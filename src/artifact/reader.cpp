#include "artifact/reader.h"

#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "core/buffer.h"
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
#    include "core/io/direct_storage_14.h"
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <system_error>

namespace ninfer::artifact {

struct Reader::Impl {
    std::filesystem::path entry;
    std::vector<std::filesystem::path> stripe_dirs;
    Directory directory;
    ArtifactId id{};
    bool is_xinfer                           = false;
    std::uint64_t entry_payload_start        = 0;
    std::uint64_t file_bytes                 = 0;
    mutable std::uint64_t payload_read_bytes = 0;
    std::array<std::byte, kHeaderBytes> entry_header{};
    mutable std::vector<std::unique_ptr<io::ReadOnlyFile>> files;
    mutable std::vector<std::optional<WeightGeometry>> geometries;

    explicit Impl(const std::filesystem::path& path,
                  std::span<const std::filesystem::path> stripe)
        : entry(path), stripe_dirs(stripe.begin(), stripe.end()) {
        auto file    = std::make_unique<io::ReadOnlyFile>(entry);
        auto& header = entry_header;
        file->read_exact(0, header);
        if (std::equal(kEntryMagic.begin(), kEntryMagic.end(), header.begin())) {
            is_xinfer = false;
        } else if (std::equal(kXinferEntryMagic.begin(), kXinferEntryMagic.end(), header.begin())) {
            is_xinfer = true;
        } else {
            if (std::equal(kEntryMagic.begin(), kEntryMagic.end() - 1, header.begin()) &&
                header[kEntryMagic.size() - 1] == std::byte{2}) {
                throw ArtifactError(
                    entry.string() +
                    ": NInfer v2 artifact is not supported. Upgrade to v3 with: "
                    "python tools/upgrade_ninfer_v2_to_v3.py INPUT.ninfer OUTPUT.ninfer");
            }
            throw ArtifactError(entry.string() + ": expected Xinfer v1 or NInfer v3 entry magic");
        }
        const auto json_bytes = read_u64_le(header.data() + 8);
        if (!json_bytes || json_bytes > file->bytes() - kHeaderBytes ||
            json_bytes > std::numeric_limits<std::size_t>::max()) {
            throw ArtifactError(entry.string() + ": invalid directory length");
        }
        std::copy_n(header.begin() + 16, id.size(), id.begin());
        std::string text(static_cast<std::size_t>(json_bytes), '\0');
        file->read_exact(kHeaderBytes, std::as_writable_bytes(std::span(text.data(), text.size())));
        directory =
            parse_directory(parse_json(text, "artifact directory"), entry.filename().string());
        entry_payload_start = align_up(checked_add(kHeaderBytes, json_bytes, "metadata end"),
                                       kPayloadAlignment, "entry payload start");
        const auto expected =
            checked_add(entry_payload_start, directory.files[0].physical_bytes, "entry length");
        if (expected != file->bytes()) {
            throw ArtifactError(entry.string() + ": entry length differs from directory");
        }
        file_bytes = expected;
        for (std::size_t i = 1; i < directory.files.size(); ++i) {
            const auto part_len = checked_add(
                kPayloadAlignment, directory.files[i].physical_bytes, "continuation file bytes");
            file_bytes = checked_add(file_bytes, part_len, "file bytes");
        }
        for (const auto& c : directory.xinfer_chunks) {
            const auto prefix   = c.file_index == 0 ? entry_payload_start : kPayloadAlignment;
            const auto file_end = checked_add(prefix, directory.files[c.file_index].physical_bytes,
                                              "chunk file end");
            if (c.file_offset < prefix ||
                checked_add(c.file_offset, c.stored_bytes, "chunk stored end") > file_end) {
                throw ArtifactError(entry.string() + ": xinfer chunk exceeds file bounds");
            }
        }
        files.resize(directory.files.size());
        files[0] = std::move(file);
        geometries.resize(directory.objects.size());
    }

    std::filesystem::path resolve_part_path(std::size_t index) const {
        if (index == 0) return entry;
        const std::filesystem::path rel(*directory.files[index].path);
        if (!stripe_dirs.empty()) {
            std::error_code ec;
            const std::size_t count     = stripe_dirs.size();
            const std::size_t preferred = (index - 1) % count;
            for (std::size_t offset = 0; offset < count; ++offset) {
                const auto& dir  = stripe_dirs[(preferred + offset) % count];
                auto flat        = dir / rel.filename();
                if (std::filesystem::exists(flat, ec)) return flat;
                auto nested = dir / rel;
                if (nested != flat && std::filesystem::exists(nested, ec)) return nested;
            }
        }
        return entry.parent_path() / rel;
    }

    io::ReadOnlyFile open_file(std::size_t index, io::ReadMode mode) const {
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        const auto& record = directory.files[index];
        io::ReadOnlyFile input(resolve_part_path(index), mode);
        const auto prefix = index ? kPayloadAlignment : entry_payload_start;
        if (input.bytes() != checked_add(prefix, record.physical_bytes, "file length"))
            throw ArtifactError("file length differs from directory");
        std::array<std::byte, kHeaderBytes> header{};
        if (mode == io::ReadMode::Buffered) {
            input.read_exact(0, header);
        } else {
            const auto window = io::direct_read_window(input.view(), 0, header.size());
            HostBuffer buffer(window.bytes,
                              std::max<std::size_t>(256, input.view().memory_alignment));
            if (input.read_direct(window.offset, {static_cast<std::byte*>(buffer.data()),
                                                  window.bytes}) < window.required)
                throw ArtifactError("short direct file header");
            std::copy_n(static_cast<const std::byte*>(buffer.data()), header.size(),
                        header.begin());
        }
        if (index) {
            const auto& expected_part_magic = is_xinfer ? kXinferPartMagic : kPartMagic;
            if (!std::equal(expected_part_magic.begin(), expected_part_magic.end(), header.begin()) ||
                read_u64_le(header.data() + 8) != index ||
                !std::equal(id.begin(), id.end(), header.begin() + 16)) {
                throw ArtifactError(*record.path +
                                    ": continuation header does not belong to this entry");
            }
        } else if (header != entry_header) {
            throw ArtifactError("entry header differs from loaded directory");
        }
        return input;
    }

    io::ReadOnlyFile& file(std::size_t index) const {
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        if (!files[index])
            files[index] =
                std::make_unique<io::ReadOnlyFile>(open_file(index, io::ReadMode::Buffered));
        return *files[index];
    }
};

Reader::Reader(const std::filesystem::path& path,
               std::span<const std::filesystem::path> stripe_dirs) {
    try {
        impl_ = std::make_unique<Impl>(path, stripe_dirs);
    } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
}

Reader::~Reader()                            = default;
Reader::Reader(Reader&&) noexcept            = default;
Reader& Reader::operator=(Reader&&) noexcept = default;

const Directory& Reader::directory() const noexcept { return impl_->directory; }

const ArtifactId& Reader::artifact_id() const noexcept { return impl_->id; }

bool Reader::is_xinfer() const noexcept { return impl_->is_xinfer; }

bool Reader::has_xinfer_chunks() const noexcept { return !impl_->directory.xinfer_chunks.empty(); }

std::uint64_t Reader::file_bytes() const noexcept { return impl_->file_bytes; }

std::uint64_t Reader::payload_read_bytes() const noexcept { return impl_->payload_read_bytes; }

ObjectHandle Reader::find(std::string_view id) const {
    const auto found = directory().object_index.find(id);
    if (found == directory().object_index.end()) {
        throw ArtifactError("missing object " + std::string(id));
    }
    return found->second;
}

const WeightGeometry& Reader::geometry(ObjectHandle handle) const {
    const auto& tensor = directory().tensor(handle);
    auto& result       = impl_->geometries[handle.index];
    if (!result) { result = describe_tensor(tensor); }
    return *result;
}

void Reader::validate_object(ObjectHandle handle) const {
    const auto& object = directory().object(handle);
    if (std::holds_alternative<TensorObject>(object)) {
        (void)geometry(handle);
    } else if (std::get<ResourceObject>(object).encoding != kRawBytesEncoding) {
        throw ArtifactError(object_id(object) + ": unsupported resource encoding");
    }
}

std::vector<ReadSegment> Reader::segments(std::uint64_t offset, std::uint64_t bytes) const {
    const auto& data = directory();
    if (offset > data.payload_bytes || bytes > data.payload_bytes - offset) {
        throw ArtifactError("read range exceeds logical payload");
    }
    std::vector<ReadSegment> result;
    if (!bytes) { return result; }
    if (!data.xinfer_chunks.empty()) {
        const auto& chunks = data.xinfer_chunks;
        const auto found = std::upper_bound(chunks.begin(), chunks.end(), offset,
                                            [](std::uint64_t pos, const XinferChunk& c) {
                                                return pos < c.logical_begin;
                                            });
        std::size_t ci     = static_cast<std::size_t>(found - chunks.begin() - 1);
        std::uint64_t copied = 0;
        while (copied < bytes) {
            const auto& c    = chunks[ci];
            const auto local = offset + copied - c.logical_begin;
            const auto avail = static_cast<std::uint64_t>(c.uncompressed_bytes) - local;
            const auto count = std::min(bytes - copied, avail);
            result.push_back({c.file_index, checked_add(c.file_offset, local, "chunk offset"),
                              copied, count});
            copied += count;
            ++ci;
        }
        return result;
    }
    const auto found     = std::upper_bound(data.files.begin(), data.files.end(), offset,
                                            [](std::uint64_t position, const FileRecord& file) {
                                            return position < file.logical_begin;
                                        });
    std::size_t index    = static_cast<std::size_t>(found - data.files.begin() - 1);
    std::uint64_t copied = 0;
    while (copied < bytes) {
        const auto& file = data.files[index];
        const auto local = offset + copied - file.logical_begin;
        const auto count = std::min(bytes - copied, file.payload_bytes - local);
        const auto start = index == 0 ? impl_->entry_payload_start : kPayloadAlignment;
        result.push_back({index, checked_add(start, local, "file offset"), copied, count});
        copied += count;
        ++index;
    }
    return result;
}

void Reader::read_into(std::uint64_t offset, std::span<std::byte> destination) const {
    try {
        const auto& data = directory();
        if (data.xinfer_chunks.empty()) {
            for (const auto& segment : segments(offset, destination.size())) {
                impl_->file(segment.file_index)
                    .read_exact(
                        segment.file_offset,
                        destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                            static_cast<std::size_t>(segment.bytes)));
                impl_->payload_read_bytes += segment.bytes;
            }
            return;
        }
        const std::uint64_t bytes = destination.size();
        if (offset > data.payload_bytes || bytes > data.payload_bytes - offset) {
            throw ArtifactError("read range exceeds logical payload");
        }
        if (!bytes) { return; }
        const auto& chunks = data.xinfer_chunks;
        const auto found = std::upper_bound(chunks.begin(), chunks.end(), offset,
                                            [](std::uint64_t pos, const XinferChunk& c) {
                                                return pos < c.logical_begin;
                                            });
        std::size_t ci       = static_cast<std::size_t>(found - chunks.begin() - 1);
        std::uint64_t copied = 0;
        std::vector<std::byte> zbuf;
        std::vector<std::byte> ubuf;
        while (copied < bytes) {
            const auto& c    = chunks[ci];
            const auto local = offset + copied - c.logical_begin;
            const auto avail = static_cast<std::uint64_t>(c.uncompressed_bytes) - local;
            const auto count = static_cast<std::size_t>(std::min(bytes - copied, avail));
            if (!c.compressed) {
                impl_->file(c.file_index)
                    .read_exact(checked_add(c.file_offset, local, "chunk offset"),
                                destination.subspan(static_cast<std::size_t>(copied), count));
                impl_->payload_read_bytes += count;
            } else {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
                zbuf.resize(c.stored_bytes);
                ubuf.resize(c.uncompressed_bytes);
                impl_->file(c.file_index).read_exact(c.file_offset, zbuf);
                impl_->payload_read_bytes += c.stored_bytes;
                if (!io::DirectStorage14Engine::instance().decompress_zstd_cpu(zbuf, ubuf)) {
                    throw ArtifactError("failed to decompress Zstd xinfer chunk");
                }
                std::memcpy(destination.data() + copied, ubuf.data() + local, count);
#else
                throw ArtifactError("compressed .xinfer chunks require DirectStorage Zstd support");
#endif
            }
            copied += count;
            ++ci;
        }
    } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
}

std::vector<std::byte> Reader::read_range(std::uint64_t offset, std::uint64_t bytes) const {
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host read size exceeds size_t");
    }
    (void)segments(offset, bytes);
    std::vector<std::byte> result(static_cast<std::size_t>(bytes));
    read_into(offset, result);
    return result;
}

std::vector<std::byte> Reader::read_object(ObjectHandle handle) const {
    validate_object(handle);
    const auto& object = directory().object(handle);
    return read_range(object_offset(object), object_bytes(object));
}

io::ReadOnlyFile Reader::open_file(std::size_t file_index, io::ReadMode mode) const {
    try {
        return impl_->open_file(file_index, mode);
    } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
}

} // namespace ninfer::artifact
