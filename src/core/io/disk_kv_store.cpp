#include "core/io/disk_kv_store.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace ninfer::io {
namespace {

constexpr std::size_t kAlignment   = 4096;
constexpr std::size_t kTrailerSize = 128;
constexpr std::uint64_t kNoStamp   = 0;

constexpr std::size_t round_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) / alignment * alignment;
}

std::string index_path_for(const std::string& data_path) { return data_path + ".idx"; }
#if defined(_WIN32)
std::string header_path_for(const std::string& data_path) { return data_path + ".hdr"; }
#endif

struct CrcTables {
    std::array<std::array<std::uint32_t, 256>, 8> t{};

    CrcTables() noexcept {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) { c = (c & 1U) != 0 ? 0xEDB88320U ^ (c >> 1U) : c >> 1U; }
            t[0][i] = c;
        }
        for (std::size_t s = 1; s < t.size(); ++s) {
            for (std::uint32_t i = 0; i < 256; ++i) {
                t[s][i] = (t[s - 1][i] >> 8U) ^ t[0][t[s - 1][i] & 0xFFU];
            }
        }
    }
};

std::uint32_t load_le32(const std::byte* bytes) noexcept {
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

std::runtime_error os_error(const std::string& path, const char* operation) {
#if defined(_WIN32)
    return std::runtime_error(path + ": " + operation + ": Win32 error " +
                              std::to_string(static_cast<unsigned long>(::GetLastError())));
#else
    return std::runtime_error(path + ": " + operation + ": " + std::strerror(errno));
#endif
}

} // namespace

std::uint32_t DiskKVStore::crc32(std::span<const std::byte> data) noexcept {
    static const CrcTables tables;
    const auto& t      = tables.t;
    const std::byte* p = data.data();
    std::size_t n      = data.size();
    std::uint32_t c    = 0xFFFFFFFFU;
    while (n >= 8) {
        c ^= load_le32(p);
        const std::uint32_t next = load_le32(p + 4);
        c = t[7][c & 0xFFU] ^ t[6][(c >> 8U) & 0xFFU] ^ t[5][(c >> 16U) & 0xFFU] ^ t[4][c >> 24U] ^
            t[3][next & 0xFFU] ^ t[2][(next >> 8U) & 0xFFU] ^ t[1][(next >> 16U) & 0xFFU] ^
            t[0][next >> 24U];
        p += 8;
        n -= 8;
    }
    for (; n > 0; --n, ++p) { c = t[0][(c ^ static_cast<std::uint32_t>(*p)) & 0xFFU] ^ (c >> 8U); }
    return c ^ 0xFFFFFFFFU;
}

std::size_t DiskKVStore::slot_pitch() const noexcept {
#if defined(_WIN32)
    return round_up(options_.slot_size, kAlignment);
#else
    return round_up(kSlotHeaderSize + options_.slot_size, kAlignment);
#endif
}

std::size_t DiskKVStore::payload_offset(std::uint32_t slot) const noexcept {
#if defined(_WIN32)
    return static_cast<std::size_t>(slot) * slot_pitch();
#else
    return static_cast<std::size_t>(slot) * slot_pitch() + kSlotHeaderSize;
#endif
}

DiskKVStore::Header& DiskKVStore::header(std::uint32_t slot) const noexcept {
#if defined(_WIN32)
    return *reinterpret_cast<Header*>(base_ + static_cast<std::size_t>(slot) * kSlotHeaderSize);
#else
    return *reinterpret_cast<Header*>(base_ + static_cast<std::size_t>(slot) * slot_pitch());
#endif
}

bool DiskKVStore::matches(const Header& header, const DiskKVIdentity& id) noexcept {
    return header.magic == Header::kMagic && header.lo == id.lo && header.hi == id.hi &&
           header.tag == id.tag && header.frontier == id.frontier;
}

DiskKVStore::DiskKVStore(Options options) : options_(std::move(options)) {
    if (options_.path.empty()) throw std::invalid_argument("disk KV store path is empty");
    if (options_.slot_size == 0 || options_.slot_size > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("disk KV store slot size is invalid");
    }
    if (options_.max_slots == 0) {
        const std::size_t slots = options_.capacity_bytes / slot_pitch();
        if (slots == 0) throw std::invalid_argument("disk KV store capacity holds no slot");
        options_.max_slots = static_cast<std::uint32_t>(
            std::min<std::size_t>(slots, std::numeric_limits<std::uint32_t>::max()));
    }
    max_slots_ = options_.max_slots;
    file_bytes_ =
        round_up(static_cast<std::size_t>(max_slots_) * slot_pitch(), kAlignment) + kTrailerSize;

    std::error_code error;
    const auto existing = std::filesystem::file_size(options_.path, error);
    const bool reuse    = !error && existing > 0;
    if (reuse && existing < file_bytes_) {
        throw std::runtime_error(options_.path +
                                 ": disk KV store is smaller than its configured geometry");
    }
    map_file(!reuse);
    slot_ids_.resize(max_slots_);
    readers_.assign(max_slots_, 0);
    lru_stamps_.assign(max_slots_, kNoStamp);
    if (!load_index()) rebuild_from_scan();
}

DiskKVStore::~DiskKVStore() {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_direct_storage) {
        DirectStorage14Engine::instance().close_file(options_.path);
    }
#endif
    unmap_file();
}

#if defined(_WIN32)

void DiskKVStore::map_file(bool create) {
    const std::filesystem::path data_path(options_.path);
    if (!data_path.parent_path().empty()) {
        std::filesystem::create_directories(data_path.parent_path());
    }
    if (create) {
        const HANDLE data_file = ::CreateFileW(
            data_path.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (data_file == INVALID_HANDLE_VALUE) throw os_error(options_.path, "CreateFileW");
        LARGE_INTEGER data_size{};
        data_size.QuadPart = static_cast<LONGLONG>(file_bytes_);
        const bool ok_data = ::SetFilePointerEx(data_file, data_size, nullptr, FILE_BEGIN) &&
                             ::SetEndOfFile(data_file);
        ::CloseHandle(data_file);
        if (!ok_data) throw os_error(options_.path, "SetEndOfFile");
    }

    const std::string hdr_str = header_path_for(options_.path);
    const std::filesystem::path hdr_path(hdr_str);
    std::error_code ec;
    const std::size_t hdr_bytes =
        round_up(static_cast<std::size_t>(max_slots_) * kSlotHeaderSize, kAlignment);
    const bool hdr_exists =
        !std::filesystem::file_size(hdr_path, ec) ? false
                                                  : (!ec && std::filesystem::file_size(hdr_path, ec) >= hdr_bytes);
    const HANDLE hdr_file = ::CreateFileW(
        hdr_path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hdr_file == INVALID_HANDLE_VALUE) throw os_error(hdr_str, "CreateFileW");
    file_handle_ = reinterpret_cast<std::intptr_t>(hdr_file);
    if (!hdr_exists) {
        LARGE_INTEGER size{};
        size.QuadPart = static_cast<LONGLONG>(hdr_bytes);
        if (!::SetFilePointerEx(hdr_file, size, nullptr, FILE_BEGIN) || !::SetEndOfFile(hdr_file)) {
            const auto err = os_error(hdr_str, "SetEndOfFile");
            unmap_file();
            throw err;
        }
    }
    const HANDLE mapping = ::CreateFileMappingW(
        hdr_file, nullptr, PAGE_READWRITE, static_cast<DWORD>(std::uint64_t{hdr_bytes} >> 32U),
        static_cast<DWORD>(hdr_bytes & 0xFFFFFFFFULL), nullptr);
    if (!mapping) {
        const auto err = os_error(hdr_str, "CreateFileMappingW");
        unmap_file();
        throw err;
    }
    map_handle_ = reinterpret_cast<std::intptr_t>(mapping);
    void* view  = ::MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, hdr_bytes);
    if (!view) {
        const auto err = os_error(hdr_str, "MapViewOfFile");
        unmap_file();
        throw err;
    }
    base_ = static_cast<std::byte*>(view);
}

void DiskKVStore::unmap_file() noexcept {
    if (base_) ::UnmapViewOfFile(base_);
    if (map_handle_ != -1) ::CloseHandle(reinterpret_cast<HANDLE>(map_handle_));
    if (file_handle_ != -1) ::CloseHandle(reinterpret_cast<HANDLE>(file_handle_));
    base_        = nullptr;
    map_handle_  = -1;
    file_handle_ = -1;
}

bool DiskKVStore::write_payload(std::uint32_t slot, std::span<const std::byte> bytes) noexcept {
    std::lock_guard io_lock(io_mutex_);
#if defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_direct_storage) {
        DirectStorage14Engine::instance().close_file(options_.path);
    }
#endif
    const std::filesystem::path data_path(options_.path);
    const HANDLE file = ::CreateFileW(
        data_path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    std::size_t done = 0;
    bool ok          = true;
    while (done < bytes.size()) {
        const std::uint64_t offset = payload_offset(slot) + done;
        OVERLAPPED at{};
        at.Offset         = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
        at.OffsetHigh     = static_cast<DWORD>(offset >> 32U);
        const auto length = static_cast<DWORD>(
            std::min<std::size_t>(bytes.size() - done, std::size_t{1} << 30U));
        DWORD written = 0;
        if (!::WriteFile(file, bytes.data() + done, length, &written, &at) || written == 0) {
            ok = false;
            break;
        }
        done += written;
    }
    ::CloseHandle(file);
    return ok;
}

bool DiskKVStore::read_payload(std::uint32_t slot, std::span<std::byte> destination) noexcept {
    std::lock_guard io_lock(io_mutex_);
    const std::filesystem::path data_path(options_.path);
    const HANDLE file = ::CreateFileW(
        data_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    std::size_t done = 0;
    bool ok          = true;
    while (done < destination.size()) {
        const std::uint64_t offset = payload_offset(slot) + done;
        OVERLAPPED at{};
        at.Offset         = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
        at.OffsetHigh     = static_cast<DWORD>(offset >> 32U);
        const auto length = static_cast<DWORD>(
            std::min<std::size_t>(destination.size() - done, std::size_t{1} << 30U));
        DWORD read = 0;
        if (!::ReadFile(file, destination.data() + done, length, &read, &at) || read == 0) {
            ok = false;
            break;
        }
        done += read;
    }
    ::CloseHandle(file);
    return ok;
}

#else

void DiskKVStore::map_file(bool create) {
    const std::filesystem::path path(options_.path);
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const int fd = ::open(options_.path.c_str(), create ? O_RDWR | O_CREAT : O_RDWR, 0644);
    if (fd < 0) throw os_error(options_.path, "open");
    file_handle_ = fd;
    if (create && ::ftruncate(fd, static_cast<off_t>(file_bytes_)) != 0) {
        const auto err = os_error(options_.path, "ftruncate");
        unmap_file();
        throw err;
    }
    void* mapped = ::mmap(nullptr, file_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        const auto err = os_error(options_.path, "mmap");
        unmap_file();
        throw err;
    }
    base_ = static_cast<std::byte*>(mapped);
}

void DiskKVStore::unmap_file() noexcept {
    if (base_) ::munmap(base_, file_bytes_);
    if (file_handle_ >= 0) ::close(static_cast<int>(file_handle_));
    base_        = nullptr;
    file_handle_ = -1;
}

bool DiskKVStore::write_payload(std::uint32_t slot, std::span<const std::byte> bytes) noexcept {
    const int fd     = static_cast<int>(file_handle_);
    std::size_t done = 0;
    while (done < bytes.size()) {
        const ssize_t written = ::pwrite(fd, bytes.data() + done, bytes.size() - done,
                                         static_cast<off_t>(payload_offset(slot) + done));
        if (written <= 0) return false;
        done += static_cast<std::size_t>(written);
    }
    return true;
}

bool DiskKVStore::read_payload(std::uint32_t slot, std::span<std::byte> destination) noexcept {
    const int fd     = static_cast<int>(file_handle_);
    std::size_t done = 0;
    while (done < destination.size()) {
        const ssize_t read = ::pread(fd, destination.data() + done, destination.size() - done,
                                     static_cast<off_t>(payload_offset(slot) + done));
        if (read <= 0) return false;
        done += static_cast<std::size_t>(read);
    }
    return true;
}

#endif

bool DiskKVStore::load_index() {
    std::ifstream in(index_path_for(options_.path), std::ios::binary);
    if (!in) return false;
    IndexHeader ih{};
    in.read(reinterpret_cast<char*>(&ih), sizeof(ih));
    if (!in || ih.magic != IndexHeader::kMagic || ih.version != IndexHeader::kVersion ||
        ih.slot_size != options_.slot_size || ih.max_slots != max_slots_ || ih.count > max_slots_) {
        return false;
    }
    std::vector<IndexRow> rows(ih.count);
    if (ih.count > 0) {
        in.read(reinterpret_cast<char*>(rows.data()),
                static_cast<std::streamsize>(rows.size() * sizeof(IndexRow)));
        if (!in) return false;
    }
    std::vector<bool> used(max_slots_, false);
    for (const auto& row : rows) {
        if (row.slot >= max_slots_ || used[row.slot]) return false;
        const Header& h = header(row.slot);
        const DiskKVIdentity id{row.lo, row.hi, row.tag, row.frontier};
        if (!matches(h, id) || h.uncompressed_bytes != options_.slot_size ||
            h.stored_bytes == 0 || h.stored_bytes > options_.slot_size) {
            return false;
        }
        used[row.slot]          = true;
        slot_ids_[row.slot]     = id;
        live_[id]               = row.slot;
        const std::uint64_t st  = h.last_used ? h.last_used : next_stamp_;
        next_stamp_             = std::max(next_stamp_, st + 1);
        lru_stamps_[row.slot]   = st;
        lru_.emplace(st, row.slot);
    }
    for (std::uint32_t s = 0; s < max_slots_; ++s) {
        if (!used[s]) free_slots_.push_back(s);
    }
    return true;
}

void DiskKVStore::rebuild_from_scan() {
    live_.clear();
    lru_.clear();
    free_slots_.clear();
    std::fill(lru_stamps_.begin(), lru_stamps_.end(), kNoStamp);
    next_stamp_ = 1;
    for (std::uint32_t s = 0; s < max_slots_; ++s) {
        const Header& h = header(s);
        if (h.magic == Header::kMagic && h.uncompressed_bytes == options_.slot_size &&
            h.stored_bytes > 0 && h.stored_bytes <= options_.slot_size) {
            const DiskKVIdentity id{h.lo, h.hi, h.tag, h.frontier};
            if (!live_.contains(id)) {
                live_[id]             = s;
                slot_ids_[s]          = id;
                const std::uint64_t st = h.last_used ? h.last_used : next_stamp_;
                next_stamp_           = std::max(next_stamp_, st + 1);
                lru_stamps_[s]        = st;
                lru_.emplace(st, s);
                continue;
            }
        }
        free_slots_.push_back(s);
    }
    index_dirty_ = true;
}

std::uint32_t DiskKVStore::live_slots() const {
    std::lock_guard lock(mutex_);
    return static_cast<std::uint32_t>(live_.size());
}

DiskKVStore::Stats DiskKVStore::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

bool DiskKVStore::contains(const DiskKVIdentity& id) const {
    std::lock_guard lock(mutex_);
    return live_.contains(id);
}

std::optional<std::uint32_t> DiskKVStore::allocate_slot(std::vector<DiskKVIdentity>* evicted) {
    if (!free_slots_.empty()) {
        const std::uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        return slot;
    }
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        const std::uint32_t slot = it->second;
        if (readers_[slot] > 0) continue;
        const DiskKVIdentity victim = slot_ids_[slot];
        lru_.erase(it);
        lru_stamps_[slot] = kNoStamp;
        live_.erase(victim);
        if (evicted) evicted->push_back(victim);
        ++stats_.evictions;
        index_dirty_ = true;
        return slot;
    }
    return std::nullopt;
}

bool DiskKVStore::upsert_page(const DiskKVIdentity& id, std::span<const std::byte> bytes,
                              std::vector<DiskKVIdentity>* evicted) {
    if (bytes.size() != options_.slot_size) return false;

    std::vector<std::byte> compressed;
    bool use_zstd = false;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_zstd && options_.enable_direct_storage) {
        auto& ds = DirectStorage14Engine::instance();
        if (ds.available() && ds.compress_zstd(bytes, compressed)) {
            use_zstd = true;
        }
    }
#endif
    const std::span<const std::byte> payload =
        use_zstd ? std::span<const std::byte>(compressed) : bytes;
    const std::uint32_t crc = options_.verify_crc ? crc32(bytes) : 0;

    std::uint32_t slot = 0;
    {
        std::lock_guard lock(mutex_);
        if (const auto found = live_.find(id); found != live_.end()) {
            slot = found->second;
            if (lru_stamps_[slot] != kNoStamp) lru_.erase({lru_stamps_[slot], slot});
            const std::uint64_t stamp = next_stamp_++;
            lru_stamps_[slot]         = stamp;
            lru_.emplace(stamp, slot);
            header(slot).last_used = stamp;
            return true;
        }
        const auto allocated = allocate_slot(evicted);
        if (!allocated) return false;
        slot            = *allocated;
        readers_[slot] += 1;
    }

    const bool ok = write_payload(slot, payload);

    {
        std::lock_guard lock(mutex_);
        readers_[slot] -= 1;
        if (!ok) {
            header(slot).magic = 0;
            free_slots_.push_back(slot);
            return false;
        }
        const std::uint64_t stamp = next_stamp_++;
        Header& h                 = header(slot);
        h.magic                   = Header::kMagic;
        h.flags                   = use_zstd ? Header::kFlagZstd : 0;
        h.last_used               = stamp;
        h.lo                      = id.lo;
        h.hi                      = id.hi;
        h.tag                     = id.tag;
        h.frontier                = id.frontier;
        h.crc                     = crc;
        h.stored_bytes            = static_cast<std::uint32_t>(payload.size());
        h.uncompressed_bytes      = static_cast<std::uint32_t>(bytes.size());

        slot_ids_[slot]   = id;
        live_[id]         = slot;
        lru_stamps_[slot] = stamp;
        lru_.emplace(stamp, slot);
        index_dirty_ = true;
        ++stats_.spills;
        stats_.spill_bytes += bytes.size();
        stats_.compressed_bytes += payload.size();
    }

    if (!options_.defer_index_updates) flush_index();
    return true;
}

std::optional<DiskKVStore::SlotInfo> DiskKVStore::claim_read(const DiskKVIdentity& id) {
    std::lock_guard lock(mutex_);
    const auto found = live_.find(id);
    if (found == live_.end()) return std::nullopt;
    const std::uint32_t slot = found->second;
    const Header& h          = header(slot);
    if (!matches(h, id) || h.uncompressed_bytes != options_.slot_size || h.stored_bytes == 0 ||
        h.stored_bytes > options_.slot_size) {
        return std::nullopt;
    }
    ++readers_[slot];
    return SlotInfo{
        .slot               = slot,
        .offset             = payload_offset(slot),
        .stored_bytes       = h.stored_bytes,
        .uncompressed_bytes = h.uncompressed_bytes,
        .crc                = h.crc,
        .zstd               = (h.flags & Header::kFlagZstd) != 0,
    };
}

void DiskKVStore::release_read(std::uint32_t slot, bool intact) {
    std::lock_guard lock(mutex_);
    if (readers_[slot] > 0) --readers_[slot];
    if (intact && lru_stamps_[slot] != kNoStamp) {
        lru_.erase({lru_stamps_[slot], slot});
        const std::uint64_t stamp = next_stamp_++;
        lru_stamps_[slot]         = stamp;
        lru_.emplace(stamp, slot);
        header(slot).last_used = stamp;
    }
}

bool DiskKVStore::read_page(const DiskKVIdentity& id, std::span<std::byte> destination) {
    if (destination.size() != options_.slot_size) return false;
    const auto claim = claim_read(id);
    if (!claim) return false;

    bool ok = false;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_direct_storage) {
        auto& ds = DirectStorage14Engine::instance();
        if (ds.available()) {
            const std::filesystem::path file_path(options_.path);
            const DirectStorageHostRead req{
                .file_index         = 0,
                .file_offset        = claim->offset,
                .source_bytes       = claim->stored_bytes,
                .uncompressed_bytes = claim->uncompressed_bytes,
                .compression =
                    claim->zstd ? DirectStorageCompression::Zstd : DirectStorageCompression::None,
                .destination = destination.data(),
            };
            {
                std::lock_guard io_lock(io_mutex_);
                ok = ds.read_to_host(std::span(&file_path, 1), std::span(&req, 1)) ==
                     DirectStorageStatus::Ok;
            }
            if (ok) {
                std::lock_guard lock(mutex_);
                ++stats_.direct_storage_reads;
            }
        }
    }
#endif
    if (!ok) {
        if (claim->zstd) {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
            std::vector<std::byte> compressed(claim->stored_bytes);
            if (read_payload(claim->slot, compressed)) {
                ok = DirectStorage14Engine::instance().decompress_zstd_cpu(compressed, destination);
            }
#endif
        } else {
            ok = read_payload(claim->slot, destination);
        }
    }
    if (ok && options_.verify_crc) {
        ok = crc32(destination) == claim->crc;
    }
    release_read(claim->slot, ok);
    if (ok) {
        std::lock_guard lock(mutex_);
        ++stats_.restores;
        stats_.restore_bytes += destination.size();
    }
    return ok;
}

struct DiskKVStore::PendingDeviceRestoreState {
    DiskKVStore* owner = nullptr;
    std::vector<DiskKVRestoreTarget> targets;
    std::vector<SlotInfo> claims;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    std::filesystem::path file_path;
    std::vector<DirectStorageSegment> segments;
    std::uint64_t zstd_count = 0;
    DirectStorageDeviceWave wave{};
    std::size_t next_segment = 0;
#endif
    bool empty     = false;
    bool finalized = false;

    ~PendingDeviceRestoreState() {
        if (finalized || !owner) return;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
        if (wave.active) {
            DirectStorage14Engine::instance().abort_device_batch(wave);
        }
#endif
        for (const auto& c : claims) {
            owner->release_read(c.slot, false);
        }
        finalized = true;
    }
};

std::optional<DiskKVStore::PendingDeviceRestore>
DiskKVStore::submit_restore_batch_to_device(std::span<const DiskKVRestoreTarget> targets) {
    if (targets.empty()) {
        auto state   = std::make_shared<PendingDeviceRestoreState>();
        state->empty = true;
        state->finalized = true;
        return PendingDeviceRestore{std::move(state)};
    }
    for (const auto& t : targets) {
        if (!t.destination || t.bytes != options_.slot_size) return std::nullopt;
    }

    auto state     = std::make_shared<PendingDeviceRestoreState>();
    state->owner   = this;
    state->targets.assign(targets.begin(), targets.end());
    state->claims.reserve(targets.size());
    for (const auto& t : targets) {
        const auto claim = claim_read(t.id);
        if (!claim) {
            for (const auto& prev : state->claims) release_read(prev.slot, false);
            state->claims.clear();
            state->finalized = true;
            return std::nullopt;
        }
        state->claims.push_back(*claim);
    }

#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_direct_storage) {
        auto& ds = DirectStorage14Engine::instance();
        if (ds.available() && ds.prepare_device_staging()) {
            state->segments.reserve(state->claims.size());
            for (const auto& c : state->claims) {
                if (c.zstd) ++state->zstd_count;
                state->segments.push_back(DirectStorageSegment{
                    .file_index         = 0,
                    .file_offset        = c.offset,
                    .source_bytes       = c.stored_bytes,
                    .uncompressed_bytes = c.uncompressed_bytes,
                    .compression =
                        c.zstd ? DirectStorageCompression::Zstd : DirectStorageCompression::None,
                });
            }
            state->file_path = std::filesystem::path(options_.path);
            std::lock_guard io_lock(io_mutex_);
            (void)ds.submit_device_batch(std::span(&state->file_path, 1), state->segments, 0,
                                         state->wave, state->next_segment);
        }
    }
#endif

    return PendingDeviceRestore{std::move(state)};
}

bool DiskKVStore::finish_restore_batch_to_device(PendingDeviceRestore& pending,
                                                 cudaStream_t stream) {
    if (!pending.state) return false;
    auto state = std::move(pending.state);
    if (state->empty) return true;
    if (state->finalized || state->owner != this) return false;

    bool all_ok = false;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_direct_storage) {
        auto& ds = DirectStorage14Engine::instance();
        const auto consumer = [&](const std::byte* d_staging, std::size_t first_segment,
                                  std::span<const std::size_t> segment_offsets) {
            for (std::size_t i = 0; i < segment_offsets.size(); ++i) {
                const auto& target = state->targets[first_segment + i];
                if (cudaMemcpyAsync(target.destination, d_staging + segment_offsets[i],
                                    target.bytes, cudaMemcpyDeviceToDevice,
                                    stream) != cudaSuccess) {
                    return false;
                }
            }
            return true;
        };

        if (state->wave.active) {
            DirectStorageStatus status = DirectStorageStatus::Ok;
            while (state->wave.active) {
                DirectStorageDeviceWave next_wave{};
                std::size_t after_next = state->next_segment;
                if (state->next_segment < state->segments.size()) {
                    std::lock_guard io_lock(io_mutex_);
                    const auto sub_st = ds.submit_device_batch(
                        std::span(&state->file_path, 1), state->segments, state->next_segment,
                        next_wave, after_next);
                    if (sub_st != DirectStorageStatus::Ok &&
                        sub_st != DirectStorageStatus::Unavailable) {
                        status = sub_st;
                        ds.abort_device_batch(state->wave);
                        break;
                    }
                }

                status = ds.finish_device_batch(state->wave, stream, consumer);
                if (status != DirectStorageStatus::Ok) {
                    ds.abort_device_batch(next_wave);
                    break;
                }

                if (!next_wave.active && state->next_segment < state->segments.size()) {
                    // Window became free after finish_device_batch; continue pipelining remaining waves.
                    std::lock_guard io_lock(io_mutex_);
                    status = ds.submit_device_batch(std::span(&state->file_path, 1), state->segments,
                                                    state->next_segment, next_wave, after_next);
                    if (status != DirectStorageStatus::Ok) break;
                }
                state->wave         = std::move(next_wave);
                state->next_segment = after_next;
            }
            if (status == DirectStorageStatus::Ok) {
                all_ok = true;
                std::lock_guard lock(mutex_);
                stats_.direct_storage_reads += state->claims.size();
                stats_.gpu_zstd_restores += state->zstd_count;
            }
        } else if (!state->segments.empty() && ds.available() && ds.prepare_device_staging()) {
            DirectStorageStatus status = DirectStorageStatus::Unavailable;
            {
                std::lock_guard io_lock(io_mutex_);
                status = ds.stream_to_device(std::span(&state->file_path, 1), state->segments,
                                             stream, consumer);
            }
            if (status == DirectStorageStatus::Ok) {
                all_ok = true;
                std::lock_guard lock(mutex_);
                stats_.direct_storage_reads += state->claims.size();
                stats_.gpu_zstd_restores += state->zstd_count;
            }
        }
    }
#endif

    if (!all_ok) {
        std::vector<std::byte> host_buf(options_.slot_size);
        all_ok = true;
        for (std::size_t i = 0; i < state->targets.size(); ++i) {
            bool ok = false;
            if (state->claims[i].zstd) {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
                std::vector<std::byte> compressed(state->claims[i].stored_bytes);
                if (read_payload(state->claims[i].slot, compressed)) {
                    ok = DirectStorage14Engine::instance().decompress_zstd_cpu(compressed,
                                                                               host_buf);
                }
#endif
            } else {
                ok = read_payload(state->claims[i].slot, host_buf);
            }
            if (ok && options_.verify_crc) ok = crc32(host_buf) == state->claims[i].crc;
            if (!ok || cudaMemcpy(state->targets[i].destination, host_buf.data(),
                                  state->targets[i].bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                all_ok = false;
                break;
            }
        }
    }

    for (const auto& c : state->claims) release_read(c.slot, all_ok);
    state->finalized = true;
    if (all_ok) {
        std::lock_guard lock(mutex_);
        stats_.restores += state->targets.size();
        stats_.restore_bytes += state->targets.size() * options_.slot_size;
    }
    return all_ok;
}

bool DiskKVStore::restore_batch_to_device(std::span<const DiskKVRestoreTarget> targets,
                                          cudaStream_t stream) {
    auto pending = submit_restore_batch_to_device(targets);
    if (!pending) return false;
    return finish_restore_batch_to_device(*pending, stream);
}

bool DiskKVStore::restore_batch_to_host(std::span<const DiskKVRestoreTarget> targets) {
    if (targets.empty()) return true;
    for (const auto& t : targets) {
        if (!t.destination || t.bytes != options_.slot_size) return false;
    }

    std::vector<SlotInfo> claims;
    claims.reserve(targets.size());
    for (const auto& t : targets) {
        const auto claim = claim_read(t.id);
        if (!claim) {
            for (const auto& prev : claims) release_read(prev.slot, false);
            return false;
        }
        claims.push_back(*claim);
    }

    bool all_ok = false;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (options_.enable_direct_storage) {
        auto& ds = DirectStorage14Engine::instance();
        if (ds.available()) {
            std::vector<DirectStorageHostRead> reqs;
            reqs.reserve(claims.size());
            for (std::size_t i = 0; i < claims.size(); ++i) {
                reqs.push_back(DirectStorageHostRead{
                    .file_index         = 0,
                    .file_offset        = claims[i].offset,
                    .source_bytes       = claims[i].stored_bytes,
                    .uncompressed_bytes = claims[i].uncompressed_bytes,
                    .compression        = claims[i].zstd ? DirectStorageCompression::Zstd
                                                         : DirectStorageCompression::None,
                    .destination        = targets[i].destination,
                });
            }
            const std::filesystem::path file_path(options_.path);
            DirectStorageStatus host_status = DirectStorageStatus::Unavailable;
            {
                std::lock_guard io_lock(io_mutex_);
                host_status = ds.read_to_host(std::span(&file_path, 1), reqs);
            }
            if (host_status == DirectStorageStatus::Ok) {
                all_ok = true;
                if (options_.verify_crc) {
                    for (std::size_t i = 0; i < targets.size(); ++i) {
                        if (crc32({static_cast<const std::byte*>(targets[i].destination),
                                   targets[i].bytes}) != claims[i].crc) {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if (all_ok) {
                    std::lock_guard lock(mutex_);
                    stats_.direct_storage_reads += claims.size();
                }
            }
        }
    }
#endif

    if (!all_ok) {
        all_ok = true;
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const std::span<std::byte> dst(static_cast<std::byte*>(targets[i].destination),
                                           targets[i].bytes);
            bool ok = false;
            if (claims[i].zstd) {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
                std::vector<std::byte> compressed(claims[i].stored_bytes);
                if (read_payload(claims[i].slot, compressed)) {
                    ok = DirectStorage14Engine::instance().decompress_zstd_cpu(compressed, dst);
                }
#endif
            } else {
                ok = read_payload(claims[i].slot, dst);
            }
            if (ok && options_.verify_crc) ok = crc32(dst) == claims[i].crc;
            if (!ok) {
                all_ok = false;
                break;
            }
        }
    }

    for (const auto& c : claims) release_read(c.slot, all_ok);
    if (all_ok) {
        std::lock_guard lock(mutex_);
        stats_.restores += targets.size();
        stats_.restore_bytes += targets.size() * options_.slot_size;
    }
    return all_ok;
}

void DiskKVStore::flush_index() {
    std::vector<IndexRow> rows;
    {
        std::lock_guard lock(mutex_);
        if (!index_dirty_) return;
        rows.reserve(live_.size());
        for (const auto& [id, slot] : live_) {
            rows.push_back(IndexRow{id.lo, id.hi, id.tag, id.frontier, slot, 0});
        }
        index_dirty_ = false;
    }
    const std::string target = index_path_for(options_.path);
    const std::string tmp    = target + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        IndexHeader ih{
            .magic     = IndexHeader::kMagic,
            .version   = IndexHeader::kVersion,
            .slot_size = options_.slot_size,
            .max_slots = max_slots_,
            .count     = static_cast<std::uint32_t>(rows.size()),
        };
        out.write(reinterpret_cast<const char*>(&ih), sizeof(ih));
        if (!rows.empty()) {
            out.write(reinterpret_cast<const char*>(rows.data()),
                      static_cast<std::streamsize>(rows.size() * sizeof(IndexRow)));
        }
        if (!out) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, target, ec);
}

} // namespace ninfer::io
