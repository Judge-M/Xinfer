#include "artifact/zstd_weight_cache.h"

#include "core/io/file.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>

namespace ninfer::artifact {
namespace {

std::optional<std::filesystem::path>& dir_override() {
    static std::optional<std::filesystem::path> path;
    return path;
}

constexpr std::uint64_t kCacheMagic   = 0x34315344574E494EULL; // "NINWDS14"
constexpr std::uint32_t kCacheVersion = 1;

struct CacheHeader {
    std::uint64_t magic   = kCacheMagic;
    std::uint32_t version = kCacheVersion;
    std::uint32_t count   = 0;
    ArtifactId id{};
};

std::string format_id(const ArtifactId& id) {
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto b : id) {
        out << std::setw(2) << static_cast<unsigned int>(static_cast<unsigned char>(b));
    }
    return out.str();
}

} // namespace

void ZstdWeightCache::set_configured_directory(std::optional<std::filesystem::path> dir) {
    if (dir && dir->empty()) dir.reset();
    dir_override() = std::move(dir);
}

std::optional<std::filesystem::path> ZstdWeightCache::configured_directory() {
    if (const auto& override_dir = dir_override(); override_dir && !override_dir->empty()) {
        return override_dir;
    }
#if defined(_WIN32)
    char* buf     = nullptr;
    std::size_t n = 0;
    if (_dupenv_s(&buf, &n, "NINFER_WEIGHT_ZSTD_CACHE") == 0 && buf != nullptr) {
        std::string val(buf);
        std::free(buf);
        if (!val.empty()) return std::filesystem::path(val);
    }
    return std::nullopt;
#else
    if (const char* v = std::getenv("NINFER_WEIGHT_ZSTD_CACHE"); v && *v) {
        return std::filesystem::path(v);
    }
    return std::nullopt;
#endif
}

std::filesystem::path ZstdWeightCache::cache_file_path(const std::filesystem::path& dir,
                                                       const ArtifactId& id) {
    return dir / ("weights_" + format_id(id) + ".ds14zst");
}

bool ZstdWeightCache::load(const std::filesystem::path& cache_path, const ArtifactId& id,
                           std::vector<ChunkRecord>& chunks) {
    std::ifstream in(cache_path, std::ios::binary);
    if (!in) return false;
    CacheHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!in || header.magic != kCacheMagic || header.version != kCacheVersion ||
        header.id != id || header.count == 0) {
        return false;
    }
    chunks.resize(header.count);
    in.read(reinterpret_cast<char*>(chunks.data()),
            static_cast<std::streamsize>(chunks.size() * sizeof(ChunkRecord)));
    return static_cast<bool>(in);
}

bool ZstdWeightCache::build(const std::filesystem::path& cache_path, const ArtifactId& id,
                            std::span<const std::filesystem::path> source_files,
                            std::span<const ChunkRecord> planned_chunks) {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    auto& ds = io::DirectStorage14Engine::instance();
    if (!ds.available() || planned_chunks.empty()) return false;

    std::error_code ec;
    if (!cache_path.parent_path().empty()) {
        std::filesystem::create_directories(cache_path.parent_path(), ec);
        if (ec) return false;
    }

    std::vector<io::ReadOnlyFile> open_files;
    open_files.reserve(source_files.size());
    for (const auto& p : source_files) {
        open_files.emplace_back(p, io::ReadMode::Buffered);
    }

    std::filesystem::path tmp = cache_path;
    tmp += ".tmp";

    std::vector<ChunkRecord> records(planned_chunks.begin(), planned_chunks.end());
    const std::uint64_t data_start =
        sizeof(CacheHeader) + static_cast<std::uint64_t>(records.size()) * sizeof(ChunkRecord);
    const std::uint64_t aligned_data_start = (data_start + 4095ULL) & ~4095ULL;

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        std::vector<char> pad(static_cast<std::size_t>(aligned_data_start), '\0');
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));

        std::uint64_t cursor = aligned_data_start;
        std::vector<std::byte> raw;
        std::vector<std::byte> zstd_buf;
        for (auto& rec : records) {
            raw.resize(rec.uncompressed_bytes);
            open_files[rec.source_file].read_exact(rec.source_offset, raw);

            bool ok_zstd = ds.compress_zstd(raw, zstd_buf);
            const std::span<const std::byte> payload =
                ok_zstd ? std::span<const std::byte>(zstd_buf) : std::span<const std::byte>(raw);

            rec.cache_offset     = cursor;
            rec.compressed_bytes = static_cast<std::uint32_t>(payload.size());
            rec.compressed       = ok_zstd;

            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
            if (!out) return false;
            cursor += payload.size();
            const std::uint64_t aligned_next = (cursor + 4095ULL) & ~4095ULL;
            if (aligned_next > cursor) {
                static constexpr std::array<char, 4096> zeros{};
                out.write(zeros.data(), static_cast<std::streamsize>(aligned_next - cursor));
                cursor = aligned_next;
            }
        }

        out.seekp(0, std::ios::beg);
        CacheHeader header{
            .magic   = kCacheMagic,
            .version = kCacheVersion,
            .count   = static_cast<std::uint32_t>(records.size()),
            .id      = id,
        };
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        out.write(reinterpret_cast<const char*>(records.data()),
                  static_cast<std::streamsize>(records.size() * sizeof(ChunkRecord)));
        if (!out) return false;
    }

    std::filesystem::rename(tmp, cache_path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
#else
    (void)cache_path;
    (void)id;
    (void)source_files;
    (void)planned_chunks;
    return false;
#endif
}

} // namespace ninfer::artifact
