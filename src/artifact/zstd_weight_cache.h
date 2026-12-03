#pragma once

#include "artifact/formats.h"
#include "artifact/framing.h"
#include "core/io/direct_storage_14.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::artifact {

// Optional DirectStorage 1.4.0 Zstd-compressed weight cache for .ninfer artifacts.
// When enabled via NINFER_WEIGHT_ZSTD_CACHE=<dir> (or CLI --weight-zstd-cache),
// device-bound weight chunks (up to 16 MiB each) are compressed using DirectStorage 1.4.0's
// Zstd codec on first load and streamed directly from NVMe into GPU VRAM via
// DirectStorage 1.4.0's GPU Zstd decompressor on subsequent loads.
class ZstdWeightCache {
public:
    static constexpr std::size_t kChunkBytes = 16ULL * 1024 * 1024;

    struct ChunkRecord {
        std::uint64_t source_file        = 0;
        std::uint64_t source_offset      = 0;
        std::uint32_t uncompressed_bytes = 0;
        std::uint64_t cache_offset       = 0;
        std::uint32_t compressed_bytes   = 0;
        bool compressed                  = false;
    };

    static void set_configured_directory(std::optional<std::filesystem::path> dir);
    static std::optional<std::filesystem::path> configured_directory();
    static std::filesystem::path cache_file_path(const std::filesystem::path& dir,
                                                 const ArtifactId& id);

    // Returns true if a valid complete cache exists and populates `chunks`.
    static bool load(const std::filesystem::path& cache_path, const ArtifactId& id,
                     std::vector<ChunkRecord>& chunks);

    // Writes a complete cache file atomically from device-weight spans.
    static bool build(const std::filesystem::path& cache_path, const ArtifactId& id,
                      std::span<const std::filesystem::path> source_files,
                      std::span<const ChunkRecord> planned_chunks);
};

} // namespace ninfer::artifact
