#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ninfer::artifact {

struct XinferPackOptions {
    std::uint64_t max_file_bytes = 4ULL * 1000 * 1000 * 1000; // 4 GB shards by default (HF-friendly)
    std::string recommended_preset;
    std::vector<std::string> extra_args;
    bool compress = true;
};

struct XinferPackStats {
    std::uint64_t logical_bytes     = 0;
    std::uint64_t physical_bytes    = 0;
    std::size_t chunks_total        = 0;
    std::size_t chunks_compressed   = 0;
    std::size_t files_written       = 0;
    std::string recommended_preset;
};

XinferPackStats pack_xinfer(const std::filesystem::path& input_path,
                            const std::filesystem::path& output_path,
                            const XinferPackOptions& options = {});

} // namespace ninfer::artifact
