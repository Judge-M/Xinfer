#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace xinfer::swap {

struct HfDownloadProgress {
    std::string current_file;
    std::size_t files_done        = 0;
    std::size_t files_total       = 0;
    std::uint64_t bytes_done      = 0;
    std::uint64_t bytes_total     = 0;
    double speed_bytes_per_sec    = 0.0;
    double percent                = 0.0;
    std::string log_line;
};

struct HfDownloadResult {
    bool ok = false;
    std::filesystem::path output_dir;
    std::filesystem::path primary_ninfer_file;
    std::vector<std::filesystem::path> files;
    std::string error;
};

struct HfDownloadOptions {
    std::string repo_id;
    std::filesystem::path output_dir;
    bool only_ninfer = false;
    std::string hf_token;
};

using HfProgressCallback = std::function<void(const HfDownloadProgress&)>;

[[nodiscard]] HfDownloadResult download_hf_repo(const HfDownloadOptions& options,
                                                const HfProgressCallback& on_progress,
                                                const std::atomic<bool>& cancel_flag);

struct ConverterEnvStatus {
    bool python_found   = false;
    bool ready          = false;
    bool cuda_available = false;
    bool in_xinfer_venv = false;
    std::string python_executable;
    std::filesystem::path venv_dir;
    std::string message;
};

[[nodiscard]] ConverterEnvStatus probe_converter_env();
[[nodiscard]] std::filesystem::path default_xinfer_venv_dir();
[[nodiscard]] std::string build_converter_setup_command();

} // namespace xinfer::swap
