#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xinfer::swap {

struct SwapModelSpec {
    std::string id;
    std::vector<std::string> aliases;
    std::filesystem::path model_path;
    std::filesystem::path config_path;
    std::string cmd;
    std::vector<std::string> extra_args;
    std::string preset;
    bool uncensored           = false;
    std::uint32_t ttl_seconds = 0; // 0 inherits SwapConfig::ttl_seconds
    std::unordered_map<std::string, std::string> env;
};

struct SwapConfig {
    std::string host                     = "127.0.0.1";
    std::uint16_t port                   = 8080;
    std::string api_key;
    std::filesystem::path serve_binary;
    std::filesystem::path models_dir;
    std::filesystem::path wcache_dir;
    std::filesystem::path disk_kv_dir;
    std::filesystem::path repo_root;
    std::uint32_t ttl_seconds            = 900;
    std::uint32_t health_timeout_seconds = 240;
    std::vector<SwapModelSpec> models;
};

[[nodiscard]] SwapConfig load_swap_config(const std::filesystem::path& path);
void save_swap_config_json(const std::filesystem::path& path, const SwapConfig& config);

[[nodiscard]] const SwapModelSpec* resolve_model_spec(const SwapConfig& config,
                                                      std::string_view requested_id);

[[nodiscard]] std::string build_backend_command(const SwapModelSpec& spec, const SwapConfig& config,
                                                std::uint16_t backend_port);

[[nodiscard]] std::optional<std::string> extract_requested_model(std::string_view json_body);

} // namespace xinfer::swap
