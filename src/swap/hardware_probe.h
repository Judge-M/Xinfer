#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace xinfer::swap {

struct ScannedArtifact {
    std::string filename;
    std::filesystem::path path;
    std::uint64_t bytes = 0;
    std::string version = "v3";
    std::string format  = "ninfer-v3";
    std::string model_name;
    std::string architecture;
    std::vector<std::string> components;
    std::string recommended_preset;
    std::vector<std::string> extra_args;
    bool compatible_16gb = true;
    bool valid           = true;
    std::string error;
};

[[nodiscard]] nlohmann::json probe_hardware_json();
[[nodiscard]] std::vector<ScannedArtifact> scan_ninfer_directory(const std::filesystem::path& dir);

} // namespace xinfer::swap
