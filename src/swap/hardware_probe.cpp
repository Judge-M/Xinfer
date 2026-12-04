#include "swap/hardware_probe.h"

#include "artifact/reader.h"
#include "core/device.h"
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
#    include "core/io/direct_storage_14.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <system_error>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

namespace xinfer::swap {
namespace {

using Json = nlohmann::json;

std::string to_lower_copy(std::string value) {
    for (char& ch : value) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return value;
}

bool has_suffix_ci(const std::string& text, const std::string& suffix) {
    if (text.size() < suffix.size()) return false;
    return to_lower_copy(text.substr(text.size() - suffix.size())) == to_lower_copy(suffix);
}

} // namespace

Json probe_hardware_json() {
    Json out;

    // System RAM snapshot.
    std::uint64_t ram_total = 0;
    std::uint64_t ram_avail = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (::GlobalMemoryStatusEx(&mem)) {
        ram_total = static_cast<std::uint64_t>(mem.ullTotalPhys);
        ram_avail = static_cast<std::uint64_t>(mem.ullAvailPhys);
    }
#endif
    out["system_ram_total_bytes"]     = ram_total;
    out["system_ram_available_bytes"] = ram_avail;

    // CUDA GPU snapshot (guard against zero-device / headless CI machines).
    Json gpu;
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            gpu["name"]               = std::string(prop.name);
            gpu["compute_capability"] = std::to_string(prop.major) + "." + std::to_string(prop.minor);
            gpu["vram_total_bytes"]   = static_cast<std::uint64_t>(prop.totalGlobalMem);
        }
        std::size_t free_b  = 0;
        std::size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            gpu["vram_free_bytes"] = static_cast<std::uint64_t>(free_b);
        }
    } else {
        gpu["name"]             = "Unavailable";
        gpu["vram_total_bytes"] = 0;
        gpu["vram_free_bytes"]  = 0;
    }
    out["gpu"] = std::move(gpu);

    // DirectStorage 1.4.0 capabilities.
    Json ds;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    const auto caps             = ninfer::io::DirectStorage14Engine::instance().capabilities();
    ds["enabled"]               = caps.initialized;
    ds["sdk_version"]           = caps.sdk_version;
    ds["zstd_gpu_supported"]    = caps.zstd_gpu_supported;
    ds["zstd_shader_fallback"]  = caps.zstd_gpu_fallback_shader;
    ds["zstd_cpu_fallback"]     = caps.zstd_cpu_fallback;
#else
    ds["enabled"] = false;
#endif
    out["direct_storage"] = std::move(ds);

    const bool is_16gb_class =
        out["gpu"]["vram_total_bytes"].get<std::uint64_t>() <= (17ULL << 30);
    const bool is_32gb_ram_class = ram_total <= (40ULL << 30);
    out["profile_hint"] = is_16gb_class && is_32gb_ram_class
                              ? "16GB Blackwell + 32GB RAM Gaming PC"
                              : "Desktop / Workstation GPU";
    return out;
}

std::vector<ScannedArtifact> scan_ninfer_directory(const std::filesystem::path& dir) {
    std::vector<ScannedArtifact> results;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
        return results;
    }

    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
        if (ec || !entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (!has_suffix_ci(name, ".xinfer") && !has_suffix_ci(name, ".ninfer")) continue;

        ScannedArtifact item;
        item.filename = name;
        item.path     = entry.path();
        item.bytes    = static_cast<std::uint64_t>(entry.file_size(ec));

        try {
            ninfer::artifact::Reader reader(entry.path());
            const auto& d = reader.directory();
            item.bytes    = reader.file_bytes();
            item.version  = reader.is_xinfer() ? "xinfer-v1" : "v3";
            item.format   = reader.is_xinfer() ? "xinfer-v1" : "ninfer-v3";
            if (d.metadata.contains("model_id") && d.metadata["model_id"].is_string()) {
                item.model_name = d.metadata["model_id"].get<std::string>();
            } else if (d.metadata.contains("name") && d.metadata["name"].is_string()) {
                item.model_name = d.metadata["name"].get<std::string>();
            }
            for (const auto& [comp_name, comp] : d.components) {
                item.components.push_back(comp_name);
                if (comp_name == "text" && comp.config.contains("architectures") &&
                    comp.config["architectures"].is_array() &&
                    !comp.config["architectures"].empty()) {
                    item.architecture = comp.config["architectures"][0].get<std::string>();
                }
            }
            if (d.metadata.contains("xinfer") && d.metadata["xinfer"].is_object()) {
                const auto& xm = d.metadata["xinfer"];
                if (xm.contains("recommended_preset") && xm["recommended_preset"].is_string()) {
                    item.recommended_preset = xm["recommended_preset"].get<std::string>();
                }
                if (xm.contains("extra_args") && xm["extra_args"].is_array()) {
                    for (const auto& a : xm["extra_args"]) {
                        if (a.is_string()) item.extra_args.push_back(a.get<std::string>());
                    }
                }
            }
            const bool is_moe = item.architecture.find("Moe") != std::string::npos ||
                                item.architecture.find("Qwen4Exp") != std::string::npos ||
                                item.architecture.find("Glm5Next") != std::string::npos ||
                                item.architecture.find("Inkling2") != std::string::npos;
            if (is_moe) {
                if (item.recommended_preset.empty()) {
                    item.recommended_preset = "16GB + 32GB MoE Offload";
                }
                item.compatible_16gb = true;
            } else {
                if (item.recommended_preset.empty()) {
                    item.recommended_preset = "16GB Blackwell Dense 27B";
                }
                item.compatible_16gb = item.bytes <= (18ULL << 30);
            }
        } catch (const std::exception& err) {
            std::ifstream f(entry.path(), std::ios::binary);
            char magic[8]{};
            if (f.read(magic, 8) && std::string_view(magic, 4) == "NINF") {
                item.version = "v2 (needs upgrade)";
                item.valid   = false;
                item.error   = "NInfer v2 artifact: click 'Upgrade v2 -> v3' to convert cleanly";
            } else {
                item.valid = false;
                item.error = err.what();
            }
        }
        results.push_back(std::move(item));
    }

    std::sort(results.begin(), results.end(),
              [](const ScannedArtifact& a, const ScannedArtifact& b) {
                  return a.filename < b.filename;
              });
    return results;
}

} // namespace xinfer::swap
