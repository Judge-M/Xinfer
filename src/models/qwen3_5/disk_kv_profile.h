#pragma once

#include "ninfer/types.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ninfer::models::qwen3_5::detail {

inline constexpr std::uint32_t kDiskFamilySaltMainKV    = 0x4D41494EU; // "MAIN"
inline constexpr std::uint32_t kDiskFamilySaltBackendKV = 0x4241434BU; // "BACK"
inline constexpr std::uint32_t kDiskFamilySaltState     = 0x53544154U; // "STAT"

[[nodiscard]] inline std::filesystem::path
disk_kv_profile_directory(const std::filesystem::path& base_dir, KvCacheStorage kv_storage,
                          LinearStateDType state_dtype, SpeculativeBackend spec_backend,
                          ProposalHead proposal_head, std::size_t main_stride,
                          std::size_t backend_stride, std::size_t state_bytes) {
    const std::string slug = "kv" + std::to_string(static_cast<int>(kv_storage)) + "_ls" +
                             std::to_string(static_cast<int>(state_dtype)) + "_sb" +
                             std::to_string(static_cast<int>(spec_backend)) + "_ph" +
                             std::to_string(static_cast<int>(proposal_head)) + "_main" +
                             std::to_string(main_stride) + "_backend" +
                             std::to_string(backend_stride) + "_state" +
                             std::to_string(state_bytes);
    return base_dir / slug;
}

} // namespace ninfer::models::qwen3_5::detail
