#pragma once

#include "core/weight_bank.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <vector>

namespace ninfer::models::moe {

// Resolves the default binary hot-expert profile path (.xprof) for an artifact:
//   Windows: %LOCALAPPDATA%\Xinfer\expert-profiles\<artifact_hex>.xprof
//   POSIX:   $XDG_CACHE_HOME/xinfer/expert-profiles/<artifact_hex>.xprof
[[nodiscard]] std::filesystem::path
default_expert_profile_path(const std::array<std::byte, 16>& artifact_id);

// Tracks per-layer routed expert selection frequencies and atomically persists them across runs
// so cold-start expert caches preload the hottest experts first.
class HotExpertProfile {
public:
    HotExpertProfile() = default;
    HotExpertProfile(std::filesystem::path path, std::array<std::byte, 16> artifact_id);

    void configure(std::filesystem::path path, std::array<std::byte, 16> artifact_id);
    void register_layer(ExpertBankId bank, std::int32_t expert_count);

    [[nodiscard]] bool enabled() const noexcept { return !path_.empty(); }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    // Loads hit counts from disk into matching registered layers. Returns true if loaded cleanly.
    bool load();

    // Sorts `priority` descending by recorded hit count if this bank has non-zero hits.
    // Preserves initial ordering as tie-breaker. Returns true if hits were available.
    bool apply_priority(ExpertBankId bank, std::vector<std::uint32_t>& priority) const;

    void record_hits(ExpertBankId bank, std::span<const std::int32_t> expert_ids);
    void on_step_complete(std::size_t flush_interval = 64);
    bool save();

private:
    struct LayerEntry {
        std::uint32_t bank_index = 0;
        std::vector<std::uint64_t> hits;
    };

    LayerEntry* find_layer_locked(std::uint32_t bank_index) noexcept;
    const LayerEntry* find_layer_locked(std::uint32_t bank_index) const noexcept;
    bool save_locked();

    mutable std::mutex mutex_;
    std::filesystem::path path_;
    std::array<std::byte, 16> artifact_id_{};
    std::vector<LayerEntry> layers_;
    std::size_t steps_ = 0;
    bool dirty_        = false;
};

} // namespace ninfer::models::moe
