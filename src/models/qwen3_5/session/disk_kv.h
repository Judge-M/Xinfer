#pragma once

#include "core/io/disk_kv_store.h"
#include "models/qwen3_5/disk_kv_profile.h"
#include "models/qwen3_5/state/continuation.h"
#include "models/qwen3_5/work.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

struct DiskCheckpointManifest {
    std::uint64_t hash_lo          = 0;
    std::uint64_t hash_hi          = 0;
    std::uint32_t domain_tag       = 0;
    std::uint32_t frontier         = 0;
    std::uint32_t backend_frontier = 0;
    std::uint32_t main_page_count  = 0;
    std::uint32_t backend_page_count = 0;
    ContinuationMetadata metadata{};
};

// Persistent catalog of NVMe-cached prefix checkpoint manifests stored alongside
// DirectStorage 1.4.0 Zstd KV/State records in `<disk_path>/<profile>/manifests/`.
class DiskCheckpointCatalog {
public:
    DiskCheckpointCatalog(std::filesystem::path profile_dir, std::uint32_t expected_domain_tag);

    [[nodiscard]] bool enabled() const noexcept { return !manifest_dir_.empty(); }

    void register_manifest(const DiskCheckpointManifest& manifest);

    template <typename KeyFn>
    [[nodiscard]] std::optional<DiskCheckpointManifest>
    find_longest_match(std::uint32_t prompt_tokens, std::uint32_t min_frontier,
                       KeyFn&& compute_prefix_key) const {
        // Manifests are kept sorted in descending frontier order.
        for (const auto& m : manifests_) {
            if (m.frontier <= min_frontier) break;
            if (m.frontier > prompt_tokens) continue;
            if (m.domain_tag != domain_tag_) continue;
            const auto key = compute_prefix_key(m.frontier);
            if (!key) continue;
            if (key->digests[0] == m.hash_lo && key->digests[1] == m.hash_hi) { return m; }
        }
        return std::nullopt;
    }

    [[nodiscard]] static DiskSpillEntry make_spill(std::uint64_t lo, std::uint64_t hi,
                                                   std::uint32_t frontier, std::uint32_t page_idx,
                                                   std::uint8_t kind,
                                                   context::ContextRange source);
    [[nodiscard]] static DiskRestoreEntry make_restore(std::uint64_t lo, std::uint64_t hi,
                                                       std::uint32_t frontier,
                                                       std::uint32_t page_idx, std::uint8_t kind,
                                                       context::ContextRange destination);

private:
    void load_existing();
    void save_manifest(const DiskCheckpointManifest& manifest) const;

    std::filesystem::path manifest_dir_;
    std::uint32_t domain_tag_ = 0;
    std::vector<DiskCheckpointManifest> manifests_;
};

} // namespace ninfer::models::qwen3_5::detail
