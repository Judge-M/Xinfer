#pragma once

#include "core/device.h"
#include "core/weight_bank.h"
#include "models/common/moe/offload/plan.h"
#include "ninfer/ops/moe.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer::models::moe::offload {

// Fixed-capacity System RAM L2 cache for file-mapped HostExperts weights.
// Eliminates Windows MapViewOfFile soft/hard page faults and synchronous
// PrefetchVirtualMemory overhead by streaming misses with asynchronous
// unbuffered NVMe I/O into pre-populated private RAM slots managed by Clock eviction.
class HostExpertCache {
public:
    HostExpertCache(std::span<const ExpertBankSource> sources,
                    std::span<const LayerPlan> layers,
                    const DeviceContext& device);
    ~HostExpertCache();

    HostExpertCache(const HostExpertCache&)            = delete;
    HostExpertCache& operator=(const HostExpertCache&) = delete;

    [[nodiscard]] bool enabled() const noexcept;
    [[nodiscard]] std::size_t capacity_bytes() const noexcept;
    [[nodiscard]] std::size_t slot_count() const noexcept;
    [[nodiscard]] std::size_t preloaded_slots() const noexcept;

    // Preloads next-hottest .xprof experts (behind VRAM resident counts) up to target_slots.
    void preload(std::span<const LayerPlan> layers, double fill_fraction = 0.80);

    // Ensures requested CPU experts for `bank` are resident in RAM where capacity allows,
    // populating per-expert [experts] override spans. Any experts that remain uncached
    // (only possible if a single call needs more unique experts than total cache slots)
    // keep `codes == nullptr` in overrides so callers fall back to mapped pointers.
    void resolve_layer(ExpertBankId bank, std::span<const std::int32_t> expert_ids,
                       std::span<const ops::CpuExpertPlanes>& gate_up_overrides,
                       std::span<const ops::CpuExpertPlanes>& down_overrides);

    // Monotonically incremented whenever slots for `bank` are inserted or evicted in Host RAM.
    [[nodiscard]] std::uint64_t bank_epoch(ExpertBankId bank) const noexcept;

    // Marks Host-RAM-cached experts for `bank` with tier 2 in `prior_mask` when currently 0.
    void fill_bank_mask(ExpertBankId bank, std::span<std::int32_t> prior_mask) const noexcept;

    struct Stats {
        std::uint64_t hits   = 0;
        std::uint64_t misses = 0;
        std::uint64_t bytes_read = 0;
        std::uint64_t io_ns  = 0;
    };

    [[nodiscard]] Stats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::moe::offload
