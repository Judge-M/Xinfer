#pragma once

#include <cstdint>

namespace ninfer::ops::detail::moe_cuda::routing {

// Tier 1 = GPU VRAM resident (full boost), tier 2 = Host RAM cached (discounted boost
// to avoid thrashing NVMe while still prioritizing VRAM first).
__device__ __forceinline__ float tiered_route_boost(std::int32_t tier,
                                                      float route_prior) noexcept {
    if (tier == 1) return route_prior;
    if (tier == 2) return route_prior * 0.75F;
    return 0.0F;
}

// Gates sigmoid routing boost by raw probability so dead-cold (<0.06) experts in cache
// do not displace genuinely relevant experts while keeping plausible ones strongly preferred.
__device__ __forceinline__ float tiered_sigmoid_route_boost(std::int32_t tier, float route_prior,
                                                              float probability) noexcept {
    if (tier <= 0) return 0.0F;
    const float gate =
        probability <= 0.0F ? 0.0F : (probability >= 0.06F ? 1.0F : probability * 16.6667F);
    return tiered_route_boost(tier, route_prior) * gate;
}

} // namespace ninfer::ops::detail::moe_cuda::routing
