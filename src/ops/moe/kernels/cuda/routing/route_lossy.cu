#include "core/device.h"
#include "ninfer/ops/moe.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kTailSkipThreads    = 256;
constexpr int kTailSkipMaxExperts = 4096;
constexpr int kTailSkipWords      = kTailSkipMaxExperts / 32;

__device__ __forceinline__ int weight_rank(const float* weights, int entry, int k) {
    const float w_entry = weights[entry];
    const int base      = entry - (entry % k);
    int rank            = 0;
    for (int j = 0; j < k; ++j) {
        const int idx = base + j;
        const float w = weights[idx];
        rank += (w > w_entry) || (w == w_entry && idx < entry);
    }
    return rank;
}

__global__ void route_tail_skip_kernel(std::int32_t* __restrict__ ids,
                                       float* __restrict__ weights,
                                       const std::int32_t* __restrict__ resident_mask,
                                       int n_entries, int k, int rank, int n_experts,
                                       bool renormalize) {
    __shared__ std::uint32_t keep_bits[kTailSkipWords];
    const int tid = threadIdx.x;
    for (int w = tid; w < kTailSkipWords; w += kTailSkipThreads) {
        keep_bits[w] = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_entries; i += kTailSkipThreads) {
        const std::int32_t e = ids[i];
        if (e >= 0 && e < n_experts) {
            const bool resident = resident_mask[e] > 0;
            if (resident || weight_rank(weights, i, k) < rank) {
                atomicOr(&keep_bits[e >> 5], std::uint32_t{1} << (e & 31));
            }
        }
    }
    __syncthreads();

    if (!renormalize) {
        for (int i = tid; i < n_entries; i += kTailSkipThreads) {
            const std::int32_t e = ids[i];
            if (e >= 0 && e < n_experts) {
                const bool keep = ((keep_bits[e >> 5] >> (e & 31)) & std::uint32_t{1}) != 0;
                if (!keep) {
                    ids[i]     = -1;
                    weights[i] = 0.0F;
                }
            }
        }
        return;
    }

    const int tokens = n_entries / k;
    for (int tok = tid; tok < tokens; tok += kTailSkipThreads) {
        const int base = tok * k;
        float orig_sq  = 0.0F;
        float kept_sq  = 0.0F;
        bool any_drop  = false;
        for (int j = 0; j < k; ++j) {
            const int idx        = base + j;
            const std::int32_t e = ids[idx];
            if (e >= 0 && e < n_experts) {
                const float w   = weights[idx];
                orig_sq        += w * w;
                const bool keep = ((keep_bits[e >> 5] >> (e & 31)) & std::uint32_t{1}) != 0;
                if (keep) {
                    kept_sq += w * w;
                } else {
                    any_drop = true;
                }
            }
        }
        if (any_drop) {
            const float scale = (kept_sq > 0.0F) ? sqrtf(orig_sq / kept_sq) : 1.0F;
            for (int j = 0; j < k; ++j) {
                const int idx        = base + j;
                const std::int32_t e = ids[idx];
                if (e >= 0 && e < n_experts) {
                    const bool keep = ((keep_bits[e >> 5] >> (e & 31)) & std::uint32_t{1}) != 0;
                    if (!keep) {
                        ids[idx]     = -1;
                        weights[idx] = 0.0F;
                    } else {
                        weights[idx] *= scale;
                    }
                }
            }
        }
    }
}

} // namespace

void route_tail_skip(ExpertRoutes& routes, const std::int32_t* resident_mask,
                     std::int32_t n_experts, std::int32_t rank, CudaExecutionView execution,
                     bool renormalize) {
    if (resident_mask == nullptr) {
        return;
    }
    if (n_experts <= 0 || n_experts > kTailSkipMaxExperts) {
        throw std::invalid_argument("route_tail_skip: invalid n_experts");
    }
    if (routes.ids.ne[2] != 1 || routes.ids.ne[3] != 1 ||
        routes.coefficients.ne[2] != 1 || routes.coefficients.ne[3] != 1 ||
        routes.ids.ne[0] != routes.coefficients.ne[0] ||
        routes.ids.ne[1] != routes.coefficients.ne[1]) {
        throw std::invalid_argument("route_tail_skip: mismatched routes shape");
    }
    const std::int32_t k      = static_cast<std::int32_t>(routes.ids.ne[0]);
    const std::int32_t tokens = static_cast<std::int32_t>(routes.ids.ne[1]);
    if (rank < 1 || rank >= k || tokens <= 0 || k < 1) {
        return;
    }
    const int n_entries = k * tokens;
    route_tail_skip_kernel<<<1, kTailSkipThreads, 0, execution.stream()>>>(
        static_cast<std::int32_t*>(routes.ids.data),
        static_cast<float*>(routes.coefficients.data), resident_mask, n_entries, k, rank,
        n_experts, renormalize);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
