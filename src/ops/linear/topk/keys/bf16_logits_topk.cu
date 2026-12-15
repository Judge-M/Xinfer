#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/topk/keys/dispatch.h"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::topk_keys {
namespace {

constexpr int kFallbackThreads        = 256;
constexpr int kFallbackItemsPerThread = 2;

using FallbackSort =
    cub::BlockMergeSort<std::uint64_t, kFallbackThreads, kFallbackItemsPerThread>;

__global__ __launch_bounds__(kFallbackThreads, 2) void bf16_logits_window_topk16_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int32_t rows, std::int32_t begin,
    std::int32_t domain, std::int32_t producer_groups, std::uint64_t* __restrict__ partial_keys) {
    __shared__ typename FallbackSort::TempStorage storage;
    const std::int32_t window = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t col    = static_cast<std::int32_t>(blockIdx.y);
    const int tid             = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* col_logits = logits + static_cast<std::size_t>(col) * rows;

    std::uint64_t keys[kFallbackItemsPerThread];
#pragma unroll
    for (int item = 0; item < kFallbackItemsPerThread; ++item) {
        const std::int32_t row = window * kFallbackWindowRows + item * kFallbackThreads + tid;
        if (row < rows && begin + row < domain) {
            keys[item] = common::score_id_order_key(__bfloat162float(col_logits[row]), begin + row);
        } else {
            keys[item] = 0;
        }
    }
    FallbackSort(storage).Sort(keys, common::ScoreIdOrderGreater{});
#pragma unroll
    for (int item = 0; item < kFallbackItemsPerThread; ++item) {
        const int rank = tid * kFallbackItemsPerThread + item;
        if (rank < kLinearTopK) {
            partial_keys[(static_cast<std::size_t>(col) * producer_groups + window) * kLinearTopK +
                         rank] = keys[item];
        }
    }
}

} // namespace

void launch_bf16_logits_topk16_partial(const Tensor& logits, std::int32_t begin,
                                       std::int32_t domain, Tensor& partial_keys,
                                       std::int32_t producer_groups, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(producer_groups), static_cast<unsigned>(logits.ne[1]),
                    1U);
    bf16_logits_window_topk16_kernel<<<grid, kFallbackThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t>(logits.ne[0]),
        begin, domain, producer_groups, static_cast<std::uint64_t*>(partial_keys.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::topk_keys
