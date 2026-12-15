#include "core/device.h"
#include "ops/kv_cache/context_materialize/dispatch.h"
#include "ops/kv_cache/context_materialize/epilogue.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::context_kv {
namespace {

__global__ void gather_prefix_columns_kernel(const __nv_bfloat16* __restrict__ src,
                                             __nv_bfloat16* __restrict__ dst,
                                             std::int32_t hidden, std::int32_t width,
                                             std::int32_t max_count, std::int32_t columns) {
    const std::int32_t h   = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.y);
    if (h >= hidden || col >= columns) return;
    const std::int32_t src_col                    = context_column(col, width, max_count);
    dst[static_cast<std::int64_t>(col) * hidden + h] =
        src[static_cast<std::int64_t>(src_col) * hidden + h];
}

__global__ void context_kv_post_projected_kernel(
    const __nv_bfloat16* __restrict__ k_proj, const __nv_bfloat16* __restrict__ v_proj,
    DeviceLayerView layer, const int* __restrict__ positions, const int* __restrict__ counts,
    const int* __restrict__ token_to_seq, std::int32_t kv_heads, std::int32_t col_offset,
    std::int32_t width, std::int32_t min_count, std::int32_t max_count, float epsilon,
    RopeD128Frequencies frequencies) {
    __shared__ float k_shared[kHeadDim];
    const int local_col  = static_cast<int>(blockIdx.x);
    const int packed_col = col_offset + local_col;
    const int head       = static_cast<int>(blockIdx.y);
    const int tid        = static_cast<int>(threadIdx.x);
    const int col = token_to_seq ? packed_col : context_column(packed_col, width, max_count);
    const int req = token_to_seq ? token_to_seq[col] : (packed_col / max_count);
    if (!token_to_seq) {
        const int c = counts[req];
        if (c < min_count || c > max_count || (packed_col % max_count) >= c) return;
    }
    const std::int32_t rows = kv_heads * kHeadDim;
    const std::int64_t base = static_cast<std::int64_t>(local_col) * rows + head * kHeadDim;
    if (tid < 32) {
        const int j       = tid * 2;
        k_shared[j]       = __bfloat162float(k_proj[base + j]);
        k_shared[j + 1]   = __bfloat162float(k_proj[base + j + 1]);
        k_shared[j + 64]  = __bfloat162float(k_proj[base + j + 64]);
        k_shared[j + 65]  = __bfloat162float(k_proj[base + j + 65]);
        __syncwarp();
        store_key_head(k_shared, layer, positions, layer.offsets, col, req, head, epsilon,
                       frequencies);
    } else {
        const int lane       = tid - 32;
        const int j          = lane * 2;
        const auto req_off   = layer.offsets[req];
        const int head_row0  = head * kHeadDim;
        store_value(head_row0 + j, col, req_off, positions, layer,
                    __bfloat162float(v_proj[base + j]));
        store_value(head_row0 + j + 1, col, req_off, positions, layer,
                    __bfloat162float(v_proj[base + j + 1]));
        store_value(head_row0 + j + 64, col, req_off, positions, layer,
                    __bfloat162float(v_proj[base + j + 64]));
        store_value(head_row0 + j + 65, col, req_off, positions, layer,
                    __bfloat162float(v_proj[base + j + 65]));
    }
}

} // namespace

void launch_gather_prefix_columns(const Tensor& src, Tensor& dst, std::int32_t hidden,
                                  std::int32_t width, std::int32_t max_count, std::int32_t columns,
                                  cudaStream_t stream) {
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned>((hidden + kThreads - 1) / kThreads),
                    static_cast<unsigned>(columns), 1U);
    gather_prefix_columns_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src.data), static_cast<__nv_bfloat16*>(dst.data), hidden,
        width, max_count, columns);
    CUDA_CHECK(cudaGetLastError());
}

void launch_post_projected_layer(const Tensor& k_proj, const Tensor& v_proj,
                                 const ContextKVMaterializeLayerView& layer_view,
                                 const ContextKVMaterializeProfile& profile, const Tensor& positions,
                                 const Tensor& counts, const Tensor* token_to_seq,
                                 std::int32_t col_offset, std::int32_t width,
                                 ContextKVMaterializeExecutionEnvelope envelope,
                                 cudaStream_t stream) {
    DeviceLayerView layer{
        static_cast<const std::uint8_t*>(layer_view.key_weight.qdata),
        static_cast<const std::uint8_t*>(layer_view.key_weight.scales),
        static_cast<const std::uint8_t*>(layer_view.value_weight.qdata),
        static_cast<const std::uint8_t*>(layer_view.value_weight.scales),
        static_cast<const __nv_bfloat16*>(layer_view.key_norm_weight.data),
        common::operand::state_field_base<__nv_bfloat16>(layer_view.cache.k),
        common::operand::state_field_base<__half>(layer_view.cache.v),
        std::int32_t(layer_view.cache.padded_capacity),
        static_cast<const std::int64_t*>(layer_view.cache.k.records.byte_offsets.data)};
    const std::int32_t local_cols = static_cast<std::int32_t>(k_proj.ne[1]);
    const dim3 grid(static_cast<unsigned>(local_cols), static_cast<unsigned>(profile.kv_heads), 1U);
    context_kv_post_projected_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_proj.data),
        static_cast<const __nv_bfloat16*>(v_proj.data), layer,
        static_cast<const int*>(positions.data),
        counts.data ? static_cast<const int*>(counts.data) : nullptr,
        token_to_seq ? static_cast<const int*>(token_to_seq->data) : nullptr, profile.kv_heads,
        col_offset, width, static_cast<std::int32_t>(envelope.min_count),
        static_cast<std::int32_t>(envelope.max_count), profile.epsilon,
        rope_d128_frequencies(profile.theta));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::context_kv
