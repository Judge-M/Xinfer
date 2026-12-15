#include "core/device.h"
#include "ops/dynamic_grouped_conv/finish/launch.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::dynamic_grouped_conv::finish {
namespace {

__global__ void conv_finish_inplace_kernel(const __nv_bfloat16* __restrict__ base,
                                           const __nv_bfloat16* __restrict__ delta,
                                           __nv_bfloat16* __restrict__ partial, std::int32_t hidden,
                                           std::int32_t groups, std::int32_t width) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t b   = static_cast<std::int32_t>(blockIdx.y);
    if (row >= hidden) return;
    const std::int32_t group = row / 16;
    const float b0           = __bfloat162float(base[2 * std::int64_t(hidden) + row]);
    const float b1           = __bfloat162float(base[3 * std::int64_t(hidden) + row]);
    for (std::int32_t col = width - 1; col >= 0; --col) {
        const std::int64_t tok = static_cast<std::int64_t>(b) * width + col;
        const std::int64_t idx = tok * hidden + row;
        const std::int64_t di  = tok * 2 * groups + group;
        const float cur        = __bfloat162float(partial[idx]);
        float val              = (b0 + __bfloat162float(delta[di])) * cur;
        if (col > 0) {
            const float prev = __bfloat162float(partial[idx - hidden]);
            val              = fmaf(b1 + __bfloat162float(delta[di + groups]), prev, val);
        }
        partial[idx] = __float2bfloat16_rn(val);
    }
}

} // namespace

void launch_generic_inplace(const Tensor& base, const Tensor& delta, Tensor& partial,
                            cudaStream_t stream) {
    const std::int32_t hidden = static_cast<std::int32_t>(partial.ne[0]);
    const std::int32_t width  = static_cast<std::int32_t>(partial.ne[1]);
    const std::int32_t batch  = static_cast<std::int32_t>(partial.ne[2]);
    const std::int32_t groups = hidden / 16;
    constexpr int kThreads    = 256;
    const dim3 grid(static_cast<unsigned>((hidden + kThreads - 1) / kThreads),
                    static_cast<unsigned>(batch), 1U);
    conv_finish_inplace_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(base.data), static_cast<const __nv_bfloat16*>(delta.data),
        static_cast<__nv_bfloat16*>(partial.data), hidden, groups, width);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::dynamic_grouped_conv::finish
