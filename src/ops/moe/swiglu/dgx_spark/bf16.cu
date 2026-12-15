#include "ninfer/ops/linear.h"
#include "ops/moe/swiglu/dispatch.h"
#include "ops/moe/swiglu/kernel/bf16_down.cuh"
#include "ops/moe/swiglu/kernel/output.cuh"
#include "ops/linear/swiglu/paired_output.cuh"

namespace ninfer::ops::detail::swiglu_ffn {
namespace {
__global__ void clamped_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gu,
                                           __nv_bfloat16* __restrict__ prod, int intermediate,
                                           int tokens, float limit) {
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = intermediate * tokens;
    if (idx >= total) return;
    const int r    = idx % intermediate;
    const int t    = idx / intermediate;
    const auto col = static_cast<std::size_t>(t) * (2 * intermediate);
    const float g  = __bfloat162float(gu[col + r]);
    const float u  = __bfloat162float(gu[col + intermediate + r]);
    prod[idx]      = __float2bfloat16_rn(ClampedSwiGluProduct{limit}(g, u));
}
} // namespace
template <class Output>
void run(const Tensor& x, const SwiGLUWeights& weights, Output output, float limit, MemoryArena& ws,
         cudaStream_t stream) {
    auto scope         = ws.scope();
    const int tokens   = x.ne[1];
    const auto storage = ws.alloc_bytes(std::size_t(1024) * tokens * sizeof(float));
    auto* product      = static_cast<float*>(storage.data);
    if (tokens <= 16) launch_bf16_gu_float(x, weights.gate_up.weight, product, limit, stream);
    if (tokens <= 16) {
        if (tokens == 1) {
            down_vector<1><<<4096 / 4, 128, 0, stream>>>(
                product, static_cast<const __nv_bfloat16*>(weights.down.weight.qdata), output);
            CUDA_CHECK(cudaGetLastError());
        } else {
            tf32_down<32>(product, weights.down.weight, output, tokens, stream);
        }
        return;
    }

    auto* planes = static_cast<__nv_bfloat16*>(storage.data);
    launch_bf16_gu_compensated(x, weights.gate_up.weight, planes, limit, stream);
    if (tokens <= 128)
        compensated_down<
            Bf16A16MmaSchedule<64, 32, 64, 16, 16, 2, 1, Cache::cg, Cache::cg,
                               Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>(
            planes, weights.down.weight, tokens, output, stream);
    else
        compensated_down<
            Bf16A16MmaSchedule<128, 64, 64, 32, 32, 2, 1, Cache::cg, Cache::cg,
                               Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::RowFast>>(
            planes, weights.down.weight, tokens, output, stream);
}

void launch_bf16_ffn(const Tensor& x, const SwiGLUWeights& weights, Tensor& out, float limit,
                     MemoryArena& ws, cudaStream_t stream) {
    run(x, weights, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), 4096}, limit, ws,
        stream);
}

void launch_bf16_ffn_join(const Tensor& x, const SwiGLUWeights& weights, Tensor& out,
                          RoutedSwiGLUContribution routed, float limit, MemoryArena& workspace,
                          cudaStream_t stream) {
    run(x, weights, SwiGluRoutedOutput<4096>{static_cast<__nv_bfloat16*>(out.data), routed}, limit,
        workspace, stream);
}

void launch_q45_ffn(const Tensor& x, const SwiGLUWeights& weights, Tensor& out, float limit,
                    MemoryArena& ws, CudaExecutionView execution) {
    auto scope             = ws.scope();
    const int tokens       = x.ne[1];
    const int intermediate = weights.down.weight.k;
    auto gu_out            = ws.alloc(DType::BF16, {2 * intermediate, tokens});
    auto prod              = ws.alloc(DType::BF16, {intermediate, tokens});
    const auto stream      = execution.stream();
    ops::linear(x, weights.gate_up.weight, gu_out, weights.gate_up.policy, ws, execution);
    const int total = intermediate * tokens;
    clamped_swiglu_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gu_out.data), static_cast<__nv_bfloat16*>(prod.data),
        intermediate, tokens, limit);
    CUDA_CHECK(cudaGetLastError());
    ops::linear(prod, weights.down.weight, out, weights.down.policy, ws, execution);
}
} // namespace ninfer::ops::detail::swiglu_ffn
