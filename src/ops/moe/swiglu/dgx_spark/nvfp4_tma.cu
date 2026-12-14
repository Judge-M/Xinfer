#include "ops/moe/swiglu/dispatch.h"
#include "ops/moe/swiglu/quantized_product.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/swiglu/token_major_mma_epilogue.cuh"

namespace ninfer::ops::detail::swiglu_ffn {
namespace {
template <int Tokens, int Stages, int Intermediate>
void launch(const Nvfp4A4Operands& p, QuantizedProductOutput out, float limit,
            cudaStream_t stream) {
    using S = Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<Tokens, Stages, 1>, 4096>;
    launch_nvfp4_a4_tma_mma<S>(p, QuantizedProductWriter<Intermediate>{out},
                               QuantizedProductEpilogue<ClampedSwiGluProduct>{{limit}}, stream,
                               SwiGluTokenMajorMmaRows<S>{});
}
} // namespace

void launch_nvfp4_gu_quantized_tma(const Nvfp4A4Operands& p, const QuantizedProductOutput& out,
                                   float limit, cudaStream_t stream) {
    if (out.intermediate == 12288) {
        if (p.scale_layout == Nvfp4ScaleLayout::Tiled128)
            launch<128, 4, 12288>(p, out, limit, stream);
        else
            launch<256, 3, 12288>(p, out, limit, stream);
    } else {
        if (p.scale_layout == Nvfp4ScaleLayout::Tiled128)
            launch<128, 4, 6144>(p, out, limit, stream);
        else
            launch<256, 3, 6144>(p, out, limit, stream);
    }
}

namespace {
template <int Tokens, int Stages, Nvfp4ScaleLayout Layout, int Intermediate>
void down(const Weight& w, Tensor& out, Nvfp4A4Workspace scratch, int tokens, cudaStream_t stream) {
    launch_nvfp4_a4_tma_mma<
        Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<Tokens, Stages, 1>, Intermediate>>(
        nvfp4_a4_operands(w, scratch, tokens, Layout),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n}, LinearIdentityEpilogue{},
        stream);
}
} // namespace

void launch_nvfp4_down_tma128(const Weight& w, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
                              cudaStream_t stream) {
    if (w.k == 12288)
        down<128, 4, Nvfp4ScaleLayout::Tiled128, 12288>(w, out, scratch, tokens, stream);
    else
        down<128, 4, Nvfp4ScaleLayout::Tiled128, 6144>(w, out, scratch, tokens, stream);
}

void launch_nvfp4_down_tma256(const Weight& w, Tensor& out, Nvfp4A4Workspace scratch, int tokens,
                              cudaStream_t stream) {
    if (w.k == 12288)
        down<256, 3, Nvfp4ScaleLayout::Tiled256, 12288>(w, out, scratch, tokens, stream);
    else
        down<256, 3, Nvfp4ScaleLayout::Tiled256, 6144>(w, out, scratch, tokens, stream);
}
} // namespace ninfer::ops::detail::swiglu_ffn
