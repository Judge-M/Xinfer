#include "ops/moe/routed_swiglu/cpu/dispatch.h"
#include "ops/moe/kernels/cpu/nvfp4/work.h"

namespace ninfer::ops::detail::moe_routed_cpu {
namespace {
namespace kernel          = moe_cpu::nvfp4;
constexpr int token_block = 64;

kernel::Plan select_plan(CpuFeatures features) {
    switch (select_isa(features)) {
    case Isa::Avx512Bf16:
        return {.run = kernel::run_clamped_avx512_bf16, .token_block = token_block, .max_columns = 8};
    case Isa::Avx512:
        return {.run = kernel::run_clamped_avx512, .token_block = token_block, .max_columns = 8};
    case Isa::AvxVnni:
        return {.run = kernel::run_clamped_avx_vnni, .token_block = token_block, .max_columns = 8};
    case Isa::Avx2:
        return {.run = kernel::run_clamped_avx2, .token_block = token_block, .max_columns = 2};
    }
#if defined(_MSC_VER)
    __assume(false);
#else
    __builtin_unreachable();
#endif
}

std::size_t capacity(int tokens) { return kernel::capacity(kernel::kGlmClampedShape, tokens, token_block); }

void launch(const moe_cpu::Invocation& args, MemoryArena& arena, CpuExecutionView execution) {
    kernel::launch(args, kernel::kGlmClampedShape, select_plan(execution.features()), arena,
                   execution);
}
} // namespace

const ShapePolicy& clamped_nvfp4_h4096_i2048_e288_k8() {
    static const ShapePolicy policy{.capacity = capacity, .launch = launch};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed_cpu
