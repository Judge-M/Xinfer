#pragma once
#include "core/platform.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/kernels/cuda/launch.h"
#include <cstddef>

namespace ninfer::ops::detail::moe_sigmoid {
struct Shape {
    RouteProfile route;
    std::size_t (*workspace_capacity_bytes)(int first, int last);
    void (*launch)(const Tensor&, const Weight&, const Tensor&, ExpertRoutes&,
                   const SigmoidRouteProfile&, float* scores, moe_cuda::TokenValidity,
                   const MoeExecutionHints&, cudaStream_t);
};

#if NINFER_TARGET_RTX5090
[[nodiscard]] const Shape& h2304_e128_k8();
#endif
#if NINFER_TARGET_SPARK || NINFER_TARGET_RTX5090
[[nodiscard]] const Shape& h4096_e288_k8();
#endif
} // namespace ninfer::ops::detail::moe_sigmoid
