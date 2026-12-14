#include "ninfer/ops/moe.h"
#include "ops/moe/operands.h"
#include "ops/moe/topk_sigmoid_route/dispatch.h"
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
const detail::moe_sigmoid::Shape& select_shape(const SigmoidRouteProfile& p) {
    if (!std::isfinite(p.scaling_factor) || p.scaling_factor <= 0 ||
        !std::isfinite(p.normalization_epsilon) || p.normalization_epsilon <= 0)
        throw std::invalid_argument("topk_sigmoid_route: invalid normalization");
    const auto matches = [&](const detail::moe_sigmoid::Shape& s) {
        return p.route.hidden == s.route.hidden && p.route.experts == s.route.experts &&
               p.route.top_k == s.route.top_k;
    };
#if NINFER_TARGET_RTX5090
    if (matches(detail::moe_sigmoid::h2304_e128_k8())) return detail::moe_sigmoid::h2304_e128_k8();
#endif
#if NINFER_TARGET_SPARK || NINFER_TARGET_RTX5090
    if (matches(detail::moe_sigmoid::h4096_e288_k8())) return detail::moe_sigmoid::h4096_e288_k8();
#endif
    throw std::invalid_argument("topk_sigmoid_route: unsupported profile");
}
} // namespace

std::size_t topk_sigmoid_route_workspace_capacity_bytes(const SigmoidRouteProfile& p, int first,
                                                        int last) {
    const auto& shape = select_shape(p);
    detail::validate_interval(first, last);
    return shape.workspace_capacity_bytes(first, last);
}

void topk_sigmoid_route(const Tensor& x, const SigmoidRouteProfile& p, const Weight& control,
                        const Tensor& bias, ExpertRoutes& routes, MoeTokenValidity validity,
                        MemoryArena& ws, CudaExecutionView execution,
                        const MoeExecutionHints& hints) {
    const auto& shape = select_shape(p);
    detail::MoeOperands operands("topk_sigmoid_route", execution);
    const int tokens = operands.input(x, p.route.hidden);
    operands.validity(validity, tokens);
    operands.sigmoid_control(control, p.route);
    operands.coefficient(bias, p.route.experts, false);
    operands.routes(routes, p.route.top_k, tokens, true);
    auto scope    = ws.scope();
    float* logits = nullptr;
    if (const auto bytes = shape.workspace_capacity_bytes(tokens, tokens)) {
        const auto scratch = ws.alloc_bytes(bytes);
        operands.workspace(scratch);
        logits = static_cast<float*>(scratch.data);
    }
    operands.finish();
    shape.launch(x, control, bias, routes, p, logits, detail::moe_cuda::token_validity(validity),
                 hints, execution.stream());
}
} // namespace ninfer::ops
