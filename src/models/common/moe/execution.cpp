#include "models/common/moe/execution.h"

#include <algorithm>
#include <cstdint>

namespace ninfer::models::moe {

std::size_t workspace_bytes(const ops::MoeProfile& profile, ops::MoeEpilogue epilogue,
                            std::int32_t first, std::int32_t last, ops::ExpertSubsetKind subset,
                            const ops::SigmoidRouteProfile* sigmoid_routing) {
    if (sigmoid_routing) {
        const auto route_bytes =
            ops::topk_sigmoid_route_workspace_capacity_bytes(*sigmoid_routing, first, last);
        const auto routed_bytes = ops::routed_swiglu_workspace_capacity_bytes(
            profile.routed, subset, DType::BF16, epilogue, first, last);
        WorkspaceLayoutBuilder a;
        const int k = profile.routed.top_k;
        (void)a.alloc(DType::I32, {k, last});
        (void)a.alloc(DType::FP32, {k, last});
        (void)a.alloc_bytes(std::max(route_bytes, routed_bytes));
        return a.peak_bytes();
    }
    return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(profile, subset, epilogue, first,
                                                                 last);
}

void execute(const Tensor& hidden, const Parameters& parameters,
             const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue, Tensor& output,
             ops::MoeTokenValidity validity, MemoryArena& workspace, CudaExecutionView execution,
             const ops::MoeExecutionHints& hints) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    const auto* sigmoid =
        parameters.sigmoid_routing ? &*parameters.sigmoid_routing : nullptr;
    const auto storage = workspace.alloc_bytes(workspace_bytes(
        parameters.profile, epilogue, columns, columns, parameters.subset.kind, sigmoid));
    MemoryArena scratch(storage);
    if (sigmoid) {
        const int k      = parameters.profile.routed.top_k;
        auto route_ids   = scratch.alloc(DType::I32, {k, columns});
        auto route_coeff = scratch.alloc(DType::FP32, {k, columns});
        ops::ExpertRoutes routes{route_ids, route_coeff};
        ops::topk_sigmoid_route(hidden, *sigmoid, parameters.control, parameters.correction_bias,
                                routes, validity, scratch, execution);
        ops::routed_swiglu(hidden, parameters.profile.routed,
                           {experts, parameters.activation_calibration}, routes, parameters.subset,
                           epilogue, output, scratch, execution);
        return;
    }
    const ops::MoeWeights weights{
        parameters.control, {experts, parameters.activation_calibration}, parameters.shared};
    ops::topk_softmax_swiglu_moe(hidden, parameters.profile, weights, parameters.subset, epilogue,
                                 output, validity, scratch, execution, hints);
}

} // namespace ninfer::models::moe
