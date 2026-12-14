#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void test_route_tail_skip(const DeviceContext& ctx) {
    constexpr int kTopK    = 8;
    constexpr int kExperts = 128;
    // Two tokens:
    // Token 0: head [0..3] are experts {10(miss,rank0), 11(miss,rank1), 12(hit,rank2), 13(miss,rank3)}
    //          tail [4..7] are experts {20(miss,rank4), 21(hit,rank5),  22(miss,rank6), 23(miss,rank7)}
    // Token 1: ranks 22 (miss) as rank 1 (head!), keeps 23 as rank 7 (tail!).
    // Expected with rank=4:
    //   20 (miss, only appears in tail) -> dropped (-1, 0.0)
    //   21 (resident hit) -> kept
    //   22 (appears as head in token 1) -> kept in BOTH tokens
    //   23 (miss, appears only in tail across both tokens) -> dropped in BOTH tokens
    std::vector<std::int32_t> ids{
        10, 11, 12, 13, 20, 21, 22, 23,
        30, 22, 31, 32, 33, 34, 35, 23,
    };
    std::vector<float> weights{
        0.40F, 0.20F, 0.15F, 0.10F, 0.06F, 0.04F, 0.03F, 0.02F,
        0.50F, 0.25F, 0.08F, 0.06F, 0.04F, 0.03F, 0.02F, 0.02F,
    };
    std::vector<std::int32_t> mask(kExperts, 0);
    mask[12] = 1;
    mask[21] = 1;
    mask[30] = 1;

    DeviceBuffer d_ids(ctx.device(), ids.size() * sizeof(std::int32_t));
    DeviceBuffer d_w(ctx.device(), weights.size() * sizeof(float));
    DeviceBuffer d_mask(ctx.device(), mask.size() * sizeof(std::int32_t));
    d_ids.copy_from_host(ids.data(), d_ids.size());
    d_w.copy_from_host(weights.data(), d_w.size());
    d_mask.copy_from_host(mask.data(), d_mask.size());

    ops::ExpertRoutes routes{
        Tensor(d_ids.span(), DType::I32, {kTopK, 2}),
        Tensor(d_w.span(), DType::FP32, {kTopK, 2}),
    };
    ops::route_tail_skip(routes, static_cast<const std::int32_t*>(d_mask.data()), kExperts, 4,
                         ctx.execution_view());
    ctx.synchronize();

    std::vector<std::int32_t> out_ids(ids.size());
    std::vector<float> out_w(weights.size());
    d_ids.copy_to_host(out_ids.data(), d_ids.size());
    d_w.copy_to_host(out_w.data(), d_w.size());

    require(out_ids[4] == -1 && out_w[4] == 0.0F, "expert 20 (miss, tail-only) must drop");
    require(out_ids[5] == 21 && out_w[5] == 0.04F, "resident tail expert 21 must stay");
    require(out_ids[6] == 22 && out_w[6] == 0.03F, "expert 22 promoted by token 1 head must stay");
    require(out_ids[7] == -1 && out_w[7] == 0.0F, "expert 23 in token 0 must drop");
    require(out_ids[15] == -1 && out_w[15] == 0.0F, "expert 23 in token 1 must drop");
    require(out_ids[0] == 10 && out_w[0] == 0.40F, "head misses must stay");
    require(out_ids[9] == 22 && out_w[9] == 0.25F, "token 1 expert 22 must stay");
}

void test_route_prior_softmax(const DeviceContext& ctx) {
    // Use standard softmax router shape H=2048, E=256, K=8.
    constexpr int H = 2048, E = 256, K = 8;
    const ops::RouteProfile profile{H, E, K};

    // Weight control has (E + 1) rows x H cols BF16. Construct identity-like signal on col 0..7 + 150.
    // Set x[0..8] = 1.0, control row e col 0: rows 0..7 have score 1.0, row 200 has score 0.9,
    // all other rows 0.0. Mark expert 200 as resident in mask and apply route_prior = 10.0F ->
    // expert 200 must jump to rank 0 in selection while its unnormalized logit stays ~0.9 (smaller
    // weight coefficient than experts with logit 1.0!).
    std::vector<__nv_bfloat16> h_x(H, __float2bfloat16(0.0F));
    h_x[0] = __float2bfloat16(1.0F);
    std::vector<__nv_bfloat16> h_w(std::size_t(E + 1) * H, __float2bfloat16(0.0F));
    for (int e = 0; e < K; ++e) h_w[std::size_t(e) * H] = __float2bfloat16(1.0F);
    h_w[std::size_t(200) * H] = __float2bfloat16(0.9F);

    DeviceBuffer d_x(ctx.device(), h_x.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_w(ctx.device(), h_w.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ids(ctx.device(), K * sizeof(std::int32_t));
    DeviceBuffer d_coeff(ctx.device(), K * sizeof(float));
    DeviceBuffer d_shared(ctx.device(), sizeof(float));
    DeviceBuffer d_mask(ctx.device(), E * sizeof(std::int32_t));

    d_x.copy_from_host(h_x.data(), d_x.size());
    d_w.copy_from_host(h_w.data(), d_w.size());
    std::vector<std::int32_t> mask(E, 0);
    mask[200] = 1;
    d_mask.copy_from_host(mask.data(), d_mask.size());

    const auto ws_bytes = ops::topk_softmax_route_workspace_capacity_bytes(profile, 1, 1);
    DeviceBuffer d_ws(ctx.device(), ws_bytes);
    MemoryArena arena(d_ws.span());

    Tensor x(d_x.span(), DType::BF16, {H, 1});
    Weight control{};
    control.device          = ctx.device();
    control.payload         = d_w.data();
    control.payload_bytes   = d_w.size();
    control.qtype           = QType::BF16;
    control.shape[0]        = E + 1;
    control.shape[1]        = H;
    control.padded_shape[0] = E + 1;
    control.padded_shape[1] = H;
    control.ndim            = 2;
    control.qdata           = d_w.data();
    control.n               = E + 1;
    control.k               = H;
    control.layout          = QuantLayout::Contiguous;
    ops::ExpertRoutes routes{Tensor(d_ids.span(), DType::I32, {K, 1}),
                             Tensor(d_coeff.span(), DType::FP32, {K, 1})};
    Tensor shared(d_shared.span(), DType::FP32, {1});

    ops::MoeExecutionHints hints;
    hints.route_resident_mask = static_cast<const std::int32_t*>(d_mask.data());
    hints.route_prior         = 10.0F;
    ops::topk_softmax_route(x, profile, control, routes, shared, {}, arena, ctx.execution_view(),
                            hints);
    ctx.synchronize();

    std::vector<std::int32_t> out_ids(K);
    std::vector<float> out_w(K);
    d_ids.copy_to_host(out_ids.data(), d_ids.size());
    d_coeff.copy_to_host(out_w.data(), d_coeff.size());

    require(out_ids[0] == 200, "route_prior should elevate resident expert 200 to first slot");
    require(out_w[0] < out_w[1],
            "softmax coefficient must remain unbiased (raw score 0.9 < 1.0 even when boosted)");
    const float sum = std::accumulate(out_w.begin(), out_w.end(), 0.0F);
    require(std::fabs(sum - 1.0F) < 1e-4F, "softmax coefficients must sum to 1");
}

} // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
        DeviceContext ctx(0);
        test_route_tail_skip(ctx);
        test_route_prior_softmax(ctx);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_route_lossy_test failed: " << e.what() << "\n";
        return 1;
    }
}
