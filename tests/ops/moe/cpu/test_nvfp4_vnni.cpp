#include "core/buffer.h"
#include "core/cpu/executor.h"
#include "core/cpu/system.h"
#include "ops/common/cpu/avx_vnni.h"
#include "ops/moe/kernels/cpu/nvfp4/work.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace ninfer;
namespace nvfp4 = ninfer::ops::detail::moe_cpu::nvfp4;

float e4m3_ref(std::uint8_t s) {
    const unsigned e = s >> 3;
    const unsigned m = s & 7U;
    return e ? std::ldexp(float(8U + m), int(e) - 10) : float(m) / 512.0F;
}

int test_scale_lut() {
    for (unsigned s = 0; s < 127; ++s) {
        const float got = ops::common::cpu::avx_vnni::kNvfp4ScaleLut.v[s];
        const float exp = e4m3_ref(static_cast<std::uint8_t>(s));
        if (std::abs(got - exp) > 1e-7F) {
            std::cerr << "ScaleLut mismatch at " << s << "\n";
            return 1;
        }
    }
    return 0;
}

int test_q8_dpbusd_if_supported() {
    CpuTopology topology;
    CpuExecutor executor(topology, plan_cpu_team(topology.info(), 1));
    const CpuFeatures features = executor.execution_view().features();
    if (!features.has(CpuFeature::AvxVnni)) {
        std::cout << "Host CPU lacks VEX AvxVnni (skipping vpdpbusd runtime test)\n";
        return 77;
    }

    constexpr int H = 2560, I = 640, E = 512, K = 10;
    const std::array<std::uint64_t, 3> gu_dims{E, 2 * I, H};
    const std::array<std::uint64_t, 3> down_dims{E, H, I};
    WeightParent gu_parent, down_parent;
    gu_parent.geometry =
        weight_geometry(QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, gu_dims);
    down_parent.geometry =
        weight_geometry(QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4, down_dims);
    HostBuffer gu_buf(gu_parent.geometry.bytes), down_buf(down_parent.geometry.bytes);
    std::array<float, E> divisors{};
    divisors.fill(4.0F);
    gu_parent.device = down_parent.device = Device::cpu();
    gu_parent.data = static_cast<const std::byte*>(gu_buf.data());
    down_parent.data = static_cast<const std::byte*>(down_buf.data());
    gu_parent.matrix_scales = divisors;
    down_parent.matrix_scales = divisors;
    auto gu_view =
        bind_weight_bank(gu_parent, describe_weight_bank(gu_parent.geometry, {0, E, 2 * I, 2 * I}));
    auto down_view =
        bind_weight_bank(down_parent, describe_weight_bank(down_parent.geometry, {0, E, H, H}));

    // Initialize expert 0 cleanly.
    std::memset(const_cast<void*>(gu_view.plane(gu_view.layout.codes, 0).data), 0x22,
                std::size_t(2 * I) * H / 2);
    std::memset(const_cast<void*>(gu_view.plane(gu_view.layout.scales, 0).data), 40,
                std::size_t(2 * I) * H / 16);
    std::memset(const_cast<void*>(down_view.plane(down_view.layout.codes, 0).data), 0x22,
                std::size_t(H) * I / 2);
    std::memset(const_cast<void*>(down_view.plane(down_view.layout.scales, 0).data), 40,
                std::size_t(H) * I / 16);

    std::vector<std::uint16_t> input(H, 0x3f80); // 1.0F in BF16
    std::vector<int> ids(K, -1);
    std::vector<float> coeffs(K, 0.0F);
    ids[0]    = 0;
    coeffs[0] = 1.0F;
    std::vector<float> out(H, 0.0F);
    const std::size_t cap = nvfp4::capacity(nvfp4::kQwenShape, 1, 256);
    HostBuffer scratch(cap);
    MemoryArena arena({scratch.data(), cap, Device::cpu()});
    const ops::CpuSwiGLUExperts experts{gu_view, down_view};
    const ops::detail::moe_cpu::Invocation inv{
        .input        = input.data(),
        .ids          = ids.data(),
        .coefficients = coeffs.data(),
        .experts      = experts,
        .subset       = ops::ExpertSubsetKind::All,
        .mask         = nullptr,
        .output       = out.data(),
        .tokens       = 1,
    };
    nvfp4::Plan plan{.run = nvfp4::run_q8_avx_vnni, .token_block = 256, .max_columns = 8};
    nvfp4::launch(inv, nvfp4::kQwenShape, plan, arena, executor.execution_view());
    for (float v : out) {
        if (!std::isfinite(v) || v <= 0.0F) {
            std::cerr << "Invalid dpbusd Q8 NVFP4 output: " << v << "\n";
            return 1;
        }
    }
    return 0;
}

} // namespace

int main() {
    if (test_scale_lut() != 0) return 1;
    const int rc = test_q8_dpbusd_if_supported();
    return rc;
}
