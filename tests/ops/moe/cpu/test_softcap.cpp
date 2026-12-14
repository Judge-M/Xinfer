#include "ops/suite.h"
#include "core/buffer.h"
#include "ninfer/ops/moe.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;
constexpr int H = 2304, I = 1152, E = 128, K = 8;
constexpr float kGateCap = 4.0F, kUpCap = 25.0F;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

unsigned xorshift(unsigned& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

double e4m3_mag(unsigned code) {
    const int e = (code >> 3) & 15, m = code & 7;
    return e ? std::ldexp(8.0 + m, e - 10) : std::ldexp(double(m), -9);
}

double e4m3_signed(unsigned code) {
    const double mag = e4m3_mag(code & 0x7FU);
    return (code & 0x80U) ? -mag : mag;
}

double ue8m0(unsigned scale) {
    return scale ? std::ldexp(1.0, int(scale) - 127) : std::ldexp(1.0, -126);
}

double bf16(std::uint16_t code) { return double(std::bit_cast<float>(std::uint32_t(code) << 16)); }

struct Nvfp4Matrix {
    int rows, columns;
    std::vector<std::uint8_t> codes, scales;
    std::vector<double> represented;

    Nvfp4Matrix(int n, int k, unsigned seed)
        : rows(n), columns(k), codes(std::size_t(n) * k / 2), scales(std::size_t(n) * k / 16),
          represented(std::size_t(n) * k) {
        for (auto& code : codes) code = static_cast<std::uint8_t>(xorshift(seed) & 255);
        for (auto& scale : scales) scale = static_cast<std::uint8_t>(xorshift(seed) % 127);
        constexpr double table[]{0, 0.5, 1, 1.5, 2, 3, 4, 6};
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < k; ++col) {
                const auto index = std::size_t(row) * k + col;
                const auto code  = (codes[index / 2] >> (4 * (col & 1))) & 15;
                const int group  = col / 16;
                const auto scale_index =
                    (((row / 128) * (k / 64) + group / 4) * 32 + row % 32) * 16 +
                    ((row % 128) / 32) * 4 + group % 4;
                represented[index] =
                    (code & 8 ? -table[code & 7] : table[code]) * e4m3_mag(scales[scale_index]);
            }
        }
    }
};

struct Mxfp8Matrix {
    int rows, columns;
    std::vector<std::uint8_t> codes, scales;
    std::vector<double> represented;

    Mxfp8Matrix(int n, int k, unsigned seed)
        : rows(n), columns(k), codes(std::size_t(n) * k), scales(std::size_t(n) * k / 32),
          represented(std::size_t(n) * k) {
        for (auto& code : codes) {
            // Valid finite E4M3FN byte (avoid 0x7F/0xFF NaN).
            const unsigned v = xorshift(seed);
            const unsigned m = (v & 0x7FU) == 0x7FU ? 0x7EU : (v & 0x7FU);
            code             = static_cast<std::uint8_t>(m | (v & 0x80U));
        }
        // Keep UE8M0 exponents moderate so FP64/FP32 test sums stay well-conditioned.
        for (auto& scale : scales) scale = static_cast<std::uint8_t>(118 + (xorshift(seed) % 15));
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < k; ++col) {
                const auto index   = std::size_t(row) * k + col;
                const auto s_index = std::size_t(row) * (k / 32) + col / 32;
                represented[index] = e4m3_signed(codes[index]) * ue8m0(scales[s_index]);
            }
        }
    }
};

struct BankHolder {
    HostBuffer storage;
    std::array<float, E> multipliers{};
    WeightParent parent{};
    WeightBankView view{};

    template <class Matrix>
    void init(QType type, QuantLayout layout, int rows, int columns, int prefix_rows,
              const std::vector<int>& used, const std::vector<Matrix>& mats, unsigned seed) {
        const std::array<std::uint64_t, 3> dims{E, unsigned(rows + prefix_rows), unsigned(columns)};
        parent.geometry = weight_geometry(type, layout, dims);
        storage         = HostBuffer(parent.geometry.bytes);
        std::memset(storage.data(), 0, storage.size());
        parent.device = Device::cpu();
        parent.data   = static_cast<const std::byte*>(storage.data());
        if (type == QType::NVFP4_MUL) {
            for (int e = 0; e < E; ++e) {
                multipliers[e] = 0.0005F + float((e * 17 + seed) % 64) * 0.00025F;
            }
            parent.matrix_scales = multipliers;
            std::memcpy(static_cast<std::byte*>(storage.data()) +
                            parent.geometry.matrix_scale_offset,
                        multipliers.data(), multipliers.size() * sizeof(float));
        }
        view = bind_weight_bank(
            parent,
            describe_weight_bank(
                parent.geometry,
                {unsigned(prefix_rows), unsigned(E), unsigned(rows), unsigned(rows + prefix_rows)}));
        for (std::size_t i = 0; i < used.size(); ++i) {
            const int expert = used[i];
            const auto& m    = mats[i];
            std::memcpy(const_cast<void*>(view.plane(view.layout.codes, expert).data),
                        m.codes.data(), m.codes.size());
            std::memcpy(const_cast<void*>(view.plane(view.layout.scales, expert).data),
                        m.scales.data(), m.scales.size());
        }
    }
};

std::vector<int> used_experts() { return {0, 1, 2, 3, 4, 5, 6, 7, 17, 63, 127}; }

std::vector<std::uint16_t> make_input(unsigned seed) {
    std::vector<std::uint16_t> out(H);
    for (int i = 0; i < H; ++i) {
        const float v = ((int(xorshift(seed) % 2001) - 1000) / 500.0F);
        std::uint32_t bits;
        std::memcpy(&bits, &v, 4);
        out[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    return out;
}

void compare(const float* actual, const std::vector<double>& expected) {
    double error2 = 0, norm2 = 0, worst = 0, scale = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        check(std::isfinite(actual[i]), "nonfinite CPU softcap output");
        const double err = std::abs(double(actual[i]) - expected[i]);
        error2 += err * err;
        norm2 += expected[i] * expected[i];
        worst = std::max(worst, err);
        scale = std::max(scale, std::abs(expected[i]));
    }
    const double relative = std::sqrt(error2 / std::max(norm2, 1e-300));
    check(relative <= 5e-5 && worst <= 5e-5 * scale + 1e-30,
          "CPU softcap MoE differs from FP64 reference");
}

template <class Matrix>
void test_format(CpuExecutor& executor, QType qtype, QuantLayout layout, unsigned seed) {
    const auto experts = used_experts();
    std::vector<Matrix> gu_mats, down_mats;
    gu_mats.reserve(experts.size());
    down_mats.reserve(experts.size());
    for (std::size_t i = 0; i < experts.size(); ++i) {
        gu_mats.emplace_back(2 * I, H, seed + unsigned(i * 11 + 1));
        down_mats.emplace_back(H, I, seed + unsigned(i * 13 + 3));
    }
    BankHolder gu, down;
    const auto parent_layout = qtype == QType::NVFP4_MUL
                                   ? QuantLayout::BatchedBlockScaleK16M128x4
                                   : QuantLayout::RowGroupScale;
    gu.init(qtype, parent_layout, 2 * I, H, 128, experts, gu_mats, seed);
    down.init(qtype, parent_layout, H, I, 128, experts, down_mats, seed + 99);

    ops::RoutedSwiGLUProfile profile{
        .ffn = {.hidden         = H,
                .intermediate   = I,
                .gate_up_type   = qtype,
                .down_type      = qtype,
                .gate_up_layout = layout,
                .down_layout    = layout,
                .gate_up_policy =
                    qtype == QType::NVFP4_MUL ? ops::LinearPolicy::AllowA4 : ops::LinearPolicy::AllowA8,
                .down_policy =
                    qtype == QType::NVFP4_MUL ? ops::LinearPolicy::AllowA4 : ops::LinearPolicy::AllowA8,
                .softcap        = ops::SwiGLUSoftcap{kGateCap, kUpCap}},
        .experts = E,
        .top_k   = K};

    const std::array inputs{make_input(seed + 1001), make_input(seed + 2002)};
    std::map<std::pair<int, int>, std::vector<double>> oracle;
    auto expert_ref = [&](int expert, int pattern) -> const std::vector<double>& {
        const auto key = std::pair{expert, pattern};
        if (const auto it = oracle.find(key); it != oracle.end()) return it->second;
        const auto idx = static_cast<std::size_t>(
            std::find(experts.begin(), experts.end(), expert) - experts.begin());
        const auto& gm       = gu_mats.at(idx);
        const auto& dm       = down_mats.at(idx);
        const double gu_mult = qtype == QType::NVFP4_MUL ? double(gu.multipliers[expert]) : 1.0;
        const double dn_mult = qtype == QType::NVFP4_MUL ? double(down.multipliers[expert]) : 1.0;
        std::vector<double> projected(2 * I), act(I);
        for (int r = 0; r < 2 * I; ++r) {
            double sum = 0.0;
            for (int k = 0; k < H; ++k) {
                sum += (gm.represented[std::size_t(r) * H + k] * gu_mult) * bf16(inputs[pattern][k]);
            }
            projected[r] = sum;
        }
        for (int r = 0; r < I; ++r) {
            const double g  = projected[r];
            const double u  = projected[I + r];
            const double cg = double(kGateCap) * std::tanh(g / double(kGateCap));
            const double cu = double(kUpCap) * std::tanh(u / double(kUpCap));
            const double s  = 1.0 / (1.0 + std::exp(-g));
            act[r]          = cg * s * cu;
        }
        auto& out = oracle[key];
        out.assign(H, 0.0);
        for (int r = 0; r < H; ++r) {
            double sum = 0.0;
            for (int k = 0; k < I; ++k) {
                sum += (dm.represented[std::size_t(r) * I + k] * dn_mult) * act[k];
            }
            out[r] = sum;
        }
        return out;
    };

    const std::array<std::pair<int, ops::ExpertSubsetKind>, 5> cases{{
        {1, ops::ExpertSubsetKind::All},
        {3, ops::ExpertSubsetKind::MaskOnes},
        {17, ops::ExpertSubsetKind::MaskZeros},
        {5, ops::ExpertSubsetKind::None},
        {4, ops::ExpertSubsetKind::MaskOnes},
    }};
    for (const auto [tokens, subset] : cases) {
        std::vector<std::uint16_t> x_host(std::size_t(H) * tokens);
        std::vector<int> ids(std::size_t(K) * tokens);
        std::vector<float> coeffs(ids.size());
        std::array<int, E> mask{};
        for (int e = 0; e < E; ++e) mask[e] = (e & 1) == 0;
        std::vector<double> expected(std::size_t(H) * tokens, 0.0);

        for (int t = 0; t < tokens; ++t) {
            const int pat = t & 1;
            std::copy(inputs[pat].begin(), inputs[pat].end(), x_host.begin() + std::size_t(t) * H);
            for (int j = 0; j < K; ++j) {
                const int e      = experts[(j + t) % experts.size()];
                const auto slot  = std::size_t(t) * K + j;
                ids[slot]        = e;
                coeffs[slot]     = (j & 1) ? -0.11F : 0.17F;
                if (subset == ops::ExpertSubsetKind::None ||
                    (subset == ops::ExpertSubsetKind::MaskOnes && !mask[e]) ||
                    (subset == ops::ExpertSubsetKind::MaskZeros && mask[e])) {
                    continue;
                }
                const auto& ref = expert_ref(e, pat);
                for (int r = 0; r < H; ++r) {
                    expected[std::size_t(t) * H + r] += double(coeffs[slot]) * ref[r];
                }
            }
        }

        Tensor x(x_host.data(), Device::cpu(), DType::BF16, {H, tokens});
        const auto cap = ops::routed_swiglu_workspace_capacity_bytes(profile, subset, tokens, tokens);
        HostBuffer scratch(cap + 512), output(std::size_t(H) * tokens * 4 + 256);
        std::memset(scratch.data(), 0x5a, scratch.size());
        std::memset(output.data(), 0x6b, output.size());
        MemoryArena arena({scratch.data(), cap + 256, Device::cpu()});
        (void)arena.alloc_bytes(256);
        Tensor out(output.span(), DType::FP32, {H, tokens});
        ops::ExpertRoutes routes{Tensor(ids.data(), Device::cpu(), DType::I32, {K, tokens}),
                                 Tensor(coeffs.data(), Device::cpu(), DType::FP32, {K, tokens})};
        ops::ExpertSubset sub{subset, Tensor(mask.data(), Device::cpu(), DType::I32, {E})};
        ops::CpuSwiGLUExperts weights{gu.view, down.view};
        ops::routed_swiglu(x, profile, subset == ops::ExpertSubsetKind::None ? ops::CpuSwiGLUExperts{} : weights,
                           subset == ops::ExpertSubsetKind::None ? ops::ExpertRoutes{} : routes, sub,
                           out, arena, executor.execution_view());
        compare(static_cast<const float*>(out.data), expected);
    }
    std::cout << "OK CPU softcap " << (qtype == QType::NVFP4_MUL ? "nvfp4_mul" : "mxfp8") << '\n';
}

} // namespace

int main() {
    try {
        ninfer::test::OpSuite suite(false);
        CpuTopology topology;
        const auto order = cpu_worker_order(topology.info());
        check(!order.empty(), "CPU softcap test requires at least one CPU core");
        const int workers = std::min<int>(8, static_cast<int>(order.size()));
        CpuExecutor executor(topology, plan_cpu_team(topology.info(), workers));
        auto active = executor.execution_view().keep_active();

        test_format<Nvfp4Matrix>(executor, QType::NVFP4_MUL, QuantLayout::BlockScaleK16M128x4, 17);
        test_format<Mxfp8Matrix>(executor, QType::MXFP8, QuantLayout::RowGroupScale, 73);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
}
