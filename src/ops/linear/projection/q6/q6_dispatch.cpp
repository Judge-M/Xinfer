#include "ops/linear/projection/q6/q6_dispatch.h"
#include "ops/linear/projection/q6/q6_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Q6Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{248320, 5120, select_q6_n248320_k5120},
    ShapeEntry{248320, 2048, select_q6_n248320_k2048},
    ShapeEntry{1152, 1536, select_q6_n1152_k1536},
};
Q6Launch select_q6_generic(std::int32_t tokens) {
    if (tokens <= 4) return launch_q6_a16_simt_r8_t4;
    if (tokens <= 16) return launch_q6_a16_sliced_r16_t8_w4_s2;
    if (tokens <= 24) return launch_q6_a16_sliced_r16_t24_w4_s2;
    if (tokens <= 80) return launch_q6_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 384) return launch_q6_a16_sliced_r32_t32_w4_s2;
    if (tokens <= 1152) return launch_q6_a16_sliced_r32_t64_w2_s1;
    return launch_q6_a16_mma_r64_t128;
}
} // namespace

Q6Launch select_q6_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q6 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    if (n > 0 && k > 0 && n % 64 == 0 && k % 128 == 0) return select_q6_generic(t);
    throw std::invalid_argument("q6 linear: unsupported shape");
}

Q6Launch select_q6_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q6 linear: unsupported policy");
    return select_q6_a16_launch(n, k, t);
}

void q6_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q6_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
