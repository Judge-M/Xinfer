#include "ops/common/cpu/avx2.h"
#include "ops/moe/kernels/cpu/softcap/compute.h"

#include <cstring>

namespace ninfer::ops::detail::moe_cpu::softcap {
namespace {

inline __m256 decode_e4m3fn_x8(const std::uint8_t* codes) noexcept {
    std::uint64_t packed;
    std::memcpy(&packed, codes, sizeof(packed));
    const auto raw       = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(packed)));
    const auto sign      = _mm256_slli_epi32(_mm256_and_si256(raw, _mm256_set1_epi32(0x80)), 24);
    const auto abs_code  = _mm256_and_si256(raw, _mm256_set1_epi32(0x7F));
    const auto is_normal = _mm256_cmpgt_epi32(abs_code, _mm256_set1_epi32(7));
    const auto normal    = _mm256_castsi256_ps(
        _mm256_add_epi32(_mm256_slli_epi32(abs_code, 20), _mm256_set1_epi32(120 << 23)));
    const auto subnormal =
        _mm256_mul_ps(_mm256_cvtepi32_ps(abs_code), _mm256_set1_ps(1.0F / 512.0F));
    const auto mag = _mm256_blendv_ps(subnormal, normal, _mm256_castsi256_ps(is_normal));
    return _mm256_or_ps(mag, _mm256_castsi256_ps(sign));
}

struct Simd : common::cpu::avx2::F32 {
    static constexpr int rows = 4, max_columns = 8;
    static constexpr bool bf16_gate = false;

    static Float broadcast(float v) noexcept { return _mm256_set1_ps(v); }

    static Float decode_nvfp4(const std::uint8_t* codes, std::uint8_t scale) noexcept {
        const auto val = common::cpu::avx2::decode_nvfp4(codes, scale & 0x7FU);
        if (scale & 0x80U) { return _mm256_xor_ps(val, _mm256_set1_ps(-0.0F)); }
        return val;
    }

    static Float decode_mxfp8(const std::uint8_t* codes) noexcept {
        return decode_e4m3fn_x8(codes);
    }
};

} // namespace

void run_nvfp4_avx_vnni(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<Format::Nvfp4Mul, Simd>(argument, worker);
}

void run_mxfp8_avx_vnni(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<Format::Mxfp8, Simd>(argument, worker);
}

} // namespace ninfer::ops::detail::moe_cpu::softcap
