#include "ops/common/cpu/avx512.h"
#include "ops/moe/kernels/cpu/softcap/compute.h"

namespace ninfer::ops::detail::moe_cpu::softcap {
namespace {

inline __m512 decode_e4m3fn_x16(const std::uint8_t* codes) noexcept {
    const auto raw =
        _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
    const auto sign      = _mm512_slli_epi32(_mm512_and_si512(raw, _mm512_set1_epi32(0x80)), 24);
    const auto abs_code  = _mm512_and_si512(raw, _mm512_set1_epi32(0x7F));
    const auto is_normal = _mm512_cmpgt_epi32_mask(abs_code, _mm512_set1_epi32(7));
    const auto normal    = _mm512_castsi512_ps(
        _mm512_add_epi32(_mm512_slli_epi32(abs_code, 20), _mm512_set1_epi32(120 << 23)));
    const auto subnormal =
        _mm512_mul_ps(_mm512_cvtepi32_ps(abs_code), _mm512_set1_ps(1.0F / 512.0F));
    const auto mag = _mm512_mask_blend_ps(is_normal, subnormal, normal);
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
}

struct Simd : common::cpu::avx512::F32 {
    static constexpr int rows = 4, max_columns = 8;
    static constexpr bool bf16_gate = true;

    static Float broadcast(float v) noexcept { return _mm512_set1_ps(v); }

    static Float decode_nvfp4(const std::uint8_t* codes, std::uint8_t scale) noexcept {
        const auto val = common::cpu::avx512::decode_nvfp4(codes, scale & 0x7FU);
        if (scale & 0x80U) {
            return _mm512_castsi512_ps(
                _mm512_xor_si512(_mm512_castps_si512(val), _mm512_set1_epi32(int(0x80000000U))));
        }
        return val;
    }

    static Float decode_mxfp8(const std::uint8_t* codes) noexcept {
        return decode_e4m3fn_x16(codes);
    }

    static bool safe(const std::uint16_t* input) noexcept {
        for (int k = 0; k < hidden; k += 32) {
            const auto words    = _mm512_loadu_si512(input + k);
            const auto absolute = _mm512_and_si512(words, _mm512_set1_epi16(0x7fff));
            const auto nonzero  = _mm512_test_epi16_mask(absolute, absolute);
            if (nonzero & _mm512_cmplt_epu16_mask(absolute, _mm512_set1_epi16(0x0900))) {
                return false;
            }
        }
        return true;
    }

    template <int Rows, int Columns>
    static bool gate_dot(const Matrix& matrix, const int (&rows)[Rows],
                         const std::uint16_t* const (&x)[Columns],
                         float (&out)[Rows][Columns]) noexcept {
        Float sums[Rows][Columns];
        const std::uint8_t* codes[Rows];
        const std::uint8_t* scales[Rows];
        for (int r = 0; r < Rows; ++r) {
            codes[r]  = matrix.codes + rows[r] * (hidden / 2);
            scales[r] = matrix.scales + common::nvfp4_scale_byte_offset(rows[r], 0, hidden);
            for (int c = 0; c < Columns; ++c) { sums[r][c] = zero(); }
        }
        for (int k = 0; k < hidden; k += 32) {
            const int s = (k / 64) * 512 + ((k / 16) & 3);
            for (int r = 0; r < Rows; ++r) {
                if ((scales[r][s] | scales[r][s + 1]) & 0x80U) { return false; }
            }
            __m512bh input[Columns];
            for (int c = 0; c < Columns; ++c) { input[c] = (__m512bh)_mm512_loadu_si512(x[c] + k); }
            for (int r = 0; r < Rows; ++r) {
                const auto w = (__m512bh)common::cpu::avx512::decode_nvfp4_bf16(
                    codes[r] + k / 2, scales[r][s], scales[r][s + 1]);
                for (int c = 0; c < Columns; ++c) {
                    sums[r][c] = _mm512_dpbf16_ps(sums[r][c], w, input[c]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Columns; ++c) {
                out[r][c] = sum(sums[r][c]) * matrix.multiplier;
            }
        }
        return true;
    }
};

} // namespace

void run_nvfp4_avx512_bf16(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<Format::Nvfp4Mul, Simd>(argument, worker);
}

void run_mxfp8_avx512_bf16(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<Format::Mxfp8, Simd>(argument, worker);
}

} // namespace ninfer::ops::detail::moe_cpu::softcap
