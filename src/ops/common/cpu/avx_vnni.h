#pragma once

#include "ops/common/cpu/avx2.h"
#include "ops/common/quant/nvfp4.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::ops::common::cpu::avx_vnni {

// UE4M3 unsigned scale values identical to nvfp4_tables.fp32[s][2] (since code=2 is 1.0F).
struct ScaleLut {
    float v[128]{};

    constexpr ScaleLut() {
        for (unsigned s = 0; s < 127; ++s) {
            v[s] = s < 8 ? float(s) / 512.0F
                         : std::bit_cast<float>(((s >> 3) + 120U) << 23 | ((s & 7U) << 20));
        }
    }
};
inline constexpr ScaleLut kNvfp4ScaleLut{};

// Pre-quantized Q8_16 activation pair covering 32 consecutive elements (two 16-element NVFP4 blocks):
// lower 128 bits hold elements [0..15] and d[0..3], upper 128 bits hold elements [16..31] and d[4..7].
struct alignas(32) Q8Block32 {
    __m256i q;
    __m256 d;
};

template <class Input>
inline void quantize_q8_block32(const Input* x, int count, Q8Block32* out) noexcept {
    const int pairs = count / 32;
    for (int b = 0; b < pairs; ++b) {
        const Input* base0 = x + b * 32;
        const Input* base1 = base0 + 16;
        __m256 f0, f1, f2, f3;
        if constexpr (std::is_same_v<Input, float>) {
            f0 = _mm256_loadu_ps(base0);
            f1 = _mm256_loadu_ps(base0 + 8);
            f2 = _mm256_loadu_ps(base1);
            f3 = _mm256_loadu_ps(base1 + 8);
        } else {
            f0 = avx2::load_bf16(base0);
            f1 = avx2::load_bf16(base0 + 8);
            f2 = avx2::load_bf16(base1);
            f3 = avx2::load_bf16(base1 + 8);
        }
        const auto abs_mask = _mm256_set1_ps(-0.0F);
        const auto max_v0   = _mm256_max_ps(_mm256_andnot_ps(abs_mask, f0),
                                            _mm256_andnot_ps(abs_mask, f1));
        const auto max_v1   = _mm256_max_ps(_mm256_andnot_ps(abs_mask, f2),
                                            _mm256_andnot_ps(abs_mask, f3));

        const auto hmax = [](__m256 v) noexcept {
            __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            m        = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m        = _mm_max_ss(m, _mm_movehdup_ps(m));
            return _mm_cvtss_f32(m);
        };
        const float max0 = hmax(max_v0);
        const float max1 = hmax(max_v1);
        const float inv0 = max0 > 0.0F ? 127.0F / max0 : 0.0F;
        const float inv1 = max1 > 0.0F ? 127.0F / max1 : 0.0F;
        // Divide by 2.0F to undo the 2x integer representation of FP4 E2M1 codes.
        const float d0 = max0 / (127.0F * 2.0F);
        const float d1 = max1 / (127.0F * 2.0F);

        const auto q0 = _mm256_cvtps_epi32(_mm256_mul_ps(f0, _mm256_set1_ps(inv0)));
        const auto q1 = _mm256_cvtps_epi32(_mm256_mul_ps(f1, _mm256_set1_ps(inv0)));
        const auto q2 = _mm256_cvtps_epi32(_mm256_mul_ps(f2, _mm256_set1_ps(inv1)));
        const auto q3 = _mm256_cvtps_epi32(_mm256_mul_ps(f3, _mm256_set1_ps(inv1)));

        // Pack each 16-element half cleanly into one 128-bit lane (elements 0..15 in lo128, 16..31 in hi128).
        const auto p01 = _mm256_packs_epi32(q0, q1);
        const auto p23 = _mm256_packs_epi32(q2, q3);
        // p01 lanes contain [0..3, 8..11 | 4..7, 12..15]; pack into bytes [0..3,8..11, 16..19,24..27 | ...]
        const auto p_i16_lo = _mm256_permute4x64_epi64(p01, 0xD8); // [0..7, 8..15] contiguous
        const auto p_i16_hi = _mm256_permute4x64_epi64(p23, 0xD8); // [16..23, 24..31] contiguous
        const auto packed_lo128 =
            _mm_packs_epi16(_mm256_castsi256_si128(p_i16_lo), _mm256_extracti128_si256(p_i16_lo, 1));
        const auto packed_hi128 =
            _mm_packs_epi16(_mm256_castsi256_si128(p_i16_hi), _mm256_extracti128_si256(p_i16_hi, 1));

        out[b].q = _mm256_inserti128_si256(_mm256_castsi128_si256(packed_lo128), packed_hi128, 1);
        out[b].d = _mm256_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1);
    }
}

// Decodes 32 NVFP4 nibbles (sequential elements 0..31) into unsigned |2*w| (for vpdpbusd) and signed 2*w.
inline void decode_nvfp4_x32_i8(const std::uint8_t* codes, __m256i& abs_w, __m256i& sgn_w) noexcept {
    // 2 * FP4 E2M1 table in signed bytes: [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12].
    const auto lut = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const auto nibbles = avx2::unpack_u4(codes);
    sgn_w              = _mm256_shuffle_epi8(lut, nibbles);
    abs_w              = _mm256_sign_epi8(sgn_w, sgn_w);
}

// Computes up to R rows x C columns against pre-quantized Q8Block32 activations using AVX-VNNI vpdpbusd.
template <int R, int C>
inline void dot_nvfp4_q8_rows(const std::uint8_t* const (&codes)[R],
                              const std::uint8_t* const (&scales)[R], const float (&divisors)[R],
                              const Q8Block32* const (&act)[C], int k,
                              float (&out)[R][C]) noexcept {
    __m256 acc[R][C];
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) { acc[r][c] = _mm256_setzero_ps(); }
    }
    const int pairs = k / 32;
    for (int b = 0; b < pairs; ++b) {
        const int elem = b * 32;
        const int s    = (elem / 64) * 512 + ((elem / 16) & 3);
        __m256i abs_w[R], sgn_w[R];
        __m256 ws[R];
        for (int r = 0; r < R; ++r) {
            decode_nvfp4_x32_i8(codes[r] + b * 16, abs_w[r], sgn_w[r]);
            const float s0 = kNvfp4ScaleLut.v[scales[r][s] & 0x7FU];
            const float s1 = kNvfp4ScaleLut.v[scales[r][s + 1] & 0x7FU];
            ws[r]          = _mm256_setr_ps(s0, s0, s0, s0, s1, s1, s1, s1);
        }
        for (int c = 0; c < C; ++c) {
            const __m256i xq = act[c][b].q;
            const __m256 xd  = act[c][b].d;
            for (int r = 0; r < R; ++r) {
                const __m256i dot = _mm256_dpbusd_avx_epi32(
                    _mm256_setzero_si256(), abs_w[r], _mm256_sign_epi8(xq, sgn_w[r]));
                acc[r][c] =
                    _mm256_fmadd_ps(_mm256_mul_ps(xd, ws[r]), _mm256_cvtepi32_ps(dot), acc[r][c]);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            out[r][c] = avx2::reduce_sum(acc[r][c]) / divisors[r];
        }
    }
}

} // namespace ninfer::ops::common::cpu::avx_vnni
