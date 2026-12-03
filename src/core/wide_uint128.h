#pragma once

#include <compare>
#include <cstdint>
#include <limits>
#include <stdexcept>

#if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#endif

namespace ninfer {

#if defined(__SIZEOF_INT128__)
using UInt128 = unsigned __int128;
#else
struct UInt128 {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    constexpr UInt128() noexcept = default;
    constexpr UInt128(std::uint64_t value) noexcept : lo(value), hi(0) {}
    constexpr UInt128(std::uint32_t value) noexcept : lo(value), hi(0) {}
    constexpr UInt128(int value) noexcept
        : lo(static_cast<std::uint64_t>(value)),
          hi(value < 0 ? std::numeric_limits<std::uint64_t>::max() : 0) {}
    constexpr UInt128(std::uint64_t low, std::uint64_t high) noexcept : lo(low), hi(high) {}

    constexpr explicit operator std::uint64_t() const noexcept { return lo; }
    constexpr explicit operator bool() const noexcept { return (lo | hi) != 0; }

    constexpr UInt128 operator~() const noexcept { return {~lo, ~hi}; }

    friend constexpr bool operator==(UInt128 a, UInt128 b) noexcept {
        return a.lo == b.lo && a.hi == b.hi;
    }

    friend constexpr std::strong_ordering operator<=>(UInt128 a, UInt128 b) noexcept {
        if (auto c = a.hi <=> b.hi; c != 0) return c;
        return a.lo <=> b.lo;
    }

    friend constexpr UInt128 operator+(UInt128 a, UInt128 b) noexcept {
        const std::uint64_t sum = a.lo + b.lo;
        return {sum, a.hi + b.hi + (sum < a.lo ? 1ULL : 0ULL)};
    }

    friend constexpr UInt128 operator-(UInt128 a, UInt128 b) noexcept {
        const std::uint64_t diff = a.lo - b.lo;
        return {diff, a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL)};
    }

    constexpr UInt128& operator+=(UInt128 other) noexcept {
        *this = *this + other;
        return *this;
    }

    constexpr UInt128& operator-=(UInt128 other) noexcept {
        *this = *this - other;
        return *this;
    }

    friend constexpr UInt128 operator<<(UInt128 a, unsigned shift) noexcept {
        if (shift == 0) return a;
        if (shift >= 128) return {0, 0};
        if (shift >= 64) return {0, a.lo << (shift - 64)};
        return {a.lo << shift, (a.hi << shift) | (a.lo >> (64 - shift))};
    }

    friend constexpr UInt128 operator>>(UInt128 a, unsigned shift) noexcept {
        if (shift == 0) return a;
        if (shift >= 128) return {0, 0};
        if (shift >= 64) return {a.hi >> (shift - 64), 0};
        return {(a.lo >> shift) | (a.hi << (64 - shift)), a.hi >> shift};
    }

    friend constexpr UInt128 operator|(UInt128 a, UInt128 b) noexcept {
        return {a.lo | b.lo, a.hi | b.hi};
    }

    friend constexpr UInt128 operator&(UInt128 a, UInt128 b) noexcept {
        return {a.lo & b.lo, a.hi & b.hi};
    }

    friend constexpr UInt128 operator*(UInt128 a, UInt128 b) noexcept {
#    if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
        if !consteval {
            std::uint64_t high = 0;
            const std::uint64_t low = _umul128(a.lo, b.lo, &high);
            high += a.lo * b.hi + a.hi * b.lo;
            return {low, high};
        }
#    endif
        const std::uint64_t a0 = a.lo & 0xffffffffULL;
        const std::uint64_t a1 = a.lo >> 32U;
        const std::uint64_t b0 = b.lo & 0xffffffffULL;
        const std::uint64_t b1 = b.lo >> 32U;

        const std::uint64_t p00 = a0 * b0;
        const std::uint64_t p01 = a0 * b1;
        const std::uint64_t p10 = a1 * b0;
        const std::uint64_t p11 = a1 * b1;

        const std::uint64_t mid1 = (p00 >> 32U) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
        const std::uint64_t low  = (p00 & 0xffffffffULL) | (mid1 << 32U);
        const std::uint64_t high =
            p11 + (p01 >> 32U) + (p10 >> 32U) + (mid1 >> 32U) + a.lo * b.hi + a.hi * b.lo;
        return {low, high};
    }

    constexpr UInt128& operator*=(UInt128 other) noexcept {
        *this = *this * other;
        return *this;
    }

    static constexpr void divmod(UInt128 dividend, UInt128 divisor, UInt128& quotient,
                                 UInt128& remainder) noexcept {
        quotient  = {};
        remainder = {};
        if (divisor == UInt128{0}) return;
        if (dividend < divisor) {
            remainder = dividend;
            return;
        }
        if (dividend.hi == 0 && divisor.hi == 0) {
            quotient  = UInt128{dividend.lo / divisor.lo, 0};
            remainder = UInt128{dividend.lo % divisor.lo, 0};
            return;
        }
        for (int bit = 127; bit >= 0; --bit) {
            remainder = remainder << 1U;
            const std::uint64_t next_bit =
                bit >= 64 ? ((dividend.hi >> (bit - 64)) & 1ULL) : ((dividend.lo >> bit) & 1ULL);
            remainder.lo |= next_bit;
            if (remainder >= divisor) {
                remainder -= divisor;
                if (bit >= 64)
                    quotient.hi |= (1ULL << (bit - 64));
                else
                    quotient.lo |= (1ULL << bit);
            }
        }
    }

    friend constexpr UInt128 operator/(UInt128 a, UInt128 b) noexcept {
        UInt128 q, r;
        divmod(a, b, q, r);
        return q;
    }

    friend constexpr UInt128 operator%(UInt128 a, UInt128 b) noexcept {
        UInt128 q, r;
        divmod(a, b, q, r);
        return r;
    }

    constexpr UInt128& operator/=(UInt128 other) noexcept {
        *this = *this / other;
        return *this;
    }

    constexpr UInt128& operator%=(UInt128 other) noexcept {
        *this = *this % other;
        return *this;
    }
};

template <typename T>
requires std::is_integral_v<T>
constexpr UInt128 operator*(T lhs, UInt128 rhs) noexcept {
    return UInt128{static_cast<std::uint64_t>(lhs)} * rhs;
}

template <typename T>
requires std::is_integral_v<T>
constexpr UInt128 operator+(T lhs, UInt128 rhs) noexcept {
    return UInt128{static_cast<std::uint64_t>(lhs)} + rhs;
}
#endif

} // namespace ninfer
