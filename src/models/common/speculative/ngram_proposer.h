#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace ninfer::models::speculative {

struct NgramMatch {
    std::vector<TokenId> tokens;
    std::uint32_t matched = 0;
};

// Bounded rolling-hash ring corpus for speculative N-gram copy drafting.
// Overwritten ring slots are rejected by absolute-position bounds checks before reading.
class NgramProposer {
public:
    using Token = TokenId;
    using Match = NgramMatch;

    [[nodiscard]] static bool maximal(const Match& match, std::size_t history_size,
                                      std::uint32_t maximum) noexcept {
        return match.matched == history_size && match.tokens.size() == maximum;
    }

    explicit NgramProposer(std::size_t token_capacity = 1U << 20,
                           std::size_t bucket_count   = 1U << 19)
        : tokens_(power_of_two(token_capacity) && token_capacity >= 64 ? token_capacity : 0, -1),
          buckets_(power_of_two(bucket_count) ? bucket_count : 0),
          token_mask_(token_capacity - 1U) {
        if (tokens_.empty() || buckets_.empty()) {
            throw std::invalid_argument("invalid ngram corpus capacity");
        }
    }

    void boundary() { append(-1); }

    void clear() noexcept {
        floor_         = end_;
        segment_start_ = end_;
    }

    void set_boundaries(std::vector<Token> tokens) {
        boundaries_ = std::move(tokens);
        std::sort(boundaries_.begin(), boundaries_.end());
    }

    void append(Token token) {
        if (!store(token)) { return; }
        for (const auto n : widths_) {
            if (insertable(n)) { insert(hash_at(end_ - n, n), n); }
        }
    }

    void ingest(std::span<const Token> tokens) {
        boundary();
        constexpr std::size_t kLookahead = 8;
        std::array<std::array<std::uint64_t, widths_.size()>, kLookahead> ahead{};
        const auto hash_windows = [&](std::size_t end) {
            auto& hashes = ahead[end % kLookahead];
            for (std::size_t w = 0; w < widths_.size(); ++w) {
                if (end < widths_[w]) { continue; }
                hashes[w] = hash(tokens.subspan(end - widths_[w], widths_[w]), widths_[w]);
                prefetch(&buckets_[hashes[w] & (buckets_.size() - 1)]);
            }
        };
        for (std::size_t end = 1; end <= std::min(kLookahead, tokens.size()); ++end) {
            hash_windows(end);
        }
        for (std::size_t end = 1; end <= tokens.size(); ++end) {
            const std::array<std::uint64_t, widths_.size()> hashes = ahead[end % kLookahead];
            if (end + kLookahead <= tokens.size()) { hash_windows(end + kLookahead); }
            if (!store(tokens[end - 1])) { continue; }
            for (std::size_t w = 0; w < widths_.size(); ++w) {
                if (insertable(widths_[w])) { insert(hashes[w], widths_[w]); }
            }
        }
        boundary();
    }

    [[nodiscard]] Match propose(std::span<const Token> history, std::uint32_t maximum,
                                std::uint32_t minimum_match = 12) const {
        if (maximum == 0 || minimum_match < widths_.front()) { return {}; }
        if (history.size() < minimum_match || end_ == floor_) { return {}; }
        const std::size_t live_begin = std::max(floor_, end_ > tokens_.size() ? end_ - tokens_.size() : 0);
        Match best;
        for (std::size_t w = widths_.size(); w > 0; --w) {
            const std::size_t n = widths_[w - 1];
            if (n > history.size()) { continue; }
            if (best.matched >= n) { break; }
            const auto tail         = history.last(n);
            const auto bucket_index = hash(tail, n) & (buckets_.size() - 1);
            const auto& bucket      = buckets_[bucket_index];
            for (const std::size_t end : bucket.ends) {
                if (end <= live_begin + n || end >= end_) { continue; }
                const std::size_t begin = end - n;
                if (begin < live_begin || end - begin < n) { continue; }
                if (!equal_tail(begin, tail)) { continue; }
                const std::uint32_t matched = extend_match(end, n, history, live_begin);
                if (matched < minimum_match || matched <= best.matched) { continue; }
                std::vector<Token> proposed;
                proposed.reserve(maximum);
                for (std::size_t p = end; p < end_ && proposed.size() < maximum; ++p) {
                    const Token t = tokens_[p & token_mask_];
                    if (t < 0 || is_boundary(t)) { break; }
                    proposed.push_back(t);
                }
                if (proposed.empty()) { continue; }
                best.matched = matched;
                best.tokens  = std::move(proposed);
            }
        }
        return best;
    }

private:
    static constexpr std::array<std::size_t, 5> widths_{4, 6, 8, 12, 16};
    static constexpr std::size_t kBucketDepth = 8;

    struct Bucket {
        std::array<std::size_t, kBucketDepth> ends{};
    };

    static bool power_of_two(std::size_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

    static void prefetch(const void* ptr) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(ptr, 0, 1);
#else
        (void)ptr;
#endif
    }

    [[nodiscard]] bool is_boundary(Token t) const noexcept {
        return std::binary_search(boundaries_.begin(), boundaries_.end(), t);
    }

    bool store(Token token) noexcept {
        const std::size_t slot = end_ & token_mask_;
        tokens_[slot]          = token;
        ++end_;
        if (token < 0 || is_boundary(token)) {
            segment_start_ = end_;
            return false;
        }
        return true;
    }

    [[nodiscard]] bool insertable(std::size_t n) const noexcept {
        return end_ >= segment_start_ + n;
    }

    static std::uint64_t mix(std::uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static std::uint64_t hash(std::span<const Token> s, std::size_t n) noexcept {
        std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ n;
        for (const Token t : s) { h = mix(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(t))); }
        return h;
    }

    [[nodiscard]] std::uint64_t hash_at(std::size_t begin, std::size_t n) const noexcept {
        std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ n;
        for (std::size_t i = 0; i < n; ++i) {
            h = mix(h ^ static_cast<std::uint64_t>(
                            static_cast<std::uint32_t>(tokens_[(begin + i) & token_mask_])));
        }
        return h;
    }

    void insert(std::uint64_t h, std::size_t) noexcept {
        auto& bucket = buckets_[h & (buckets_.size() - 1)];
        for (std::size_t i = kBucketDepth - 1; i > 0; --i) { bucket.ends[i] = bucket.ends[i - 1]; }
        bucket.ends[0] = end_;
    }

    [[nodiscard]] bool equal_tail(std::size_t begin, std::span<const Token> tail) const noexcept {
        for (std::size_t i = 0; i < tail.size(); ++i) {
            if (tokens_[(begin + i) & token_mask_] != tail[i]) { return false; }
        }
        return true;
    }

    [[nodiscard]] std::uint32_t extend_match(std::size_t end, std::size_t tail_width,
                                             std::span<const Token> history,
                                             std::size_t live_begin) const noexcept {
        const std::size_t avail_ring = end > live_begin ? end - live_begin : 0;
        const std::size_t limit      = std::min({history.size(), avail_ring, std::size_t(64)});
        std::size_t matched          = tail_width;
        while (matched < limit) {
            const Token ring_tok = tokens_[(end - 1 - matched) & token_mask_];
            const Token hist_tok = history[history.size() - 1 - matched];
            if (ring_tok < 0 || is_boundary(ring_tok) || ring_tok != hist_tok) { break; }
            ++matched;
        }
        return static_cast<std::uint32_t>(matched);
    }

    std::vector<Token> tokens_;
    std::vector<Bucket> buckets_;
    std::vector<Token> boundaries_;
    std::size_t token_mask_    = 0;
    std::size_t end_           = 0;
    std::size_t floor_         = 0;
    std::size_t segment_start_ = 0;
};

} // namespace ninfer::models::speculative
