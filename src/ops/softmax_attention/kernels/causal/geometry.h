#pragma once

#include <stdexcept>

namespace ninfer::ops::detail {

template <int QHeadsValue, int KVHeadsValue>
struct AttentionHeadMapping {
    static_assert(QHeadsValue > 0 && KVHeadsValue > 0);
    static_assert(QHeadsValue % KVHeadsValue == 0);

    static constexpr int QHeads    = QHeadsValue;
    static constexpr int KVHeads   = KVHeadsValue;
    static constexpr int GroupSize = QHeads / KVHeads;
};

inline constexpr int kCausalHeadDim = 256;

template <int HeadDim, int QueryHeads, int KVHeads>
struct CausalGeometry : AttentionHeadMapping<QueryHeads, KVHeads> {
    static_assert(HeadDim > 0 && HeadDim % 64 == 0);
    static constexpr int kHeadDim = HeadDim;
};

using CausalD256H24Kv4 = CausalGeometry<256, 24, 4>;
using CausalD256H16Kv2 = CausalGeometry<256, 16, 2>;
using CausalD256H16Kv4 = CausalGeometry<256, 16, 4>;
using CausalD256H8Kv2  = CausalGeometry<256, 8, 2>;

inline bool valid_causal_head_counts(int query_heads, int kv_heads) noexcept {
    return (query_heads == 24 && kv_heads == 4) ||
           (query_heads == 16 && (kv_heads == 2 || kv_heads == 4)) ||
           (query_heads == 8 && kv_heads == 2);
}

template <class Fn>
decltype(auto) dispatch_causal_geometry(int query_heads, int kv_heads, Fn&& fn) {
    if (query_heads == 24 && kv_heads == 4) return fn.template operator()<CausalD256H24Kv4>();
    if (query_heads == 16 && kv_heads == 2) return fn.template operator()<CausalD256H16Kv2>();
    if (query_heads == 16 && kv_heads == 4) return fn.template operator()<CausalD256H16Kv4>();
    if (query_heads == 8 && kv_heads == 2) return fn.template operator()<CausalD256H8Kv2>();
    throw std::invalid_argument("causal_softmax_attention: unsupported head geometry");
}

} // namespace ninfer::ops::detail
