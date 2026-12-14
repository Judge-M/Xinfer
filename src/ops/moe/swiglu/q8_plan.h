#pragma once

#include "core/layout.h"
#include <algorithm>
#include <utility>

namespace ninfer::ops::detail::swiglu_ffn {
inline int q8_product_columns(int tokens) {
    if (tokens == 1) return 1;
    if (tokens <= 8) return 8;
    if (tokens <= 16) return 16;
    if (tokens <= 32) return 64;
    return tokens;
}

template <class Arena>
auto allocate_q8_product(Arena& arena, int tokens, int intermediate = 1024) {
    const int columns = q8_product_columns(tokens);
    return std::pair{columns, arena.alloc_bytes(std::size_t(intermediate) * columns * sizeof(float))};
}

inline std::size_t q8_workspace_bytes(int tokens, int intermediate = 1024) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_q8_product(layout, tokens, intermediate);
    return layout.peak_bytes(1);
}

inline std::size_t q8_workspace_capacity_bytes(int first, int last, int intermediate = 1024) {
    auto result = std::max(q8_workspace_bytes(first, intermediate),
                           q8_workspace_bytes(last, intermediate));
    // The padded 17..32 route has a larger product allocation than 33..63.
    if (first <= 32 && last >= 17)
        result = std::max(result, q8_workspace_bytes(32, intermediate));
    return result;
}
} // namespace ninfer::ops::detail::swiglu_ffn
