#pragma once
#include "core/platform.h"

namespace ninfer::ops::detail::qsa {
template <int KvHeads, int Ratio = (KvHeads == 4 ? 6 : 12)>
struct HeadGeometry {
    static_assert((KvHeads == 1 && Ratio == 12) || (KvHeads == 2 && (Ratio == 12 || Ratio == 8)) ||
                  (KvHeads == 4 && Ratio == 6));
    static constexpr int query_heads = KvHeads * Ratio;
    static constexpr int ratio       = Ratio;
};

template <int Ratio>
inline constexpr int kCompactPacketHeads = Ratio <= 8 ? Ratio : 6;

template <int Ratio>
inline constexpr int kCompactHeadPackets = Ratio / kCompactPacketHeads<Ratio>;

// Represented head geometries. Each Op admits only its implemented profiles.
inline bool supports_head_geometry(int kv, int query) {
    if (kv == 1) return query == 12;
    if (kv == 2) return query == 24 || query == 16;
#if NINFER_TARGET_RTX5090
    if (kv == 4) return query == 24;
#endif
    return false;
}

inline int registered_query_heads(int kv) {
    if (kv == 1) return HeadGeometry<1>::query_heads;
    if (kv == 2) return HeadGeometry<2>::query_heads;
#if NINFER_TARGET_RTX5090
    if (kv == 4) return HeadGeometry<4>::query_heads;
#endif
    return 0;
}
} // namespace ninfer::ops::detail::qsa
