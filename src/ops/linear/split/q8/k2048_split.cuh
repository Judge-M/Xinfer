#pragma once

#include "ops/linear/kernels/q8/q8_output_launch.cuh"
#include "ops/linear/split/dispatch.h"
#include <array>
#include <utility>

namespace ninfer::ops::detail::linear_split {
namespace k2048_detail {

template <int... SegmentRows, std::size_t... I>
LinearBf16SegmentedOutput<SegmentRows...> make_output(std::span<const Tensor> out,
                                                      std::index_sequence<I...>) {
    return {static_cast<__nv_bfloat16*>(out[I].data)...};
}

template <int K, class Output, int Columns>
void launch_exact(const Q8A16OutputLaunch<Output>& routes) {
    constexpr int capacity   = (Columns + 7) / 8 * 8;
    constexpr int min_blocks = capacity == 8 ? 5 : capacity == 16 ? 4 : capacity == 24 ? 3 : 2;
    constexpr auto scales    = Columns > 4 ? Q8ScaleAccess::Shared : Q8ScaleAccess::Direct;
    using Schedule           = Q8A16SlicedKMmaSchedule<capacity, 8, 1, min_blocks, scales>;
    routes.template sliced<typename Schedule::template with_problem<K, Columns, true>>();
}

template <int K, class Output, std::size_t... I>
constexpr auto exact_launchers(std::index_sequence<I...>) {
    return std::array{&launch_exact<K, Output, 2 + static_cast<int>(I)>...};
}

template <int K, int... SegmentRows>
void launch_q8_split(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                     cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<SegmentRows...>;
    using Routes = Q8A16OutputLaunch<Output>;
    static constexpr auto kExact =
        exact_launchers<K, Output>(std::make_index_sequence<47>{});
    const Output output =
        make_output<SegmentRows...>(out, std::make_index_sequence<sizeof...(SegmentRows)>{});
    auto operands       = q8_linear_operands(x, weights.first);
    operands.rows       = (SegmentRows + ...);
    const Routes routes{operands, output, stream};
    const int t = x.ne[1];
    if (t == 1) return routes.template gemv<Q8A16GemvSchedule<8, 1, 2, K>>();
    if (t <= 48) return kExact[t - 2](routes);
    if (t <= 64)
        return routes.template grouped<
            Q8A16GroupedSlicedKMmaSchedule<64, 4, 2, 1, 2, K, Cache::cg, Cache::cg, false>>();
    if (t <= 128) return routes.template mma<Q8A16MmaSchedule<32, 128, 64, 32, 16, 2, 2>>();
    routes.template mma<Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
}

} // namespace k2048_detail

template <int K, int... SegmentRows>
constexpr SplitShape make_q8_split() {
    return {(SegmentRows + ...), K, kSplitRows<SegmentRows...>,
            &k2048_detail::launch_q8_split<K, SegmentRows...>};
}

template <int... SegmentRows>
constexpr SplitShape make_q8_k2048_split() {
    return make_q8_split<2048, SegmentRows...>();
}

template <int ParentRows, int... SegmentRows>
constexpr SplitShape make_q8_k2048_prefix_split() {
    return {ParentRows, 2048, kSplitRows<SegmentRows...>,
            &k2048_detail::launch_q8_split<2048, SegmentRows...>};
}

} // namespace ninfer::ops::detail::linear_split
