#include "ops/linear/split/q8/k2048_split.cuh"

namespace ninfer::ops::detail::linear_split {
const SplitShape kQ8SplitN1664K2048 = make_q8_k2048_split<512, 512, 512, 128>();
} // namespace ninfer::ops::detail::linear_split
