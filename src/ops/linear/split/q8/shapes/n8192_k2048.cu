#include "ops/linear/split/q8/k2048_split.cuh"

namespace ninfer::ops::detail::linear_split {
const SplitShape kQ8SplitN8192K2048 = make_q8_k2048_split<4096, 4096>();
} // namespace ninfer::ops::detail::linear_split
