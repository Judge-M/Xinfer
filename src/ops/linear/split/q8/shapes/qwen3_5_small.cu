#include "ops/linear/split/q8/k2048_split.cuh"

namespace ninfer::ops::detail::linear_split {

const SplitShape kQ8SplitN5120K2048     = make_q8_split<2048, 2048, 512, 2048, 512>();
const SplitShape kQ8SplitN6144N2048K2048 = make_q8_split<2048, 6144, 2048>();
const SplitShape kQ8SplitN10240K2560    = make_q8_split<2560, 4096, 1024, 4096, 1024>();
const SplitShape kQ8SplitN8192N4096K2560 = make_q8_split<2560, 8192, 4096>();
const SplitShape kQ8SplitN10240K4096    = make_q8_split<4096, 4096, 1024, 4096, 1024>();
const SplitShape kQ8SplitN8192N4096K4096 = make_q8_split<4096, 8192, 4096>();

} // namespace ninfer::ops::detail::linear_split
