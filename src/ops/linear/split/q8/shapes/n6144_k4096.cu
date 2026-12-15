#include "ops/linear/split/q8/shapes/n1024_n1024_n4096.cuh"

namespace ninfer::ops::detail::linear_split {

const SplitShape kQ8SplitN1024N1024N4096K4096{6144, 4096, kSplitRows<1024, 1024, 4096>,
                                               &Q8SplitN1024N1024N4096<4096>::launch_split};

const SplitShape kQ8SplitN1024N1024N4096K2560{6144, 2560, kSplitRows<1024, 1024, 4096>,
                                               &Q8SplitN1024N1024N4096<2560>::launch_split};

} // namespace ninfer::ops::detail::linear_split
