#include "ops/linear_attention/gated_delta_net/control/kernels/mma_launch.cuh"

namespace ninfer::ops::detail::gdn_control {
namespace {

template <int Heads, int K>
void launch_mma_control(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                        CudaExecutionView e) {
    using Geometry = MmaGeometry<Heads, K, 64>;
    bool launched  = false;
    switch (plan.split_k) {
    case 16:
        if constexpr ((K / 64) % 16 == 0) {
            launched = launch_mma<Geometry, 16>(in, out, scratch, e);
        } else {
            launched = launch_mma<Geometry, 8>(in, out, scratch, e);
        }
        break;
    case 8:
        launched = launch_mma<Geometry, 8>(in, out, scratch, e);
        break;
    case 4:
        launched = launch_mma<Geometry, 4>(in, out, scratch, e);
        break;
    case 2:
        launched = launch_mma<Geometry, 2>(in, out, scratch, e);
        break;
    case 1:
        launched = launch_mma<Geometry, 1>(in, out, {}, e);
        break;
    default:
        throw std::logic_error("gdn_control: invalid control projection plan");
    }
    if (!launched) (void)launch_mma<Geometry, 1>(in, out, {}, e);
}

} // namespace

void launch_n32_k2048(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    launch_mma_control<16, 2048>(in, out, plan, scratch, e);
}

void launch_n64_k2560(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    launch_mma_control<32, 2560>(in, out, plan, scratch, e);
}

void launch_n64_k4096(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    launch_mma_control<32, 4096>(in, out, plan, scratch, e);
}

} // namespace ninfer::ops::detail::gdn_control
