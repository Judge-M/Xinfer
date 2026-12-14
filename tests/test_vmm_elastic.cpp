#include "core/buffer.h"
#include "core/device.h"
#include "core/vmm_buffer.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

} // namespace

int main() {
    try {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            return 77;
        }
        const auto d = Device::cuda(0);
        if (!VmmBuffer::is_supported(d)) {
            std::cout << "ninfer_vmm_elastic_test: CUDA VMM unsupported on device 0, skipping\n";
            return 77;
        }
        const std::size_t min_gran    = VmmBuffer::granularity(d);
        require(min_gran > 0, "VMM granularity must be positive");
        const std::size_t granularity = std::max<std::size_t>(min_gran, 4ULL << 20);

        const std::size_t fixed_bytes    = granularity;
        const std::size_t reserved_bytes = granularity * 3;
        VmmBuffer vmm(d, reserved_bytes, fixed_bytes, granularity);
        require(vmm.virtual_size() == reserved_bytes, "virtual size mismatch");
        require(vmm.fixed_size() >= fixed_bytes, "fixed size mismatch");
        require(vmm.mapped_size() == reserved_bytes, "initial mapped size should fill reservation");
        const void* const base_ptr = vmm.data();
        require(base_ptr != nullptr, "VMM VA base pointer must be non-null");

        // Write sentinel data in [0, fixed_bytes).
        std::vector<std::uint32_t> pattern(fixed_bytes / sizeof(std::uint32_t), 0xA5A55A5Au);
        CUDA_CHECK(cudaMemcpy(vmm.data(), pattern.data(), fixed_bytes, cudaMemcpyHostToDevice));

        // Shrink below fixed_bytes should clamp to fixed_bytes without moving base VA.
        const std::size_t shrunk = vmm.shrink(fixed_bytes / 2);
        require(shrunk == vmm.fixed_size(), "shrink must not unmap fixed prefix");
        require(vmm.mapped_size() == vmm.fixed_size(), "mapped size must reflect clamp");
        require(vmm.data() == base_ptr, "shrink must preserve base VA pointer");

        // Verify fixed prefix contents survived intact.
        std::vector<std::uint32_t> readback(pattern.size(), 0);
        CUDA_CHECK(cudaMemcpy(readback.data(), vmm.data(), fixed_bytes, cudaMemcpyDeviceToHost));
        require(readback == pattern, "fixed prefix contents altered across VMM shrink");

        // Grow back up to 2 segments, then full reservation.
        const std::size_t grown2 = vmm.grow(granularity * 2);
        require(grown2 >= granularity * 2 && vmm.data() == base_ptr, "grow step 1 mismatch");
        const std::size_t grown_all = vmm.grow(reserved_bytes * 2);
        require(grown_all == reserved_bytes && vmm.data() == base_ptr,
                "grow past reservation must clamp to reserved_size");

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_vmm_elastic_test failed: " << e.what() << "\n";
        return 1;
    }
}
