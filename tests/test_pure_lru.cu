#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/pure_lru.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver ||
           err == cudaErrorNotSupported;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

__global__ void probe_view_kernel(mflashkv::cuda::LruView view, const int* keys, int n, int* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = view[keys[i]];
}

} // namespace

int main() {
    int count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&count);
    if (cuda_unavailable(probe) || count <= 0) {
        std::cout << "skipping PureLRU test: no CUDA device\n";
        return 77;
    }
    CUDA_CHECK(probe);

    try {
        ninfer::DeviceContext device(0);
        const cudaStream_t stream = device.stream();

        // 1. Seed & lookup hit/miss/eviction ordering.
        constexpr int kNumKeys  = 256;
        constexpr int kNumSlots = 8;
        ninfer::PureLruPool pool(kNumKeys, kNumSlots);

        const std::vector<int> initial_keys{10, 20, 30, 40}; // oldest=10 -> newest=40
        CUDA_CHECK(pool.seed(initial_keys.data(), static_cast<int>(initial_keys.size())));

        ninfer::DeviceBuffer d_keys(device.device(), 32 * sizeof(int));
        ninfer::DeviceBuffer d_slots(device.device(), 32 * sizeof(int));
        ninfer::DeviceBuffer d_misses(device.device(), 32 * sizeof(bool));
        ninfer::DeviceBuffer d_evicted(device.device(), 32 * sizeof(int));
        ninfer::DeviceBuffer d_count(device.device(), sizeof(int));
        ninfer::DeviceBuffer d_view_out(device.device(), 32 * sizeof(int));

        auto run_access = [&](const std::vector<int>& batch, std::vector<int>& slots_out,
                              std::vector<uint8_t>& misses_out, std::vector<int>& evicted_out) {
            const int n = static_cast<int>(batch.size());
            CUDA_CHECK(cudaMemcpyAsync(d_keys.data(), batch.data(), n * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_count.data(), &n, sizeof(int), cudaMemcpyHostToDevice,
                                       stream));
            CUDA_CHECK(pool.access(static_cast<const int*>(d_keys.data()),
                                   static_cast<const int*>(d_count.data()), 32,
                                   static_cast<int*>(d_slots.data()),
                                   static_cast<bool*>(d_misses.data()),
                                   static_cast<int*>(d_evicted.data()), stream));
            slots_out.resize(n);
            misses_out.resize(n);
            evicted_out.resize(n);
            CUDA_CHECK(cudaMemcpyAsync(slots_out.data(), d_slots.data(), n * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(misses_out.data(), d_misses.data(), n * sizeof(bool),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(evicted_out.data(), d_evicted.data(), n * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };

        std::vector<int> slots, evicted;
        std::vector<uint8_t> misses;

        // Access key 10 (hit in slot 0, moves to MRU) and 50, 60, 70, 80, 90 (fill + evict 20).
        run_access({10, 50, 60, 70, 80, 90}, slots, misses, evicted);
        require(slots[0] == 0 && misses[0] == 0 && evicted[0] == -1,
                "PureLRU key 10 hit changed slot unexpectedly");
        for (int i = 1; i <= 5; ++i) {
            require(misses[i] == 1, "PureLRU new keys did not register as misses");
        }
        // 4 initial keys + 4 free slots -> 5th miss (90) must evict oldest surviving key = 20.
        require(evicted[1] == -1 && evicted[2] == -1 && evicted[3] == -1 && evicted[4] == -1 &&
                    evicted[5] == 20,
                "PureLRU failed to evict oldest key (20) after key 10 became MRU");

        // Verify device LruView matches final directory without changing recency.
        const std::vector<int> probe_keys{10, 20, 30, 90};
        CUDA_CHECK(cudaMemcpyAsync(d_keys.data(), probe_keys.data(),
                                   probe_keys.size() * sizeof(int), cudaMemcpyHostToDevice,
                                   stream));
        probe_view_kernel<<<1, 32, 0, stream>>>(
            pool.view(), static_cast<const int*>(d_keys.data()),
            static_cast<int>(probe_keys.size()), static_cast<int*>(d_view_out.data()));
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> viewed(probe_keys.size());
        CUDA_CHECK(cudaMemcpyAsync(viewed.data(), d_view_out.data(), viewed.size() * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(viewed[0] == 0 && viewed[1] == -1 && viewed[2] >= 0 && viewed[3] == slots[5],
                "PureLRU device LruView returned wrong slot mapping");

        // 2. Variable-count CUDA Graph replay using PureLRU cooperative launch.
        constexpr int kGraphKeys  = 2048;
        constexpr int kGraphSlots = 512;
        ninfer::PureLruPool graph_pool(kGraphKeys, kGraphSlots);
        ninfer::DeviceBuffer g_keys(device.device(), kGraphSlots * sizeof(int));
        ninfer::DeviceBuffer g_slots(device.device(), kGraphSlots * sizeof(int));
        ninfer::DeviceBuffer g_misses(device.device(), kGraphSlots * sizeof(bool));
        ninfer::DeviceBuffer g_evicted(device.device(), kGraphSlots * sizeof(int));
        ninfer::DeviceBuffer g_count(device.device(), sizeof(int));

        ninfer::DecodeGraphDefinition def;
        def.capture(stream, [&] {
            CUDA_CHECK(graph_pool.access(static_cast<const int*>(g_keys.data()),
                                         static_cast<const int*>(g_count.data()), kGraphSlots,
                                         static_cast<int*>(g_slots.data()),
                                         static_cast<bool*>(g_misses.data()),
                                         static_cast<int*>(g_evicted.data()), stream));
        });
        ninfer::DecodeGraphExecutable exec;
        exec.instantiate(def);

        for (int n : {0, 12, 300, 512, 24}) {
            std::vector<int> batch(n);
            std::iota(batch.begin(), batch.end(), 100);
            if (n > 0) {
                CUDA_CHECK(cudaMemcpyAsync(g_keys.data(), batch.data(), n * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(g_count.data(), &n, sizeof(int), cudaMemcpyHostToDevice,
                                       stream));
            exec.launch(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (n > 0) {
                std::vector<int> out_slots(n);
                CUDA_CHECK(cudaMemcpy(out_slots.data(), g_slots.data(), n * sizeof(int),
                                      cudaMemcpyDeviceToHost));
                std::set<int> uniq(out_slots.begin(), out_slots.end());
                require(static_cast<int>(uniq.size()) == n &&
                            *uniq.begin() >= 0 && *uniq.rbegin() < kGraphSlots,
                        "PureLRU CUDA Graph replay returned duplicate or out-of-range slots");
            }
        }

        std::cout << "[PASS] MFlashKV PureLRU Windows CUDA + variable CUDA Graph replay checks\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "PureLRU test failed: " << e.what() << '\n';
        return 1;
    }
}
