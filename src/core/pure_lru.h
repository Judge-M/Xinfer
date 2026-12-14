#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

// Adapted from MiniMax-AI/MFlashKV CUDA PureLRU (MIT License).
namespace mflashkv::cuda {

// One metadata pool on the current GPU. The application owns the slot payloads.
struct PureLRU;

// A borrowed, read-only view for device code. Queries do not change recency.
struct LruView {
    const int2* directory = nullptr;
#ifdef __CUDACC__
    __device__ int operator[](int key) const { return directory[key].y; } // -1 if absent
#endif
};

[[nodiscard]] cudaError_t create_lru(PureLRU** out, int num_keys, int num_slots);
[[nodiscard]] cudaError_t destroy_lru(PureLRU* lru);
[[nodiscard]] LruView lru_view(const PureLRU* lru);

[[nodiscard]] cudaError_t seed_lru(PureLRU* lru, const int* keys, int count,
                                   const int* order = nullptr);

[[nodiscard]] cudaError_t access_lru(PureLRU* lru, const int* keys, const int* count, int capacity,
                                     int* slots, bool* misses, int* evicted_keys,
                                     cudaStream_t stream);

} // namespace mflashkv::cuda

namespace ninfer {

// RAII wrapper for MFlashKV's PureLRU cooperative GPU cache directory.
class PureLruPool {
public:
    PureLruPool() = default;

    PureLruPool(int num_keys, int num_slots) : num_keys_(num_keys), num_slots_(num_slots) {
        const cudaError_t rc = mflashkv::cuda::create_lru(&lru_, num_keys, num_slots);
        if (rc != cudaSuccess) {
            throw std::runtime_error(std::string("create_lru failed: ") + cudaGetErrorString(rc));
        }
    }

    ~PureLruPool() { reset(); }

    PureLruPool(const PureLruPool&)            = delete;
    PureLruPool& operator=(const PureLruPool&) = delete;

    PureLruPool(PureLruPool&& other) noexcept
        : lru_(other.lru_), num_keys_(other.num_keys_), num_slots_(other.num_slots_) {
        other.lru_       = nullptr;
        other.num_keys_  = 0;
        other.num_slots_ = 0;
    }

    PureLruPool& operator=(PureLruPool&& other) noexcept {
        if (this != &other) {
            reset();
            lru_             = other.lru_;
            num_keys_        = other.num_keys_;
            num_slots_       = other.num_slots_;
            other.lru_       = nullptr;
            other.num_keys_  = 0;
            other.num_slots_ = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (lru_) {
            (void)mflashkv::cuda::destroy_lru(lru_);
            lru_       = nullptr;
            num_keys_  = 0;
            num_slots_ = 0;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return lru_ != nullptr; }
    [[nodiscard]] int num_keys() const noexcept { return num_keys_; }
    [[nodiscard]] int num_slots() const noexcept { return num_slots_; }
    [[nodiscard]] mflashkv::cuda::PureLRU* handle() const noexcept { return lru_; }

    [[nodiscard]] mflashkv::cuda::LruView view() const noexcept {
        return lru_ ? mflashkv::cuda::lru_view(lru_) : mflashkv::cuda::LruView{};
    }

    [[nodiscard]] cudaError_t seed(const int* keys, int count, const int* order = nullptr) {
        return mflashkv::cuda::seed_lru(lru_, keys, count, order);
    }

    [[nodiscard]] cudaError_t access(const int* d_keys, const int* d_count, int capacity,
                                     int* d_slots, bool* d_misses, int* d_evicted_keys,
                                     cudaStream_t stream) {
        return mflashkv::cuda::access_lru(lru_, d_keys, d_count, capacity, d_slots, d_misses,
                                          d_evicted_keys, stream);
    }

private:
    mflashkv::cuda::PureLRU* lru_ = nullptr;
    int num_keys_                 = 0;
    int num_slots_                = 0;
};

} // namespace ninfer
