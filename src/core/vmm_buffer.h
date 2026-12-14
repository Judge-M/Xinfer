#pragma once

#include "core/device.h"
#include "core/memory.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer {

// CUDA Virtual Memory Management (VMM) device allocation with a fixed non-evictable prefix
// and dynamically shrinkable/growable trailing physical segments at a stable virtual address.
class VmmBuffer {
public:
    VmmBuffer() noexcept;
    VmmBuffer(Device device, std::size_t virtual_bytes, std::size_t fixed_bytes,
              std::size_t segment_bytes);
    ~VmmBuffer();

    VmmBuffer(const VmmBuffer&)            = delete;
    VmmBuffer& operator=(const VmmBuffer&) = delete;
    VmmBuffer(VmmBuffer&& other) noexcept;
    VmmBuffer& operator=(VmmBuffer&& other) noexcept;

    [[nodiscard]] static bool is_supported(Device device) noexcept;
    [[nodiscard]] static std::size_t granularity(Device device) noexcept;

    [[nodiscard]] void* data() noexcept { return data_; }
    [[nodiscard]] const void* data() const noexcept { return data_; }
    [[nodiscard]] Device device() const noexcept { return device_; }
    [[nodiscard]] std::size_t virtual_size() const noexcept { return virtual_bytes_; }
    [[nodiscard]] std::size_t fixed_size() const noexcept { return fixed_bytes_; }
    [[nodiscard]] std::size_t segment_size() const noexcept { return segment_bytes_; }
    [[nodiscard]] std::size_t mapped_size() const noexcept { return mapped_bytes_; }

    // Span covers the reserved virtual address range for layout binding; physical backing tracks mapped_size().
    [[nodiscard]] MemorySpan span() noexcept { return {data_, virtual_bytes_, device_}; }
    [[nodiscard]] ConstMemorySpan span() const noexcept { return {data_, virtual_bytes_, device_}; }

    // Unmaps and releases trailing physical segments past max(fixed_size(), keep_bytes).
    std::size_t shrink(std::size_t keep_bytes);
    // Maps physical segments up to min(virtual_size(), target_bytes).
    std::size_t grow(std::size_t target_bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    void* data_                = nullptr;
    std::size_t virtual_bytes_ = 0;
    std::size_t fixed_bytes_   = 0;
    std::size_t segment_bytes_ = 0;
    std::size_t mapped_bytes_  = 0;
    Device device_;

    void release() noexcept;
};

} // namespace ninfer
