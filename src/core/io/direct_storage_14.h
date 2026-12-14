#pragma once

#if defined(_WIN32)

#    include <cuda_runtime.h>

#    include <cstddef>
#    include <cstdint>
#    include <filesystem>
#    include <functional>
#    include <memory>
#    include <span>
#    include <string>
#    include <vector>

namespace ninfer::io {

enum class DirectStorageCompression : std::uint8_t {
    None = 0,
    Zstd = 2,
};

struct DirectStorageSegment {
    std::uint32_t file_index  = 0;
    std::uint64_t file_offset = 0;
    std::uint32_t source_bytes = 0;       // Compressed bytes on disk (or raw if None)
    std::uint32_t uncompressed_bytes = 0; // Uncompressed bytes into staging buffer
    DirectStorageCompression compression = DirectStorageCompression::None;
};

enum class DirectStorageStatus : std::uint8_t {
    Ok = 0,
    Unavailable,
    OpenFailed,
    ReadFailed,
    ConsumerRejected,
};

// Called per staging batch once DirectStorage 1.4.0 has written/decompressed all segments
// into the persistent CUDA-mapped VRAM staging buffer (`d_staging`), with D3D12->CUDA
// fence wait already enqueued on `stream`.
using DirectStorageDeviceBatchConsumer =
    std::function<bool(const std::byte* d_staging, std::size_t first_segment,
                       std::span<const std::size_t> segment_offsets)>;

struct DirectStorageHostRead {
    std::uint32_t file_index = 0;
    std::uint64_t file_offset = 0;
    std::uint32_t source_bytes = 0;
    std::uint32_t uncompressed_bytes = 0;
    DirectStorageCompression compression = DirectStorageCompression::None;
    void* destination = nullptr;
};

// MFlashKV-inspired two-phase GPU staging wave handle for overlapped NVMe/GPU Zstd submit+finish.
struct DirectStorageDeviceWave {
    std::size_t window_index    = 0;
    std::size_t window_offset   = 0;
    std::size_t first_segment   = 0;
    std::uint64_t fence_value   = 0;
    std::vector<std::size_t> segment_offsets;
    bool active                 = false;
};

struct DirectStorage14Capabilities {
    bool initialized = false;
    bool zstd_gpu_supported = false;
    bool zstd_gpu_fallback_shader = false;
    bool zstd_cpu_fallback = false;
    std::uint32_t sdk_version = 0;
    std::size_t staging_capacity_bytes = 0;
};

// Process-wide DirectStorage 1.4.0 engine providing:
//   1. DSTORAGE_CONFIGURATION2 (CreatorID, BypassIO, GPU Zstd decompression enabled)
//   2. IDStorageFactory1::CreateQueue1 (IDStorageQueue4) for both:
//      - GPU-direct destination (persistent D3D12-CUDA interop VRAM staging buffer)
//      - Host-memory destination (for CPU buffers and DirectReadQueue)
//   3. IDStorageCompressionCodec (Zstandard) for host-side compression / decompression
class DirectStorage14Engine {
public:
    static constexpr std::size_t kStagingCapacityBytes = 64ULL * 1024 * 1024;
    static constexpr std::uint32_t kMaxRequestBytes = 32U * 1024U * 1024U;

    [[nodiscard]] static DirectStorage14Engine& instance();

    DirectStorage14Engine(const DirectStorage14Engine&)            = delete;
    DirectStorage14Engine& operator=(const DirectStorage14Engine&) = delete;
    DirectStorage14Engine(DirectStorage14Engine&&)                 = delete;
    DirectStorage14Engine& operator=(DirectStorage14Engine&&)      = delete;

    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] DirectStorage14Capabilities capabilities() const noexcept;

    // Pre-allocates the persistent D3D12-CUDA VRAM staging buffer before KV capacity planning.
    bool prepare_device_staging();

    // Releases the D3D12-CUDA VRAM staging allocation and cached model file handles once weight
    // streaming finishes so KV cache and CUDA Graphs can reclaim that VRAM.
    void release_device_resources() noexcept;

    // Closes any cached DirectStorage file handle for `path` (e.g., before updating a DiskKV file).
    void close_file(const std::filesystem::path& path);

    // Compresses `src` into a single-frame Zstd payload compatible with DirectStorage 1.4 GPU
    // decompression. Returns false if compression fails or expands data.
    [[nodiscard]] bool compress_zstd(std::span<const std::byte> src,
                                     std::vector<std::byte>& out_compressed);
    [[nodiscard]] bool decompress_zstd_cpu(std::span<const std::byte> src,
                                           std::span<std::byte> dst);

    // Two-phase asynchronous device queue API (double-buffered 32 MiB VRAM staging windows):
    //   1. submit_device_batch enqueues NVMe + GPU Zstd work and returns immediately.
    //   2. finish_device_batch binds the external semaphore wait and runs consumer scatter onto stream.
    [[nodiscard]] DirectStorageStatus
    submit_device_batch(std::span<const std::filesystem::path> files,
                        std::span<const DirectStorageSegment> segments, std::size_t first_segment,
                        DirectStorageDeviceWave& out_wave, std::size_t& out_next_segment);

    [[nodiscard]] DirectStorageStatus
    finish_device_batch(DirectStorageDeviceWave& wave, cudaStream_t stream,
                        const DirectStorageDeviceBatchConsumer& consumer);

    void abort_device_batch(DirectStorageDeviceWave& wave) noexcept;

    // Streams `segments` directly from NVMe into the persistent VRAM staging buffer (with
    // GPU Zstd decompression for any Zstd segment) and invokes `consumer` per batch.
    [[nodiscard]] DirectStorageStatus
    stream_to_device(std::span<const std::filesystem::path> files,
                     std::span<const DirectStorageSegment> segments, cudaStream_t stream,
                     const DirectStorageDeviceBatchConsumer& consumer);

    // Streams compressed or uncompressed segments directly from NVMe to host memory.
    [[nodiscard]] DirectStorageStatus
    read_to_host(std::span<const std::filesystem::path> files,
                 std::span<const DirectStorageHostRead> reads);

    // Decompresses a Zstd payload from host memory directly into the VRAM staging buffer
    // using the DirectStorage 1.4.0 memory->GPU queue.
    [[nodiscard]] DirectStorageStatus
    decompress_memory_to_device(std::span<const std::byte> compressed, std::uint32_t uncompressed_bytes,
                                cudaStream_t stream,
                                const std::function<bool(const std::byte* d_staging)>& consumer);

private:
    DirectStorage14Engine();
    ~DirectStorage14Engine();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::io

#endif // _WIN32
