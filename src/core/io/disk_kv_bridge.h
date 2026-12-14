#pragma once

#include "core/io/disk_kv_store.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::io {

enum class DiskKVKind : std::uint8_t { MainKV, BackendKV, StateImage };

enum class SpillStatus : std::uint8_t { Pending, Present, Missing, Written, Failed };

struct SpillCompletion {
    std::atomic<SpillStatus> status{SpillStatus::Pending};
};

using SpillTicket = std::shared_ptr<SpillCompletion>;

struct DiskKVBridgeStats {
    std::uint64_t spills               = 0;
    std::uint64_t spill_bytes          = 0;
    std::uint64_t compressed_bytes     = 0;
    std::uint64_t spill_dups           = 0;
    std::uint64_t queue_drops          = 0;
    std::uint64_t restores             = 0;
    std::uint64_t restore_bytes        = 0;
    std::uint64_t restore_misses       = 0;
    std::uint64_t direct_storage_reads = 0;
    std::uint64_t gpu_zstd_restores    = 0;
    std::uint64_t evicted_pages        = 0;
};

// Multi-family asynchronous disk KV & StateImage bridge backed by DiskKVStore and
// DirectStorage 1.4.0 (with Zstd GPU decompression for device restores).
class DiskKVBridge {
public:
    struct Options {
        std::string base_path;
        std::size_t main_page_stride    = 0;
        std::size_t backend_page_stride = 0;
        std::size_t state_page_stride   = 0;
        std::size_t capacity_bytes      = 0;
        bool verify_crc                 = true;
        bool direct_storage             = true;
        bool enable_zstd                = true;
    };

    explicit DiskKVBridge(Options options);
    ~DiskKVBridge();

    DiskKVBridge(const DiskKVBridge&)            = delete;
    DiskKVBridge& operator=(const DiskKVBridge&) = delete;

    [[nodiscard]] std::uint32_t slot_count(DiskKVKind kind) const;
    [[nodiscard]] bool contains(const DiskKVIdentity& id, DiskKVKind kind) const;
    [[nodiscard]] DiskKVBridgeStats stats() const;

    bool spill_page_wait(const DiskKVIdentity& id, DiskKVKind kind,
                         std::span<const std::byte> bytes,
                         std::chrono::milliseconds timeout = std::chrono::milliseconds(50));
    bool spill_page_sync(const DiskKVIdentity& id, DiskKVKind kind,
                         std::span<const std::byte> bytes);
    [[nodiscard]] SpillTicket try_submit(const DiskKVIdentity& id, DiskKVKind kind,
                                         std::span<const std::byte> bytes);

    bool restore_page_to_host(const DiskKVIdentity& id, DiskKVKind kind,
                              std::span<std::byte> destination);

    // Two-phase overlapped GPU restore API (submit NVMe+Zstd wave, then finish D2D scatter).
    struct PendingDeviceBatch {
        DiskKVKind kind          = DiskKVKind::MainKV;
        std::size_t target_count = 0;
        DiskKVStore::PendingDeviceRestore inner;
        [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(inner); }
    };

    [[nodiscard]] std::optional<PendingDeviceBatch>
    submit_restore_batch_to_device(DiskKVKind kind, std::span<const DiskKVRestoreTarget> targets);

    bool finish_restore_batch_to_device(PendingDeviceBatch& batch, cudaStream_t stream);

    // Restores a batch of pages/states directly into GPU VRAM destinations via
    // DirectStorage 1.4.0 (decompressing Zstd on the GPU when compressed).
    bool restore_batch_to_device(DiskKVKind kind, std::span<const DiskKVRestoreTarget> targets,
                                 cudaStream_t stream);

    // Restores a batch of pages/states into host memory via DirectStorage 1.4.0.
    bool restore_batch_to_host(DiskKVKind kind, std::span<const DiskKVRestoreTarget> targets);

    void flush_indexes();
    void wait_idle();

private:
    static constexpr std::size_t kWorkerCount   = 2;
    static constexpr std::size_t kQueueCapacity = 256;
    static constexpr std::size_t kFlushInterval = 32;

    struct Family {
        std::size_t stride = 0;
        std::unique_ptr<DiskKVStore> store;
    };

    struct Job {
        DiskKVIdentity id;
        DiskKVKind kind = DiskKVKind::MainKV;
        std::vector<std::byte> bytes;
        std::span<const std::byte> borrowed;
        SpillTicket completion;
    };

    [[nodiscard]] Family& family(DiskKVKind kind) noexcept {
        return families_[static_cast<std::size_t>(kind)];
    }

    [[nodiscard]] const Family& family(DiskKVKind kind) const noexcept {
        return families_[static_cast<std::size_t>(kind)];
    }

    void worker_loop();
    void apply(Job& job);

    Options options_;
    std::array<Family, 3> families_;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<Job> queue_;
    std::size_t in_flight_ = 0;
    bool quit_             = false;
    std::atomic<std::size_t> flush_pending_{0};
    std::vector<std::thread> workers_;

    mutable std::mutex stats_mutex_;
    DiskKVBridgeStats stats_;
};

} // namespace ninfer::io
