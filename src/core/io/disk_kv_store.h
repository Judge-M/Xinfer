#pragma once

#include "core/io/direct_storage_14.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::io {

struct DiskKVIdentity {
    std::uint64_t lo       = 0;
    std::uint64_t hi       = 0;
    std::uint32_t tag      = 0;
    std::uint32_t frontier = 0;

    [[nodiscard]] friend constexpr bool operator==(const DiskKVIdentity&,
                                                   const DiskKVIdentity&) noexcept = default;
};

struct DiskKVIdentityHash {
    std::size_t operator()(const DiskKVIdentity& id) const noexcept {
        std::uint64_t h = id.lo;
        h ^= id.hi + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
        h ^= std::uint64_t{id.tag} * 0xff51afd7ed558ccdULL;
        h ^= std::uint64_t{id.frontier} * 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 31U;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33U;
        return static_cast<std::size_t>(h);
    }
};

struct DiskKVRestoreTarget {
    DiskKVIdentity id;
    void* destination = nullptr;
    std::size_t bytes = 0;
};

// Persistent 4 KiB-aligned LRU page/state store backed by DirectStorage 1.4.0:
//   - On spill: optionally compresses pages via DirectStorage 1.4.0's Zstd codec
//     (DStorageCreateCompressionCodec) before writing to NVMe.
//   - On restore to GPU VRAM: streams compressed slots through DirectStorage 1.4.0's
//     IDStorageQueue4 (CreateQueue1) with GPU Zstd decompression directly into the
//     D3D12-CUDA VRAM staging buffer, then D2D-copies to target device memory.
class DiskKVStore {
public:
    struct Options {
        std::string path;
        std::size_t slot_size      = 0;
        std::size_t capacity_bytes = 0;
        std::uint32_t max_slots    = 0;
        bool verify_crc            = true;
        bool enable_zstd           = true;
        bool enable_direct_storage = true;
        bool defer_index_updates   = false;
    };

    struct Stats {
        std::uint64_t spills               = 0;
        std::uint64_t spill_bytes          = 0;
        std::uint64_t compressed_bytes     = 0;
        std::uint64_t restores             = 0;
        std::uint64_t restore_bytes        = 0;
        std::uint64_t direct_storage_reads = 0;
        std::uint64_t gpu_zstd_restores    = 0;
        std::uint64_t evictions            = 0;
    };

    explicit DiskKVStore(Options options);
    ~DiskKVStore();

    DiskKVStore(const DiskKVStore&)            = delete;
    DiskKVStore& operator=(const DiskKVStore&) = delete;

    [[nodiscard]] std::size_t slot_size() const noexcept { return options_.slot_size; }
    [[nodiscard]] std::uint32_t slot_count() const noexcept { return max_slots_; }
    [[nodiscard]] std::uint32_t live_slots() const;
    [[nodiscard]] const std::string& path() const noexcept { return options_.path; }
    [[nodiscard]] Stats stats() const;

    [[nodiscard]] bool contains(const DiskKVIdentity& id) const;

    bool upsert_page(const DiskKVIdentity& id, std::span<const std::byte> bytes,
                     std::vector<DiskKVIdentity>* evicted = nullptr);

    // Restores one page into host memory (via DirectStorage 1.4.0 or mapped read).
    bool read_page(const DiskKVIdentity& id, std::span<std::byte> destination);

    // Two-phase asynchronous GPU restore matching MFlashKV's submit/finish batch model.
    struct PendingDeviceRestoreState;
    struct PendingDeviceRestore {
        std::shared_ptr<PendingDeviceRestoreState> state;
        [[nodiscard]] explicit operator bool() const noexcept { return state != nullptr; }
    };

    [[nodiscard]] std::optional<PendingDeviceRestore>
    submit_restore_batch_to_device(std::span<const DiskKVRestoreTarget> targets);

    bool finish_restore_batch_to_device(PendingDeviceRestore& pending, cudaStream_t stream);

    // Restores a batch of pages directly into CUDA device pointers via DirectStorage 1.4.0
    // (with GPU Zstd decompression for compressed slots). Returns true if every target
    // was found and restored onto `stream`.
    bool restore_batch_to_device(std::span<const DiskKVRestoreTarget> targets, cudaStream_t stream);

    // Restores a batch of pages into host pointers via DirectStorage 1.4.0.
    bool restore_batch_to_host(std::span<const DiskKVRestoreTarget> targets);

    void flush_index();

    static constexpr std::size_t kSlotHeaderSize = 64;
    [[nodiscard]] static std::uint32_t crc32(std::span<const std::byte> data) noexcept;

private:
    struct Header {
        std::uint32_t magic              = 0;
        std::uint32_t flags              = 0; // bit 0: Zstd compressed
        std::uint64_t last_used          = 0;
        std::uint64_t lo                 = 0;
        std::uint64_t hi                 = 0;
        std::uint32_t tag                = 0;
        std::uint32_t frontier           = 0;
        std::uint32_t crc                = 0;
        std::uint32_t stored_bytes       = 0;
        std::uint32_t uncompressed_bytes = 0;
        std::uint32_t reserved[3]        = {};

        static constexpr std::uint32_t kMagic    = 0x4E445334; // "NDS4"
        static constexpr std::uint32_t kFlagZstd = 1U << 0U;
    };

    static_assert(sizeof(Header) == kSlotHeaderSize);

    struct IndexRow {
        std::uint64_t lo       = 0;
        std::uint64_t hi       = 0;
        std::uint32_t tag      = 0;
        std::uint32_t frontier = 0;
        std::uint32_t slot     = 0;
        std::uint32_t pad      = 0;
    };

    struct IndexHeader {
        std::uint32_t magic                = 0;
        std::uint32_t version              = 0;
        std::uint64_t slot_size            = 0;
        std::uint32_t max_slots            = 0;
        std::uint32_t count                = 0;
        static constexpr std::uint32_t kMagic   = 0x4E494434; // "NID4"
        static constexpr std::uint32_t kVersion = 1;
    };

    struct SlotInfo {
        std::uint32_t slot               = 0;
        std::uint64_t offset             = 0;
        std::uint32_t stored_bytes       = 0;
        std::uint32_t uncompressed_bytes = 0;
        std::uint32_t crc                = 0;
        bool zstd                        = false;
    };

    [[nodiscard]] std::size_t slot_pitch() const noexcept;
    [[nodiscard]] std::size_t payload_offset(std::uint32_t slot) const noexcept;
    [[nodiscard]] Header& header(std::uint32_t slot) const noexcept;
    [[nodiscard]] static bool matches(const Header& header, const DiskKVIdentity& id) noexcept;

    void map_file(bool create);
    void unmap_file() noexcept;
    bool write_payload(std::uint32_t slot, std::span<const std::byte> bytes) noexcept;
    bool read_payload(std::uint32_t slot, std::span<std::byte> destination) noexcept;
    bool load_index();
    void rebuild_from_scan();
    std::optional<SlotInfo> claim_read(const DiskKVIdentity& id);
    void release_read(std::uint32_t slot, bool intact);
    std::optional<std::uint32_t> allocate_slot(std::vector<DiskKVIdentity>* evicted);

    Options options_;
    std::uint32_t max_slots_   = 0;
    std::size_t file_bytes_    = 0;
    std::intptr_t file_handle_ = -1;
    std::intptr_t map_handle_  = -1;
    std::byte* base_           = nullptr;

    mutable std::mutex mutex_;
    mutable std::mutex io_mutex_;
    std::uint64_t next_stamp_ = 1;
    bool index_dirty_         = false;
    std::unordered_map<DiskKVIdentity, std::uint32_t, DiskKVIdentityHash> live_;
    std::vector<DiskKVIdentity> slot_ids_;
    std::vector<std::uint32_t> readers_;
    std::vector<std::uint64_t> lru_stamps_;
    std::set<std::pair<std::uint64_t, std::uint32_t>> lru_;
    std::vector<std::uint32_t> free_slots_;
    Stats stats_;
};

} // namespace ninfer::io
