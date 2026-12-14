#include "core/io/disk_kv_bridge.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ninfer::io {
namespace {

const char* family_name(DiskKVKind kind) noexcept {
    switch (kind) {
    case DiskKVKind::MainKV:
        return "main";
    case DiskKVKind::BackendKV:
        return "backend";
    case DiskKVKind::StateImage:
        return "state";
    }
    return "unknown";
}

} // namespace

DiskKVBridge::DiskKVBridge(Options options) : options_(std::move(options)) {
    if (options_.base_path.empty() || options_.capacity_bytes == 0 ||
        options_.main_page_stride == 0) {
        throw std::invalid_argument("disk KV tier needs a path, budget, and main page stride");
    }
    std::error_code error;
    std::filesystem::create_directories(options_.base_path, error);
    if (error) {
        throw std::runtime_error(options_.base_path +
                                 ": cannot create disk KV directory: " + error.message());
    }
    const bool backend              = options_.backend_page_stride != 0;
    const std::size_t main_share    = backend ? 65 : 85;
    const std::size_t backend_share = backend ? 25 : 0;
    const std::size_t state_share   = 100 - main_share - backend_share;

    const auto open_family = [&](DiskKVKind kind, std::size_t stride, std::size_t share) {
        Family& target           = family(kind);
        target.stride            = stride;
        const std::size_t budget = (options_.capacity_bytes / 100) * share;
        if (stride == 0 || budget < stride) return;
        DiskKVStore::Options store;
        store.path                  = (std::filesystem::path(options_.base_path) /
                                      ("diskkv_" + std::string(family_name(kind))))
                                          .string();
        store.slot_size             = stride;
        store.capacity_bytes        = budget;
        store.verify_crc            = options_.verify_crc;
        store.enable_zstd           = options_.enable_zstd;
        store.enable_direct_storage = options_.direct_storage;
        store.defer_index_updates   = true;
        target.store                = std::make_unique<DiskKVStore>(std::move(store));
    };

    open_family(DiskKVKind::MainKV, options_.main_page_stride, main_share);
    open_family(DiskKVKind::BackendKV, options_.backend_page_stride, backend_share);
    open_family(DiskKVKind::StateImage, options_.state_page_stride, state_share);
    if (!family(DiskKVKind::MainKV).store) {
        throw std::invalid_argument("disk KV budget does not hold one main KV page");
    }
    workers_.reserve(kWorkerCount);
    for (std::size_t i = 0; i < kWorkerCount; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

DiskKVBridge::~DiskKVBridge() {
    {
        std::lock_guard lock(queue_mutex_);
        quit_ = true;
    }
    queue_cv_.notify_all();
    for (std::thread& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    flush_indexes();
}

std::uint32_t DiskKVBridge::slot_count(DiskKVKind kind) const {
    const auto& store = family(kind).store;
    return store ? store->slot_count() : 0U;
}

bool DiskKVBridge::contains(const DiskKVIdentity& id, DiskKVKind kind) const {
    const auto& store = family(kind).store;
    return store && store->contains(id);
}

DiskKVBridgeStats DiskKVBridge::stats() const {
    DiskKVBridgeStats out;
    {
        std::lock_guard lock(stats_mutex_);
        out = stats_;
    }
    out.compressed_bytes     = 0;
    out.direct_storage_reads = 0;
    out.gpu_zstd_restores    = 0;
    for (const auto& f : families_) {
        if (!f.store) continue;
        const auto s = f.store->stats();
        out.compressed_bytes += s.compressed_bytes;
        out.direct_storage_reads += s.direct_storage_reads;
        out.gpu_zstd_restores += s.gpu_zstd_restores;
    }
    return out;
}

void DiskKVBridge::flush_indexes() {
    flush_pending_.store(0, std::memory_order_relaxed);
    for (Family& target : families_) {
        if (target.store) target.store->flush_index();
    }
}

void DiskKVBridge::wait_idle() {
    std::unique_lock lock(queue_mutex_);
    queue_cv_.wait(lock, [this] { return queue_.empty() && in_flight_ == 0; });
}

void DiskKVBridge::worker_loop() {
    for (;;) {
        Job job;
        {
            std::unique_lock lock(queue_mutex_);
            queue_cv_.wait(lock, [this] { return quit_ || !queue_.empty(); });
            if (queue_.empty()) return;
            job = std::move(queue_.front());
            queue_.pop_front();
            ++in_flight_;
        }
        queue_cv_.notify_all();
        apply(job);
        bool flush = false;
        {
            std::unique_lock lock(queue_mutex_);
            if (queue_.empty() && flush_pending_.load(std::memory_order_relaxed) != 0 && !quit_) {
                queue_cv_.wait_for(lock, std::chrono::milliseconds(10),
                                   [this] { return quit_ || !queue_.empty(); });
            }
            flush = queue_.empty() && flush_pending_.load(std::memory_order_relaxed) != 0;
        }
        if (flush) {
            try {
                flush_indexes();
            } catch (...) {}
        }
        {
            std::lock_guard lock(queue_mutex_);
            --in_flight_;
        }
        queue_cv_.notify_all();
    }
}

void DiskKVBridge::apply(Job& job) {
    const auto finish = [&job](SpillStatus status) {
        if (job.completion) job.completion->status.store(status, std::memory_order_release);
    };
    try {
        Family& target = family(job.kind);
        const std::span<const std::byte> bytes =
            job.borrowed.empty() ? std::span<const std::byte>(job.bytes) : job.borrowed;
        std::vector<DiskKVIdentity> evicted;
        if (!target.store || bytes.size() != target.stride ||
            !target.store->upsert_page(job.id, bytes, &evicted)) {
            finish(SpillStatus::Failed);
            return;
        }
        if (flush_pending_.fetch_add(1, std::memory_order_relaxed) + 1 >= kFlushInterval) {
            flush_indexes();
        }
        {
            std::lock_guard lock(stats_mutex_);
            ++stats_.spills;
            stats_.spill_bytes += bytes.size();
            stats_.evicted_pages += evicted.size();
        }
        finish(SpillStatus::Written);
    } catch (...) { finish(SpillStatus::Failed); }
}

bool DiskKVBridge::spill_page_wait(const DiskKVIdentity& id, DiskKVKind kind,
                                   std::span<const std::byte> bytes,
                                   std::chrono::milliseconds timeout) {
    const Family& target = family(kind);
    if (!target.store || bytes.size() != target.stride) return false;
    if (target.store->contains(id)) {
        std::lock_guard lock(stats_mutex_);
        ++stats_.spill_dups;
        return true;
    }
    std::unique_lock lock(queue_mutex_);
    if (!queue_cv_.wait_for(lock, timeout,
                            [this] { return quit_ || queue_.size() < kQueueCapacity; }) ||
        quit_) {
        std::lock_guard stats_lock(stats_mutex_);
        ++stats_.queue_drops;
        return false;
    }
    queue_.push_back(Job{.id = id, .kind = kind, .bytes = {bytes.begin(), bytes.end()}});
    lock.unlock();
    queue_cv_.notify_all();
    return true;
}

bool DiskKVBridge::spill_page_sync(const DiskKVIdentity& id, DiskKVKind kind,
                                   std::span<const std::byte> bytes) {
    Family& target = family(kind);
    if (!target.store || bytes.size() != target.stride) return false;
    if (target.store->contains(id)) {
        std::lock_guard lock(stats_mutex_);
        ++stats_.spill_dups;
        return true;
    }
    std::vector<DiskKVIdentity> evicted;
    if (!target.store->upsert_page(id, bytes, &evicted)) return false;
    target.store->flush_index();
    std::lock_guard lock(stats_mutex_);
    ++stats_.spills;
    stats_.spill_bytes += bytes.size();
    stats_.evicted_pages += evicted.size();
    return true;
}

SpillTicket DiskKVBridge::try_submit(const DiskKVIdentity& id, DiskKVKind kind,
                                     std::span<const std::byte> bytes) {
    std::unique_lock lock(queue_mutex_, std::try_to_lock);
    if (!lock || quit_ || queue_.size() + in_flight_ >= kQueueCapacity) return {};
    auto ticket = std::make_shared<SpillCompletion>();
    queue_.push_back(Job{.id = id, .kind = kind, .borrowed = bytes, .completion = ticket});
    lock.unlock();
    queue_cv_.notify_one();
    return ticket;
}

bool DiskKVBridge::restore_page_to_host(const DiskKVIdentity& id, DiskKVKind kind,
                                        std::span<std::byte> destination) {
    const Family& target = family(kind);
    const bool read      = target.store && destination.size() == target.stride &&
                      target.store->read_page(id, destination);
    std::lock_guard lock(stats_mutex_);
    if (read) {
        ++stats_.restores;
        stats_.restore_bytes += destination.size();
    } else {
        ++stats_.restore_misses;
    }
    return read;
}

std::optional<DiskKVBridge::PendingDeviceBatch>
DiskKVBridge::submit_restore_batch_to_device(DiskKVKind kind,
                                             std::span<const DiskKVRestoreTarget> targets) {
    Family& target = family(kind);
    if (!target.store) {
        if (targets.empty()) return PendingDeviceBatch{.kind = kind};
        return std::nullopt;
    }
    auto inner = target.store->submit_restore_batch_to_device(targets);
    if (!inner) {
        std::lock_guard lock(stats_mutex_);
        stats_.restore_misses += targets.size();
        return std::nullopt;
    }
    return PendingDeviceBatch{
        .kind         = kind,
        .target_count = targets.size(),
        .inner        = std::move(*inner),
    };
}

bool DiskKVBridge::finish_restore_batch_to_device(PendingDeviceBatch& batch, cudaStream_t stream) {
    if (batch.target_count == 0) return true;
    Family& target = family(batch.kind);
    if (!target.store) return false;
    const bool ok = target.store->finish_restore_batch_to_device(batch.inner, stream);
    std::lock_guard lock(stats_mutex_);
    if (ok) {
        stats_.restores += batch.target_count;
        stats_.restore_bytes += batch.target_count * target.stride;
    } else {
        stats_.restore_misses += batch.target_count;
    }
    return ok;
}

bool DiskKVBridge::restore_batch_to_device(DiskKVKind kind,
                                           std::span<const DiskKVRestoreTarget> targets,
                                           cudaStream_t stream) {
    const Family& target = family(kind);
    if (!target.store || targets.empty()) return targets.empty();
    const bool ok = target.store->restore_batch_to_device(targets, stream);
    std::lock_guard lock(stats_mutex_);
    if (ok) {
        stats_.restores += targets.size();
        stats_.restore_bytes += targets.size() * target.stride;
    } else {
        stats_.restore_misses += targets.size();
    }
    return ok;
}

bool DiskKVBridge::restore_batch_to_host(DiskKVKind kind,
                                         std::span<const DiskKVRestoreTarget> targets) {
    const Family& target = family(kind);
    if (!target.store || targets.empty()) return targets.empty();
    const bool ok = target.store->restore_batch_to_host(targets);
    std::lock_guard lock(stats_mutex_);
    if (ok) {
        stats_.restores += targets.size();
        stats_.restore_bytes += targets.size() * target.stride;
    } else {
        stats_.restore_misses += targets.size();
    }
    return ok;
}

} // namespace ninfer::io
