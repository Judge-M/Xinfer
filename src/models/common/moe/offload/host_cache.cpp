#include "models/common/moe/offload/host_cache.h"

#include "core/cpu/system.h"
#include "core/io/file.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

namespace ninfer::models::moe::offload {
namespace {

constexpr std::size_t kSectorBytes = 4096;

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) / alignment * alignment;
}

struct PlaneSliceSpec {
    std::uint64_t expert_bytes = 0;
    std::size_t slot_offset    = 0;
};

struct BankPlaneSpecs {
    PlaneSliceSpec codes, high, scales;
};

struct MappedSeg {
    std::uint64_t logical_begin = 0;
    std::uint64_t logical_end   = 0;
    std::uint64_t file_offset   = 0;
    std::size_t file_index      = 0;
};

struct LayerEntry {
    ExpertBankId bank;
    std::uint32_t expert_count = 0;
    std::size_t flat_offset    = 0;
    std::size_t max_experts    = 0;
    bool mapped                = false;
    std::vector<MappedSeg> gu_segments;
    std::vector<MappedSeg> dn_segments;
    WeightBankView gate_up;
    WeightBankView down;
    BankPlaneSpecs gu_planes;
    BankPlaneSpecs dn_planes;
};

struct ReadTask {
    std::size_t file_index    = 0;
    std::uint64_t file_offset = 0;
    std::size_t bytes         = 0;
    std::byte* slot_region    = nullptr;
    std::uint32_t head_pad    = 0;
    bool force_buffered       = false;
};

struct SlotMeta {
    std::size_t layer_index   = SIZE_MAX;
    std::uint32_t expert      = 0;
    std::uint64_t last_gen    = 0;
    std::uint8_t ref          = 0;
    // Per-plane head_pad inside this slot so pointers stay exact without copying.
    std::array<std::uint32_t, 6> plane_head_pad{};
};

void populate_pages_parallel(std::byte* base, std::size_t bytes) {
    if (!base || bytes == 0) return;
    const std::size_t pages = (bytes + kSectorBytes - 1) / kSectorBytes;
    const auto hw           = std::thread::hardware_concurrency();
    const std::size_t threads =
        std::min<std::size_t>(pages, std::max<std::size_t>(1, std::min<unsigned>(16, hw)));
    if (threads <= 1) {
        for (std::size_t p = 0; p < pages; ++p) { base[p * kSectorBytes] = std::byte{0}; }
        return;
    }
    std::vector<std::jthread> workers;
    workers.reserve(threads);
    const std::size_t chunk = (pages + threads - 1) / threads;
    for (std::size_t t = 0; t < threads; ++t) {
        const std::size_t begin = t * chunk;
        const std::size_t end   = std::min(pages, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([base, begin, end]() {
            for (std::size_t p = begin; p < end; ++p) { base[p * kSectorBytes] = std::byte{0}; }
        });
    }
}

#if defined(_WIN32)
bool use_no_buffering() noexcept {
    const char* v = std::getenv("XINFER_HOST_CACHE_NO_BUFFERING");
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

struct DirectFile {
    std::filesystem::path path;
    HANDLE direct_handle = INVALID_HANDLE_VALUE;
    std::unique_ptr<io::ReadOnlyFile> buffered;
    std::uint64_t bytes     = 0;
    std::size_t sector_size = kSectorBytes;
    bool no_buffering       = false;

    explicit DirectFile(const std::filesystem::path& p)
        : path(p),
          buffered(std::make_unique<io::ReadOnlyFile>(p, io::ReadMode::Buffered)),
          no_buffering(use_no_buffering()) {
        bytes = buffered->bytes();
        DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        if (no_buffering) { flags |= FILE_FLAG_NO_BUFFERING; }
        direct_handle =
            ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          flags, nullptr);
        if (direct_handle != INVALID_HANDLE_VALUE) {
            FILE_STORAGE_INFO info{};
            if (::GetFileInformationByHandleEx(direct_handle, FileStorageInfo, &info,
                                               sizeof(info))) {
                const std::size_t s = std::max<std::size_t>(
                    info.LogicalBytesPerSector, info.PhysicalBytesPerSectorForAtomicity);
                if (s >= kSectorBytes && (s & (s - 1)) == 0 && s <= 65536) { sector_size = s; }
            }
        }
    }

    ~DirectFile() {
        if (direct_handle != INVALID_HANDLE_VALUE) { ::CloseHandle(direct_handle); }
    }

    DirectFile(const DirectFile&)            = delete;
    DirectFile& operator=(const DirectFile&) = delete;
};
#else
struct DirectFile {
    std::filesystem::path path;
    std::unique_ptr<io::ReadOnlyFile> buffered;
    std::uint64_t bytes     = 0;
    std::size_t sector_size = kSectorBytes;

    explicit DirectFile(const std::filesystem::path& p)
        : path(p), buffered(std::make_unique<io::ReadOnlyFile>(p, io::ReadMode::Buffered)) {
        bytes = buffered->bytes();
    }
};
#endif

std::optional<std::size_t> env_cache_mib() noexcept {
    const char* value = std::getenv("XINFER_HOST_EXPERT_CACHE_MIB");
    if (!value || !*value) return std::nullopt;
    char* end        = nullptr;
    const auto parsed = std::strtoull(value, &end, 10);
    if (end == value) return std::nullopt;
    return static_cast<std::size_t>(parsed);
}

} // namespace

struct HostExpertCache::Impl {
    std::vector<std::unique_ptr<DirectFile>> files;
    std::vector<LayerEntry> layers;
    std::vector<std::size_t> bank_to_layer;
    std::vector<std::int32_t> expert_to_slot;
    std::vector<std::uint64_t> layer_epochs;

    std::size_t slot_stride_bytes = 0;
    std::size_t max_pad_bytes     = kSectorBytes;
    std::size_t num_slots         = 0;
    std::size_t preloaded         = 0;
    std::size_t clock_hand        = 0;
    std::uint64_t generation      = 0;

    std::byte* buffer      = nullptr;
    std::size_t alloc_bytes = 0;
    std::vector<SlotMeta> slots;

    std::size_t max_layer_experts = 0;
    std::vector<ops::CpuExpertPlanes> gu_overrides;
    std::vector<ops::CpuExpertPlanes> dn_overrides;

    // Reusable per-call scratch vectors to avoid heap allocation in hot decode loop.
    std::vector<std::int32_t> misses;
    std::vector<std::size_t> miss_slots;
    std::vector<ReadTask> read_tasks;

#if defined(_WIN32)
    static constexpr std::size_t kMaxOverlappedBatch = 64;
    std::array<HANDLE, kMaxOverlappedBatch> events{};
#endif

    Stats stats;

    Impl(std::span<const ExpertBankSource> sources, std::span<const LayerPlan> plan_layers,
         const DeviceContext& device) {
        std::unordered_map<std::wstring, std::size_t> file_map;
        const auto intern_file = [&](const std::filesystem::path* p) -> std::size_t {
            if (!p) return SIZE_MAX;
            const auto key = p->wstring();
            auto it        = file_map.find(key);
            if (it != file_map.end()) return it->second;
            const auto idx = files.size();
            files.push_back(std::make_unique<DirectFile>(*p));
            file_map.emplace(key, idx);
            max_pad_bytes = std::max(max_pad_bytes, files.back()->sector_size);
            return idx;
        };

        std::uint64_t total_expert_bytes = 0;
        std::size_t total_experts        = 0;
        std::uint64_t max_gu_codes = 0, max_gu_high = 0, max_gu_scales = 0;
        std::uint64_t max_dn_codes = 0, max_dn_high = 0, max_dn_scales = 0;
        std::uint32_t max_bank_idx = 0;
        for (const auto& l : plan_layers) {
            max_bank_idx = std::max(max_bank_idx, l.spec.bank.index);
        }
        bank_to_layer.assign(plan_layers.empty() ? 0 : std::size_t(max_bank_idx) + 1, SIZE_MAX);

        layers.resize(plan_layers.size());
        bool any_mapped = false;
        for (std::size_t i = 0; i < plan_layers.size(); ++i) {
            const auto& pl    = plan_layers[i];
            auto& dst         = layers[i];
            dst.bank          = pl.spec.bank;
            dst.expert_count  = static_cast<std::uint32_t>(pl.spec.profile.routed.experts);
            dst.flat_offset   = total_experts;
            total_experts += dst.expert_count;
            max_layer_experts = std::max<std::size_t>(max_layer_experts, dst.expert_count);
            bank_to_layer[dst.bank.index] = i;
            if (dst.bank.index >= sources.size() || !dst.expert_count) continue;

            const auto& src = sources[dst.bank.index];
            dst.gate_up     = src.gate_up;
            dst.down        = src.down;
            const auto parent_mapped = [](const WeightParent* p) {
                return p != nullptr && (!p->mapped_segments.empty() || p->mapped_file_path != nullptr);
            };
            const auto build_segments = [&](const WeightParent* p) {
                std::vector<MappedSeg> out;
                if (!p->mapped_segments.empty()) {
                    out.reserve(p->mapped_segments.size());
                    std::uint64_t pos = 0;
                    for (const auto& s : p->mapped_segments) {
                        out.push_back(
                            {pos, pos + s.bytes, s.file_offset, intern_file(s.path)});
                        pos += s.bytes;
                    }
                } else {
                    out.push_back({0, p->geometry.bytes, p->mapped_file_offset,
                                   intern_file(p->mapped_file_path)});
                }
                return out;
            };
            if (parent_mapped(src.gate_up.parent) && parent_mapped(src.down.parent)) {
                dst.mapped      = true;
                dst.gu_segments = build_segments(src.gate_up.parent);
                dst.dn_segments = build_segments(src.down.parent);
                any_mapped      = true;

                const auto& gul = src.gate_up.layout;
                const auto& dnl = src.down.layout;
                max_gu_codes    = std::max(max_gu_codes, gul.codes.expert_bytes);
                max_gu_high     = std::max(max_gu_high, gul.high.expert_bytes);
                max_gu_scales   = std::max(max_gu_scales, gul.scales.expert_bytes);
                max_dn_codes    = std::max(max_dn_codes, dnl.codes.expert_bytes);
                max_dn_high     = std::max(max_dn_high, dnl.high.expert_bytes);
                max_dn_scales   = std::max(max_dn_scales, dnl.scales.expert_bytes);

                const auto per_expert = gul.codes.expert_bytes + gul.high.expert_bytes +
                                        gul.scales.expert_bytes + dnl.codes.expert_bytes +
                                        dnl.high.expert_bytes + dnl.scales.expert_bytes;
                total_expert_bytes += per_expert * dst.expert_count;
            }
        }
        const bool diag = []() {
            const char* v = std::getenv("NINFER_PROFILE_HOST");
            return v && *v == '1';
        }();
        if (!any_mapped || !total_expert_bytes) {
            if (diag) {
                std::fprintf(stderr, "[HOST CACHE INIT] disabled: any_mapped=%d total_expert_bytes=%llu\n",
                             any_mapped ? 1 : 0, static_cast<unsigned long long>(total_expert_bytes));
            }
            return;
        }

        // Lay out per-slot offsets with max_pad_bytes headroom + sector-rounded extent per plane.
        std::size_t cursor   = 0;
        const auto add_plane = [&](std::uint64_t bytes) -> std::size_t {
            if (!bytes) return 0;
            const std::size_t off = cursor;
            cursor += align_up(max_pad_bytes + static_cast<std::size_t>(bytes) + max_pad_bytes,
                               max_pad_bytes);
            return off;
        };
        const std::size_t off_gu_codes  = add_plane(max_gu_codes);
        const std::size_t off_gu_high   = add_plane(max_gu_high);
        const std::size_t off_gu_scales = add_plane(max_gu_scales);
        const std::size_t off_dn_codes  = add_plane(max_dn_codes);
        const std::size_t off_dn_high   = add_plane(max_dn_high);
        const std::size_t off_dn_scales = add_plane(max_dn_scales);
        slot_stride_bytes               = align_up(cursor, max_pad_bytes);
        if (!slot_stride_bytes) return;

        for (auto& l : layers) {
            if (!l.mapped) continue;
            const auto& gul = l.gate_up.layout;
            const auto& dnl = l.down.layout;
            l.gu_planes     = {{gul.codes.expert_bytes, off_gu_codes},
                               {gul.high.expert_bytes, off_gu_high},
                               {gul.scales.expert_bytes, off_gu_scales}};
            l.dn_planes     = {{dnl.codes.expert_bytes, off_dn_codes},
                               {dnl.high.expert_bytes, off_dn_high},
                               {dnl.scales.expert_bytes, off_dn_scales}};
        }

        // Determine safe RAM budget dynamically from current OS free physical RAM & commit slack.
        std::size_t budget_bytes = 0;
        const auto snap          = device_memory_snapshot(device.device());
        const std::size_t avail  = snap.system_available_bytes;
        const std::size_t keep   = std::min<std::size_t>(
            6ULL << 30, std::max<std::size_t>(3ULL << 30, avail / 3));
        const std::size_t keep_commit = 1536ULL << 20;
        if (const auto requested = env_cache_mib()) {
            budget_bytes = *requested * (1024ULL * 1024ULL);
        } else {
            if (avail > keep + (512ULL << 20)) { budget_bytes = avail - keep; }
            if (snap.system_commit_available_bytes > keep_commit) {
                budget_bytes = std::min(budget_bytes, snap.system_commit_available_bytes - keep_commit);
            } else {
                budget_bytes = 0;
            }
        }
        const std::size_t needed_slots =
            static_cast<std::size_t>((total_expert_bytes + slot_stride_bytes - 1) / slot_stride_bytes);
        // Never exceed physical commit slack on Windows.
        const std::size_t max_bytes =
            std::min<std::size_t>(budget_bytes, needed_slots * slot_stride_bytes);
        num_slots = max_bytes / slot_stride_bytes;
        if (diag) {
            std::fprintf(stderr,
                "[HOST CACHE INIT] avail=%.2f GiB total=%.2f GiB commit_avail=%.2f GiB keep=%.2f GiB budget=%.2f GiB slot_stride=%.2f MiB num_slots=%zu\n",
                avail / (1024.0 * 1024.0 * 1024.0), snap.system_total_bytes / (1024.0 * 1024.0 * 1024.0),
                snap.system_commit_available_bytes / (1024.0 * 1024.0 * 1024.0),
                keep / (1024.0 * 1024.0 * 1024.0), budget_bytes / (1024.0 * 1024.0 * 1024.0),
                slot_stride_bytes / (1024.0 * 1024.0), num_slots);
        }
        if (num_slots == 0) return;

        // Allocate with graceful backoff in case OS commit rejects the full request.
        while (num_slots > 0) {
            const std::size_t candidate = num_slots * slot_stride_bytes;
#if defined(_WIN32)
            void* p = ::VirtualAlloc(nullptr, candidate, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
            void* p = std::aligned_alloc(max_pad_bytes, candidate);
#endif
            if (p != nullptr) {
                buffer      = static_cast<std::byte*>(p);
                alloc_bytes = candidate;
                break;
            }
            num_slots = num_slots * 3 / 4;
            if (num_slots < 16) break;
        }
        if (!buffer) {
            num_slots = 0;
            return;
        }

        populate_pages_parallel(buffer, alloc_bytes);

        expert_to_slot.assign(total_experts, -1);
        layer_epochs.assign(layers.size(), 0);
        slots.resize(num_slots);
        gu_overrides.resize(max_layer_experts);
        dn_overrides.resize(max_layer_experts);

#if defined(_WIN32)
        for (std::size_t k = 0; k < kMaxOverlappedBatch; ++k) {
            events[k] = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!events[k]) { throw std::runtime_error("HostExpertCache: CreateEventW failed"); }
        }
#endif
    }

    ~Impl() {
#if defined(_WIN32)
        for (HANDLE h : events) {
            if (h) { ::CloseHandle(h); }
        }
        if (buffer) { ::VirtualFree(buffer, 0, MEM_RELEASE); }
#else
        std::free(buffer);
#endif
    }

    [[nodiscard]] std::byte* slot_base(std::size_t slot) const noexcept {
        return buffer + slot * slot_stride_bytes;
    }

    void execute_reads(std::span<ReadTask> tasks) {
        if (tasks.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t total_read = 0;
        std::sort(tasks.begin(), tasks.end(), [](const ReadTask& a, const ReadTask& b) {
            return a.file_index != b.file_index ? a.file_index < b.file_index
                                                : a.file_offset < b.file_offset;
        });

#if defined(_WIN32)
        struct ActiveOp {
            const ReadTask* task = nullptr;
            HANDLE handle        = INVALID_HANDLE_VALUE;
            OVERLAPPED ov{};
            std::size_t required_bytes = 0;
            bool in_use                = false;
        };
        std::array<ActiveOp, kMaxOverlappedBatch> active{};
        std::array<HANDLE, kMaxOverlappedBatch> wait_events{};
        std::array<std::size_t, kMaxOverlappedBatch> wait_slots{};
        std::size_t next_task = 0;
        std::size_t inflight  = 0;

        auto finish_buffered = [&](const ReadTask& task) {
            files[task.file_index]->buffered->read_exact(
                task.file_offset, {task.slot_region + task.head_pad, task.bytes});
            total_read += task.bytes;
        };

        auto fill_slot = [&](std::size_t slot) {
            while (next_task < tasks.size()) {
                const auto& task = tasks[next_task++];
                auto& f          = *files[task.file_index];
                const std::uint64_t read_off =
                    f.no_buffering ? (task.file_offset & ~(static_cast<std::uint64_t>(f.sector_size) - 1))
                                   : task.file_offset;
                const std::size_t read_head =
                    f.no_buffering ? static_cast<std::size_t>(task.file_offset - read_off) : 0;
                const std::size_t read_len =
                    f.no_buffering ? align_up(read_head + task.bytes, f.sector_size) : task.bytes;
                std::byte* read_dst =
                    f.no_buffering ? task.slot_region : (task.slot_region + task.head_pad);

                if (!task.force_buffered && f.direct_handle != INVALID_HANDLE_VALUE &&
                    read_off < f.bytes && read_len <= std::numeric_limits<DWORD>::max()) {
                    auto& op          = active[slot];
                    op                = ActiveOp{};
                    op.task           = &task;
                    op.handle         = f.direct_handle;
                    op.required_bytes = read_head + task.bytes;
                    op.ov.Offset      = static_cast<DWORD>(read_off & 0xffffffffULL);
                    op.ov.OffsetHigh  = static_cast<DWORD>(read_off >> 32);
                    op.ov.hEvent      = events[slot];
                    ::ResetEvent(events[slot]);
                    DWORD immediate = 0;
                    const BOOL ok = ::ReadFile(op.handle, read_dst, static_cast<DWORD>(read_len),
                                               &immediate, &op.ov);
                    if (ok) {
                        if (immediate < op.required_bytes) {
                            finish_buffered(task);
                        } else {
                            total_read += immediate;
                        }
                        continue;
                    }
                    const DWORD err = ::GetLastError();
                    if (err == ERROR_IO_PENDING) {
                        op.in_use = true;
                        ++inflight;
                        return;
                    }
                }
                finish_buffered(task);
            }
        };

        for (std::size_t slot = 0; slot < kMaxOverlappedBatch && next_task < tasks.size(); ++slot) {
            fill_slot(slot);
        }

        while (inflight > 0) {
            DWORD pending_events = 0;
            for (std::size_t slot = 0; slot < kMaxOverlappedBatch; ++slot) {
                if (active[slot].in_use) {
                    wait_events[pending_events] = events[slot];
                    wait_slots[pending_events]  = slot;
                    ++pending_events;
                }
            }
            const DWORD wait = ::WaitForMultipleObjects(pending_events, wait_events.data(), FALSE, INFINITE);
            if (wait == WAIT_FAILED || wait < WAIT_OBJECT_0 || wait >= WAIT_OBJECT_0 + pending_events) {
                throw std::runtime_error("HostExpertCache: WaitForMultipleObjects failed");
            }
            const std::size_t slot = wait_slots[wait - WAIT_OBJECT_0];
            auto& op               = active[slot];
            DWORD transferred      = 0;
            if (!::GetOverlappedResult(op.handle, &op.ov, &transferred, TRUE) ||
                transferred < op.required_bytes) {
                finish_buffered(*op.task);
            } else {
                total_read += transferred;
            }
            op.in_use = false;
            --inflight;
            fill_slot(slot);
        }
#else
        for (const auto& task : tasks) {
            files[task.file_index]->buffered->read_exact(
                task.file_offset, {task.slot_region + task.head_pad, task.bytes});
            total_read += task.bytes;
        }
#endif

        stats.bytes_read += total_read;
        stats.io_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                .count());
    }

    void queue_expert_reads(std::size_t layer_idx, std::uint32_t expert, std::size_t slot,
                            std::vector<ReadTask>& out_tasks) {
        const auto& layer  = layers[layer_idx];
        auto& meta         = slots[slot];
        std::byte* base    = slot_base(slot);
        meta.plane_head_pad.fill(0);

        const auto queue_bank = [&](const WeightBankView& view, const BankPlaneSpecs& specs,
                                    const std::vector<MappedSeg>& segs, int plane_base_idx) {
            const WeightBankPlane planes[3] = {view.layout.codes, view.layout.high, view.layout.scales};
            const PlaneSliceSpec dsts[3]    = {specs.codes, specs.high, specs.scales};
            for (int p = 0; p < 3; ++p) {
                if (!dsts[p].expert_bytes) continue;
                const std::uint64_t want_begin =
                    planes[p].offset + static_cast<std::uint64_t>(expert) * planes[p].expert_stride;
                const std::uint64_t want_end = want_begin + dsts[p].expert_bytes;
                bool single_seg              = false;
                std::size_t hits             = 0;
                const MappedSeg* first_hit   = nullptr;
                for (const auto& s : segs) {
                    if (s.logical_end > want_begin && s.logical_begin < want_end) {
                        if (++hits == 1) first_hit = &s;
                    }
                }
                single_seg = (hits == 1 && first_hit->logical_begin <= want_begin &&
                              first_hit->logical_end >= want_end);
                if (single_seg) {
                    const std::uint64_t file_off =
                        first_hit->file_offset + (want_begin - first_hit->logical_begin);
                    const std::uint64_t sec      = files[first_hit->file_index]->sector_size;
                    const std::uint32_t head_pad = static_cast<std::uint32_t>(file_off & (sec - 1));
                    meta.plane_head_pad[plane_base_idx + p] = head_pad;
                    out_tasks.push_back(ReadTask{
                        .file_index  = first_hit->file_index,
                        .file_offset = file_off,
                        .bytes       = static_cast<std::size_t>(dsts[p].expert_bytes),
                        .slot_region = base + dsts[p].slot_offset,
                        .head_pad    = head_pad,
                    });
                } else {
                    meta.plane_head_pad[plane_base_idx + p] = 0;
                    std::size_t written                     = 0;
                    for (const auto& s : segs) {
                        if (s.logical_end <= want_begin || s.logical_begin >= want_end) continue;
                        const std::uint64_t from = std::max(s.logical_begin, want_begin);
                        const std::uint64_t to   = std::min(s.logical_end, want_end);
                        const std::size_t len    = static_cast<std::size_t>(to - from);
                        out_tasks.push_back(ReadTask{
                            .file_index     = s.file_index,
                            .file_offset    = s.file_offset + (from - s.logical_begin),
                            .bytes          = len,
                            .slot_region    = base + dsts[p].slot_offset + written,
                            .head_pad       = 0,
                            .force_buffered = true,
                        });
                        written += len;
                    }
                }
            }
        };

        queue_bank(layer.gate_up, layer.gu_planes, layer.gu_segments, 0);
        queue_bank(layer.down, layer.dn_planes, layer.dn_segments, 3);
    }

    void fill_overrides(const LayerEntry& layer, std::uint32_t expert, std::size_t slot,
                        ops::CpuExpertPlanes& out_gu, ops::CpuExpertPlanes& out_dn) const noexcept {
        const auto& meta    = slots[slot];
        const std::byte* b  = slot_base(slot);
        const auto ptr_for  = [&](const PlaneSliceSpec& s, int pad_idx) -> const std::byte* {
            return s.expert_bytes ? (b + s.slot_offset + meta.plane_head_pad[pad_idx]) : nullptr;
        };
        out_gu = ops::CpuExpertPlanes{
            .codes   = ptr_for(layer.gu_planes.codes, 0),
            .high    = ptr_for(layer.gu_planes.high, 1),
            .scales  = ptr_for(layer.gu_planes.scales, 2),
            .divisor = layer.gate_up.layout.has_matrix_scales ? layer.gate_up.matrix_scale(expert) : 0.0F,
        };
        out_dn = ops::CpuExpertPlanes{
            .codes   = ptr_for(layer.dn_planes.codes, 3),
            .high    = ptr_for(layer.dn_planes.high, 4),
            .scales  = ptr_for(layer.dn_planes.scales, 5),
            .divisor = layer.down.layout.has_matrix_scales ? layer.down.matrix_scale(expert) : 0.0F,
        };
    }

    std::size_t alloc_victim_slot() noexcept {
        // Guaranteed at least one slot has last_gen != generation when called < num_slots times.
        while (true) {
            auto& s = slots[clock_hand];
            const std::size_t idx = clock_hand;
            clock_hand            = (clock_hand + 1) % num_slots;
            if (s.last_gen == generation) continue;
            if (s.ref) {
                s.ref = 0;
                continue;
            }
            if (s.layer_index != SIZE_MAX) {
                const auto& old_layer                            = layers[s.layer_index];
                expert_to_slot[old_layer.flat_offset + s.expert] = -1;
                ++layer_epochs[s.layer_index];
            }
            return idx;
        }
    }
};

HostExpertCache::HostExpertCache(std::span<const ExpertBankSource> sources,
                                 std::span<const LayerPlan> layers,
                                 const DeviceContext& device)
    : impl_(std::make_unique<Impl>(sources, layers, device)) {}

HostExpertCache::~HostExpertCache() = default;

bool HostExpertCache::enabled() const noexcept { return impl_->num_slots > 0; }

std::size_t HostExpertCache::capacity_bytes() const noexcept { return impl_->alloc_bytes; }

std::size_t HostExpertCache::slot_count() const noexcept { return impl_->num_slots; }

std::size_t HostExpertCache::preloaded_slots() const noexcept { return impl_->preloaded; }

void HostExpertCache::preload(std::span<const LayerPlan> plan_layers, double fill_fraction) {
    auto& s = *impl_;
    if (s.num_slots == 0) return;
    const std::size_t target = std::min<std::size_t>(
        s.num_slots, static_cast<std::size_t>(s.num_slots * std::clamp(fill_fraction, 0.0, 1.0)));
    if (target == 0) return;

    std::vector<ReadTask> batch;
    batch.reserve(256);
    std::size_t cursor = 0;
    std::size_t max_rank = 0;
    for (std::size_t i = 0; i < plan_layers.size() && i < s.layers.size(); ++i) {
        if (!s.layers[i].mapped) continue;
        const std::size_t avail = plan_layers[i].spec.priority.size() > plan_layers[i].cache_experts
                                      ? plan_layers[i].spec.priority.size() - plan_layers[i].cache_experts
                                      : 0;
        max_rank = std::max(max_rank, avail);
    }

    for (std::size_t r = 0; r < max_rank && cursor < target; ++r) {
        for (std::size_t i = 0; i < plan_layers.size() && i < s.layers.size() && cursor < target; ++i) {
            const auto& layer = s.layers[i];
            if (!layer.mapped) continue;
            const std::size_t rank_idx = plan_layers[i].cache_experts + r;
            if (rank_idx >= plan_layers[i].spec.priority.size()) continue;
            const std::uint32_t expert = plan_layers[i].spec.priority[rank_idx];
            if (expert >= layer.expert_count) continue;
            if (s.expert_to_slot[layer.flat_offset + expert] >= 0) continue;

            const std::size_t slot = cursor++;
            s.slots[slot]          = SlotMeta{.layer_index = i, .expert = expert, .last_gen = 0, .ref = 1};
            s.expert_to_slot[layer.flat_offset + expert] = static_cast<std::int32_t>(slot);
            ++s.layer_epochs[i];
            s.queue_expert_reads(i, expert, slot, batch);
            if (batch.size() >= 240) {
                s.execute_reads(batch);
                batch.clear();
            }
        }
    }
    if (!batch.empty()) { s.execute_reads(batch); }
    s.preloaded  = cursor;
    s.clock_hand = cursor % s.num_slots;
    s.stats      = Stats{};
}

void HostExpertCache::resolve_layer(ExpertBankId bank, std::span<const std::int32_t> expert_ids,
                                    std::span<const ops::CpuExpertPlanes>& gate_up_overrides,
                                    std::span<const ops::CpuExpertPlanes>& down_overrides) {
    auto& s = *impl_;
    if (s.num_slots == 0 || bank.index >= s.bank_to_layer.size()) {
        gate_up_overrides = {};
        down_overrides    = {};
        return;
    }
    const std::size_t layer_idx = s.bank_to_layer[bank.index];
    if (layer_idx == SIZE_MAX || !s.layers[layer_idx].mapped) {
        gate_up_overrides = {};
        down_overrides    = {};
        return;
    }
    const auto& layer = s.layers[layer_idx];
    std::fill_n(s.gu_overrides.data(), layer.expert_count, ops::CpuExpertPlanes{});
    std::fill_n(s.dn_overrides.data(), layer.expert_count, ops::CpuExpertPlanes{});

    ++s.generation;
    s.misses.clear();
    s.miss_slots.clear();
    s.read_tasks.clear();

    std::size_t live_pinned = 0;
    for (const std::int32_t id : expert_ids) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= layer.expert_count) continue;
        const std::int32_t slot = s.expert_to_slot[layer.flat_offset + id];
        if (slot >= 0) {
            auto& meta     = s.slots[slot];
            meta.last_gen  = s.generation;
            meta.ref       = 1;
            ++live_pinned;
            ++s.stats.hits;
            s.fill_overrides(layer, static_cast<std::uint32_t>(id), static_cast<std::size_t>(slot),
                             s.gu_overrides[id], s.dn_overrides[id]);
        } else {
            s.misses.push_back(id);
            ++s.stats.misses;
        }
    }

    if (!s.misses.empty()) {
        std::sort(s.misses.begin(), s.misses.end());
        const std::size_t available_slots = s.num_slots > live_pinned ? s.num_slots - live_pinned : 0;
        const std::size_t to_load         = std::min(available_slots, s.misses.size());
        for (std::size_t m = 0; m < to_load; ++m) {
            const std::uint32_t expert = static_cast<std::uint32_t>(s.misses[m]);
            const std::size_t slot     = s.alloc_victim_slot();
            s.slots[slot]              = SlotMeta{
                .layer_index = layer_idx, .expert = expert, .last_gen = s.generation, .ref = 1};
            s.expert_to_slot[layer.flat_offset + expert] = static_cast<std::int32_t>(slot);
            s.miss_slots.push_back(slot);
            s.queue_expert_reads(layer_idx, expert, slot, s.read_tasks);
        }
        if (!s.read_tasks.empty()) { s.execute_reads(s.read_tasks); }
        for (std::size_t m = 0; m < to_load; ++m) {
            const std::uint32_t expert = static_cast<std::uint32_t>(s.misses[m]);
            const std::size_t slot     = s.miss_slots[m];
            s.fill_overrides(layer, expert, slot, s.gu_overrides[expert], s.dn_overrides[expert]);
        }
        ++s.layer_epochs[layer_idx];
    }

    gate_up_overrides = {s.gu_overrides.data(), layer.expert_count};
    down_overrides    = {s.dn_overrides.data(), layer.expert_count};
}

std::uint64_t HostExpertCache::bank_epoch(ExpertBankId bank) const noexcept {
    const auto& s = *impl_;
    if (s.num_slots == 0 || bank.index >= s.bank_to_layer.size()) return 0;
    const std::size_t layer_idx = s.bank_to_layer[bank.index];
    return layer_idx < s.layer_epochs.size() ? s.layer_epochs[layer_idx] : 0;
}

void HostExpertCache::fill_bank_mask(ExpertBankId bank,
                                     std::span<std::int32_t> prior_mask) const noexcept {
    const auto& s = *impl_;
    if (s.num_slots == 0 || bank.index >= s.bank_to_layer.size()) return;
    const std::size_t layer_idx = s.bank_to_layer[bank.index];
    if (layer_idx >= s.layers.size() || !s.layers[layer_idx].mapped) return;
    const auto& layer    = s.layers[layer_idx];
    const auto count     = std::min<std::size_t>(prior_mask.size(), layer.expert_count);
    const auto* to_slot  = s.expert_to_slot.data() + layer.flat_offset;
    for (std::size_t e = 0; e < count; ++e) {
        if (prior_mask[e] == 0 && to_slot[e] >= 0) { prior_mask[e] = 2; }
    }
}

HostExpertCache::Stats HostExpertCache::stats() const noexcept { return impl_->stats; }

} // namespace ninfer::models::moe::offload
