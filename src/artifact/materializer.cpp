#include "artifact/materializer.h"

#include "artifact/framing.h"
#include "artifact/csf_selection.h"
#include "artifact/reader.h"
#include "artifact/zstd_weight_cache.h"
#include "core/buffer.h"
#include "core/cpu/system.h"
#include "core/io/direct_storage_14.h"
#include "core/startup.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>

namespace ninfer::artifact {
namespace {

constexpr std::size_t kReadBlockBytes   = 64ULL * 1024 * 1024;
constexpr std::size_t kMaximumSlotCount = 4;

void populate_host_pages(MemorySpan storage) {
    if (storage.bytes < kReadBlockBytes) return;

    const CpuTopology topology;
    const auto workers = static_cast<std::uint32_t>(
        std::min<std::size_t>(16, cpu_worker_order(topology.info()).size()));
    const auto plan = plan_cpu_team(topology.info(), workers);

    struct Pages {
        std::byte* data;
        std::size_t count;
        std::uint32_t workers;
    } pages{static_cast<std::byte*>(storage.data),
            (storage.bytes + kPayloadAlignment - 1) / kPayloadAlignment, workers};

    auto threads = cpu_detail::start_workers(
        workers,
        [&](std::uint32_t rank) {
            bind_current_thread(topology, std::span(&plan.worker_cpus[rank], 1));
        },
        [](void* argument, std::uint32_t rank) noexcept {
            const auto& pages = *static_cast<Pages*>(argument);
            const auto width  = pages.count / pages.workers;
            const auto tail   = pages.count % pages.workers;
            const auto begin  = rank * width + std::min<std::size_t>(rank, tail);
            const auto end    = begin + width + (rank < tail);
            for (auto page = begin; page < end; ++page)
                pages.data[page * kPayloadAlignment] = std::byte{};
        },
        &pages);
    cpu_detail::join_workers(threads);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw ArtifactError(std::string(operation) + ": " + cudaGetErrorName(status) + ": " +
                            cudaGetErrorString(status));
    }
}

class Slot {
public:
    static std::size_t allocation_bytes(std::size_t bytes, std::size_t alignment, bool cuda) {
        return cuda ? checked_add(bytes, alignment - 1, "aligned weight staging") : bytes;
    }

    Slot(std::size_t bytes, std::size_t alignment, bool cuda) {
        if (!cuda) {
            host_ = HostBuffer(bytes, alignment);
            data_ = static_cast<std::byte*>(host_.data());
            return;
        }
        pinned_            = PinnedHostBuffer(allocation_bytes(bytes, alignment, cuda));
        const auto address = reinterpret_cast<std::uintptr_t>(pinned_.data());
        const auto padding = (alignment - address % alignment) % alignment;
        data_              = static_cast<std::byte*>(pinned_.data()) + padding;
        check_cuda(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming),
                   "create weight staging completion event");
    }

    ~Slot() {
        if (pending_) { (void)cudaEventSynchronize(event_); }
        if (event_) { (void)cudaEventDestroy(event_); }
    }

    void wait() {
        if (pending_) {
            check_cuda(cudaEventSynchronize(event_), "wait for weight staging transfer");
            pending_ = false;
        }
    }

    void record(cudaStream_t stream) {
        check_cuda(cudaEventRecord(event_, stream), "record weight staging completion");
        pending_ = true;
    }

    std::byte* data() const noexcept { return data_; }

private:
    HostBuffer host_;
    PinnedHostBuffer pinned_;
    std::byte* data_   = nullptr;
    cudaEvent_t event_ = nullptr;
    bool pending_      = false;
};

// Also covers failure between a queued copy and its event record. Destruct before slots.
struct TransferCompletion {
    cudaStream_t stream;
    bool pending = true;

    ~TransferCompletion() {
        if (pending) { (void)cudaStreamSynchronize(stream); }
    }

    void finish() {
        check_cuda(cudaStreamSynchronize(stream), "complete weight upload");
        pending = false;
    }
};

struct CopyRange {
    std::size_t file                  = 0;
    std::uint64_t begin               = 0;
    std::uint64_t end                 = 0;
    std::byte* host                   = nullptr;
    std::byte* device                 = nullptr;
    std::uint64_t object_offset       = 0;
    std::uint64_t matrix_scale_offset = 0;
    std::span<std::byte> matrix_scales;
    std::uint64_t pattern_offset = 0, row_bytes = 0, rows = 1;
    std::uint64_t source_stride = 0, destination_stride = 0;
};

struct ReadSpan {
    std::size_t file = 0;
    io::DirectReadWindow window{};
    std::byte* host_destination = nullptr;

    std::size_t block_bytes(io::FileView source) const {
        const auto alignment = host_destination
                                   ? std::max(source.offset_alignment, source.memory_alignment)
                                   : source.offset_alignment;
        return std::min(window.bytes, static_cast<std::size_t>(align_up(kReadBlockBytes, alignment,
                                                                        "direct read block")));
    }
};

std::vector<ReadSpan> plan_reads(std::span<const CopyRange> ranges,
                                 std::span<const io::FileView> files) {
    std::vector<ReadSpan> spans;
    bool overlaps          = false;
    std::uint64_t furthest = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        if (!i || ranges[i - 1].file != range.file) furthest = 0;
        overlaps |= range.begin < furthest;
        furthest = std::max(furthest, range.end);
        const auto window =
            io::direct_read_window(files[range.file], range.begin, range.end - range.begin);
        if (spans.empty() || spans.back().file != range.file ||
            window.offset > spans.back().window.offset + spans.back().window.bytes) {
            spans.push_back({range.file, window});
        } else {
            auto& previous   = spans.back().window;
            const auto begin = previous.offset + previous.prefix;
            const auto end   = std::max(previous.offset + previous.required, range.end);
            previous         = io::direct_read_window(files[range.file], begin, end - begin);
        }
    }

    // Host-only payloads can be filled in place. Keep shared boundary pages and CPU/GPU
    // fanout in staging so every file byte is read once and GPU uploads remain asynchronous.
    if (overlaps) return spans;
    std::vector<ReadSpan> reads;
    std::size_t next_range = 0;
    for (const auto& span : spans) {
        const auto file         = files[span.file];
        const auto required_end = span.window.offset + span.window.required;
        auto cursor             = span.window.offset;
        while (next_range < ranges.size() && ranges[next_range].file == span.file &&
               ranges[next_range].begin < required_end) {
            const auto& range = ranges[next_range++];
            if (!range.host || range.device || range.rows != 1) continue;
            auto begin     = align_up(range.begin, file.offset_alignment, "Host direct range");
            const auto end = range.end / file.offset_alignment * file.offset_alignment;
            if (begin >= end) continue;
            auto* destination  = range.host + range.pattern_offset + begin - range.begin;
            const auto address = reinterpret_cast<std::uintptr_t>(destination);
            const auto padding =
                (file.memory_alignment - address % file.memory_alignment) % file.memory_alignment;
            if (padding % file.offset_alignment || padding >= end - begin) continue;
            begin += padding;
            destination += padding;
            if (cursor < begin)
                reads.push_back({span.file, io::direct_read_window(file, cursor, begin - cursor)});
            reads.push_back(
                {span.file, io::direct_read_window(file, begin, end - begin), destination});
            cursor = end;
        }
        if (cursor < required_end)
            reads.push_back(
                {span.file, io::direct_read_window(file, cursor, required_end - cursor)});
    }
    return reads;
}

void validate_matrix_scales(std::span<float> values, const std::string& name) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto* word = reinterpret_cast<const std::byte*>(values.data() + i);
        values[i]        = std::bit_cast<float>(read_u32_le(word));
        if (!std::isfinite(values[i]) || values[i] <= 0) {
            throw ArtifactError(name + ": invalid weight matrix scale");
        }
    }
}

} // namespace

MaterializedArtifact& MaterializedArtifact::operator=(MaterializedArtifact&& other) noexcept {
    if (this != &other) {
        host_registration_ = {};
        resources_.clear();
        tensors_.clear();
        host_storage_        = std::move(other.host_storage_);
        host_registration_   = std::move(other.host_registration_);
        transfer_device_     = std::exchange(other.transfer_device_, std::nullopt);
        transfer_host_bytes_ = std::exchange(other.transfer_host_bytes_, 0);
        device_storage_      = std::move(other.device_storage_);
        resources_           = std::move(other.resources_);
        tensors_             = std::move(other.tensors_);
        object_storage_      = std::move(other.object_storage_);
        stats_               = other.stats_;
    }
    return *this;
}

CudaHostView MaterializedArtifact::host_transfer_view(StorageId id) const {
    const auto& backing   = parent(id, Device::cpu());
    const auto registered = host_registration_.view();
    if (registered.host.bytes) {
        const auto offset = static_cast<std::size_t>(
            backing.data - static_cast<const std::byte*>(registered.host.data));
        if (offset < registered.host.bytes &&
            backing.geometry.bytes <= registered.host.bytes - offset) {
            return registered.subspan(offset, backing.geometry.bytes);
        }
    }
    if (!transfer_device_) { return {}; }
    if (tensors_.at(id.index).mapped_host_transfer) {
        if (!backing.data) {
            return {{nullptr, backing.geometry.bytes, Device::cpu(), false},
                    nullptr,
                    *transfer_device_};
        }
        return {{backing.data, backing.geometry.bytes, Device::cpu(), false},
                nullptr,
                *transfer_device_};
    }
    if (!transfer_host_bytes_) { return {}; }
    const auto offset =
        static_cast<std::size_t>(backing.data - static_cast<const std::byte*>(host_storage_.data()));
    if (offset >= transfer_host_bytes_) { return {}; }
    return {{backing.data, backing.geometry.bytes, Device::cpu(), false},
            nullptr,
            *transfer_device_};
}

CudaHostView MaterializedArtifact::host_transfer_view(ObjectHandle handle) const {
    if (handle.index >= object_storage_.size() || !object_storage_[handle.index])
        throw ArtifactError("object has no Host weight backing");
    return host_transfer_view(*object_storage_[handle.index]);
}

const WeightParent& MaterializedArtifact::device_parent(ObjectHandle handle) const {
    if (!has_device(handle)) { throw ArtifactError("object has no device weight backing"); }
    return *tensors_[object_storage_[handle.index]->index].device;
}

const WeightParent& MaterializedArtifact::parent(StorageId id, Device device) const {
    const auto& tensor = tensors_.at(id.index);
    const auto& value  = device == Device::cpu() ? tensor.host : tensor.device;
    if (!value || value->device != device)
        throw ArtifactError("tensor has no backing on requested device");
    return *value;
}

const WeightParent& MaterializedArtifact::host_parent(ObjectHandle handle) const {
    if (handle.index >= object_storage_.size() || !object_storage_[handle.index])
        throw ArtifactError("object has no Host weight backing");
    return parent(*object_storage_[handle.index], Device::cpu());
}

std::span<const std::byte> MaterializedArtifact::host_bytes(ObjectHandle handle) const {
    if (handle.index >= resources_.size()) { throw ArtifactError("object has no Host backing"); }
    const auto& bytes = resources_[handle.index];
    if (object_storage_[handle.index]) {
        const auto& tensor = tensors_[object_storage_[handle.index]->index];
        if (tensor.host) return {tensor.host->data, tensor.host->geometry.bytes};
    }
    if (!bytes.empty()) { return bytes; }
    throw ArtifactError("object has no retained Host bytes");
}

bool MaterializedArtifact::has_device(ObjectHandle handle) const noexcept {
    return handle.index < object_storage_.size() && object_storage_[handle.index] &&
           tensors_[object_storage_[handle.index]->index].device.has_value();
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 std::optional<CudaExecutionView> execution,
                                 const StartupObserver* startup_observer) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    const bool cuda = !plan.device_objects.empty();
    if (plan.registered_host_bytes && !execution) {
        throw ArtifactError("registered Host weights require a CUDA execution view");
    }
    if (cuda && (!execution || execution->device() != plan.device)) {
        throw ArtifactError("device materialization requires its CUDA execution view");
    }
    std::optional<CudaDeviceScope> device_scope;
    if (cuda) { device_scope.emplace(plan.device); }
    const auto stream = cuda ? execution->stream() : nullptr;
    const StartupObserver no_observer;
    const auto& observer = startup_observer ? *startup_observer : no_observer;
    std::uint64_t total  = 0;
    for (const auto* placements : {&plan.device_objects, &plan.resident_ordinary_host_objects,
                                   &plan.resident_registered_host_objects}) {
        for (const auto& placement : *placements) {
            const auto& tensor = plan.tensors.at(placement.storage.index);
            for (const auto& copy : tensor.copies)
                total = checked_add(total, checked_mul(copy.bytes, copy.count, "copy payload"),
                                    "materialized payload bytes");
            if (!tensor.csf_slices.empty())
                total = checked_add(total, csf_repack_bytes(tensor.geometry), "CSF payload bytes");
        }
    }
    StartupPhaseScope phase(observer, StartupPhase::WeightsMaterialize, StartupProgressUnit::Bytes,
                            total);
    MaterializedArtifact out;
    out.resources_.resize(plan.object_count);
    out.tensors_.resize(plan.tensors.size());
    out.object_storage_   = plan.objects;
    out.stats_.file_bytes = reader.file_bytes();
    out.stats_.read_bytes = checked_add(plan.resources.read_bytes, plan.preparation_read_bytes,
                                        "prepared payload reads");
    out.stats_.owned_value_bytes            = plan.resources.owned_value_bytes;
    out.stats_.device_capacity_bytes        = plan.device_capacity_bytes;
    out.stats_.host_capacity_bytes          = plan.host_capacity_bytes;
    out.stats_.resident_host_capacity_bytes = plan.resident_host_capacity_bytes;
    out.stats_.mapped_host_bytes            = plan.mapped_host_bytes;
    out.stats_.device_object_count          = plan.device_objects.size();
    out.stats_.host_object_count            = plan.ordinary_host_objects.size() +
                                   plan.registered_host_objects.size() +
                                   plan.resources.objects.size();
    out.host_storage_ = HostBuffer(plan.resident_host_capacity_bytes, plan.host_alignment);
    if (cuda) { out.device_storage_ = DeviceBuffer(plan.device, plan.device_capacity_bytes); }
    populate_host_pages(out.host_storage_.span());
    if (cuda && (plan.resident_registered_host_bytes || !plan.mapped_host_objects.empty())) {
        out.transfer_device_ = execution->device();
    }
    if (plan.resident_registered_host_bytes) {
        out.transfer_host_bytes_ = plan.resident_registered_host_bytes;
        const auto register_prefix = [&](std::size_t bytes) {
            if (!bytes) return false;
            try {
                // Pin the populated destination before direct I/O, keeping page faults out of reads.
                const auto registration_start = std::chrono::steady_clock::now();
                out.host_registration_        = CudaHostRegistration(
                    out.host_storage_.span().subspan(0, bytes), execution->device());
                out.stats_.registered_host_bytes = bytes;
                out.stats_.host_registration_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                  registration_start)
                        .count();
                return true;
            } catch (const std::exception&) {
                out.host_registration_           = {};
                out.stats_.registered_host_bytes = 0;
                return false;
            }
        };
        bool register_all = true;
#ifdef _WIN32
        // Windows WDDM rejects locking more than ~half of available RAM and can exhaust WDDM
        // quota for subsequent DirectStorage/pinned allocations even when cudaHostRegister fails.
        const auto avail_host = device_memory_snapshot(execution->device()).system_available_bytes;
        register_all = avail_host && plan.resident_registered_host_bytes <= avail_host / 2;
#endif
        if (!register_all || !register_prefix(plan.resident_registered_host_bytes)) {
            if (plan.resident_priority_registered_host_bytes &&
                plan.resident_priority_registered_host_bytes <
                    plan.resident_registered_host_bytes) {
                (void)register_prefix(plan.resident_priority_registered_host_bytes);
            }
        }
    }
    for (auto& resource : plan.resources.objects) {
        reader.validate_object(resource.object);
        const auto& object = reader.directory().object(resource.object);
        auto& storage      = out.resources_.at(resource.object.index);
        if (std::holds_alternative<TensorObject>(object) || !storage.empty() ||
            resource.data.size() != object_bytes(object)) {
            throw ArtifactError("invalid prepared resource");
        }
        out.stats_.retained_host_bytes += resource.data.size();
        storage = std::move(resource.data);
    }
    const auto place = [&](const std::vector<TensorPlacement>& placements, MemorySpan backing,
                           bool on_device, std::size_t alignment = 1) {
        LayoutBuilder layout;
        for (const auto& placement : placements) {
            const auto& tensor = plan.tensors.at(placement.storage.index);
            const auto& g      = tensor.geometry;
            const auto expected =
                !on_device && tensor.whole_object
                    ? plan_host_tensor_region(layout, reader, *tensor.whole_object)
                    : layout.add(g.bytes, g.alignment, "weight placement");
            const auto& region = placement.region;
            if (region.offset != expected.offset || region.bytes != expected.bytes ||
                region.alignment != expected.alignment) {
                throw ArtifactError("weight placement differs from its encoded geometry");
            }
            auto& object = out.tensors_.at(placement.storage.index);
            auto& parent = on_device ? object.device : object.host;
            if (parent) { throw ArtifactError("duplicate tensor placement"); }
            const auto bytes = region.bind(backing);
            parent = WeightParent{g, bytes.device, static_cast<const std::byte*>(bytes.data), {}};
            if (!on_device) { out.stats_.retained_host_bytes += g.bytes; }
            if (!tensor.whole_object) {
                if (on_device)
                    check_cuda(cudaMemsetAsync(bytes.data, 0, bytes.bytes, stream),
                               "initialize encoded padding");
                else
                    std::memset(bytes.data, 0, bytes.bytes);
            }
        }
        if (layout.finish(alignment) != backing.bytes) {
            throw ArtifactError("weight backing capacity differs from placements");
        }
    };
    place(plan.resident_registered_host_objects,
          out.host_storage_.span().subspan(0, plan.resident_registered_host_bytes), false,
          plan.host_alignment);
    place(plan.resident_ordinary_host_objects,
          out.host_storage_.span().subspan(plan.resident_registered_host_bytes), false);
    place(plan.device_objects, out.device_storage_.span(), true);
    std::vector<bool> mapped_host(out.tensors_.size());
    if (!plan.mapped_host_objects.empty()) {
        const auto file_count = reader.directory().files.size();
        out.mapped_files_.resize(file_count);
        out.mapped_paths_.resize(file_count);
        std::vector<std::unique_ptr<io::ReadOnlyFile>> open_files(file_count);
        const auto ensure_path = [&](std::size_t file_index) -> const std::filesystem::path* {
            if (out.mapped_paths_[file_index].empty()) {
                out.mapped_paths_[file_index] =
                    reader.open_file(file_index, io::ReadMode::Buffered).path();
            }
            return &out.mapped_paths_[file_index];
        };
        for (const auto& m : plan.mapped_host_objects) {
            auto& object       = out.tensors_.at(m.storage.index);
            const auto& tensor = plan.tensors.at(m.storage.index);
            const auto& g      = tensor.geometry;
            if (object.host) { throw ArtifactError("duplicate tensor placement"); }
            std::vector<FileSegment> file_segments;
            file_segments.reserve(m.segments.size());
            for (const auto& seg : m.segments) {
                file_segments.push_back(
                    {ensure_path(seg.file_index), seg.file_offset, seg.bytes});
            }
            if (m.can_mmap) {
                if (!out.mapped_files_[m.file_index].bytes()) {
                    out.mapped_files_[m.file_index] = io::MappedFile(*ensure_path(m.file_index));
                }
                const auto& file = out.mapped_files_[m.file_index];
                if (m.file_offset > file.bytes() || m.bytes > file.bytes() - m.file_offset) {
                    throw ArtifactError("mapped host object exceeds file length");
                }
                const auto* base = file.data() + m.file_offset;
                object.host = WeightParent{g, Device::cpu(), base, {}, file.path(), m.file_offset,
                                           std::move(file_segments)};
                if (g.matrix_scale_count) {
                    object.matrix_scales.resize(g.matrix_scale_count);
                    const auto scale_bytes = std::as_writable_bytes(std::span(object.matrix_scales));
                    if (g.matrix_scale_offset > g.bytes ||
                        scale_bytes.size() > g.bytes - g.matrix_scale_offset) {
                        throw ArtifactError("mapped matrix scales exceed object bounds");
                    }
                    std::memcpy(scale_bytes.data(), base + g.matrix_scale_offset,
                                scale_bytes.size());
                }
            } else {
                object.host = WeightParent{
                    g, Device::cpu(), nullptr, {}, nullptr, 0, std::move(file_segments)};
                if (g.matrix_scale_count) {
                    object.matrix_scales.resize(g.matrix_scale_count);
                    const auto scale_bytes = std::as_writable_bytes(std::span(object.matrix_scales));
                    if (g.matrix_scale_offset > g.bytes ||
                        scale_bytes.size() > g.bytes - g.matrix_scale_offset) {
                        throw ArtifactError("mapped matrix scales exceed object bounds");
                    }
                    std::uint64_t pos    = 0;
                    std::size_t copied   = 0;
                    const std::uint64_t want_begin = g.matrix_scale_offset;
                    const std::uint64_t want_end   = want_begin + scale_bytes.size();
                    for (const auto& seg : m.segments) {
                        const std::uint64_t seg_end = pos + seg.bytes;
                        if (seg_end > want_begin && pos < want_end) {
                            const std::uint64_t take_from = std::max(pos, want_begin);
                            const std::uint64_t take_to   = std::min(seg_end, want_end);
                            const std::size_t len = static_cast<std::size_t>(take_to - take_from);
                            if (!open_files[seg.file_index]) {
                                open_files[seg.file_index] = std::make_unique<io::ReadOnlyFile>(
                                    *ensure_path(seg.file_index), io::ReadMode::Buffered);
                            }
                            open_files[seg.file_index]->read_exact(
                                seg.file_offset + (take_from - pos),
                                scale_bytes.subspan(copied, len));
                            copied += len;
                        }
                        pos = seg_end;
                    }
                    if (copied != scale_bytes.size()) {
                        throw ArtifactError("failed to read mapped matrix scales from segments");
                    }
                }
            }
            object.mapped_host_transfer  = m.cuda_transfer;
            mapped_host[m.storage.index] = true;
            out.stats_.retained_host_bytes += g.bytes;
        }
    }
    const bool xinfer_chunked = reader.has_xinfer_chunks();
    std::vector<CopyRange> ranges;
    for (std::size_t i = 0; i < out.tensors_.size(); ++i) {
        if (mapped_host[i]) continue;
        auto& object       = out.tensors_[i];
        const auto& tensor = plan.tensors[i];
        object.matrix_scales.resize(tensor.geometry.matrix_scale_count);
        const auto matrix_scales = std::as_writable_bytes(std::span(object.matrix_scales));
        for (const auto& copy : tensor.copies) {
            const auto& source = reader.directory().tensor(copy.object);
            if (!copy.count || !copy.bytes) throw ArtifactError("empty encoded copy");
            const auto extent =
                checked_add(checked_mul(copy.count - 1, copy.source_stride, "encoded copy extent"),
                            copy.bytes, "encoded copy extent");
            if (copy.source > source.bytes || extent > source.bytes - copy.source ||
                copy.destination > tensor.geometry.bytes ||
                checked_add(checked_mul(copy.count - 1, copy.destination_stride, "copy extent"),
                            copy.bytes, "copy extent") > tensor.geometry.bytes - copy.destination)
                throw ArtifactError("encoded copy exceeds backing");
            const auto address = [&](const std::optional<WeightParent>& parent) {
                return parent ? const_cast<std::byte*>(parent->data) + copy.destination
                              : nullptr;
            };
            if (xinfer_chunked) {
                const auto begin = checked_add(source.offset, copy.source, "chunk copy begin");
                ranges.push_back(
                    {0, begin, checked_add(begin, extent, "chunk copy end"),
                     address(object.host), address(object.device), copy.destination,
                     tensor.geometry.matrix_scale_offset, matrix_scales, 0,
                     copy.bytes, copy.count, copy.source_stride, copy.destination_stride});
            } else {
                for (const auto& segment : reader.segments(source.offset + copy.source, extent)) {
                    ranges.push_back(
                        {segment.file_index, segment.file_offset, segment.file_offset + segment.bytes,
                         address(object.host), address(object.device), copy.destination,
                         tensor.geometry.matrix_scale_offset, matrix_scales, segment.destination_offset,
                         copy.bytes, copy.count, copy.source_stride, copy.destination_stride});
                }
            }
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return std::tie(a.file, a.begin) < std::tie(b.file, b.begin);
    });
    std::vector<std::unique_ptr<io::ReadOnlyFile>> files(reader.directory().files.size());
    std::vector<io::FileView> file_views(files.size());
    std::vector<ReadSpan> spans;
    std::vector<XinferChunk> active_chunks;
    std::uint64_t staged_bytes = 0;
    std::size_t slot_bytes = 0, slot_alignment = 1;
    if (xinfer_chunked) {
        const auto& all_chunks = reader.directory().xinfer_chunks;
        std::size_t ri         = 0;
        for (const auto& c : all_chunks) {
            const auto c_end = checked_add(c.logical_begin, c.uncompressed_bytes, "chunk end");
            while (ri < ranges.size() && ranges[ri].end <= c.logical_begin) ++ri;
            if (ri < ranges.size() && ranges[ri].begin < c_end) {
                active_chunks.push_back(c);
                staged_bytes = checked_add(staged_bytes, c.uncompressed_bytes, "xinfer staging");
                slot_bytes   = std::max<std::size_t>(slot_bytes, c.uncompressed_bytes);
                if (!files[c.file_index]) {
                    files[c.file_index] = std::make_unique<io::ReadOnlyFile>(
                        reader.open_file(c.file_index, io::ReadMode::Buffered));
                    file_views[c.file_index] = files[c.file_index]->view();
                }
            }
        }
        slot_alignment = kPayloadAlignment;
    } else {
        for (const auto& range : ranges) {
            if (files[range.file]) continue;
            files[range.file] = std::make_unique<io::ReadOnlyFile>(
                reader.open_file(range.file, io::ReadMode::Direct));
            file_views[range.file] = files[range.file]->view();
        }
        spans = plan_reads(ranges, file_views);
        for (const auto& span : spans) {
            if (span.host_destination) continue;
            const auto file = file_views[span.file];
            staged_bytes    = checked_add(staged_bytes, span.window.bytes, "staging bytes");
            slot_bytes      = std::max(slot_bytes, span.block_bytes(file));
            slot_alignment  = std::max(slot_alignment, file.memory_alignment);
        }
    }
    std::size_t slot_count = slot_bytes ? 1 : 0;
    if (cuda && slot_bytes) {
        slot_count = static_cast<std::size_t>(
            std::min<std::uint64_t>(kMaximumSlotCount, 1 + (staged_bytes - 1) / slot_bytes));
    }
    std::vector<std::unique_ptr<Slot>> slots;
    out.stats_.peak_staging_bytes = checked_mul(
        Slot::allocation_bytes(slot_bytes, slot_alignment, cuda), slot_count, "staging backing");
    std::optional<StartupPhaseScope> pin_phase;
    if (cuda) {
        pin_phase.emplace(observer, StartupPhase::WeightsStagingPin, StartupProgressUnit::Bytes,
                          out.stats_.peak_staging_bytes);
    }
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<Slot>(slot_bytes, slot_alignment, cuda));
    }
    if (pin_phase) { pin_phase->complete(); }
    TransferCompletion completion{stream, cuda};
    std::size_t next_slot = 0, next_range = 0;
    std::uint64_t copied = 0, uploaded_bytes = 0;
    const auto start = std::chrono::steady_clock::now();

    const auto apply_chunk = [&](std::size_t file_index, std::uint64_t source,
                                 const std::byte* source_ptr, std::size_t received,
                                 bool source_on_device, Slot* host_slot) {
        const auto chunk_end = checked_add(source, received, "read block end");
        bool uploaded        = false;
        while (next_range < ranges.size() &&
               (ranges[next_range].file < file_index ||
                (ranges[next_range].file == file_index && ranges[next_range].end <= source)))
            ++next_range;
        for (auto index = next_range;
             index < ranges.size() && ranges[index].file == file_index &&
             ranges[index].begin < chunk_end;
             ++index) {
            const auto& range = ranges[index];
            const auto begin  = std::max(source, range.begin),
                       end    = std::min(chunk_end, range.end);
            if (begin >= end) continue;
            const auto first_byte = range.pattern_offset + begin - range.begin;
            const auto last_byte  = range.pattern_offset + end - range.begin;
            auto row              = range.rows == 1 ? 0 : first_byte / range.source_stride;
            while (row < range.rows) {
                const auto row_begin = row * range.source_stride;
                if (row_begin >= last_byte) break;
                const auto first = std::max(first_byte, row_begin);
                const auto last  = std::min(last_byte, row_begin + range.row_bytes);
                if (first >= last) {
                    ++row;
                    continue;
                }
                auto count = std::uint64_t{1};
                if (range.rows > 1 && first == row_begin && last == row_begin + range.row_bytes)
                    count = std::min(range.rows - row,
                                     1 + (last_byte - row_begin - range.row_bytes) /
                                             range.source_stride);
                const auto dst_offset = row * range.destination_stride + first - row_begin;
                const auto* bytes     = source_ptr + begin - source + first - first_byte;
                const auto width      = last - first;
                if (!source_on_device && !range.matrix_scales.empty()) {
                    for (std::uint64_t n = 0; n < count; ++n) {
                        const auto object_begin =
                            range.object_offset + dst_offset + n * range.destination_stride;
                        const auto a = std::max(object_begin, range.matrix_scale_offset);
                        const auto b = std::min(
                            object_begin + width,
                            range.matrix_scale_offset + range.matrix_scales.size());
                        if (a < b)
                            std::memcpy(
                                range.matrix_scales.data() + a - range.matrix_scale_offset,
                                bytes + n * range.source_stride + a - object_begin, b - a);
                    }
                }
                if (!source_on_device && range.host) {
                    for (std::uint64_t n = 0; n < count; ++n) {
                        auto* target = range.host + dst_offset + n * range.destination_stride;
                        const auto* input = bytes + n * range.source_stride;
                        if (target != input) std::memcpy(target, input, width);
                    }
                    copied += width * count;
                }
                if (range.device) {
                    const cudaMemcpyKind copy_kind =
                        source_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
                    if (count == 1)
                        check_cuda(cudaMemcpyAsync(range.device + dst_offset, bytes, width,
                                                   copy_kind, stream),
                                   "upload weight bytes");
                    else
                        check_cuda(cudaMemcpy2DAsync(range.device + dst_offset,
                                                     range.destination_stride, bytes,
                                                     range.source_stride, width, count, copy_kind,
                                                     stream),
                                   "upload weight rows");
                    uploaded = true;
                    copied += width * count;
                    uploaded_bytes += width * count;
                }
                row += count;
            }
        }
        if (uploaded && host_slot) { host_slot->record(stream); }
        phase.progress(copied, total);
    };

    if (xinfer_chunked) {
        std::vector<bool> chunk_streamed_ds14(active_chunks.size(), false);
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
        if (cuda && !active_chunks.empty()) {
            auto& ds = io::DirectStorage14Engine::instance();
            if (ds.available() && ds.prepare_device_staging()) {
                std::vector<std::size_t> ds_chunk_indices;
                std::vector<io::DirectStorageSegment> ds_segments;
                std::uint64_t planned_read_bytes = 0;
                std::size_t scan_range           = 0;
                for (std::size_t ci = 0; ci < active_chunks.size(); ++ci) {
                    const auto& c   = active_chunks[ci];
                    const auto c_end = c.logical_begin + c.uncompressed_bytes;
                    while (scan_range < ranges.size() && ranges[scan_range].end <= c.logical_begin)
                        ++scan_range;
                    bool device_only = true;
                    bool has_device  = false;
                    for (auto ri = scan_range; ri < ranges.size() && ranges[ri].begin < c_end; ++ri) {
                        const auto& r = ranges[ri];
                        if (r.host || !r.matrix_scales.empty() || !r.device) {
                            device_only = false;
                            break;
                        }
                        has_device = true;
                    }
                    if (!device_only || !has_device) continue;
                    ds_chunk_indices.push_back(ci);
                    ds_segments.push_back(io::DirectStorageSegment{
                        .file_index         = static_cast<std::uint32_t>(c.file_index),
                        .file_offset        = c.file_offset,
                        .source_bytes       = c.stored_bytes,
                        .uncompressed_bytes = c.uncompressed_bytes,
                        .compression        = c.compressed ? io::DirectStorageCompression::Zstd
                                                           : io::DirectStorageCompression::None,
                    });
                    planned_read_bytes += c.stored_bytes;
                    chunk_streamed_ds14[ci] = true;
                }
                if (!ds_segments.empty()) {
                    std::vector<std::filesystem::path> file_paths(files.size());
                    for (std::size_t fi = 0; fi < files.size(); ++fi) {
                        if (files[fi]) file_paths[fi] = files[fi]->path();
                    }
                    const auto ds_status = ds.stream_to_device(
                        file_paths, ds_segments, stream,
                        [&](const std::byte* d_staging, std::size_t first_seg,
                            std::span<const std::size_t> segment_offsets) {
                            for (std::size_t i = 0; i < segment_offsets.size(); ++i) {
                                const auto& c = active_chunks[ds_chunk_indices[first_seg + i]];
                                apply_chunk(0, c.logical_begin, d_staging + segment_offsets[i],
                                            c.uncompressed_bytes, true, nullptr);
                            }
                            return true;
                        });
                    if (ds_status == io::DirectStorageStatus::Ok) {
                        out.stats_.read_bytes = checked_add(out.stats_.read_bytes,
                                                            planned_read_bytes, "DS14 read bytes");
                    } else {
                        std::fill(chunk_streamed_ds14.begin(), chunk_streamed_ds14.end(), false);
                    }
                }
                ds.release_device_resources();
            }
        }
#endif
        next_range = 0;
        std::vector<std::byte> zbuf;
        for (std::size_t ci = 0; ci < active_chunks.size(); ++ci) {
            if (chunk_streamed_ds14[ci]) continue;
            const auto& c = active_chunks[ci];
            auto* slot    = slots[next_slot++ % slot_count].get();
            slot->wait();
            if (!c.compressed) {
                try {
                    files[c.file_index]->read_exact(c.file_offset,
                                                    {slot->data(), c.uncompressed_bytes});
                } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
                out.stats_.read_bytes =
                    checked_add(out.stats_.read_bytes, c.uncompressed_bytes, "read bytes");
            } else {
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
                zbuf.resize(c.stored_bytes);
                try {
                    files[c.file_index]->read_exact(c.file_offset, zbuf);
                } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
                out.stats_.read_bytes =
                    checked_add(out.stats_.read_bytes, c.stored_bytes, "read bytes");
                if (!io::DirectStorage14Engine::instance().decompress_zstd_cpu(
                        zbuf, {slot->data(), c.uncompressed_bytes})) {
                    throw ArtifactError("failed to decompress Zstd .xinfer chunk");
                }
#else
                throw ArtifactError("compressed .xinfer chunks require DirectStorage Zstd support");
#endif
            }
            apply_chunk(0, c.logical_begin, slot->data(), c.uncompressed_bytes, false, slot);
        }
    } else {
    std::vector<bool> span_streamed_ds14(spans.size(), false);
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (cuda && !spans.empty()) {
        auto& ds = io::DirectStorage14Engine::instance();
        if (ds.available() && ds.prepare_device_staging()) {
            struct Ds14Block {
                std::size_t span_index    = 0;
                std::size_t file_index    = 0;
                std::uint64_t file_offset = 0;
                std::uint32_t bytes       = 0;
            };
            std::vector<Ds14Block> ds_blocks;
            std::size_t scan_range = 0;
            for (std::size_t si = 0; si < spans.size(); ++si) {
                const auto& span = spans[si];
                if (span.host_destination) continue;
                const auto span_begin = span.window.offset;
                const auto span_end =
                    checked_add(span.window.offset, span.window.required, "DS14 span end");
                while (scan_range < ranges.size() &&
                       (ranges[scan_range].file < span.file ||
                        (ranges[scan_range].file == span.file &&
                         ranges[scan_range].end <= span_begin))) {
                    ++scan_range;
                }
                bool device_only = true;
                bool has_device  = false;
                for (auto ri = scan_range;
                     ri < ranges.size() && ranges[ri].file == span.file &&
                     ranges[ri].begin < span_end;
                     ++ri) {
                    const auto& r = ranges[ri];
                    if (r.host || !r.matrix_scales.empty() || !r.device) {
                        device_only = false;
                        break;
                    }
                    has_device = true;
                }
                if (!device_only || !has_device) continue;

                const std::uint64_t file_limit = file_views[span.file].bytes;
                const std::uint64_t read_end   = std::min(span_end, file_limit);
                if (span_begin >= read_end) continue;
                for (std::uint64_t off = span_begin; off < read_end;
                     off += ZstdWeightCache::kChunkBytes) {
                    const std::uint32_t chunk_len = static_cast<std::uint32_t>(
                        std::min<std::uint64_t>(ZstdWeightCache::kChunkBytes, read_end - off));
                    ds_blocks.push_back({si, span.file, off, chunk_len});
                }
                span_streamed_ds14[si] = true;
            }

            if (!ds_blocks.empty()) {
                std::vector<std::filesystem::path> file_paths(files.size());
                for (std::size_t fi = 0; fi < files.size(); ++fi) {
                    if (files[fi]) file_paths[fi] = files[fi]->path();
                }

                std::vector<ZstdWeightCache::ChunkRecord> zstd_records;
                std::filesystem::path zstd_cache_path;
                bool use_zstd_cache = false;
                if (const auto cache_dir = ZstdWeightCache::configured_directory()) {
                    zstd_cache_path =
                        ZstdWeightCache::cache_file_path(*cache_dir, reader.artifact_id());
                    if (ZstdWeightCache::load(zstd_cache_path, reader.artifact_id(),
                                              zstd_records) &&
                        zstd_records.size() == ds_blocks.size()) {
                        use_zstd_cache = true;
                        for (std::size_t bi = 0; bi < ds_blocks.size(); ++bi) {
                            if (zstd_records[bi].source_file != ds_blocks[bi].file_index ||
                                zstd_records[bi].source_offset != ds_blocks[bi].file_offset ||
                                zstd_records[bi].uncompressed_bytes != ds_blocks[bi].bytes) {
                                use_zstd_cache = false;
                                break;
                            }
                        }
                    }
                }

                std::vector<io::DirectStorageSegment> ds_segments;
                ds_segments.reserve(ds_blocks.size());
                std::uint64_t planned_read_bytes = 0;
                if (use_zstd_cache) {
                    for (const auto& rec : zstd_records) {
                        ds_segments.push_back(io::DirectStorageSegment{
                            .file_index         = 0,
                            .file_offset        = rec.cache_offset,
                            .source_bytes       = rec.compressed_bytes,
                            .uncompressed_bytes = rec.uncompressed_bytes,
                            .compression        = rec.compressed
                                                      ? io::DirectStorageCompression::Zstd
                                                      : io::DirectStorageCompression::None,
                        });
                        planned_read_bytes += rec.compressed_bytes;
                    }
                } else {
                    for (const auto& blk : ds_blocks) {
                        ds_segments.push_back(io::DirectStorageSegment{
                            .file_index         = static_cast<std::uint32_t>(blk.file_index),
                            .file_offset        = blk.file_offset,
                            .source_bytes       = blk.bytes,
                            .uncompressed_bytes = blk.bytes,
                            .compression        = io::DirectStorageCompression::None,
                        });
                        planned_read_bytes += blk.bytes;
                    }
                }

                const std::array<std::filesystem::path, 1> cache_files{zstd_cache_path};
                const auto ds_status = ds.stream_to_device(
                    use_zstd_cache ? std::span<const std::filesystem::path>(cache_files)
                                   : std::span<const std::filesystem::path>(file_paths),
                    ds_segments, stream,
                    [&](const std::byte* d_staging, std::size_t first_segment,
                        std::span<const std::size_t> segment_offsets) {
                        for (std::size_t i = 0; i < segment_offsets.size(); ++i) {
                            const auto& blk = ds_blocks[first_segment + i];
                            apply_chunk(blk.file_index, blk.file_offset,
                                        d_staging + segment_offsets[i], blk.bytes, true, nullptr);
                        }
                        return true;
                    });

                if (ds_status == io::DirectStorageStatus::Ok) {
                    out.stats_.read_bytes =
                        checked_add(out.stats_.read_bytes, planned_read_bytes, "DS14 read bytes");
                    if (!use_zstd_cache && !zstd_cache_path.empty()) {
                        std::vector<ZstdWeightCache::ChunkRecord> plan_records;
                        plan_records.reserve(ds_blocks.size());
                        for (const auto& blk : ds_blocks) {
                            plan_records.push_back(ZstdWeightCache::ChunkRecord{
                                .source_file        = blk.file_index,
                                .source_offset      = blk.file_offset,
                                .uncompressed_bytes = blk.bytes,
                            });
                        }
                        (void)ZstdWeightCache::build(zstd_cache_path, reader.artifact_id(),
                                                     file_paths, plan_records);
                    }
                } else {
                    std::fill(span_streamed_ds14.begin(), span_streamed_ds14.end(), false);
                }
            }
            ds.release_device_resources();
        }
    }
#endif

    next_range = 0;
    for (std::size_t si = 0; si < spans.size(); ++si) {
        if (span_streamed_ds14[si]) continue;
        const auto& span       = spans[si];
        const auto block_bytes = span.block_bytes(file_views[span.file]);
        for (std::size_t offset = 0; offset < span.window.bytes; offset += block_bytes) {
            const auto source = span.window.offset + offset;
            Slot* slot        = nullptr;
            auto* destination = span.host_destination ? span.host_destination + offset : nullptr;
            if (!destination) {
                slot = slots[next_slot++ % slot_count].get();
                slot->wait();
                destination = slot->data();
            }
            const auto request   = std::min(block_bytes, span.window.bytes - offset);
            std::size_t received = 0;
            try {
                received = files[span.file]->read_direct(source, {destination, request});
            } catch (const std::system_error& e) { throw ArtifactError(e.what()); }
            const auto chunk_end = checked_add(source, received, "read block end");
            if (received < request && chunk_end < span.window.offset + span.window.required) {
                throw ArtifactError("direct read ended before the required payload");
            }
            out.stats_.read_bytes = checked_add(out.stats_.read_bytes, received, "read bytes");
            apply_chunk(span.file, source, destination, received, false, slot);
        }
    }
    }
    const auto metadata_read_begin = reader.payload_read_bytes();
    for (std::size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& tensor = plan.tensors[i];
        if (tensor.csf_slices.empty()) continue;
        const auto& object = out.tensors_[i];
        if (!object.host && !object.device) continue;
        out.stats_.peak_staging_bytes = std::max(
            out.stats_.peak_staging_bytes,
            checked_add(checked_mul(Slot::allocation_bytes(slot_bytes, slot_alignment, cuda),
                                    slot_count, "weight staging"),
                        kCsfRepackScratchBytes, "CSF staging"));
        repack_csf_scales(
            reader, tensor, [&](std::uint64_t offset, std::span<const std::byte> bytes) {
                if (offset > tensor.geometry.bytes || bytes.size() > tensor.geometry.bytes - offset)
                    throw ArtifactError("CSF repack exceeds destination backing");
                if (object.host) {
                    std::memcpy(const_cast<std::byte*>(object.host->data) + offset, bytes.data(),
                                bytes.size());
                    copied += bytes.size();
                }
                if (object.device) {
                    for (std::size_t begin = 0; begin < bytes.size();) {
                        auto& slot = *slots[next_slot++ % slot_count];
                        slot.wait();
                        const auto count = std::min(slot_bytes, bytes.size() - begin);
                        std::memcpy(slot.data(), bytes.data() + begin, count);
                        check_cuda(cudaMemcpyAsync(
                                       const_cast<std::byte*>(object.device->data) + offset + begin,
                                       slot.data(), count, cudaMemcpyHostToDevice, stream),
                                   "upload compressed CSF scales");
                        slot.record(stream);
                        copied += count;
                        uploaded_bytes += count;
                        begin += count;
                    }
                }
                phase.progress(copied, total);
            });
    }
    out.stats_.read_bytes += reader.payload_read_bytes() - metadata_read_begin;
    if (cuda) { completion.finish(); }
    if (copied != total) { throw ArtifactError("incomplete tensor materialization"); }
    for (std::size_t i = 0; i < out.tensors_.size(); ++i) {
        auto& object = out.tensors_[i];
        if (!object.host && !object.device) { continue; }
        validate_matrix_scales(object.matrix_scales, "materialized tensor " + std::to_string(i));
        if (object.host) { object.host->matrix_scales = object.matrix_scales; }
        if (object.device) { object.device->matrix_scales = object.matrix_scales; }
    }
    out.stats_.h2d_bytes = uploaded_bytes;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    phase.complete(copied, total);
    return out;
}

} // namespace ninfer::artifact
