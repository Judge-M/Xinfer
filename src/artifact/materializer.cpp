#include "artifact/materializer.h"

#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
#    include "artifact/zstd_weight_cache.h"
#    include "core/io/direct_storage_14.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::artifact {
namespace {

constexpr std::size_t kSlotBytes        = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaximumSlotCount = 4;

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) { throw ArtifactError(label); }
    return a + b;
}

std::uint64_t align_down(std::uint64_t value, std::uint64_t alignment) {
    return value / alignment * alignment;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, const char* label) {
    return checked_add(value, alignment - 1, label) / alignment * alignment;
}

class Slot {
public:
    explicit Slot(std::size_t bytes) : buffer(bytes) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }

    ~Slot() {
        if (pending) { (void)cudaEventSynchronize(event); }
        if (event != nullptr) { (void)cudaEventDestroy(event); }
    }

    void wait() {
        if (pending) {
            CUDA_CHECK(cudaEventSynchronize(event));
            pending = false;
        }
    }

    PinnedHostBuffer buffer;
    cudaEvent_t event = nullptr;
    bool pending      = false;
};

struct CopyRange {
    std::uint64_t source_begin = 0;
    std::uint64_t source_end   = 0;
    std::byte* destination     = nullptr;
};

struct ReadSpan {
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

} // namespace

void* MaterializedArtifact::device_data(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].device == nullptr) {
        throw ArtifactError("object handle does not name a materialized tensor");
    }
    return objects_[handle.index].device;
}

std::span<const std::byte> MaterializedArtifact::resource_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].resource.empty()) {
        throw ArtifactError("object handle does not name a materialized resource");
    }
    return objects_[handle.index].resource;
}

std::vector<std::byte> MaterializedArtifact::take_resource_bytes(ObjectHandle handle) {
    if (handle.index >= objects_.size() || objects_[handle.index].resource.empty()) {
        throw ArtifactError("object handle does not name a materialized resource");
    }
    auto& resource = objects_[handle.index].resource;
    stats_.retained_resource_bytes -= resource.size();
    return std::move(resource);
}

DeviceArena& MaterializedArtifact::device_arena() {
    if (!device_arena_) { throw ArtifactError("artifact has no device tensor backing"); }
    return *device_arena_;
}

MaterializedArtifact materialize(const Reader& reader, const MaterializationPlan& plan,
                                 DeviceContext& device, LoadProgress* progress) {
    MaterializedArtifact out;
    out.objects_.resize(plan.object_count);
    const std::uint64_t capacity = plan.device_capacity_bytes;
    if (capacity == 0 || capacity > static_cast<std::uint64_t>(SIZE_MAX)) {
        throw ArtifactError("artifact tensor backing size is invalid");
    }
    out.device_arena_ = std::make_unique<DeviceArena>(static_cast<std::size_t>(capacity));
    out.stats_.device_capacity_bytes = capacity;
    out.stats_.tensor_count          = plan.device_objects.size();
    out.stats_.resource_count        = plan.host_objects.size();

    for (const HostMaterialization& placement : plan.host_objects) {
        auto& resource            = out.objects_.at(placement.object.index).resource;
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        resource.assign(payload.data.begin(), payload.data.end());
        out.stats_.retained_resource_bytes += resource.size();
        out.stats_.file_bytes =
            checked_add(out.stats_.file_bytes, resource.size(), "artifact read bytes overflow u64");
    }

std::vector<CopyRange> ranges;
    ranges.reserve(plan.device_objects.size());
    std::uint64_t copied         = 0;
    std::uint64_t last_published = 0;
    std::uint64_t total          = 0;
    for (const DeviceMaterialization& placement : plan.device_objects) {
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        DeviceSpan storage =
            out.device_arena_->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                           static_cast<std::size_t>(placement.alignment));
        const auto actual_offset =
            static_cast<std::uint64_t>(static_cast<std::byte*>(storage.data) -
                                       static_cast<std::byte*>(out.device_arena_->base()));
        if (actual_offset != placement.offset || payload.data.size() != placement.bytes) {
            throw ArtifactError("materialization plan does not match artifact payload");
        }
        out.objects_.at(placement.object.index).device = storage.data;
        ranges.push_back(CopyRange{
            .source_begin = payload.absolute_offset,
            .source_end   = checked_add(payload.absolute_offset, placement.bytes,
                                        "artifact tensor source range overflows u64"),
            .destination  = static_cast<std::byte*>(storage.data),
        });
        total = checked_add(total, placement.bytes, "artifact tensor byte count overflows u64");
    }
    if (ranges.empty()) { throw ArtifactError("materialization plan has no device tensors"); }
    std::sort(ranges.begin(), ranges.end(), [](const CopyRange& a, const CopyRange& b) {
        return a.source_begin < b.source_begin;
    });
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].source_begin < ranges[i - 1].source_end) {
            throw ArtifactError("materialization source ranges overlap");
        }
    }

    constexpr std::uint64_t alignment = Reader::direct_io_alignment;
    std::vector<ReadSpan> read_spans;
    read_spans.reserve(ranges.size());
    std::uint64_t aligned_read_bytes = 0;
    for (const CopyRange& range : ranges) {
        const std::uint64_t begin = align_down(range.source_begin, alignment);
        if (read_spans.empty() || begin > align_up(read_spans.back().end, alignment,
                                                   "artifact direct I/O span overflows u64")) {
            read_spans.push_back(ReadSpan{begin, range.source_end});
        } else {
            read_spans.back().end = std::max(read_spans.back().end, range.source_end);
        }
    }
    for (const ReadSpan& span : read_spans) {
        aligned_read_bytes = checked_add(
            aligned_read_bytes,
            align_up(span.end - span.begin, alignment, "artifact direct I/O span overflows u64"),
            "artifact direct I/O byte count overflows u64");
    }
    const std::size_t slot_bytes =
        static_cast<std::size_t>(std::min<std::uint64_t>(kSlotBytes, aligned_read_bytes));
    const std::size_t slot_count = static_cast<std::size_t>(
        std::min<std::uint64_t>(kMaximumSlotCount, 1 + (aligned_read_bytes - 1) / slot_bytes));
    std::size_t next_slot  = 0;
    std::size_t next_range = 0;
    const auto start       = std::chrono::steady_clock::now();
    if (progress != nullptr && progress->callback) { progress->callback("weights", 0, total); }

    bool streamed_with_ds14 = false;
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (auto& ds = io::DirectStorage14Engine::instance(); ds.available()) {
        struct ChunkSpan {
            std::uint64_t begin = 0;
            std::uint64_t end   = 0;
        };
        std::vector<ChunkSpan> chunks;
        std::vector<ZstdWeightCache::ChunkRecord> planned_chunks;
        std::vector<io::DirectStorageSegment> raw_segments;
        const std::uint64_t file_size = reader.file_bytes();

        for (const ReadSpan& span : read_spans) {
            const std::uint64_t capped_end =
                std::min(file_size, align_up(span.end, alignment, "artifact span overflows u64"));
            for (std::uint64_t pos = span.begin; pos < span.end;
                 pos += ZstdWeightCache::kChunkBytes) {
                const std::uint64_t chunk_end = std::min<std::uint64_t>(
                    pos + ZstdWeightCache::kChunkBytes, capped_end);
                const auto chunk_bytes = static_cast<std::uint32_t>(chunk_end - pos);
                chunks.push_back(ChunkSpan{pos, std::min(span.end, chunk_end)});
                planned_chunks.push_back(ZstdWeightCache::ChunkRecord{
                    .source_file        = 0,
                    .source_offset      = pos,
                    .uncompressed_bytes = chunk_bytes,
                });
                raw_segments.push_back(io::DirectStorageSegment{
                    .file_index         = 0,
                    .file_offset        = pos,
                    .source_bytes       = chunk_bytes,
                    .uncompressed_bytes = chunk_bytes,
                    .compression        = io::DirectStorageCompression::None,
                });
            }
        }

        std::vector<std::filesystem::path> stream_files = {reader.path()};
        std::vector<io::DirectStorageSegment> stream_segments = std::move(raw_segments);

        if (const auto cache_dir = ZstdWeightCache::configured_directory();
            cache_dir.has_value() && !planned_chunks.empty()) {
            const std::filesystem::path cache_path =
                ZstdWeightCache::cache_file_path(*cache_dir, reader.artifact_id());
            std::vector<ZstdWeightCache::ChunkRecord> cached_chunks;
            auto matches_plan = [&](const std::vector<ZstdWeightCache::ChunkRecord>& rec) {
                if (rec.size() != planned_chunks.size()) { return false; }
                for (std::size_t i = 0; i < rec.size(); ++i) {
                    if (rec[i].source_file != planned_chunks[i].source_file ||
                        rec[i].source_offset != planned_chunks[i].source_offset ||
                        rec[i].uncompressed_bytes != planned_chunks[i].uncompressed_bytes) {
                        return false;
                    }
                }
                return true;
            };
            bool cache_ready =
                ZstdWeightCache::load(cache_path, reader.artifact_id(), cached_chunks) &&
                matches_plan(cached_chunks);
            if (!cache_ready) {
                const std::array<std::filesystem::path, 1> src_arr = {reader.path()};
                cache_ready = ZstdWeightCache::build(cache_path, reader.artifact_id(), src_arr,
                                                     planned_chunks) &&
                              ZstdWeightCache::load(cache_path, reader.artifact_id(),
                                                    cached_chunks) &&
                              matches_plan(cached_chunks);
            }
            if (cache_ready) {
                stream_files = {cache_path};
                stream_segments.clear();
                stream_segments.reserve(cached_chunks.size());
                for (const auto& rec : cached_chunks) {
                    stream_segments.push_back(io::DirectStorageSegment{
                        .file_index         = 0,
                        .file_offset        = rec.cache_offset,
                        .source_bytes       = rec.compressed_bytes,
                        .uncompressed_bytes = rec.uncompressed_bytes,
                        .compression        = rec.compressed
                                                    ? io::DirectStorageCompression::Zstd
                                                    : io::DirectStorageCompression::None,
                    });
                }
            }
        }

        std::uint64_t ds_file_bytes = 0;
        for (const auto& seg : stream_segments) { ds_file_bytes += seg.source_bytes; }

        const io::DirectStorageStatus ds_status = ds.stream_to_device(
            stream_files, stream_segments, device.load_stream,
            [&](const std::byte* d_staging, std::size_t first_segment,
                std::span<const std::size_t> segment_offsets) -> bool {
                for (std::size_t k = 0; k < segment_offsets.size(); ++k) {
                    const ChunkSpan& span = chunks[first_segment + k];
                    const std::byte* d_chunk = d_staging + segment_offsets[k];
                    while (next_range < ranges.size() && ranges[next_range].source_end <= span.begin) {
                        ++next_range;
                    }
                    std::size_t range_index = next_range;
                    while (range_index < ranges.size() &&
                           ranges[range_index].source_begin < span.end) {
                        const CopyRange& range         = ranges[range_index];
                        const std::uint64_t copy_begin = std::max(span.begin, range.source_begin);
                        const std::uint64_t copy_end   = std::min(span.end, range.source_end);
                        if (copy_begin < copy_end) {
                            const auto amount = static_cast<std::size_t>(copy_end - copy_begin);
                            CUDA_CHECK(cudaMemcpyAsync(
                                range.destination +
                                    static_cast<std::size_t>(copy_begin - range.source_begin),
                                d_chunk + static_cast<std::size_t>(copy_begin - span.begin),
                                amount, cudaMemcpyDeviceToDevice, device.load_stream));
                            copied = checked_add(copied, amount,
                                                 "artifact copied byte count overflows u64");
                        }
                        if (range.source_end <= span.end) {
                            ++range_index;
                        } else {
                            break;
                        }
                    }
                    next_range = range_index;
                }
                if (progress != nullptr && progress->callback && copied != last_published &&
                    copied < total) {
                    last_published = copied;
                    progress->callback("weights", copied, total);
                }
                return true;
            });

        if (ds_status == io::DirectStorageStatus::Ok && copied == total) {
            out.stats_.file_bytes = checked_add(out.stats_.file_bytes, ds_file_bytes,
                                                "artifact read bytes overflow u64");
            out.stats_.peak_staging_bytes =
                std::max<std::uint64_t>(out.stats_.peak_staging_bytes,
                                        ds.capabilities().staging_capacity_bytes);
            streamed_with_ds14 = true;
        } else {
            copied         = 0;
            next_range     = 0;
            last_published = 0;
        }
    }
#endif

    if (!streamed_with_ds14) {
        std::vector<std::unique_ptr<Slot>> slots;
        slots.reserve(slot_count);
        for (std::size_t i = 0; i < slot_count; ++i) {
            slots.push_back(std::make_unique<Slot>(slot_bytes));
        }
        out.stats_.peak_staging_bytes = static_cast<std::uint64_t>(slot_bytes) * slot_count;

        for (const ReadSpan& span : read_spans) {
            for (std::uint64_t source = span.begin; source < span.end; source += slot_bytes) {
                Slot& slot = *slots[next_slot++ % slot_count];
                slot.wait();

                const std::uint64_t remaining = span.end - source;
                const std::size_t request     = static_cast<std::size_t>(std::min<std::uint64_t>(
                    slot_bytes,
                    align_up(remaining, alignment, "artifact direct I/O request overflows u64")));
                auto destination =
                    std::span<std::byte>(static_cast<std::byte*>(slot.buffer.data()), request);
                const std::size_t bytes_read = reader.read_direct(source, destination);
                const std::uint64_t required = std::min<std::uint64_t>(request, remaining);
                if (bytes_read < required) {
                    throw ArtifactError("direct artifact read ended before the planned tensor range");
                }
                out.stats_.file_bytes =
                    checked_add(out.stats_.file_bytes, bytes_read,
                                "artifact read bytes overflow u64");
                const std::uint64_t chunk_end =
                    checked_add(source, bytes_read, "artifact direct I/O result overflows u64");

                while (next_range < ranges.size() && ranges[next_range].source_end <= source) {
                    ++next_range;
                }
                std::size_t range_index = next_range;
                while (range_index < ranges.size() && ranges[range_index].source_begin < chunk_end) {
                    const CopyRange& range         = ranges[range_index];
                    const std::uint64_t copy_begin = std::max(source, range.source_begin);
                    const std::uint64_t copy_end   = std::min(chunk_end, range.source_end);
                    if (copy_begin < copy_end) {
                        const auto amount = static_cast<std::size_t>(copy_end - copy_begin);
                        CUDA_CHECK(cudaMemcpyAsync(
                            range.destination +
                                static_cast<std::size_t>(copy_begin - range.source_begin),
                            static_cast<std::byte*>(slot.buffer.data()) +
                                static_cast<std::size_t>(copy_begin - source),
                            amount, cudaMemcpyHostToDevice, device.load_stream));
                        copied =
                            checked_add(copied, amount, "artifact copied byte count overflows u64");
                    }
                    if (range.source_end <= chunk_end) {
                        ++range_index;
                    } else {
                        break;
                    }
                }
                next_range = range_index;
                CUDA_CHECK(cudaEventRecord(slot.event, device.load_stream));
                slot.pending = true;

                if (progress != nullptr && progress->callback && copied != last_published &&
                    copied < total) {
                    last_published = copied;
                    progress->callback("weights", copied, total);
                }
            }
        }
        for (const auto& slot : slots) { slot->wait(); }
    }
    CUDA_CHECK(cudaStreamSynchronize(device.load_stream));
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
    if (streamed_with_ds14) {
        io::DirectStorage14Engine::instance().release_device_resources();
    }
#endif
    if (copied != total || next_range != ranges.size()) {
        throw ArtifactError("direct materialization did not cover every tensor byte");
    }
    out.stats_.h2d_bytes = copied;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (progress != nullptr && progress->callback) { progress->callback("weights", copied, total); }

    for (const HostMappedMaterialization& placement : plan.host_mapped_objects) {
        const PayloadSpan payload =
            reader.payload(reader.objects().at(placement.object.index));

        if (payload.data.size() != placement.bytes) {
            throw ArtifactError("mapped host materialization size does not match artifact payload");
        }
        if (placement.bytes == 0 ||
            placement.bytes > static_cast<std::uint64_t>(SIZE_MAX)) {
            throw ArtifactError("mapped host tensor backing size is invalid");
        }

        auto mapped =
            std::make_unique<MappedHostBuffer>(static_cast<std::size_t>(placement.bytes));

        std::memcpy(
            mapped->data(),
            payload.data.data(),
            static_cast<std::size_t>(placement.bytes));

        auto& object = out.objects_.at(placement.object.index);
        object.device = mapped->device_data();
        object.mapped = std::move(mapped);

        out.stats_.file_bytes =
            checked_add(out.stats_.file_bytes, placement.bytes,
                        "artifact read bytes overflow u64");
    }

    out.stats_.tensor_count += plan.host_mapped_objects.size();

    return out;
}

} // namespace ninfer::artifact
