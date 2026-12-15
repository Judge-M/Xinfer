#include "artifact/placement.h"

#include "artifact/framing.h"
#include "artifact/reader.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::artifact {

LayoutRegion plan_host_tensor_region(LayoutBuilder& layout, const Reader& reader,
                                     ObjectHandle handle) {
    const auto& geometry = reader.geometry(handle);
    const auto& tensor   = reader.directory().tensor(handle);
    if (geometry.bytes >= 2 * kPayloadAlignment) {
        const auto source    = reader.segments(tensor.offset, 1).front().file_offset;
        const auto bias      = source % kPayloadAlignment;
        const auto alignment = std::min<std::size_t>(geometry.alignment, kPayloadAlignment);
        if (bias % alignment == 0) {
            const auto cursor = layout.finish();
            auto offset       = layout.finish(geometry.alignment);
            offset += (bias + kPayloadAlignment - offset % kPayloadAlignment) % kPayloadAlignment;
            if (offset > cursor) (void)layout.add(offset - cursor, 1, "Host I/O alignment");
        }
    }
    return layout.add(geometry.bytes, geometry.alignment, tensor.id);
}

namespace {
std::size_t tensor_hash(const EncodedTensor& t) {
    std::size_t value = static_cast<std::size_t>(t.geometry.format);
    const auto mix    = [&](std::uint64_t n) {
        value ^= n + 0x9e3779b97f4a7c15ULL + (value << 6) + (value >> 2);
    };
    mix(static_cast<std::uint64_t>(t.geometry.layout));
    for (const auto n : t.geometry.shape) mix(n);
    for (const auto& c : t.copies) {
        mix(c.object.index);
        mix(c.source);
        mix(c.destination);
        mix(c.bytes);
        mix(c.count);
        mix(c.source_stride);
        mix(c.destination_stride);
    }
    mix(t.geometry.csf.exception_count);
    for (const auto& s : t.csf_slices) {
        mix(s.object.index);
        mix(s.row);
        mix(s.column);
        mix(s.rows);
        mix(s.columns);
        mix(s.destination_row);
        mix(s.destination_column);
    }
    return value;
}

bool same_tensor(const EncodedTensor& a, const EncodedTensor& b) {
    return a.geometry.format == b.geometry.format && a.geometry.layout == b.geometry.layout &&
           a.geometry.shape == b.geometry.shape && a.copies == b.copies &&
           a.geometry.csf == b.geometry.csf && a.csf_slices == b.csf_slices;
}
} // namespace

MaterializationPlan plan_materialization(const Reader& reader,
                                         std::span<const PlacementRequest> requests,
                                         PreparedResources resources) {
    std::vector<TensorRequest> tensors;
    tensors.reserve(requests.size());
    for (const auto& r : requests)
        tensors.push_back(
            {whole_tensor(reader, r.object), r.device, r.host_access, 0, r.allow_file_mapping});
    return plan_materialization(reader, tensors, std::move(resources));
}

MaterializationPlan plan_materialization(const Reader& reader,
                                         std::span<const TensorRequest> requests,
                                         PreparedResources resources) {
    if (resources.source && resources.source != &reader)
        throw ArtifactError("prepared resources belong to another load session");
    MaterializationPlan out;
    out.source       = &reader;
    out.object_count = reader.directory().objects.size();
    out.objects.resize(out.object_count);
    out.resources = std::move(resources);
    std::unordered_multimap<std::size_t, StorageId> catalog;
    std::unordered_set<const EncodedPreparationStats*> preparations;
    std::vector<bool> host, registered, device, map_allowed;
    std::vector<std::uint64_t> domains;
    bool has_device = false;
    for (const auto& request : requests) {
        const auto& preparation = request.tensor.preparation;
        if (preparation && preparations.insert(preparation.get()).second)
            out.preparation_read_bytes = checked_add(
                out.preparation_read_bytes, preparation->read_bytes, "encoded preparation reads");
        const auto key =
            tensor_hash(request.tensor) ^ std::hash<std::uint64_t>{}(request.storage_domain);
        const auto [begin, end] = catalog.equal_range(key);
        auto found              = end;
        for (auto it = begin; it != end; ++it)
            if (domains[it->second.index] == request.storage_domain &&
                same_tensor(out.tensors[it->second.index], request.tensor)) {
                found = it;
                break;
            }
        StorageId id;
        if (found == end) {
            id = {out.tensors.size()};
            catalog.emplace(key, id);
            out.tensors.push_back(request.tensor);
            domains.push_back(request.storage_domain);
            host.push_back(false);
            registered.push_back(false);
            device.push_back(false);
            map_allowed.push_back(true);
            if (request.tensor.whole_object && !request.storage_domain)
                out.objects.at(request.tensor.whole_object->index) = id;
        } else {
            id = found->second;
        }
        out.requests.push_back(id);
        if (request.device == Device::cpu()) {
            host[id.index] = true;
            registered[id.index] =
                registered[id.index] || request.host_access == HostAccess::CudaTransfer;
            map_allowed[id.index] = map_allowed[id.index] && request.allow_file_mapping;
        } else {
            if (request.device.type() != DeviceType::CUDA ||
                (has_device && request.device != out.device) ||
                request.host_access != HostAccess::CpuOnly)
                throw ArtifactError("materialization requires one CUDA device");
            out.device            = request.device;
            has_device            = true;
            device[id.index]      = true;
            map_allowed[id.index] = false;
        }
    }
    LayoutBuilder host_layout, registered_layout, device_layout;
    LayoutBuilder resident_host_layout, resident_registered_layout;
    const auto add_host_tensor = [&](std::size_t i, LayoutBuilder& layout,
                                     std::vector<TensorPlacement>& placements) {
        const auto& tensor = out.tensors[i];
        const auto& g      = tensor.geometry;
        const auto region  = tensor.whole_object
                                 ? plan_host_tensor_region(layout, reader, *tensor.whole_object)
                                 : layout.add(g.bytes, g.alignment, "selected Host tensor");
        placements.push_back({{i}, region});
        out.host_alignment =
            std::max({out.host_alignment, static_cast<std::size_t>(g.alignment),
                      static_cast<std::size_t>(kPayloadAlignment)});
    };
    constexpr std::size_t kMinimumMappedHostBytes = 16ULL << 20;
    const auto try_mapped_host = [&](std::size_t i) -> std::optional<MappedHostPlacement> {
        if (!host[i] || device[i] || !map_allowed[i]) return std::nullopt;
        const auto& tensor = out.tensors[i];
        const auto& g      = tensor.geometry;
        if (g.bytes < kMinimumMappedHostBytes || !tensor.csf_slices.empty() ||
            tensor.copies.size() != 1) {
            return std::nullopt;
        }
        const auto& copy = tensor.copies.front();
        if (copy.count != 1 || copy.source != 0 || copy.destination != 0 || copy.bytes != g.bytes) {
            return std::nullopt;
        }
        const auto& source = reader.directory().tensor(copy.object);
        const auto align   = std::max<std::size_t>(g.alignment, 1);
        if (!reader.has_xinfer_chunks()) {
            const auto segments = reader.segments(source.offset, g.bytes);
            if (segments.empty()) { return std::nullopt; }
            std::vector<MappedHostSegment> out_segs;
            out_segs.reserve(segments.size());
            std::uint64_t covered = 0;
            for (const auto& s : segments) {
                if (s.destination_offset != covered || s.bytes == 0) { return std::nullopt; }
                out_segs.push_back({s.file_index, s.file_offset, s.bytes});
                covered += s.bytes;
            }
            if (covered != g.bytes) { return std::nullopt; }
            const bool can_mmap =
                out_segs.size() == 1 && (out_segs.front().file_offset % align == 0);
            return MappedHostPlacement{{i},
                                       out_segs.front().file_index,
                                       out_segs.front().file_offset,
                                       g.bytes,
                                       registered[i],
                                       can_mmap,
                                       std::move(out_segs)};
        }
        const auto& chunks = reader.directory().xinfer_chunks;
        const auto found   = std::upper_bound(chunks.begin(), chunks.end(), source.offset,
                                              [](std::uint64_t pos, const XinferChunk& c) {
                                                return pos < c.logical_begin;
                                            });
        if (found == chunks.begin()) return std::nullopt;
        std::size_t ci                  = static_cast<std::size_t>(found - chunks.begin() - 1);
        std::uint64_t copied            = 0;
        std::size_t mapped_file         = 0;
        std::uint64_t mapped_offset     = 0;
        std::uint64_t expected_next_off = 0;
        bool first                      = true;
        bool contiguous_aligned         = true;
        std::vector<MappedHostSegment> out_segs;
        while (copied < g.bytes) {
            if (ci >= chunks.size()) return std::nullopt;
            const auto& c = chunks[ci];
            if (c.compressed) return std::nullopt;
            const auto local = source.offset + copied - c.logical_begin;
            const auto avail = static_cast<std::uint64_t>(c.uncompressed_bytes) - local;
            const auto count = std::min(g.bytes - copied, avail);
            const auto off   = c.file_offset + local;
            if (!out_segs.empty() && out_segs.back().file_index == c.file_index &&
                out_segs.back().file_offset + out_segs.back().bytes == off) {
                out_segs.back().bytes += count;
            } else {
                out_segs.push_back({c.file_index, off, count});
            }
            if (first) {
                if (off % align != 0) { contiguous_aligned = false; }
                mapped_file       = c.file_index;
                mapped_offset     = off;
                expected_next_off = off + count;
                first             = false;
            } else {
                if (c.file_index != mapped_file || off != expected_next_off) {
                    contiguous_aligned = false;
                }
                expected_next_off += count;
            }
            copied += count;
            ++ci;
        }
        if (first) return std::nullopt;
        return MappedHostPlacement{{i},
                                   mapped_file,
                                   mapped_offset,
                                   g.bytes,
                                   registered[i],
                                   contiguous_aligned,
                                   std::move(out_segs)};
    };
    std::vector<std::optional<MappedHostPlacement>> mapped(out.tensors.size());
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
        mapped[i] = try_mapped_host(i);
        if (mapped[i]) {
            out.mapped_host_objects.push_back(*mapped[i]);
            out.mapped_host_bytes =
                checked_add(out.mapped_host_bytes, mapped[i]->bytes, "mapped Host weights");
        }
    }
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
        if (host[i] && registered[i] && domains[i] == 0) {
            add_host_tensor(i, registered_layout, out.registered_host_objects);
            if (!mapped[i]) {
                add_host_tensor(i, resident_registered_layout, out.resident_registered_host_objects);
            }
        }
    }
    if (!out.registered_host_objects.empty())
        out.priority_registered_host_bytes = registered_layout.finish(kPayloadAlignment);
    if (!out.resident_registered_host_objects.empty())
        out.resident_priority_registered_host_bytes =
            resident_registered_layout.finish(kPayloadAlignment);
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
        if (host[i] && !(registered[i] && domains[i] == 0)) {
            if (registered[i]) {
                add_host_tensor(i, registered_layout, out.registered_host_objects);
                if (!mapped[i]) {
                    add_host_tensor(i, resident_registered_layout,
                                    out.resident_registered_host_objects);
                }
            } else {
                add_host_tensor(i, host_layout, out.ordinary_host_objects);
                if (!mapped[i]) {
                    add_host_tensor(i, resident_host_layout, out.resident_ordinary_host_objects);
                }
            }
        }
        if (device[i]) {
            const auto& g = out.tensors[i].geometry;
            out.device_objects.push_back(
                {{i}, device_layout.add(g.bytes, g.alignment, "device tensor")});
        }
    }
    if (!out.registered_host_objects.empty()) {
        out.registered_host_bytes = registered_layout.finish(out.host_alignment);
        out.priority_registered_host_bytes =
            std::min(out.priority_registered_host_bytes, out.registered_host_bytes);
    }
    if (!out.resident_registered_host_objects.empty()) {
        out.resident_registered_host_bytes = resident_registered_layout.finish(out.host_alignment);
        out.resident_priority_registered_host_bytes = std::min(
            out.resident_priority_registered_host_bytes, out.resident_registered_host_bytes);
    }
    LayoutBuilder host_storage, resident_host_storage;
    if (out.registered_host_bytes)
        (void)host_storage.add(out.registered_host_bytes, out.host_alignment,
                               "registered Host weights");
    if (host_layout.finish())
        (void)host_storage.add(host_layout.finish(), out.host_alignment, "ordinary Host weights");
    if (out.resident_registered_host_bytes)
        (void)resident_host_storage.add(out.resident_registered_host_bytes, out.host_alignment,
                                        "resident registered Host weights");
    if (resident_host_layout.finish())
        (void)resident_host_storage.add(resident_host_layout.finish(), out.host_alignment,
                                        "resident ordinary Host weights");
    out.host_capacity_bytes          = host_storage.finish();
    out.resident_host_capacity_bytes = resident_host_storage.finish();
    out.device_capacity_bytes        = device_layout.finish();
    return out;
}

} // namespace ninfer::artifact
