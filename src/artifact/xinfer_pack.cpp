#include "artifact/xinfer_pack.h"

#include "artifact/framing.h"
#include "artifact/reader.h"
#include "artifact/zstd_weight_cache.h"
#include "core/io/direct_storage_14.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstring>
#include <fstream>
#include <random>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <variant>

namespace ninfer::artifact {
namespace {

void write_u64_le(std::byte* dst, std::uint64_t value) noexcept {
    for (unsigned i = 0; i < 8; ++i) {
        dst[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFU);
    }
}

bool contains_ci(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(haystack[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

std::unordered_set<std::string> collect_uncompressed_ids(const Directory& dir) {
    std::unordered_set<std::string> excluded;
    for (const auto& [param_name, binding] : dir.bindings) {
        const bool is_routed_expert =
            param_name.rfind("mtp/", 0) != 0 &&
            (contains_ci(param_name, "/moe/experts/") ||
             (contains_ci(param_name, "expert") && !contains_ci(param_name, "shared")));
        if (!contains_ci(param_name, "ple") && !contains_ci(param_name, "per_layer") &&
            !contains_ci(param_name, "embed") && !is_routed_expert) {
            continue;
        }
        for (const auto& part : binding.parts) {
            if (part.object.index < dir.objects.size()) {
                excluded.insert(object_id(dir.objects[part.object.index]));
            }
        }
    }
    return excluded;
}

bool is_compress_eligible(const Object& object,
                          const std::unordered_set<std::string>& excluded_ids) {
    if (!std::holds_alternative<TensorObject>(object)) return false;
    const auto& t = std::get<TensorObject>(object);
    if (t.bytes < 65536ULL) return false;
    // Keep random-access NVMe Disk PLE, host-pinned embeddings, CSF tables, and offloaded
    // MoE expert banks raw 4K-aligned so OS MappedHost streaming works without RAM copies.
    if (excluded_ids.contains(t.id) || contains_ci(t.id, "ple") ||
        contains_ci(t.id, "per_layer") || contains_ci(t.id, "embed") ||
        contains_ci(t.id, "expert") || t.layout == "row_paged_g16_4k_v1" ||
        t.layout == "batched_block_scale_k16_m128x4_v1" || t.format == "nf4_g16_e4m3fn" ||
        t.layout.find("csf") != std::string::npos) {
        return false;
    }
    return true;
}

ArtifactId generate_artifact_id() {
    ArtifactId id{};
    std::random_device rd;
    for (auto& b : id) {
        b = static_cast<std::byte>(rd() & 0xFFU);
    }
    return id;
}

void infer_preset_defaults(const Directory& dir, XinferPackOptions& opts) {
    if (dir.metadata.contains("xinfer") && dir.metadata["xinfer"].is_object()) {
        const auto& xm = dir.metadata["xinfer"];
        if (opts.recommended_preset.empty() && xm.contains("recommended_preset") &&
            xm["recommended_preset"].is_string()) {
            opts.recommended_preset = xm["recommended_preset"].get<std::string>();
        }
        if (opts.extra_args.empty() && xm.contains("extra_args") && xm["extra_args"].is_array()) {
            for (const auto& a : xm["extra_args"]) {
                if (a.is_string()) opts.extra_args.push_back(a.get<std::string>());
            }
        }
    }
    std::string arch;
    if (const auto it = dir.components.find("text"); it != dir.components.end()) {
        if (it->second.config.contains("architectures") &&
            it->second.config["architectures"].is_array() &&
            !it->second.config["architectures"].empty()) {
            arch = it->second.config["architectures"][0].get<std::string>();
        }
    }
    const bool is_moe = arch.find("Moe") != std::string::npos ||
                        arch.find("Qwen4Exp") != std::string::npos ||
                        arch.find("Glm5Next") != std::string::npos ||
                        arch.find("Inkling2") != std::string::npos;
    if (opts.recommended_preset.empty()) {
        opts.recommended_preset = is_moe ? "16GB + 32GB MoE Offload" : "16GB Blackwell Dense 27B";
    }
    if (opts.extra_args.empty()) {
        if (is_moe) {
            opts.extra_args = {"--kv-dtype", "fp8", "--memory-headroom", "256MiB",
                               "--prefix-reuse"};
        } else {
            opts.extra_args = {"--embedding-host", "--kv-dtype", "nvfp4", "--linear-state-dtype",
                               "bf16", "--memory-headroom", "256MiB", "--prefix-reuse"};
        }
    }
}

void write_header(std::ofstream& out, std::span<const std::byte, 8> magic, std::uint64_t val,
                  const ArtifactId& id) {
    std::array<std::byte, kHeaderBytes> hdr{};
    std::copy_n(magic.begin(), 8, hdr.begin());
    write_u64_le(hdr.data() + 8, val);
    std::copy_n(id.begin(), id.size(), hdr.data() + 16);
    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
}

void rename_with_retry(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::error_code ec;
    for (int attempt = 0; attempt < 30; ++attempt) {
        std::error_code rm_ec;
        if (std::filesystem::exists(dst, rm_ec)) {
            std::filesystem::remove(dst, rm_ec);
        }
        ec.clear();
        std::filesystem::rename(src, dst, ec);
        if (!ec) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
    }
    throw ArtifactError("failed to finalize " + dst.string() + ": " + ec.message());
}

} // namespace

XinferPackStats pack_xinfer(const std::filesystem::path& input_path,
                            const std::filesystem::path& output_path,
                            const XinferPackOptions& raw_options) {
    XinferPackOptions options = raw_options;
    if (options.max_file_bytes < 64ULL * 1024 * 1024) {
        throw ArtifactError("max_file_bytes must be at least 64 MiB");
    }

    Reader reader(input_path);
    const auto& dir = reader.directory();
    if (dir.payload_bytes == 0 || dir.objects.empty()) {
        throw ArtifactError(input_path.string() + ": artifact payload is empty");
    }
    infer_preset_defaults(dir, options);

    // Reconstruct raw directory JSON cleanly from entry header so all architecture configs/uses stay exact.
    Json dir_json;
    {
        io::ReadOnlyFile raw_entry(input_path, io::ReadMode::Buffered);
        std::array<std::byte, kHeaderBytes> hdr{};
        raw_entry.read_exact(0, hdr);
        const auto json_bytes = read_u64_le(hdr.data() + 8);
        std::string text(static_cast<std::size_t>(json_bytes), '\0');
        raw_entry.read_exact(kHeaderBytes,
                             std::as_writable_bytes(std::span(text.data(), text.size())));
        dir_json = Json::parse(text);
    }

    struct PlannedSpan {
        std::uint64_t logical_begin = 0;
        std::uint64_t bytes         = 0;
        bool compress_eligible      = false;
        bool keep_single_file       = false;
    };
    std::vector<PlannedSpan> spans;
    const auto excluded_ids = collect_uncompressed_ids(dir);
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < dir.objects.size(); ++i) {
        const auto& obj        = dir.objects[i];
        const auto obj_begin   = object_offset(obj);
        const auto obj_bytes   = object_bytes(obj);
        const auto obj_end     = obj_begin + obj_bytes;
        const bool eligible    = is_compress_eligible(obj, excluded_ids);
        // Keep >=16 MiB uncompressed host-mappable tensors aligned to chunk starts and whole-file.
        const bool keep_single = !eligible && std::holds_alternative<TensorObject>(obj) &&
                                 obj_bytes >= (16ULL << 20);
        if (obj_begin > cursor) {
            // Keep inter-object padding attached to a plain uncompressed span.
            if (!spans.empty() && !spans.back().compress_eligible && !spans.back().keep_single_file) {
                spans.back().bytes += (obj_begin - cursor);
            } else {
                spans.push_back({cursor, obj_begin - cursor, false, false});
            }
        }
        if (!keep_single && !spans.empty() && spans.back().compress_eligible == eligible &&
            !spans.back().keep_single_file) {
            spans.back().bytes += obj_bytes;
        } else {
            spans.push_back({obj_begin, obj_bytes, eligible, keep_single});
        }
        cursor = obj_end;
    }
    if (cursor < dir.payload_bytes) {
        if (!spans.empty() && !spans.back().compress_eligible && !spans.back().keep_single_file) {
            spans.back().bytes += (dir.payload_bytes - cursor);
        } else {
            spans.push_back({cursor, dir.payload_bytes - cursor, false, false});
        }
    }

    struct RawChunkPlan {
        std::uint64_t logical_begin     = 0;
        std::uint32_t uncompressed_bytes = 0;
        bool compress_eligible          = false;
        std::uint64_t atomic_span_bytes = 0;
    };
    std::vector<RawChunkPlan> chunk_plans;
    for (const auto& s : spans) {
        const std::uint64_t aligned_span =
            s.keep_single_file ? align_up(s.bytes, kPayloadAlignment, "atomic xinfer tensor align")
                               : 0ULL;
        for (std::uint64_t off = 0; off < s.bytes; off += ZstdWeightCache::kChunkBytes) {
            const auto len = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(ZstdWeightCache::kChunkBytes, s.bytes - off));
            chunk_plans.push_back(
                {s.logical_begin + off, len, s.compress_eligible, off == 0 ? aligned_span : 0ULL});
        }
    }

    // Reserve aligned space at start of output entry file for updated JSON directory + chunk table.
    Json base_probe = dir_json;
    base_probe.erase("metadata");
    const std::size_t est_base_bytes = base_probe.dump().size();
    const std::uint64_t entry_reserve =
        align_up(kHeaderBytes + est_base_bytes + chunk_plans.size() * 72ULL + 131072ULL,
                 kPayloadAlignment, "xinfer header reserve");
    if (entry_reserve + 64ULL * 1024 * 1024 > options.max_file_bytes) {
        throw ArtifactError("max_file_bytes too small for .xinfer directory reserve");
    }

    std::error_code ec;
    if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path(), ec);
        if (ec) throw ArtifactError("cannot create output directory: " + ec.message());
    }

    const ArtifactId new_id = generate_artifact_id();
    std::vector<std::filesystem::path> tmp_paths;
    std::vector<std::filesystem::path> final_paths;
    std::vector<std::string> sibling_names;
    std::vector<std::uint64_t> file_logical_bytes;
    std::vector<std::uint64_t> file_physical_bytes;
    std::unique_ptr<std::ofstream> cur_out;
    std::uint64_t cur_file_pos = 0;

    auto cleanup_tmps = [&]() noexcept {
        if (cur_out && cur_out->is_open()) cur_out->close();
        for (const auto& tp : tmp_paths) {
            std::error_code rm_ec;
            std::filesystem::remove(tp, rm_ec);
        }
    };

    try {
        const auto open_next_file = [&](bool is_entry) {
            if (cur_out && cur_out->is_open()) {
                cur_out->flush();
                cur_out->close();
            }
            const std::size_t idx = final_paths.size();
            std::filesystem::path final_p = output_path;
            std::string sib_name;
            if (!is_entry) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), ".part-%04zu", idx);
                sib_name = output_path.filename().string() + buf;
                final_p  = output_path.parent_path() / sib_name;
            }
            auto tmp_p = final_p;
            tmp_p += ".xinfer_pack.tmp";
            auto stream = std::make_unique<std::ofstream>(tmp_p, std::ios::binary | std::ios::trunc);
            if (!stream || !stream->is_open()) {
                throw ArtifactError("cannot open temporary output file: " + tmp_p.string());
            }
            const std::uint64_t prefix = is_entry ? entry_reserve : kPayloadAlignment;
            std::vector<char> blank(static_cast<std::size_t>(prefix), '\0');
            if (!is_entry) {
                // Stamp continuation header right away.
                std::array<std::byte, kHeaderBytes> hdr{};
                std::copy_n(kXinferPartMagic.begin(), 8, hdr.begin());
                write_u64_le(hdr.data() + 8, idx);
                std::copy_n(new_id.begin(), new_id.size(), hdr.data() + 16);
                std::memcpy(blank.data(), hdr.data(), hdr.size());
            }
            stream->write(blank.data(), static_cast<std::streamsize>(blank.size()));
            if (!*stream) throw ArtifactError("failed writing file prefix: " + tmp_p.string());

            tmp_paths.push_back(tmp_p);
            final_paths.push_back(final_p);
            sibling_names.push_back(sib_name);
            file_logical_bytes.push_back(0);
            file_physical_bytes.push_back(0);
            cur_out      = std::move(stream);
            cur_file_pos = prefix;
        };

        open_next_file(true);

        Json chunks_json = Json::array();
        std::vector<std::byte> raw_buf;
        std::vector<std::byte> zstd_buf;
        std::size_t compressed_count = 0;

#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
        auto& ds              = io::DirectStorage14Engine::instance();
        const bool ds_compress = options.compress && ds.available();
#else
        const bool ds_compress = false;
#endif

        static constexpr std::array<char, kPayloadAlignment> kZeroPad{};
        for (const auto& plan : chunk_plans) {
            raw_buf.resize(plan.uncompressed_bytes);
            reader.read_into(plan.logical_begin, raw_buf);

            bool is_compressed = false;
            std::span<const std::byte> payload(raw_buf);
#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
            if (plan.compress_eligible && ds_compress && ds.compress_zstd(raw_buf, zstd_buf)) {
                payload       = std::span<const std::byte>(zstd_buf);
                is_compressed = true;
                ++compressed_count;
            }
#endif
            const std::uint32_t stored = static_cast<std::uint32_t>(payload.size());
            const std::uint64_t aligned_stored =
                align_up(stored, kPayloadAlignment, "chunk physical align");

            const std::size_t cur_idx = final_paths.size() - 1;
            const bool atomic_rollover =
                plan.atomic_span_bytes > 0 &&
                plan.atomic_span_bytes <= options.max_file_bytes - kPayloadAlignment &&
                cur_file_pos + plan.atomic_span_bytes > options.max_file_bytes;
            if (file_logical_bytes[cur_idx] > 0 &&
                (atomic_rollover || cur_file_pos + aligned_stored > options.max_file_bytes)) {
                open_next_file(false);
            }

            const std::size_t idx          = final_paths.size() - 1;
            const std::uint64_t chunk_off  = cur_file_pos;
            cur_out->write(reinterpret_cast<const char*>(payload.data()),
                           static_cast<std::streamsize>(stored));
            if (aligned_stored > stored) {
                cur_out->write(kZeroPad.data(),
                               static_cast<std::streamsize>(aligned_stored - stored));
            }
            if (!*cur_out) throw ArtifactError("failed writing .xinfer chunk payload");

            cur_file_pos += aligned_stored;
            file_logical_bytes[idx]  += plan.uncompressed_bytes;
            file_physical_bytes[idx] += aligned_stored;

            chunks_json.push_back(Json::array({plan.logical_begin, plan.uncompressed_bytes, idx,
                                               chunk_off, stored, is_compressed ? 1 : 0}));
        }

        cur_out->flush();
        cur_out->close();
        cur_out.reset();

        Json files_json = Json::array();
        std::uint64_t total_phys = entry_reserve;
        for (std::size_t i = 0; i < final_paths.size(); ++i) {
            Json rec;
            if (i == 0)
                rec["path"] = nullptr;
            else
                rec["path"] = sibling_names[i];
            rec["payload_bytes"]  = file_logical_bytes[i];
            rec["physical_bytes"] = file_physical_bytes[i];
            files_json.push_back(std::move(rec));
            total_phys += file_physical_bytes[i];
            if (i > 0) total_phys += kPayloadAlignment;
        }
        dir_json["files"] = std::move(files_json);
        if (!dir_json.contains("metadata") || !dir_json["metadata"].is_object()) {
            dir_json["metadata"] = Json::object();
        }
        dir_json["metadata"]["xinfer"] = Json{
            {"format", "xinfer-v1"},
            {"recommended_preset", options.recommended_preset},
            {"extra_args", options.extra_args},
            {"chunks", std::move(chunks_json)},
        };
        if (!dir_json.contains("provenance") || !dir_json["provenance"].is_object()) {
            dir_json["provenance"] = Json::object();
        }
        dir_json["provenance"]["xinfer_packer"] = "xinfer-v1";

        std::string encoded = dir_json.dump();
        if (kHeaderBytes + encoded.size() > entry_reserve) {
            throw ArtifactError("encoded .xinfer directory JSON exceeded header reserve");
        }
        encoded.resize(static_cast<std::size_t>(entry_reserve - kHeaderBytes), ' ');

        // Patch entry header + padded JSON cleanly inside entry .tmp file.
        {
            std::fstream entry_rw(tmp_paths[0],
                                  std::ios::binary | std::ios::in | std::ios::out);
            if (!entry_rw.is_open()) throw ArtifactError("cannot reopen entry tmp for header write");
            std::array<std::byte, kHeaderBytes> hdr{};
            std::copy_n(kXinferEntryMagic.begin(), 8, hdr.begin());
            write_u64_le(hdr.data() + 8, encoded.size());
            std::copy_n(new_id.begin(), new_id.size(), hdr.data() + 16);
            entry_rw.seekp(0, std::ios::beg);
            entry_rw.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
            entry_rw.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
            entry_rw.flush();
            if (!entry_rw) throw ArtifactError("failed writing entry JSON header");
        }

        for (std::size_t i = 0; i < tmp_paths.size(); ++i) {
            rename_with_retry(tmp_paths[i], final_paths[i]);
        }

        return XinferPackStats{
            .logical_bytes      = dir.payload_bytes,
            .physical_bytes     = total_phys,
            .chunks_total       = chunk_plans.size(),
            .chunks_compressed  = compressed_count,
            .files_written      = final_paths.size(),
            .recommended_preset = options.recommended_preset,
        };
    } catch (...) {
        cleanup_tmps();
        throw;
    }
}

} // namespace ninfer::artifact
