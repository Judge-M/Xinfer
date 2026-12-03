#pragma once

#include "core/device.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "ninfer/types.h"
#include "targets/qwen3_6/impl/runtime/dflash_context.h"

#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)
#    include "core/io/disk_kv_bridge.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_6::detail::NINFER_QWEN36_RUNTIME_NS {

struct DiskKvMatch {
    std::uint64_t checkpoint_id = 0;
    std::uint32_t frontier      = 0;
};

#if defined(_WIN32) && defined(NINFER_DIRECTSTORAGE)

class DiskKvManager {
public:
    struct Options {
        std::filesystem::path directory;
        std::size_t capacity_bytes = 16ULL << 30;
        bool direct_storage        = true;
        bool enable_zstd           = true;
        std::uint64_t scope_hash   = 0;
    };

    DiskKvManager(const Options& options, const PagedKVPool& text_pool,
                  const PagedKVPool* backend_pool,
                  const LinearAttentionStatePool& linear_pool,
                  std::size_t tail_hidden_bytes,
                  std::size_t dflash_checkpoint_bytes)
        : options_(options),
          main_page_bytes_(compute_page_bytes(text_pool)),
          backend_page_bytes_(backend_pool ? compute_page_bytes(*backend_pool) : 0),
          linear_bytes_(linear_pool.slot_bytes()),
          tail_hidden_bytes_(tail_hidden_bytes),
          dflash_checkpoint_bytes_(dflash_checkpoint_bytes) {
        const std::size_t state_bytes =
            linear_bytes_ + tail_hidden_bytes_ + dflash_checkpoint_bytes_;
        io::DiskKVBridge::Options bridge_opts{
            .base_path           = options_.directory.string(),
            .main_page_stride    = main_page_bytes_,
            .backend_page_stride = backend_page_bytes_,
            .state_page_stride   = state_bytes,
            .capacity_bytes      = options_.capacity_bytes,
            .verify_crc          = true,
            .direct_storage      = options_.direct_storage,
            .enable_zstd         = options_.enable_zstd,
        };
        bridge_ = std::make_unique<io::DiskKVBridge>(std::move(bridge_opts));
        load_catalog();
        std::cerr << "[info] ninfer: [directstorage-kv] opened L3 store at "
                  << options_.directory.string() << " (catalog=" << records_.size()
                  << ", page_bytes=" << main_page_bytes_
                  << ", state_bytes=" << state_bytes
                  << ", ds=" << (options_.direct_storage ? "on" : "off")
                  << ", zstd=" << (options_.enable_zstd ? "on" : "off") << ")\n";
    }

    ~DiskKvManager() {
        try {
            if (bridge_) {
                bridge_->wait_idle();
                bridge_->flush_indexes();
            }
            std::lock_guard lock(mutex_);
            save_catalog_locked();
        } catch (...) {}
    }

    DiskKvManager(const DiskKvManager&)            = delete;
    DiskKvManager& operator=(const DiskKvManager&) = delete;

    [[nodiscard]] std::optional<DiskKvMatch>
    find_best_match(std::span<const TokenId> tokens, std::uint32_t max_frontier) const {
        if (!bridge_ || tokens.size() < static_cast<std::size_t>(kPagedKVPageSize) ||
            max_frontier < static_cast<std::size_t>(kPagedKVPageSize)) {
            return std::nullopt;
        }
        const std::uint32_t limit =
            std::min<std::uint32_t>(max_frontier, static_cast<std::uint32_t>(tokens.size()));
        std::lock_guard lock(mutex_);
        const Record* best = nullptr;
        for (const Record& rec : records_) {
            if (rec.frontier < static_cast<std::uint32_t>(kPagedKVPageSize) ||
                rec.frontier > limit || rec.scope_hash != options_.scope_hash) {
                continue;
            }
            if (best != nullptr && rec.frontier <= best->frontier) { continue; }
            if (rec.tokens.size() != rec.frontier ||
                !std::equal(rec.tokens.begin(), rec.tokens.end(), tokens.begin())) {
                continue;
            }
            if (!bridge_->contains(rec.state_id, io::DiskKVKind::StateImage)) { continue; }
            bool all_pages = true;
            for (const auto& pid : rec.main_pages) {
                if (!bridge_->contains(pid, io::DiskKVKind::MainKV)) {
                    all_pages = false;
                    break;
                }
            }
            if (!all_pages) { continue; }
            for (const auto& pid : rec.backend_pages) {
                if (!bridge_->contains(pid, io::DiskKVKind::BackendKV)) {
                    all_pages = false;
                    break;
                }
            }
            if (!all_pages) { continue; }
            best = &rec;
        }
        if (!best) { return std::nullopt; }
        return DiskKvMatch{.checkpoint_id = best->checkpoint_id, .frontier = best->frontier};
    }

    bool spill_sequence(std::span<const TokenId> tokens, std::uint32_t frontier,
                        std::int32_t rope_delta, const PagedKVPool& text_pool,
                        std::span<const std::int32_t> text_page_ids,
                        const PagedKVPool* backend_pool,
                        std::span<const std::int32_t> backend_page_ids,
                        const LinearAttentionStatePool& linear_pool,
                        std::int32_t linear_slot, const Tensor& tail_hidden,
                        const DFlashPersistentState* dflash, std::int32_t lane,
                        cudaStream_t stream,
                        const std::byte* host_linear_override = nullptr,
                        const std::byte* host_dflash_override = nullptr) {
        if (!bridge_ || frontier < static_cast<std::uint32_t>(kPagedKVPageSize) ||
            tokens.size() < frontier) {
            return false;
        }
        const std::uint32_t page_count =
            1U + (frontier - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
        if (text_page_ids.size() < page_count) { return false; }

        const io::DiskKVIdentity state_id =
            hash_state(options_.scope_hash, tokens.subspan(0, frontier), rope_delta);

        {
            std::lock_guard lock(mutex_);
            if (bridge_->contains(state_id, io::DiskKVKind::StateImage)) {
                for (const auto& r : records_) {
                    if (r.state_id == state_id && r.frontier == frontier) { return true; }
                }
            }
        }

        Record rec;
        rec.scope_hash = options_.scope_hash;
        rec.frontier   = frontier;
        rec.rope_delta = rope_delta;
        rec.state_id   = state_id;
        rec.tokens.assign(tokens.begin(), tokens.begin() + frontier);
        rec.main_pages.reserve(page_count);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<std::byte> page_buf(main_page_bytes_);
        for (std::uint32_t p = 0; p < page_count; ++p) {
            const std::uint32_t page_end =
                std::min<std::uint32_t>(frontier, (p + 1U) * kPagedKVPageSize);
            const io::DiskKVIdentity page_id =
                hash_page(options_.scope_hash, tokens.subspan(0, page_end), p);
            rec.main_pages.push_back(page_id);
            if (!bridge_->contains(page_id, io::DiskKVKind::MainKV)) {
                copy_page_to_host(text_pool, text_page_ids[p], page_buf.data(), stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                (void)bridge_->spill_page_wait(page_id, io::DiskKVKind::MainKV, page_buf);
            }
        }

        if (backend_pool != nullptr && backend_page_bytes_ != 0 &&
            backend_page_ids.size() >= page_count) {
            rec.backend_pages.reserve(page_count);
            std::vector<std::byte> bpage_buf(backend_page_bytes_);
            for (std::uint32_t p = 0; p < page_count; ++p) {
                const std::uint32_t page_end =
                    std::min<std::uint32_t>(frontier, (p + 1U) * kPagedKVPageSize);
                const io::DiskKVIdentity page_id =
                    hash_page(options_.scope_hash ^ 0x424B56ULL, tokens.subspan(0, page_end), p);
                rec.backend_pages.push_back(page_id);
                if (!bridge_->contains(page_id, io::DiskKVKind::BackendKV)) {
                    copy_page_to_host(*backend_pool, backend_page_ids[p], bpage_buf.data(), stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    (void)bridge_->spill_page_wait(page_id, io::DiskKVKind::BackendKV, bpage_buf);
                }
            }
        }

        std::vector<std::byte> state_buf(
            linear_bytes_ + tail_hidden_bytes_ + dflash_checkpoint_bytes_);
        if (host_linear_override != nullptr) {
            std::memcpy(state_buf.data(), host_linear_override, linear_bytes_);
        } else {
            linear_pool.copy_slot_to_host(linear_slot, state_buf.data(), stream);
        }
        if (tail_hidden_bytes_ != 0 && tail_hidden.data != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_buf.data() + linear_bytes_, tail_hidden.data,
                                       tail_hidden_bytes_, cudaMemcpyDeviceToHost, stream));
        }
        if (dflash_checkpoint_bytes_ != 0) {
            if (host_dflash_override != nullptr) {
                std::memcpy(state_buf.data() + linear_bytes_ + tail_hidden_bytes_,
                            host_dflash_override, dflash_checkpoint_bytes_);
            } else if (dflash != nullptr) {
                dflash->save_rewrite_checkpoint(
                    lane, state_buf.data() + linear_bytes_ + tail_hidden_bytes_,
                    dflash_checkpoint_bytes_, stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!bridge_->spill_page_wait(state_id, io::DiskKVKind::StateImage, state_buf)) {
            return false;
        }
        bridge_->wait_idle();
        bridge_->flush_indexes();

        std::lock_guard lock(mutex_);
        rec.checkpoint_id = next_checkpoint_id_++;
        if (records_.size() >= kMaxCatalogRecords) { records_.erase(records_.begin()); }
        records_.push_back(std::move(rec));
        save_catalog_locked();
        std::cerr << "[info] ninfer: [directstorage-kv] spilled checkpoint id="
                  << (next_checkpoint_id_ - 1) << " frontier=" << frontier
                  << " pages=" << page_count << "\n";
        return true;
    }

    bool restore_checkpoint(std::uint64_t checkpoint_id, const PagedKVPool& text_pool,
                            std::span<const std::int32_t> text_page_ids,
                            const PagedKVPool* backend_pool,
                            std::span<const std::int32_t> backend_page_ids,
                            LinearAttentionStatePool& linear_pool, std::int32_t linear_slot,
                            Tensor& tail_hidden, DFlashPersistentState* dflash, std::int32_t lane,
                            std::int32_t& out_rope_delta, cudaStream_t stream) {
        if (!bridge_) { return false; }
        Record rec;
        {
            std::lock_guard lock(mutex_);
            const auto it = std::find_if(records_.begin(), records_.end(), [&](const Record& r) {
                return r.checkpoint_id == checkpoint_id;
            });
            if (it == records_.end()) { return false; }
            rec = *it;
        }
        if (text_page_ids.size() < rec.main_pages.size()) { return false; }
        if (!rec.backend_pages.empty() &&
            (backend_pool == nullptr || backend_page_ids.size() < rec.backend_pages.size())) {
            return false;
        }

        // Batch-read MainKV pages via DirectStorage 1.4.0 (+ Zstd decompression).
        std::vector<std::byte> main_buffers(rec.main_pages.size() * main_page_bytes_);
        std::vector<io::DiskKVRestoreTarget> main_targets;
        main_targets.reserve(rec.main_pages.size());
        for (std::size_t p = 0; p < rec.main_pages.size(); ++p) {
            main_targets.push_back(io::DiskKVRestoreTarget{
                .id          = rec.main_pages[p],
                .destination = main_buffers.data() + p * main_page_bytes_,
                .bytes       = main_page_bytes_,
            });
        }
        if (!bridge_->restore_batch_to_host(io::DiskKVKind::MainKV, main_targets)) {
            return false;
        }
        for (std::size_t p = 0; p < rec.main_pages.size(); ++p) {
            copy_page_from_host(text_pool, text_page_ids[p],
                                main_buffers.data() + p * main_page_bytes_, stream);
        }

        if (!rec.backend_pages.empty() && backend_pool != nullptr && backend_page_bytes_ != 0) {
            std::vector<std::byte> back_buffers(rec.backend_pages.size() * backend_page_bytes_);
            std::vector<io::DiskKVRestoreTarget> back_targets;
            back_targets.reserve(rec.backend_pages.size());
            for (std::size_t p = 0; p < rec.backend_pages.size(); ++p) {
                back_targets.push_back(io::DiskKVRestoreTarget{
                    .id          = rec.backend_pages[p],
                    .destination = back_buffers.data() + p * backend_page_bytes_,
                    .bytes       = backend_page_bytes_,
                });
            }
            if (!bridge_->restore_batch_to_host(io::DiskKVKind::BackendKV, back_targets)) {
                return false;
            }
            for (std::size_t p = 0; p < rec.backend_pages.size(); ++p) {
                copy_page_from_host(*backend_pool, backend_page_ids[p],
                                    back_buffers.data() + p * backend_page_bytes_, stream);
            }
        }

        std::vector<std::byte> state_buf(
            linear_bytes_ + tail_hidden_bytes_ + dflash_checkpoint_bytes_);
        if (!bridge_->restore_page_to_host(rec.state_id, io::DiskKVKind::StateImage, state_buf)) {
            return false;
        }
        linear_pool.copy_slot_from_host(state_buf.data(), linear_slot, stream);
        if (tail_hidden_bytes_ != 0 && tail_hidden.data != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(tail_hidden.data, state_buf.data() + linear_bytes_,
                                       tail_hidden_bytes_, cudaMemcpyHostToDevice, stream));
        }
        if (dflash != nullptr && dflash_checkpoint_bytes_ != 0) {
            dflash->restore_rewrite_checkpoint(
                state_buf.data() + linear_bytes_ + tail_hidden_bytes_, dflash_checkpoint_bytes_,
                lane, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        out_rope_delta = rec.rope_delta;
        std::cerr << "[info] ninfer: [directstorage-kv] restored checkpoint id=" << checkpoint_id
                  << " frontier=" << rec.frontier
                  << " pages=" << rec.main_pages.size() << "\n";
        return true;
    }

private:
    static constexpr std::uint64_t kCatalogMagic   = 0x4E49444341543031ULL; // "NIDCAT01"
    static constexpr std::uint32_t kCatalogVersion = 1;
    static constexpr std::size_t kMaxCatalogRecords = 512;

    struct Record {
        std::uint64_t checkpoint_id = 0;
        std::uint64_t scope_hash    = 0;
        std::uint32_t frontier      = 0;
        std::int32_t rope_delta     = 0;
        io::DiskKVIdentity state_id;
        std::vector<io::DiskKVIdentity> main_pages;
        std::vector<io::DiskKVIdentity> backend_pages;
        std::vector<TokenId> tokens;
    };

    static std::size_t compute_page_bytes(const PagedKVPool& pool) {
        std::size_t total = 0;
        for (std::size_t p = 0; p < pool.plane_count(); ++p) {
            total += static_cast<std::size_t>(pool.plane(p).nb[3]);
        }
        return total;
    }

    static void copy_page_to_host(const PagedKVPool& pool, std::int32_t pid, std::byte* dst,
                                  cudaStream_t stream) {
        std::size_t off = 0;
        for (std::size_t p = 0; p < pool.plane_count(); ++p) {
            const Tensor& plane   = pool.plane(p);
            const std::size_t nb  = static_cast<std::size_t>(plane.nb[3]);
            const auto* src       = static_cast<const std::byte*>(plane.data) +
                              static_cast<std::int64_t>(pid) * plane.nb[3];
            CUDA_CHECK(cudaMemcpyAsync(dst + off, src, nb, cudaMemcpyDeviceToHost, stream));
            off += nb;
        }
    }

    static void copy_page_from_host(const PagedKVPool& pool, std::int32_t pid, const std::byte* src,
                                    cudaStream_t stream) {
        std::size_t off = 0;
        for (std::size_t p = 0; p < pool.plane_count(); ++p) {
            const Tensor& plane   = pool.plane(p);
            const std::size_t nb  = static_cast<std::size_t>(plane.nb[3]);
            auto* dst             = static_cast<std::byte*>(plane.data) +
                        static_cast<std::int64_t>(pid) * plane.nb[3];
            CUDA_CHECK(cudaMemcpyAsync(dst, src + off, nb, cudaMemcpyHostToDevice, stream));
            off += nb;
        }
    }

    static std::pair<std::uint64_t, std::uint64_t>
    hash_tokens(std::uint64_t seed, std::span<const TokenId> tokens) noexcept {
        std::uint64_t h0 = 0xcbf29ce484222325ULL ^ seed;
        std::uint64_t h1 = 0x9e3779b97f4a7c15ULL ^ (seed * 0xbf58476d1ce4e5b9ULL);
        for (const TokenId tok : tokens) {
            const auto v = static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok));
            h0           = (h0 ^ v) * 0x100000001b3ULL;
            h1           = (h1 ^ (v + 0x9e3779b9ULL)) * 0xbf58476d1ce4e5b9ULL;
            h0 ^= h0 >> 29U;
            h1 ^= h1 >> 31U;
        }
        return {h0, h1};
    }

    static io::DiskKVIdentity hash_page(std::uint64_t scope, std::span<const TokenId> tokens,
                                        std::uint32_t page_idx) noexcept {
        const auto [lo, hi] = hash_tokens(scope, tokens);
        return io::DiskKVIdentity{
            .lo       = lo,
            .hi       = hi,
            .tag      = page_idx,
            .frontier = static_cast<std::uint32_t>(tokens.size()),
        };
    }

    static io::DiskKVIdentity hash_state(std::uint64_t scope, std::span<const TokenId> tokens,
                                         std::int32_t rope_delta) noexcept {
        const auto [lo, hi] =
            hash_tokens(scope ^ static_cast<std::uint64_t>(rope_delta), tokens);
        return io::DiskKVIdentity{
            .lo       = lo,
            .hi       = hi,
            .tag      = 0x53544154U,
            .frontier = static_cast<std::uint32_t>(tokens.size()),
        };
    }

    [[nodiscard]] std::filesystem::path catalog_path() const {
        return options_.directory / "catalog_v1.bin";
    }

    void load_catalog() {
        std::ifstream in(catalog_path(), std::ios::binary);
        if (!in) { return; }
        std::uint64_t magic      = 0;
        std::uint32_t version    = 0;
        std::uint32_t count      = 0;
        std::uint64_t scope_hash = 0;
        std::uint64_t main_b     = 0;
        std::uint64_t state_b    = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        in.read(reinterpret_cast<char*>(&scope_hash), sizeof(scope_hash));
        in.read(reinterpret_cast<char*>(&main_b), sizeof(main_b));
        in.read(reinterpret_cast<char*>(&state_b), sizeof(state_b));
        if (!in || magic != kCatalogMagic || version != kCatalogVersion ||
            scope_hash != options_.scope_hash || main_b != main_page_bytes_ ||
            state_b != (linear_bytes_ + tail_hidden_bytes_ + dflash_checkpoint_bytes_)) {
            return;
        }
        const std::size_t n = std::min<std::size_t>(count, kMaxCatalogRecords);
        for (std::size_t i = 0; i < n; ++i) {
            Record r;
            std::uint32_t mp = 0, bp = 0, tc = 0;
            in.read(reinterpret_cast<char*>(&r.checkpoint_id), sizeof(r.checkpoint_id));
            in.read(reinterpret_cast<char*>(&r.scope_hash), sizeof(r.scope_hash));
            in.read(reinterpret_cast<char*>(&r.frontier), sizeof(r.frontier));
            in.read(reinterpret_cast<char*>(&r.rope_delta), sizeof(r.rope_delta));
            in.read(reinterpret_cast<char*>(&r.state_id), sizeof(r.state_id));
            in.read(reinterpret_cast<char*>(&mp), sizeof(mp));
            in.read(reinterpret_cast<char*>(&bp), sizeof(bp));
            in.read(reinterpret_cast<char*>(&tc), sizeof(tc));
            if (!in) { break; }
            r.main_pages.resize(mp);
            r.backend_pages.resize(bp);
            r.tokens.resize(tc);
            if (mp) in.read(reinterpret_cast<char*>(r.main_pages.data()), mp * sizeof(io::DiskKVIdentity));
            if (bp) in.read(reinterpret_cast<char*>(r.backend_pages.data()), bp * sizeof(io::DiskKVIdentity));
            if (tc) in.read(reinterpret_cast<char*>(r.tokens.data()), tc * sizeof(TokenId));
            if (!in) { break; }
            next_checkpoint_id_ = std::max(next_checkpoint_id_, r.checkpoint_id + 1ULL);
            records_.push_back(std::move(r));
        }
    }

    void save_catalog_locked() const {
        const auto final_path = catalog_path();
        auto tmp_path         = final_path;
        tmp_path += ".tmp";
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) { return; }
        const std::uint64_t magic   = kCatalogMagic;
        const std::uint32_t version = kCatalogVersion;
        const std::uint32_t count   = static_cast<std::uint32_t>(records_.size());
        const std::uint64_t state_b = linear_bytes_ + tail_hidden_bytes_ + dflash_checkpoint_bytes_;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(&options_.scope_hash), sizeof(options_.scope_hash));
        out.write(reinterpret_cast<const char*>(&main_page_bytes_), sizeof(main_page_bytes_));
        out.write(reinterpret_cast<const char*>(&state_b), sizeof(state_b));
        for (const Record& r : records_) {
            const std::uint32_t mp = static_cast<std::uint32_t>(r.main_pages.size());
            const std::uint32_t bp = static_cast<std::uint32_t>(r.backend_pages.size());
            const std::uint32_t tc = static_cast<std::uint32_t>(r.tokens.size());
            out.write(reinterpret_cast<const char*>(&r.checkpoint_id), sizeof(r.checkpoint_id));
            out.write(reinterpret_cast<const char*>(&r.scope_hash), sizeof(r.scope_hash));
            out.write(reinterpret_cast<const char*>(&r.frontier), sizeof(r.frontier));
            out.write(reinterpret_cast<const char*>(&r.rope_delta), sizeof(r.rope_delta));
            out.write(reinterpret_cast<const char*>(&r.state_id), sizeof(r.state_id));
            out.write(reinterpret_cast<const char*>(&mp), sizeof(mp));
            out.write(reinterpret_cast<const char*>(&bp), sizeof(bp));
            out.write(reinterpret_cast<const char*>(&tc), sizeof(tc));
            if (mp) out.write(reinterpret_cast<const char*>(r.main_pages.data()), mp * sizeof(io::DiskKVIdentity));
            if (bp) out.write(reinterpret_cast<const char*>(r.backend_pages.data()), bp * sizeof(io::DiskKVIdentity));
            if (tc) out.write(reinterpret_cast<const char*>(r.tokens.data()), tc * sizeof(TokenId));
        }
        out.flush();
        out.close();
        std::error_code ec;
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) { std::filesystem::remove(tmp_path, ec); }
    }

    Options options_;
    std::size_t main_page_bytes_         = 0;
    std::size_t backend_page_bytes_      = 0;
    std::size_t linear_bytes_            = 0;
    std::size_t tail_hidden_bytes_       = 0;
    std::size_t dflash_checkpoint_bytes_ = 0;
    std::unique_ptr<io::DiskKVBridge> bridge_;

    mutable std::mutex mutex_;
    std::uint64_t next_checkpoint_id_ = 1;
    std::vector<Record> records_;
};

#else

class DiskKvManager {
public:
    struct Options {
        std::filesystem::path directory;
        std::size_t capacity_bytes = 0;
        bool direct_storage        = false;
        bool enable_zstd           = false;
        std::uint64_t scope_hash   = 0;
    };

    DiskKvManager(const Options&, const PagedKVPool&, const PagedKVPool*,
                  const LinearAttentionStatePool&, std::size_t, std::size_t) {}

    [[nodiscard]] std::optional<DiskKvMatch>
    find_best_match(std::span<const TokenId>, std::uint32_t) const {
        return std::nullopt;
    }

    bool spill_sequence(std::span<const TokenId>, std::uint32_t, std::int32_t, const PagedKVPool&,
                        std::span<const std::int32_t>, const PagedKVPool*,
                        std::span<const std::int32_t>, const LinearAttentionStatePool&,
                        std::int32_t, const Tensor&, const DFlashPersistentState*, std::int32_t,
                        cudaStream_t) {
        return false;
    }

    bool restore_checkpoint(std::uint64_t, const PagedKVPool&, std::span<const std::int32_t>,
                            const PagedKVPool*, std::span<const std::int32_t>,
                            LinearAttentionStatePool&, std::int32_t, Tensor&,
                            DFlashPersistentState*, std::int32_t, std::int32_t&, cudaStream_t) {
        return false;
    }
};

#endif

} // namespace ninfer::targets::qwen3_6::detail::NINFER_QWEN36_RUNTIME_NS
