#include "artifact/zstd_weight_cache.h"
#include "core/device.h"
#include "core/io/direct_storage_14.h"
#include "core/io/disk_kv_bridge.h"
#include "core/io/disk_kv_store.h"
#include "core/io/file.h"
#include "core/io/read_queue.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <process.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct TempDir {
    std::filesystem::path path;

    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("ninfer-ds14-test-" + std::to_string(_getpid()) + "-" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<std::byte> make_pattern(std::size_t bytes, std::uint32_t seed) {
    std::vector<std::byte> buf(bytes);
    // Structured compressible tensor-like pattern (blocks + small deltas).
    for (std::size_t i = 0; i < bytes; ++i) {
        const std::uint32_t block = static_cast<std::uint32_t>(i / 64U);
        const std::uint8_t val =
            static_cast<std::uint8_t>(((block * 13U + seed) ^ ((i & 7U) * 3U)) & 0x7FU);
        buf[i] = static_cast<std::byte>(val);
    }
    return buf;
}

void write_file(const std::filesystem::path& p, std::span<const std::byte> bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    require(bool(out), "failed to create test fixture file");
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.flush();
    require(bool(out), "failed to write test fixture file");
}

void test_engine_and_zstd_stream(const TempDir& tmp, cudaStream_t stream) {
    using namespace ninfer::io;
    auto& ds = DirectStorage14Engine::instance();
    const auto caps = ds.capabilities();
    std::cout << "[DS14] initialized=" << caps.initialized
              << " sdk_version=" << caps.sdk_version
              << " zstd_gpu=" << caps.zstd_gpu_supported
              << " zstd_shader=" << caps.zstd_gpu_fallback_shader
              << " zstd_cpu=" << caps.zstd_cpu_fallback << "\n";

    require(ds.available(), "DirectStorage14Engine not available");
    require(caps.initialized, "DirectStorage14Engine not initialized");
    require(caps.sdk_version == 400U, "Expected DSTORAGE_SDK_VERSION == 400 (1.4.0)");
    require(ds.prepare_device_staging(), "prepare_device_staging failed");
    require(ds.capabilities().staging_capacity_bytes >= 64ULL * 1024 * 1024,
            "staging buffer capacity smaller than expected 64 MiB");

    // 1. Zstd compress + CPU decompress round-trip
    constexpr std::size_t kChunkBytes = 256ULL * 1024;
    const auto raw_zstd               = make_pattern(kChunkBytes, 11);
    const auto raw_plain              = make_pattern(64ULL * 1024, 29);
    std::vector<std::byte> compressed;
    require(ds.compress_zstd(raw_zstd, compressed), "compress_zstd failed");
    require(!compressed.empty() && compressed.size() < raw_zstd.size(),
            "compress_zstd did not shrink compressible buffer");

    std::vector<std::byte> cpu_roundtrip(raw_zstd.size());
    require(ds.decompress_zstd_cpu(compressed, cpu_roundtrip), "decompress_zstd_cpu failed");
    require(cpu_roundtrip == raw_zstd, "CPU Zstd round-trip mismatch");

    // 2. stream_to_device (both None + Zstd segments into VRAM + CUDA D2D copy)
    const auto zstd_file  = tmp.path / "seg_zstd.bin";
    const auto plain_file = tmp.path / "seg_plain.bin";
    write_file(zstd_file, compressed);
    write_file(plain_file, raw_plain);

    const std::array<std::filesystem::path, 2> files{zstd_file, plain_file};
    const std::array<DirectStorageSegment, 2> segments{
        DirectStorageSegment{
            .file_index         = 0,
            .file_offset        = 0,
            .source_bytes       = static_cast<std::uint32_t>(compressed.size()),
            .uncompressed_bytes = static_cast<std::uint32_t>(raw_zstd.size()),
            .compression        = DirectStorageCompression::Zstd,
        },
        DirectStorageSegment{
            .file_index         = 1,
            .file_offset        = 0,
            .source_bytes       = static_cast<std::uint32_t>(raw_plain.size()),
            .uncompressed_bytes = static_cast<std::uint32_t>(raw_plain.size()),
            .compression        = DirectStorageCompression::None,
        },
    };

    void* d_out0 = nullptr;
    void* d_out1 = nullptr;
    require(cudaMalloc(&d_out0, raw_zstd.size()) == cudaSuccess, "cudaMalloc d_out0 failed");
    require(cudaMalloc(&d_out1, raw_plain.size()) == cudaSuccess, "cudaMalloc d_out1 failed");

    const auto status = ds.stream_to_device(
        files, segments, stream,
        [&](const std::byte* d_staging, std::size_t first, std::span<const std::size_t> offsets) {
            if (first != 0 || offsets.size() != 2) return false;
            if (cudaMemcpyAsync(d_out0, d_staging + offsets[0], raw_zstd.size(),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
            if (cudaMemcpyAsync(d_out1, d_staging + offsets[1], raw_plain.size(),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
            return true;
        });
    require(status == DirectStorageStatus::Ok, "stream_to_device failed");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "stream synchronize failed");

    std::vector<std::byte> gpu_back0(raw_zstd.size());
    std::vector<std::byte> gpu_back1(raw_plain.size());
    require(cudaMemcpy(gpu_back0.data(), d_out0, gpu_back0.size(), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "cudaMemcpy back0 failed");
    require(cudaMemcpy(gpu_back1.data(), d_out1, gpu_back1.size(), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "cudaMemcpy back1 failed");
    cudaFree(d_out0);
    cudaFree(d_out1);

    require(gpu_back0 == raw_zstd, "DirectStorage GPU Zstd stream_to_device mismatch");
    require(gpu_back1 == raw_plain, "DirectStorage raw stream_to_device mismatch");
    std::cout << "[PASS] DirectStorage14Engine capabilities, Zstd codec, and stream_to_device ("
              << compressed.size() << " -> " << raw_zstd.size() << " B)\n";
}

void test_zstd_weight_cache(const TempDir& tmp, cudaStream_t stream) {
    using namespace ninfer::artifact;
    using namespace ninfer::io;

    const auto src_file   = tmp.path / "weights.ninfer";
    const auto cache_dir  = tmp.path / "wcache";
    const auto payload    = make_pattern(512ULL * 1024, 77);
    write_file(src_file, payload);

    ArtifactId id{};
    for (std::size_t i = 0; i < id.size(); ++i) id[i] = static_cast<std::byte>(0xA0 + i);

    const std::array<std::filesystem::path, 1> sources{src_file};
    const std::array<ZstdWeightCache::ChunkRecord, 2> planned{
        ZstdWeightCache::ChunkRecord{
            .source_file        = 0,
            .source_offset      = 0,
            .uncompressed_bytes = 256U * 1024U,
        },
        ZstdWeightCache::ChunkRecord{
            .source_file        = 0,
            .source_offset      = 256ULL * 1024ULL,
            .uncompressed_bytes = 256U * 1024U,
        },
    };

    const auto cache_path = ZstdWeightCache::cache_file_path(cache_dir, id);
    require(ZstdWeightCache::build(cache_path, id, sources, planned), "ZstdWeightCache::build failed");

    std::vector<ZstdWeightCache::ChunkRecord> loaded;
    require(ZstdWeightCache::load(cache_path, id, loaded), "ZstdWeightCache::load failed");
    require(loaded.size() == 2, "unexpected ZstdWeightCache chunk count");
    require(loaded[0].compressed && loaded[1].compressed, "expected Zstd-compressed chunks");

    std::vector<DirectStorageSegment> segs;
    for (const auto& r : loaded) {
        segs.push_back(DirectStorageSegment{
            .file_index         = 0,
            .file_offset        = r.cache_offset,
            .source_bytes       = r.compressed_bytes,
            .uncompressed_bytes = r.uncompressed_bytes,
            .compression        = r.compressed ? DirectStorageCompression::Zstd
                                               : DirectStorageCompression::None,
        });
    }

    void* d_weights = nullptr;
    require(cudaMalloc(&d_weights, payload.size()) == cudaSuccess, "cudaMalloc d_weights failed");

    const std::array<std::filesystem::path, 1> cache_files{cache_path};
    std::size_t cursor = 0;
    const auto st      = DirectStorage14Engine::instance().stream_to_device(
        cache_files, segs, stream,
        [&](const std::byte* d_staging, std::size_t first, std::span<const std::size_t> offsets) {
            for (std::size_t i = 0; i < offsets.size(); ++i) {
                const auto bytes = segs[first + i].uncompressed_bytes;
                if (cudaMemcpyAsync(static_cast<std::byte*>(d_weights) + cursor,
                                    d_staging + offsets[i], bytes, cudaMemcpyDeviceToDevice,
                                    stream) != cudaSuccess) {
                    return false;
                }
                cursor += bytes;
            }
            return true;
        });
    require(st == DirectStorageStatus::Ok, "ZstdWeightCache DirectStorage GPU load failed");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "cudaStreamSynchronize failed");

    std::vector<std::byte> actual(payload.size());
    require(cudaMemcpy(actual.data(), d_weights, actual.size(), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "cudaMemcpy weight readback failed");
    cudaFree(d_weights);

    require(actual == payload, "ZstdWeightCache GPU readback mismatch");
    std::cout << "[PASS] ZstdWeightCache build/load + DirectStorage GPU Zstd decompression\n";
}

void test_direct_read_queue(const TempDir& tmp) {
    using namespace ninfer;
    using namespace ninfer::io;

    const auto fpath = tmp.path / "queue_read.bin";
    const auto data  = make_pattern(16384, 53);
    write_file(fpath, data);

    ReadOnlyFile rf(fpath, ReadMode::Direct);
    const std::array<FileView, 1> files{rf.view()};
    alignas(4096) std::array<std::byte, 4096> buf0{};
    alignas(4096) std::array<std::byte, 4096> buf1{};
    const std::array<MemorySpan, 2> bufs{
        MemorySpan{buf0.data(), buf0.size(), Device::cpu(), false},
        MemorySpan{buf1.data(), buf1.size(), Device::cpu(), false},
    };

    DirectReadQueue queue(files, bufs, 2);
    require(queue.try_enqueue(DirectRead{0, 0, 0, 4096, 101}) == ReadAdmission::Accepted,
            "enqueue 0 failed");
    require(queue.try_enqueue(DirectRead{0, 1, 8192, 4096, 202}) == ReadAdmission::Accepted,
            "enqueue 1 failed");
    queue.submit();

    std::size_t done = 0;
    while (done < 2) {
        (void)queue.wait();
        std::array<ReadCompletion, 4> comp{};
        const auto n = queue.poll(comp);
        for (std::size_t i = 0; i < n; ++i) {
            require(comp[i].error == 0, "DirectReadQueue completion error");
            require(comp[i].bytes == 4096, "DirectReadQueue short read");
            ++done;
        }
    }

    require(std::equal(buf0.begin(), buf0.end(), data.begin()), "DirectReadQueue buf0 mismatch");
    require(std::equal(buf1.begin(), buf1.end(), data.begin() + 8192),
            "DirectReadQueue buf1 mismatch");
    queue.close();
    queue.drain();
    std::cout << "[PASS] DirectReadQueue DirectStorage host read queue\n";
}

void test_disk_kv_bridge(const TempDir& tmp, cudaStream_t stream) {
    using namespace ninfer::io;

    constexpr std::size_t kMainStride    = 65536;
    constexpr std::size_t kBackendStride = 32768;
    constexpr std::size_t kStateStride   = 16384;

    const auto kv_dir = tmp.path / "disk_kv";
    const auto p_main0 = make_pattern(kMainStride, 101);
    const auto p_main1 = make_pattern(kMainStride, 102);
    const auto p_back0 = make_pattern(kBackendStride, 201);
    const auto p_state = make_pattern(kStateStride, 301);

    const DiskKVIdentity id_main0{111ULL, 222ULL, 0U, 1024U};
    const DiskKVIdentity id_main1{111ULL, 222ULL, 1U, 1024U};
    const DiskKVIdentity id_back0{111ULL, 222ULL, 0U, 1024U};
    const DiskKVIdentity id_state{111ULL, 222ULL, 2U, 1024U};

    {
        DiskKVBridge bridge(DiskKVBridge::Options{
            .base_path           = kv_dir.string(),
            .main_page_stride    = kMainStride,
            .backend_page_stride = kBackendStride,
            .state_page_stride   = kStateStride,
            .capacity_bytes      = 16ULL * 1024 * 1024,
            .verify_crc          = true,
            .direct_storage      = true,
            .enable_zstd         = true,
        });
        auto t0 = bridge.try_submit(id_main0, DiskKVKind::MainKV, p_main0);
        auto t1 = bridge.try_submit(id_main1, DiskKVKind::MainKV, p_main1);
        auto t2 = bridge.try_submit(id_back0, DiskKVKind::BackendKV, p_back0);
        auto t3 = bridge.try_submit(id_state, DiskKVKind::StateImage, p_state);
        require(t0 && t1 && t2 && t3, "DiskKVBridge try_submit returned null");
        bridge.wait_idle();
        bridge.flush_indexes();
        const auto s = bridge.stats();
        require(s.spills == 4, "unexpected DiskKVBridge spill count");
        require(s.compressed_bytes > 0 && s.compressed_bytes < s.spill_bytes,
                "DiskKVBridge did not Zstd-compress pages");
    }

    // Reopen cleanly from disk to verify persistence across process restarts + GPU DS14 restore.
    {
        DiskKVBridge reopened(DiskKVBridge::Options{
            .base_path           = kv_dir.string(),
            .main_page_stride    = kMainStride,
            .backend_page_stride = kBackendStride,
            .state_page_stride   = kStateStride,
            .capacity_bytes      = 16ULL * 1024 * 1024,
            .verify_crc          = true,
            .direct_storage      = true,
            .enable_zstd         = true,
        });
        require(reopened.contains(id_main0, DiskKVKind::MainKV), "reopened missing main0");
        require(reopened.contains(id_main1, DiskKVKind::MainKV), "reopened missing main1");
        require(reopened.contains(id_back0, DiskKVKind::BackendKV), "reopened missing back0");
        require(reopened.contains(id_state, DiskKVKind::StateImage), "reopened missing state");

        void* d_m0 = nullptr;
        void* d_m1 = nullptr;
        void* d_b0 = nullptr;
        void* d_st = nullptr;
        require(cudaMalloc(&d_m0, kMainStride) == cudaSuccess, "cudaMalloc m0 failed");
        require(cudaMalloc(&d_m1, kMainStride) == cudaSuccess, "cudaMalloc m1 failed");
        require(cudaMalloc(&d_b0, kBackendStride) == cudaSuccess, "cudaMalloc b0 failed");
        require(cudaMalloc(&d_st, kStateStride) == cudaSuccess, "cudaMalloc st failed");

        const std::array<DiskKVRestoreTarget, 2> main_targets{
            DiskKVRestoreTarget{id_main0, d_m0, kMainStride},
            DiskKVRestoreTarget{id_main1, d_m1, kMainStride},
        };
        const std::array<DiskKVRestoreTarget, 1> back_targets{
            DiskKVRestoreTarget{id_back0, d_b0, kBackendStride},
        };
        const std::array<DiskKVRestoreTarget, 1> state_targets{
            DiskKVRestoreTarget{id_state, d_st, kStateStride},
        };

        require(reopened.restore_batch_to_device(DiskKVKind::MainKV, main_targets, stream),
                "restore_batch_to_device MainKV failed");
        require(reopened.restore_batch_to_device(DiskKVKind::BackendKV, back_targets, stream),
                "restore_batch_to_device BackendKV failed");
        require(reopened.restore_batch_to_device(DiskKVKind::StateImage, state_targets, stream),
                "restore_batch_to_device StateImage failed");
        require(cudaStreamSynchronize(stream) == cudaSuccess, "cudaStreamSynchronize failed");

        auto check_dev = [&](void* dev_ptr, const std::vector<std::byte>& expected, const char* name) {
            std::vector<std::byte> host(expected.size());
            require(cudaMemcpy(host.data(), dev_ptr, host.size(), cudaMemcpyDeviceToHost) ==
                        cudaSuccess,
                    name);
            require(host == expected, name);
        };
        check_dev(d_m0, p_main0, "MainKV page 0 GPU mismatch");
        check_dev(d_m1, p_main1, "MainKV page 1 GPU mismatch");
        check_dev(d_b0, p_back0, "BackendKV GPU mismatch");
        check_dev(d_st, p_state, "StateImage GPU mismatch");

        cudaFree(d_m0);
        cudaFree(d_m1);
        cudaFree(d_b0);
        cudaFree(d_st);

        const auto rs = reopened.stats();
        std::cout << "[PASS] DiskKVBridge L3 NVMe DirectStorage 1.4.0 GPU Zstd restore: "
                  << "restores=" << rs.restores << " ds_reads=" << rs.direct_storage_reads
                  << " gpu_zstd=" << rs.gpu_zstd_restores << "\n";
        require(rs.restores == 4, "expected 4 DiskKV restores");
        require(rs.direct_storage_reads >= 4, "expected DirectStorage reads for all 4 slots");
        require(rs.gpu_zstd_restores >= 4, "expected DirectStorage GPU Zstd restores");
    }
}

} // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            std::cout << "[SKIP] No CUDA device available\n";
            return 77;
        }
        cudaSetDevice(0);
        cudaStream_t stream = nullptr;
        require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");

        TempDir tmp;
        test_engine_and_zstd_stream(tmp, stream);
        test_zstd_weight_cache(tmp, stream);
        test_direct_read_queue(tmp);
        test_disk_kv_bridge(tmp, stream);

        cudaStreamDestroy(stream);
        std::cout << "ALL DIRECTSTORAGE 1.4.0 TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
