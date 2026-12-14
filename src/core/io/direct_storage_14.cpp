#if defined(_WIN32)

#    include "core/io/direct_storage_14.h"

#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>

#    include <d3d12.h>
#    include <dxgi1_6.h>
#    include <dstorage.h>
#    include <dstorageerr.h>
#    include <wrl/client.h>

#    include <algorithm>
#    include <array>
#    include <atomic>
#    include <cstring>
#    include <iostream>
#    include <mutex>
#    include <optional>
#    include <unordered_map>
#    include <vector>

namespace ninfer::io {
namespace {

using Microsoft::WRL::ComPtr;

// Unique CreatorID GUID for NInfer DirectStorage 1.4 command queues:
// {8E47C2D1-6A39-4B8F-9C12-7D3A5E901400}
constexpr GUID kNInferCreatorId = {
    0x8e47c2d1, 0x6a39, 0x4b8f, {0x9c, 0x12, 0x7d, 0x3a, 0x5e, 0x90, 0x14, 0x00}};

DSTORAGE_COMPRESSION_FORMAT to_ds_format(DirectStorageCompression compression) noexcept {
    switch (compression) {
    case DirectStorageCompression::None:
        return DSTORAGE_COMPRESSION_FORMAT_NONE;
    case DirectStorageCompression::Zstd:
        return DSTORAGE_COMPRESSION_FORMAT_ZSTD;
    }
    return DSTORAGE_COMPRESSION_FORMAT_NONE;
}

} // namespace

struct DirectStorage14Engine::Impl {
    std::atomic<bool> initialized{false};
    mutable std::recursive_mutex mutex;
    mutable std::mutex codec_mutex;

    ComPtr<IDXGIFactory6> dxgi_factory;
    ComPtr<ID3D12Device> d3d12_device;
    ComPtr<ID3D12Resource> staging_resource;
    ComPtr<ID3D12Fence> d3d12_fence;
    std::uint64_t fence_value = 0;
    std::size_t current_capacity = 0;

    ComPtr<IDStorageFactory1> ds_factory;
    ComPtr<IDStorageQueue4> ds_device_queue;
    ComPtr<IDStorageQueue4> ds_memory_to_device_queue;
    ComPtr<IDStorageQueue4> ds_host_queue;
    ComPtr<IDStorageStatusArray> host_status;
    ComPtr<IDStorageCompressionCodec> zstd_codec;

    std::unordered_map<std::wstring, ComPtr<IDStorageFile>> open_files;

    static constexpr std::size_t kWindowCount = 2;
    struct StagingWindow {
        std::uint64_t fence_value = 0;
        cudaEvent_t consumer_event = nullptr;
        bool consumer_pending = false;
        bool in_use = false;
    };

    cudaExternalMemory_t cuda_ext_mem = nullptr;
    cudaExternalSemaphore_t cuda_fence_sem = nullptr;
    void* d_staging_ptr = nullptr;
    std::array<StagingWindow, kWindowCount> windows{};
    std::size_t next_window = 0;

    DSTORAGE_COMPRESSION_SUPPORT zstd_support = DSTORAGE_COMPRESSION_SUPPORT_NONE;

    ~Impl() { cleanup(); }

    bool init_d3d12_and_fence() {
        int current_device = 0;
        if (cudaGetDevice(&current_device) != cudaSuccess) {
            std::cerr << "[warning] ninfer: [directstorage] cudaGetDevice failed\n";
            return false;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, current_device) != cudaSuccess) {
            std::cerr << "[warning] ninfer: [directstorage] cudaGetDeviceProperties failed\n";
            return false;
        }

        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&dxgi_factory)))) {
            std::cerr << "[warning] ninfer: [directstorage] CreateDXGIFactory2 failed\n";
            return false;
        }

        ComPtr<IDXGIAdapter1> matched;
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0; dxgi_factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if (std::memcmp(&desc.AdapterLuid, prop.luid, sizeof(LUID)) == 0) {
                matched = adapter;
                break;
            }
            adapter.Reset();
        }
        if (!matched) dxgi_factory->EnumAdapters1(0, &matched);
        if (!matched) {
            std::cerr << "[warning] ninfer: [directstorage] no DXGI adapter matched\n";
            return false;
        }

        const HRESULT d3d_hr =
            D3D12CreateDevice(matched.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d12_device));
        if (FAILED(d3d_hr)) {
            std::cerr << "[warning] ninfer: [directstorage] D3D12CreateDevice failed (hr=0x"
                      << std::hex << static_cast<unsigned long>(d3d_hr) << std::dec << ")\n";
            return false;
        }
        if (FAILED(d3d12_device->CreateFence(0, D3D12_FENCE_FLAG_SHARED,
                                             IID_PPV_ARGS(&d3d12_fence)))) {
            std::cerr << "[warning] ninfer: [directstorage] CreateFence failed\n";
            return false;
        }
        fence_value = 0;

        HANDLE shared_fence = nullptr;
        if (FAILED(d3d12_device->CreateSharedHandle(d3d12_fence.Get(), nullptr, GENERIC_ALL,
                                                    nullptr, &shared_fence)) ||
            !shared_fence) {
            std::cerr << "[warning] ninfer: [directstorage] CreateSharedHandle(fence) failed\n";
            return false;
        }
        cudaExternalSemaphoreHandleDesc sem_desc{};
        sem_desc.type                = cudaExternalSemaphoreHandleTypeD3D12Fence;
        sem_desc.handle.win32.handle = shared_fence;
        const cudaError_t cerr       = cudaImportExternalSemaphore(&cuda_fence_sem, &sem_desc);
        ::CloseHandle(shared_fence);
        if (cerr != cudaSuccess) {
            std::cerr << "[warning] ninfer: [directstorage] cudaImportExternalSemaphore failed: "
                      << cudaGetErrorString(cerr) << "\n";
        }
        return cerr == cudaSuccess;
    }

    bool init_zstd_codec() {
        if (zstd_codec) return true;
        if (::LoadLibraryW(L"dstorage.dll") == nullptr) {
            std::cerr << "[warning] ninfer: [directstorage] LoadLibraryW(dstorage.dll) failed: "
                      << ::GetLastError() << "\n";
            return false;
        }
        const HRESULT hr =
            DStorageCreateCompressionCodec(DSTORAGE_COMPRESSION_FORMAT_ZSTD, 0,
                                           IID_PPV_ARGS(&zstd_codec));
        return SUCCEEDED(hr) && zstd_codec != nullptr;
    }

    bool init_direct_storage() {
        if (!init_zstd_codec()) return false;

        DSTORAGE_CONFIGURATION2 cfg{};
        cfg.DisableGpuDecompression = FALSE;
        cfg.DisableBypassIO         = FALSE;
        cfg.CreatorID               = kNInferCreatorId;
        (void)DStorageSetConfiguration2(&cfg);

        if (FAILED(DStorageGetFactory(IID_PPV_ARGS(&ds_factory))) || !ds_factory) {
            std::cerr << "[warning] ninfer: [directstorage] DStorageGetFactory failed\n";
            return false;
        }

        ds_factory->SetDebugFlags(DSTORAGE_DEBUG_SHOW_ERRORS);
        (void)ds_factory->SetStagingBufferSize(DSTORAGE_STAGING_BUFFER_SIZE_32MB);

        DSTORAGE_QUEUE_DESC1 dev_desc{};
        dev_desc.SourceType               = DSTORAGE_REQUEST_SOURCE_FILE;
        dev_desc.Capacity                 = DSTORAGE_MAX_QUEUE_CAPACITY;
        dev_desc.Priority                 = DSTORAGE_PRIORITY_NORMAL;
        dev_desc.Name                     = "NInferDS14DeviceQueue";
        dev_desc.Device                   = d3d12_device.Get();
        dev_desc.CompressionFormat        = DSTORAGE_COMPRESSION_FORMAT_ZSTD;
        dev_desc.UsesGaclShuffleTransform = FALSE;
        if (FAILED(ds_factory->CreateQueue1(&dev_desc, IID_PPV_ARGS(&ds_device_queue))) ||
            !ds_device_queue) {
            std::cerr << "[warning] ninfer: [directstorage] CreateQueue1(device) failed\n";
            return false;
        }

        DSTORAGE_QUEUE_DESC1 mem_dev_desc{};
        mem_dev_desc.SourceType               = DSTORAGE_REQUEST_SOURCE_MEMORY;
        mem_dev_desc.Capacity                 = DSTORAGE_MAX_QUEUE_CAPACITY;
        mem_dev_desc.Priority                 = DSTORAGE_PRIORITY_NORMAL;
        mem_dev_desc.Name                     = "NInferDS14MemToDeviceQueue";
        mem_dev_desc.Device                   = d3d12_device.Get();
        mem_dev_desc.CompressionFormat        = DSTORAGE_COMPRESSION_FORMAT_ZSTD;
        mem_dev_desc.UsesGaclShuffleTransform = FALSE;
        (void)ds_factory->CreateQueue1(&mem_dev_desc, IID_PPV_ARGS(&ds_memory_to_device_queue));

        DSTORAGE_QUEUE_DESC1 host_desc{};
        host_desc.SourceType               = DSTORAGE_REQUEST_SOURCE_FILE;
        host_desc.Capacity                 = DSTORAGE_MAX_QUEUE_CAPACITY;
        host_desc.Priority                 = DSTORAGE_PRIORITY_NORMAL;
        host_desc.Name                     = "NInferDS14HostQueue";
        host_desc.Device                   = nullptr;
        host_desc.CompressionFormat        = DSTORAGE_COMPRESSION_FORMAT_ZSTD;
        host_desc.UsesGaclShuffleTransform = FALSE;
        if (FAILED(ds_factory->CreateQueue1(&host_desc, IID_PPV_ARGS(&ds_host_queue))) ||
            !ds_host_queue) {
            return false;
        }

        if (FAILED(ds_factory->CreateStatusArray(1, "NInferDS14HostStatus",
                                                 IID_PPV_ARGS(&host_status))) ||
            !host_status) {
            return false;
        }

        zstd_support = ds_device_queue->GetCompressionSupport(DSTORAGE_COMPRESSION_FORMAT_ZSTD);
        return true;
    }

    bool ensure_device_alive() {
        if (initialized.load(std::memory_order_acquire) && d3d12_device) {
            if (SUCCEEDED(d3d12_device->GetDeviceRemovedReason())) return true;
        }
        cleanup();
        if (!init_d3d12_and_fence() || !init_direct_storage()) {
            cleanup();
            return false;
        }
        initialized.store(true, std::memory_order_release);
        return true;
    }

    bool ensure_staging_vram() {
        if (staging_resource && d_staging_ptr) return true;
        const std::size_t aligned_bytes = (kStagingCapacityBytes + 65535ULL) & ~65535ULL;

        D3D12_HEAP_PROPERTIES heap_props{};
        heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;

        D3D12_RESOURCE_DESC res_desc{};
        res_desc.Dimension          = D3D12_RESOURCE_DIMENSION_BUFFER;
        res_desc.Alignment          = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        res_desc.Width              = aligned_bytes;
        res_desc.Height             = 1;
        res_desc.DepthOrArraySize   = 1;
        res_desc.MipLevels          = 1;
        res_desc.Format             = DXGI_FORMAT_UNKNOWN;
        res_desc.SampleDesc.Count   = 1;
        res_desc.Layout             = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        res_desc.Flags              = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (FAILED(d3d12_device->CreateCommittedResource(
                &heap_props, D3D12_HEAP_FLAG_SHARED, &res_desc, D3D12_RESOURCE_STATE_COMMON,
                nullptr, IID_PPV_ARGS(&staging_resource))) ||
            !staging_resource) {
            return false;
        }

        HANDLE shared_res = nullptr;
        if (FAILED(d3d12_device->CreateSharedHandle(staging_resource.Get(), nullptr, GENERIC_ALL,
                                                    nullptr, &shared_res)) ||
            !shared_res) {
            release_staging();
            return false;
        }

        cudaExternalMemoryHandleDesc mem_desc{};
        mem_desc.type                = cudaExternalMemoryHandleTypeD3D12Resource;
        mem_desc.handle.win32.handle = shared_res;
        mem_desc.size                = aligned_bytes;
        mem_desc.flags               = cudaExternalMemoryDedicated;
        const cudaError_t err1       = cudaImportExternalMemory(&cuda_ext_mem, &mem_desc);
        ::CloseHandle(shared_res);
        if (err1 != cudaSuccess) {
            release_staging();
            return false;
        }

        cudaExternalMemoryBufferDesc buf_desc{};
        buf_desc.offset = 0;
        buf_desc.size   = aligned_bytes;
        if (cudaExternalMemoryGetMappedBuffer(&d_staging_ptr, cuda_ext_mem, &buf_desc) !=
                cudaSuccess ||
            !d_staging_ptr) {
            release_staging();
            return false;
        }
        current_capacity = aligned_bytes;
        return true;
    }

    [[nodiscard]] std::size_t window_capacity() const noexcept {
        return current_capacity / kWindowCount;
    }

    void record_window_consumer(std::size_t w, cudaStream_t stream) noexcept {
        auto& win = windows[w];
        if (!win.consumer_event &&
            cudaEventCreateWithFlags(&win.consumer_event, cudaEventDisableTiming) != cudaSuccess) {
            win.consumer_event = nullptr;
            (void)cudaStreamSynchronize(stream);
            win.consumer_pending = false;
            return;
        }
        (void)cudaEventRecord(win.consumer_event, stream);
        win.consumer_pending = true;
    }

    bool wait_fence_value(std::uint64_t target) noexcept {
        if (!d3d12_fence || target == 0) return true;
        if (d3d12_fence->GetCompletedValue() >= target) return true;
        HANDLE event = ::CreateEventExW(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
        if (event && FAILED(d3d12_fence->SetEventOnCompletion(target, event))) {
            ::CloseHandle(event);
            event = nullptr;
        }
        bool completed = false;
        for (;;) {
            if (d3d12_fence->GetCompletedValue() >= target) {
                completed = true;
                break;
            }
            if (d3d12_device && FAILED(d3d12_device->GetDeviceRemovedReason())) break;
            if (event)
                ::WaitForSingleObject(event, 1000);
            else
                ::Sleep(1);
        }
        if (event) ::CloseHandle(event);
        return completed;
    }

    bool sync_window(std::size_t w) noexcept {
        auto& win = windows[w];
        if (win.consumer_pending) {
            (void)cudaEventSynchronize(win.consumer_event);
            win.consumer_pending = false;
        }
        const bool ok = wait_fence_value(win.fence_value);
        win.fence_value = 0;
        return ok;
    }

    bool sync_all_windows() noexcept {
        bool ok = true;
        for (std::size_t w = 0; w < kWindowCount; ++w) {
            ok = sync_window(w) && ok;
        }
        return ok;
    }

    void release_staging() noexcept {
        (void)sync_all_windows();
        for (auto& win : windows) win.in_use = false;
        if (cuda_ext_mem) {
            (void)cudaDestroyExternalMemory(cuda_ext_mem);
            cuda_ext_mem = nullptr;
        }
        d_staging_ptr = nullptr;
        staging_resource.Reset();
        current_capacity = 0;
    }

    void cleanup() noexcept {
        initialized.store(false, std::memory_order_release);
        if (ds_device_queue) ds_device_queue->Close();
        if (ds_memory_to_device_queue) ds_memory_to_device_queue->Close();
        if (ds_host_queue) ds_host_queue->Close();
        for (auto& [path, file] : open_files) {
            if (file) file->Close();
        }
        open_files.clear();
        release_staging();
        for (auto& win : windows) {
            if (win.consumer_event) {
                (void)cudaEventDestroy(win.consumer_event);
                win.consumer_event = nullptr;
            }
            win.consumer_pending = false;
            win.fence_value      = 0;
            win.in_use           = false;
        }
        if (cuda_fence_sem) {
            (void)cudaDestroyExternalSemaphore(cuda_fence_sem);
            cuda_fence_sem = nullptr;
        }
        zstd_codec.Reset();
        host_status.Reset();
        ds_device_queue.Reset();
        ds_memory_to_device_queue.Reset();
        ds_host_queue.Reset();
        ds_factory.Reset();
        d3d12_fence.Reset();
        d3d12_device.Reset();
        dxgi_factory.Reset();
        fence_value = 0;
    }

    IDStorageFile* get_or_open_file(const std::filesystem::path& path) {
        const std::wstring wpath = path.wstring();
        if (const auto it = open_files.find(wpath); it != open_files.end()) {
            return it->second.Get();
        }
        ComPtr<IDStorageFile> file;
        if (FAILED(ds_factory->OpenFile(wpath.c_str(), IID_PPV_ARGS(&file))) || !file) {
            return nullptr;
        }
        IDStorageFile* raw = file.Get();
        open_files.emplace(wpath, std::move(file));
        return raw;
    }
};

DirectStorage14Engine& DirectStorage14Engine::instance() {
    static DirectStorage14Engine engine;
    return engine;
}

DirectStorage14Engine::DirectStorage14Engine() : impl_(std::make_unique<Impl>()) {
    (void)impl_->init_zstd_codec();
    if (!impl_->init_d3d12_and_fence() || !impl_->init_direct_storage()) {
        // Keep the standalone CPU Zstd codec alive even if GPU DirectStorage/D3D12 init fails.
        auto kept_codec = std::move(impl_->zstd_codec);
        impl_->cleanup();
        impl_->zstd_codec = std::move(kept_codec);
        return;
    }
    impl_->initialized.store(true, std::memory_order_release);
    std::cerr << "[info] ninfer: [directstorage] initialized DirectStorage 1.4.0 (sdk="
              << DSTORAGE_SDK_VERSION
              << ", gpu_zstd="
              << ((impl_->zstd_support &
                   (DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED |
                    DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK)) != 0
                      ? "on"
                      : "cpu-fallback")
              << ")\n";
}

DirectStorage14Engine::~DirectStorage14Engine() = default;

bool DirectStorage14Engine::available() const noexcept {
    return impl_->initialized.load(std::memory_order_acquire);
}

DirectStorage14Capabilities DirectStorage14Engine::capabilities() const noexcept {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const auto s = impl_->zstd_support;
    return DirectStorage14Capabilities{
        .initialized               = impl_->initialized.load(std::memory_order_acquire),
        .zstd_gpu_supported        = (s & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED) != 0,
        .zstd_gpu_fallback_shader  = (s & DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK) != 0,
        .zstd_cpu_fallback         = (s & DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK) != 0,
        .sdk_version               = DSTORAGE_SDK_VERSION,
        .staging_capacity_bytes    = impl_->current_capacity,
    };
}

bool DirectStorage14Engine::prepare_device_staging() {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire)) return false;
    return impl_->ensure_device_alive() && impl_->ensure_staging_vram();
}

void DirectStorage14Engine::release_device_resources() noexcept {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    for (auto& [path, file] : impl_->open_files) {
        if (file) file->Close();
    }
    impl_->open_files.clear();
    impl_->release_staging();
}

void DirectStorage14Engine::close_file(const std::filesystem::path& path) {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const auto it = impl_->open_files.find(path.wstring());
    if (it != impl_->open_files.end()) {
        if (it->second) it->second->Close();
        impl_->open_files.erase(it);
    }
}

bool DirectStorage14Engine::compress_zstd(std::span<const std::byte> src,
                                          std::vector<std::byte>& out_compressed) {
    if (!impl_->zstd_codec || src.empty()) return false;
    std::lock_guard<std::mutex> lock(impl_->codec_mutex);
    const std::size_t bound = impl_->zstd_codec->CompressBufferBound(src.size());
    out_compressed.resize(bound);
    std::size_t written = 0;
    const HRESULT hr    = impl_->zstd_codec->CompressBuffer(
        src.data(), src.size(), DSTORAGE_COMPRESSION_FASTEST, out_compressed.data(),
        out_compressed.size(), &written);
    if (FAILED(hr) || written == 0 || written >= src.size()) {
        out_compressed.clear();
        return false;
    }
    out_compressed.resize(written);
    return true;
}

bool DirectStorage14Engine::decompress_zstd_cpu(std::span<const std::byte> src,
                                                std::span<std::byte> dst) {
    if (!impl_->zstd_codec || src.empty() || dst.empty()) {
        std::cerr << "[warning] ninfer: [directstorage] decompress_zstd_cpu precheck failed (codec="
                  << (impl_->zstd_codec ? 1 : 0) << ", src=" << src.size()
                  << ", dst=" << dst.size() << ")\n";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->codec_mutex);
    std::size_t written = 0;
    const HRESULT hr    = impl_->zstd_codec->DecompressBuffer(src.data(), src.size(), dst.data(),
                                                              dst.size(), &written);
    if (FAILED(hr) || written != dst.size()) {
        std::cerr << "[warning] ninfer: [directstorage] DecompressBuffer failed hr=0x" << std::hex
                  << static_cast<unsigned long>(hr) << std::dec << " written=" << written
                  << " expected=" << dst.size() << " src=" << src.size() << "\n";
        return false;
    }
    return true;
}

DirectStorageStatus DirectStorage14Engine::submit_device_batch(
    std::span<const std::filesystem::path> files, std::span<const DirectStorageSegment> segments,
    std::size_t first_segment, DirectStorageDeviceWave& out_wave, std::size_t& out_next_segment) {
    out_wave         = {};
    out_next_segment = first_segment;

    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) || segments.empty() || files.empty() ||
        first_segment >= segments.size()) {
        return DirectStorageStatus::Unavailable;
    }
    if (!impl_->ensure_device_alive() || !impl_->ensure_staging_vram()) {
        return DirectStorageStatus::Unavailable;
    }

    const std::size_t win_cap = impl_->window_capacity();
    if (win_cap == 0) return DirectStorageStatus::Unavailable;

    std::optional<std::size_t> chosen;
    for (std::size_t k = 0; k < Impl::kWindowCount; ++k) {
        const std::size_t candidate = (impl_->next_window + k) % Impl::kWindowCount;
        if (!impl_->windows[candidate].in_use) {
            chosen = candidate;
            break;
        }
    }
    if (!chosen) return DirectStorageStatus::Unavailable;

    const std::size_t w          = *chosen;
    const std::size_t win_offset = w * win_cap;

    // Validate segments for this wave first so open handles and window state stay clean on error.
    std::vector<IDStorageFile*> ds_files(files.size(), nullptr);
    std::vector<std::size_t> offsets;
    offsets.reserve(std::min<std::size_t>(segments.size() - first_segment, 4096));

    std::size_t batch_bytes = 0;
    std::size_t end         = first_segment;
    while (end < segments.size()) {
        const auto& seg               = segments[end];
        const std::uint32_t dst_bytes = seg.uncompressed_bytes ? seg.uncompressed_bytes : seg.source_bytes;
        if (seg.file_index >= files.size() || seg.source_bytes == 0 ||
            seg.source_bytes > kMaxRequestBytes || dst_bytes == 0 || dst_bytes > win_cap) {
            return DirectStorageStatus::Unavailable;
        }
        if (batch_bytes + dst_bytes > win_cap) break;
        if ((end - first_segment) >= (DSTORAGE_MAX_QUEUE_CAPACITY - 2U)) break;
        if (!ds_files[seg.file_index]) {
            ds_files[seg.file_index] = impl_->get_or_open_file(files[seg.file_index]);
            if (!ds_files[seg.file_index]) return DirectStorageStatus::OpenFailed;
        }
        offsets.push_back(batch_bytes);
        batch_bytes += dst_bytes;
        ++end;
    }
    if (end == first_segment) return DirectStorageStatus::Unavailable;

    // Wait ONLY for any prior consumer/DMA on this selected half-buffer before reusing it.
    if (!impl_->sync_window(w)) return DirectStorageStatus::ReadFailed;

    for (std::size_t i = first_segment; i < end; ++i) {
        const auto& seg               = segments[i];
        const std::uint32_t dst_bytes = seg.uncompressed_bytes ? seg.uncompressed_bytes : seg.source_bytes;
        DSTORAGE_REQUEST req{};
        req.Options.CompressionFormat   = to_ds_format(seg.compression);
        req.Options.GaclTransformType   = DSTORAGE_GACL_SHUFFLE_TRANSFORM_NONE;
        req.Options.SourceType          = DSTORAGE_REQUEST_SOURCE_FILE;
        req.Options.DestinationType     = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        req.Source.File.Source          = ds_files[seg.file_index];
        req.Source.File.Offset          = seg.file_offset;
        req.Source.File.Size            = seg.source_bytes;
        req.Destination.Buffer.Resource = impl_->staging_resource.Get();
        req.Destination.Buffer.Offset   = win_offset + offsets[i - first_segment];
        req.Destination.Buffer.Size     = dst_bytes;
        req.UncompressedSize            = dst_bytes;
        impl_->ds_device_queue->EnqueueRequest(&req);
    }

    const std::uint64_t signal_val = ++impl_->fence_value;
    impl_->ds_device_queue->EnqueueSignal(impl_->d3d12_fence.Get(), signal_val);
    impl_->ds_device_queue->Submit();

    impl_->windows[w].in_use      = true;
    impl_->windows[w].fence_value = signal_val;
    impl_->next_window            = (w + 1) % Impl::kWindowCount;

    out_wave.window_index    = w;
    out_wave.window_offset   = win_offset;
    out_wave.first_segment   = first_segment;
    out_wave.fence_value     = signal_val;
    out_wave.segment_offsets = std::move(offsets);
    out_wave.active          = true;
    out_next_segment         = end;
    return DirectStorageStatus::Ok;
}

DirectStorageStatus DirectStorage14Engine::finish_device_batch(
    DirectStorageDeviceWave& wave, cudaStream_t stream,
    const DirectStorageDeviceBatchConsumer& consumer) {
    if (!wave.active) return DirectStorageStatus::Unavailable;

    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) ||
        wave.window_index >= Impl::kWindowCount || !impl_->d_staging_ptr) {
        abort_device_batch(wave);
        return DirectStorageStatus::Unavailable;
    }

    const std::size_t w      = wave.window_index;
    const std::byte* base    = static_cast<const std::byte*>(impl_->d_staging_ptr) + wave.window_offset;

    cudaExternalSemaphoreWaitParams wait_params{};
    wait_params.params.fence.value = wave.fence_value;
    if (cudaWaitExternalSemaphoresAsync(&impl_->cuda_fence_sem, &wait_params, 1, stream) !=
        cudaSuccess) {
        (void)impl_->wait_fence_value(wave.fence_value);
        impl_->windows[w].in_use      = false;
        impl_->windows[w].fence_value = 0;
        wave.active                   = false;
        return DirectStorageStatus::ReadFailed;
    }

    const bool ok = consumer(base, wave.first_segment, wave.segment_offsets);
    impl_->record_window_consumer(w, stream);
    impl_->windows[w].in_use = false;
    wave.active              = false;

    DSTORAGE_ERROR_RECORD err{};
    impl_->ds_device_queue->RetrieveErrorRecord(&err);
    if (err.FailureCount > 0) {
        std::cerr << "[warn] ninfer: [directstorage] device queue error count="
                  << err.FailureCount << " hr=0x" << std::hex << err.FirstFailure.HResult
                  << std::dec << "\n";
        return DirectStorageStatus::ReadFailed;
    }

    return ok ? DirectStorageStatus::Ok : DirectStorageStatus::ConsumerRejected;
}

void DirectStorage14Engine::abort_device_batch(DirectStorageDeviceWave& wave) noexcept {
    if (!wave.active) return;
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (wave.window_index < Impl::kWindowCount) {
        (void)impl_->sync_window(wave.window_index);
        impl_->windows[wave.window_index].in_use = false;
    }
    wave.active = false;
}

DirectStorageStatus DirectStorage14Engine::stream_to_device(
    std::span<const std::filesystem::path> files, std::span<const DirectStorageSegment> segments,
    cudaStream_t stream, const DirectStorageDeviceBatchConsumer& consumer) {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) || segments.empty() || files.empty()) {
        return DirectStorageStatus::Unavailable;
    }

    if (!impl_->ensure_device_alive() || !impl_->ensure_staging_vram()) {
        return DirectStorageStatus::Unavailable;
    }

    DSTORAGE_ERROR_RECORD stale{};
    impl_->ds_device_queue->RetrieveErrorRecord(&stale);

    DirectStorageDeviceWave current{};
    std::size_t next_segment = 0;
    DirectStorageStatus st   = submit_device_batch(files, segments, 0, current, next_segment);
    if (st != DirectStorageStatus::Ok) return st;

    while (current.active) {
        DirectStorageDeviceWave next{};
        std::size_t after_next = next_segment;
        if (next_segment < segments.size()) {
            st = submit_device_batch(files, segments, next_segment, next, after_next);
            if (st != DirectStorageStatus::Ok) {
                abort_device_batch(current);
                (void)impl_->sync_all_windows();
                return st;
            }
        }

        st = finish_device_batch(current, stream, consumer);
        if (st != DirectStorageStatus::Ok) {
            abort_device_batch(next);
            (void)impl_->sync_all_windows();
            return st;
        }

        current      = std::move(next);
        next_segment = after_next;
    }

    if (!impl_->sync_all_windows()) return DirectStorageStatus::ReadFailed;
    return DirectStorageStatus::Ok;
}

DirectStorageStatus DirectStorage14Engine::read_to_host(std::span<const std::filesystem::path> files,
                                                        std::span<const DirectStorageHostRead> reads) {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) || reads.empty() || files.empty()) {
        return DirectStorageStatus::Unavailable;
    }
    if (!impl_->ensure_device_alive()) return DirectStorageStatus::Unavailable;

    std::vector<IDStorageFile*> ds_files(files.size(), nullptr);
    for (const auto& r : reads) {
        const std::uint32_t dst_bytes = r.uncompressed_bytes ? r.uncompressed_bytes : r.source_bytes;
        if (r.file_index >= files.size() || !r.destination || r.source_bytes == 0 ||
            dst_bytes == 0) {
            return DirectStorageStatus::Unavailable;
        }
        if (!ds_files[r.file_index]) {
            ds_files[r.file_index] = impl_->get_or_open_file(files[r.file_index]);
            if (!ds_files[r.file_index]) return DirectStorageStatus::OpenFailed;
        }
    }

    DSTORAGE_ERROR_RECORD stale{};
    impl_->ds_host_queue->RetrieveErrorRecord(&stale);

    const std::size_t batch_cap = DSTORAGE_MAX_QUEUE_CAPACITY - 1U;
    for (std::size_t first = 0; first < reads.size(); first += batch_cap) {
        const std::size_t end = std::min(reads.size(), first + batch_cap);
        for (std::size_t i = first; i < end; ++i) {
            const auto& r                 = reads[i];
            const std::uint32_t dst_bytes = r.uncompressed_bytes ? r.uncompressed_bytes : r.source_bytes;
            DSTORAGE_REQUEST req{};
            req.Options.CompressionFormat  = to_ds_format(r.compression);
            req.Options.GaclTransformType  = DSTORAGE_GACL_SHUFFLE_TRANSFORM_NONE;
            req.Options.SourceType         = DSTORAGE_REQUEST_SOURCE_FILE;
            req.Options.DestinationType    = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            req.Source.File.Source         = ds_files[r.file_index];
            req.Source.File.Offset         = r.file_offset;
            req.Source.File.Size           = r.source_bytes;
            req.Destination.Memory.Buffer  = r.destination;
            req.Destination.Memory.Size    = dst_bytes;
            req.UncompressedSize           = dst_bytes;
            impl_->ds_host_queue->EnqueueRequest(&req);
        }
        impl_->ds_host_queue->EnqueueStatus(impl_->host_status.Get(), 0);
        impl_->ds_host_queue->Submit();
        while (!impl_->host_status->IsComplete(0)) {
            ::SwitchToThread();
        }
        if (FAILED(impl_->host_status->GetHResult(0))) {
            DSTORAGE_ERROR_RECORD err{};
            impl_->ds_host_queue->RetrieveErrorRecord(&err);
            return DirectStorageStatus::ReadFailed;
        }
    }
    return DirectStorageStatus::Ok;
}

DirectStorageStatus DirectStorage14Engine::decompress_memory_to_device(
    std::span<const std::byte> compressed, std::uint32_t uncompressed_bytes, cudaStream_t stream,
    const std::function<bool(const std::byte* d_staging)>& consumer) {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) || !impl_->ds_memory_to_device_queue ||
        compressed.empty() || uncompressed_bytes == 0 ||
        compressed.size() > kMaxRequestBytes) {
        return DirectStorageStatus::Unavailable;
    }

    (void)impl_->sync_all_windows();
    if (!impl_->ensure_device_alive() || !impl_->ensure_staging_vram() ||
        uncompressed_bytes > impl_->current_capacity) {
        return DirectStorageStatus::Unavailable;
    }

    DSTORAGE_REQUEST req{};
    req.Options.CompressionFormat   = DSTORAGE_COMPRESSION_FORMAT_ZSTD;
    req.Options.GaclTransformType   = DSTORAGE_GACL_SHUFFLE_TRANSFORM_NONE;
    req.Options.SourceType          = DSTORAGE_REQUEST_SOURCE_MEMORY;
    req.Options.DestinationType     = DSTORAGE_REQUEST_DESTINATION_BUFFER;
    req.Source.Memory.Source        = compressed.data();
    req.Source.Memory.Size          = static_cast<UINT32>(compressed.size());
    req.Destination.Buffer.Resource = impl_->staging_resource.Get();
    req.Destination.Buffer.Offset   = 0;
    req.Destination.Buffer.Size     = uncompressed_bytes;
    req.UncompressedSize            = uncompressed_bytes;

    impl_->ds_memory_to_device_queue->EnqueueRequest(&req);
    const std::uint64_t signal_val = ++impl_->fence_value;
    impl_->ds_memory_to_device_queue->EnqueueSignal(impl_->d3d12_fence.Get(), signal_val);
    impl_->ds_memory_to_device_queue->Submit();

    impl_->windows[0].fence_value = signal_val;
    cudaExternalSemaphoreWaitParams wait_params{};
    wait_params.params.fence.value = signal_val;
    if (cudaWaitExternalSemaphoresAsync(&impl_->cuda_fence_sem, &wait_params, 1, stream) !=
        cudaSuccess) {
        (void)impl_->wait_fence_value(signal_val);
        impl_->windows[0].fence_value = 0;
        return DirectStorageStatus::ReadFailed;
    }

    const bool ok = consumer(static_cast<const std::byte*>(impl_->d_staging_ptr));
    impl_->record_window_consumer(0, stream);
    if (!impl_->sync_window(0)) return DirectStorageStatus::ReadFailed;

    DSTORAGE_ERROR_RECORD err{};
    impl_->ds_memory_to_device_queue->RetrieveErrorRecord(&err);
    if (err.FailureCount > 0) return DirectStorageStatus::ReadFailed;
    return ok ? DirectStorageStatus::Ok : DirectStorageStatus::ConsumerRejected;
}

} // namespace ninfer::io

#endif // _WIN32
