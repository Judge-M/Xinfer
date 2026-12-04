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
#    include <atomic>
#    include <cstring>
#    include <iostream>
#    include <mutex>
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

    cudaExternalMemory_t cuda_ext_mem = nullptr;
    cudaExternalSemaphore_t cuda_fence_sem = nullptr;
    void* d_staging_ptr = nullptr;
    cudaEvent_t consumer_event = nullptr;
    bool consumer_pending = false;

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

    void record_consumer(cudaStream_t stream) noexcept {
        if (!consumer_event &&
            cudaEventCreateWithFlags(&consumer_event, cudaEventDisableTiming) != cudaSuccess) {
            consumer_event = nullptr;
            (void)cudaStreamSynchronize(stream);
            consumer_pending = false;
            return;
        }
        (void)cudaEventRecord(consumer_event, stream);
        consumer_pending = true;
    }

    void sync_last_consumer() noexcept {
        if (!consumer_pending) return;
        (void)cudaEventSynchronize(consumer_event);
        consumer_pending = false;
    }

    bool wait_fence_on_cpu() noexcept {
        if (!d3d12_fence || fence_value == 0) return true;
        HANDLE event = ::CreateEventExW(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
        if (event && FAILED(d3d12_fence->SetEventOnCompletion(fence_value, event))) {
            ::CloseHandle(event);
            event = nullptr;
        }
        bool completed = false;
        for (;;) {
            if (d3d12_fence->GetCompletedValue() >= fence_value) {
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

    void release_staging() noexcept {
        sync_last_consumer();
        (void)wait_fence_on_cpu();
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
        if (consumer_event) {
            (void)cudaEventDestroy(consumer_event);
            consumer_event = nullptr;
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

DirectStorageStatus DirectStorage14Engine::stream_to_device(
    std::span<const std::filesystem::path> files, std::span<const DirectStorageSegment> segments,
    cudaStream_t stream, const DirectStorageDeviceBatchConsumer& consumer) {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) || segments.empty() || files.empty()) {
        return DirectStorageStatus::Unavailable;
    }

    impl_->sync_last_consumer();
    if (!impl_->ensure_device_alive() || !impl_->ensure_staging_vram()) {
        return DirectStorageStatus::Unavailable;
    }

    std::vector<IDStorageFile*> ds_files(files.size(), nullptr);
    for (const auto& seg : segments) {
        const std::uint32_t dst_bytes = seg.uncompressed_bytes ? seg.uncompressed_bytes : seg.source_bytes;
        if (seg.file_index >= files.size() || seg.source_bytes == 0 ||
            seg.source_bytes > kMaxRequestBytes || dst_bytes == 0 ||
            dst_bytes > impl_->current_capacity) {
            return DirectStorageStatus::Unavailable;
        }
        if (!ds_files[seg.file_index]) {
            ds_files[seg.file_index] = impl_->get_or_open_file(files[seg.file_index]);
            if (!ds_files[seg.file_index]) return DirectStorageStatus::OpenFailed;
        }
    }

    DSTORAGE_ERROR_RECORD stale{};
    impl_->ds_device_queue->RetrieveErrorRecord(&stale);

    const std::byte* d_staging = static_cast<const std::byte*>(impl_->d_staging_ptr);
    std::vector<std::size_t> offsets;
    offsets.reserve(std::min<std::size_t>(segments.size(), 4096));

    DirectStorageStatus result = DirectStorageStatus::Ok;
    std::size_t first          = 0;
    while (first < segments.size()) {
        offsets.clear();
        std::size_t batch_bytes = 0;
        std::size_t end         = first;
        while (end < segments.size()) {
            const std::uint32_t dst_bytes =
                segments[end].uncompressed_bytes ? segments[end].uncompressed_bytes
                                                 : segments[end].source_bytes;
            if (batch_bytes + dst_bytes > impl_->current_capacity) break;
            if ((end - first) >= (DSTORAGE_MAX_QUEUE_CAPACITY - 2U)) break;
            offsets.push_back(batch_bytes);
            batch_bytes += dst_bytes;
            ++end;
        }
        if (end == first) {
            result = DirectStorageStatus::Unavailable;
            break;
        }

        for (std::size_t i = first; i < end; ++i) {
            const auto& seg               = segments[i];
            const std::uint32_t dst_bytes = seg.uncompressed_bytes ? seg.uncompressed_bytes
                                                                   : seg.source_bytes;
            DSTORAGE_REQUEST req{};
            req.Options.CompressionFormat = to_ds_format(seg.compression);
            req.Options.GaclTransformType = DSTORAGE_GACL_SHUFFLE_TRANSFORM_NONE;
            req.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_FILE;
            req.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_BUFFER;
            req.Source.File.Source        = ds_files[seg.file_index];
            req.Source.File.Offset        = seg.file_offset;
            req.Source.File.Size          = seg.source_bytes;
            req.Destination.Buffer.Resource = impl_->staging_resource.Get();
            req.Destination.Buffer.Offset   = offsets[i - first];
            req.Destination.Buffer.Size     = dst_bytes;
            req.UncompressedSize            = dst_bytes;
            impl_->ds_device_queue->EnqueueRequest(&req);
        }

        const std::uint64_t signal_val = ++impl_->fence_value;
        impl_->ds_device_queue->EnqueueSignal(impl_->d3d12_fence.Get(), signal_val);
        impl_->ds_device_queue->Submit();

        cudaExternalSemaphoreWaitParams wait_params{};
        wait_params.params.fence.value = signal_val;
        if (cudaWaitExternalSemaphoresAsync(&impl_->cuda_fence_sem, &wait_params, 1, stream) !=
            cudaSuccess) {
            (void)impl_->wait_fence_on_cpu();
            result = DirectStorageStatus::ReadFailed;
            break;
        }

        if (!consumer(d_staging, first, offsets)) {
            impl_->record_consumer(stream);
            result = DirectStorageStatus::ConsumerRejected;
            break;
        }

        impl_->record_consumer(stream);
        impl_->sync_last_consumer();
        if (!impl_->wait_fence_on_cpu()) {
            result = DirectStorageStatus::ReadFailed;
            break;
        }

        DSTORAGE_ERROR_RECORD err{};
        impl_->ds_device_queue->RetrieveErrorRecord(&err);
        if (err.FailureCount > 0) {
            std::cerr << "[warn] ninfer: [directstorage] device queue error count="
                      << err.FailureCount << " hr=0x" << std::hex << err.FirstFailure.HResult
                      << std::dec << "\n";
            result = DirectStorageStatus::ReadFailed;
            break;
        }

        first = end;
    }

    return result;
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

    impl_->sync_last_consumer();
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

    cudaExternalSemaphoreWaitParams wait_params{};
    wait_params.params.fence.value = signal_val;
    if (cudaWaitExternalSemaphoresAsync(&impl_->cuda_fence_sem, &wait_params, 1, stream) !=
        cudaSuccess) {
        (void)impl_->wait_fence_on_cpu();
        return DirectStorageStatus::ReadFailed;
    }

    const bool ok = consumer(static_cast<const std::byte*>(impl_->d_staging_ptr));
    impl_->record_consumer(stream);
    impl_->sync_last_consumer();
    if (!impl_->wait_fence_on_cpu()) return DirectStorageStatus::ReadFailed;

    DSTORAGE_ERROR_RECORD err{};
    impl_->ds_memory_to_device_queue->RetrieveErrorRecord(&err);
    if (err.FailureCount > 0) return DirectStorageStatus::ReadFailed;
    return ok ? DirectStorageStatus::Ok : DirectStorageStatus::ConsumerRejected;
}

} // namespace ninfer::io

#endif // _WIN32
