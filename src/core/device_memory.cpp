#include "core/device.h"
#include "core/platform.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <dxgi1_4.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
#if defined(_WIN32)
bool wddm_budget_disabled_by_env() noexcept {
    static const bool disabled = [] {
        const char* v = std::getenv("XINFER_WDDM_BUDGET");
        if (!v) v = std::getenv("STRATA_WDDM_BUDGET");
        return v != nullptr && std::atoi(v) == 0;
    }();
    return disabled;
}

void query_dxgi_vram(const cudaDeviceProp& props, DeviceMemorySnapshot& snapshot) noexcept {
    if (props.luidDeviceNodeMask == 0) return;
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    static HMODULE dxgi = ::LoadLibraryW(L"dxgi.dll");
    static auto create  = dxgi ? reinterpret_cast<CreateFactoryFn>(
                                    reinterpret_cast<void*>(::GetProcAddress(dxgi, "CreateDXGIFactory1")))
                               : nullptr;
    if (!create) return;
    IDXGIFactory4* factory = nullptr;
    if (FAILED(create(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
        return;
    }
    LUID luid{};
    std::memcpy(&luid, props.luid, sizeof(luid));
    IDXGIAdapter3* adapter = nullptr;
    if (SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3),
                                             reinterpret_cast<void**>(&adapter))) &&
        adapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            snapshot.dxgi_budget_bytes = static_cast<std::size_t>(info.Budget);
            snapshot.dxgi_usage_bytes  = static_cast<std::size_t>(info.CurrentUsage);
        }
        DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal{};
        if (SUCCEEDED(
                adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal))) {
            snapshot.dxgi_shared_usage_bytes = static_cast<std::size_t>(nonlocal.CurrentUsage);
        }
        adapter->Release();
    }
    factory->Release();
}

void query_nvml_free(const cudaDeviceProp& props, DeviceMemorySnapshot& snapshot) noexcept {
    struct MemoryV2 {
        unsigned version;
        unsigned long long total, reserved, free, used;
    };
    using InitFn     = int (*)();
    using ShutdownFn = int (*)();
    using ByPciFn    = int (*)(const char*, void**);
    using MemoryFn   = int (*)(void*, MemoryV2*);

    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    static HMODULE nvml     = ::LoadLibraryW(L"nvml.dll");
    static auto init        = nvml ? reinterpret_cast<InitFn>(reinterpret_cast<void*>(
                                  ::GetProcAddress(nvml, "nvmlInit_v2")))
                                   : nullptr;
    static auto shutdown    = nvml ? reinterpret_cast<ShutdownFn>(reinterpret_cast<void*>(
                                      ::GetProcAddress(nvml, "nvmlShutdown")))
                                   : nullptr;
    static auto by_pci      = nvml ? reinterpret_cast<ByPciFn>(reinterpret_cast<void*>(
                                    ::GetProcAddress(nvml, "nvmlDeviceGetHandleByPciBusId_v2")))
                                   : nullptr;
    static auto memory_info = nvml ? reinterpret_cast<MemoryFn>(reinterpret_cast<void*>(
                                         ::GetProcAddress(nvml, "nvmlDeviceGetMemoryInfo_v2")))
                                   : nullptr;
    if (!init || !shutdown || !by_pci || !memory_info) return;
    if (init() != 0) return;
    char bus[32];
    std::snprintf(bus, sizeof(bus), "%08x:%02x:%02x.0", props.pciDomainID, props.pciBusID,
                  props.pciDeviceID);
    void* dev = nullptr;
    if (by_pci(bus, &dev) == 0 && dev != nullptr) {
        MemoryV2 mem{};
        mem.version = static_cast<unsigned>(sizeof(MemoryV2)) | (2U << 24U);
        if (memory_info(dev, &mem) == 0) {
            snapshot.nvml_free_bytes = static_cast<std::size_t>(mem.free);
        }
    }
    (void)shutdown();
}
#endif

void read_system_memory(DeviceMemorySnapshot& snapshot) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!::GlobalMemoryStatusEx(&status)) {
        throw std::runtime_error("cannot read Windows system memory availability");
    }
    snapshot.system_available_bytes = static_cast<std::size_t>(status.ullAvailPhys);
    snapshot.system_total_bytes     = static_cast<std::size_t>(status.ullTotalPhys);
    const auto commit_avail         = static_cast<std::size_t>(status.ullAvailPageFile);
    const auto host_headroom        = std::min<std::size_t>(snapshot.system_total_bytes / 8, 2ULL << 30);
    const auto physical_cap =
        snapshot.system_total_bytes > host_headroom ? snapshot.system_total_bytes - host_headroom
                                                    : snapshot.system_total_bytes;
    snapshot.system_commit_available_bytes = std::min(commit_avail, physical_cap);
#else
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") snapshot.system_available_bytes = kib * 1024;
        if (key == "MemTotal:") snapshot.system_total_bytes = kib * 1024;
        if (snapshot.system_available_bytes && snapshot.system_total_bytes) return;
    }
    throw std::runtime_error("cannot read system memory availability");
#endif
}
} // namespace

DeviceMemorySnapshot device_memory_snapshot(Device device, bool allow_vram_past_budget) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
#if defined(_WIN32)
    if (!snapshot.shared_physical_memory) {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, device.index()) == cudaSuccess) {
            query_dxgi_vram(props, snapshot);
            query_nvml_free(props, snapshot);
            const bool enforce_budget = !allow_vram_past_budget && !wddm_budget_disabled_by_env();
            if (enforce_budget && snapshot.dxgi_budget_bytes > 0 &&
                snapshot.dxgi_budget_bytes < snapshot.total_bytes) {
                const std::size_t withheld = snapshot.total_bytes - snapshot.dxgi_budget_bytes;
                snapshot.cuda_free_bytes =
                    snapshot.cuda_free_bytes > withheld ? snapshot.cuda_free_bytes - withheld : 0;
                snapshot.wddm_budget_enforced = true;
            } else if (!enforce_budget && snapshot.nvml_free_bytes > 0 &&
                       snapshot.nvml_free_bytes < snapshot.cuda_free_bytes) {
                snapshot.cuda_free_bytes = snapshot.nvml_free_bytes;
            }
        }
    }
#else
    (void)allow_vram_past_budget;
#endif
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

} // namespace ninfer
