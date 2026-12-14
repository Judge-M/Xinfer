#include "core/vmm_buffer.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

struct VmmFns {
    CUresult(CUDAAPI* device_get)(CUdevice*, int)                                            = nullptr;
    CUresult(CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice)                         = nullptr;
    CUresult(CUDAAPI* granularity)(std::size_t*, const CUmemAllocationProp*,
                                   CUmemAllocationGranularity_flags)                         = nullptr;
    CUresult(CUDAAPI* reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                               unsigned long long)                                           = nullptr;
    CUresult(CUDAAPI* address_free)(CUdeviceptr, std::size_t)                                = nullptr;
    CUresult(CUDAAPI* create)(CUmemGenericAllocationHandle*, std::size_t,
                              const CUmemAllocationProp*, unsigned long long)                = nullptr;
    CUresult(CUDAAPI* release)(CUmemGenericAllocationHandle)                                 = nullptr;
    CUresult(CUDAAPI* map)(CUdeviceptr, std::size_t, std::size_t,
                           CUmemGenericAllocationHandle, unsigned long long)                 = nullptr;
    CUresult(CUDAAPI* unmap)(CUdeviceptr, std::size_t)                                       = nullptr;
    CUresult(CUDAAPI* set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                  std::size_t)                                               = nullptr;
    CUresult(CUDAAPI* error_name)(CUresult, const char**)                                    = nullptr;
    bool ok                                                                                  = false;
};

template <class Fn>
bool load_entry(const char* name, Fn& out) noexcept {
    void* ptr                         = nullptr;
    cudaDriverEntryPointQueryResult q = {};
#if CUDART_VERSION >= 12050
    const cudaError_t err =
        cudaGetDriverEntryPointByVersion(name, &ptr, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t err = cudaGetDriverEntryPoint(name, &ptr, cudaEnableDefault, &q);
#endif
    if (err != cudaSuccess || q != cudaDriverEntryPointSuccess || ptr == nullptr) {
        (void)cudaGetLastError();
        return false;
    }
    out = reinterpret_cast<Fn>(ptr);
    return true;
}

const VmmFns& vmm_fns() noexcept {
    static const VmmFns fns = [] {
        VmmFns x;
        x.ok = load_entry("cuDeviceGet", x.device_get) &&
               load_entry("cuDeviceGetAttribute", x.attribute) &&
               load_entry("cuMemGetAllocationGranularity", x.granularity) &&
               load_entry("cuMemAddressReserve", x.reserve) &&
               load_entry("cuMemAddressFree", x.address_free) &&
               load_entry("cuMemCreate", x.create) &&
               load_entry("cuMemRelease", x.release) &&
               load_entry("cuMemMap", x.map) &&
               load_entry("cuMemUnmap", x.unmap) &&
               load_entry("cuMemSetAccess", x.set_access);
        (void)load_entry("cuGetErrorName", x.error_name);
        return x;
    }();
    return fns;
}

const char* cu_error_name(CUresult r) noexcept {
    const char* name = nullptr;
    const auto& f    = vmm_fns();
    return f.error_name && f.error_name(r, &name) == CUDA_SUCCESS && name ? name : "CUDA_ERROR";
}

CUmemAllocationProp make_prop(int device_id) noexcept {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device_id;
    return prop;
}

std::size_t round_up(std::size_t value, std::size_t step) noexcept {
    if (step == 0) return value;
    return ((value + step - 1) / step) * step;
}

} // namespace

struct VmmBuffer::Impl {
    struct Segment {
        std::size_t offset                 = 0;
        std::size_t bytes                  = 0;
        CUmemGenericAllocationHandle handle = 0;
        bool mapped                        = false;
    };

    CUdeviceptr base = 0;
    CUmemAllocationProp prop{};
    CUmemAccessDesc access{};
    std::vector<Segment> fixed_segments;
    std::vector<Segment> tail_segments;
};

bool VmmBuffer::is_supported(Device device) noexcept {
    const auto& f = vmm_fns();
    if (!f.ok || device.type() != DeviceType::CUDA) return false;
    CudaDeviceScope scope(device);
    int supported = 0;
    CUdevice cu   = 0;
    return f.device_get(&cu, device.index()) == CUDA_SUCCESS &&
           f.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) ==
               CUDA_SUCCESS &&
           supported != 0;
}

std::size_t VmmBuffer::granularity(Device device) noexcept {
    const auto& f = vmm_fns();
    if (!f.ok || device.type() != DeviceType::CUDA) return 0;
    CudaDeviceScope scope(device);
    const auto prop = make_prop(device.index());
    std::size_t g   = 0;
    if (f.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return g;
}

VmmBuffer::VmmBuffer() noexcept = default;

VmmBuffer::VmmBuffer(Device device, std::size_t virtual_bytes, std::size_t fixed_bytes,
                     std::size_t segment_bytes)
    : device_(device) {
    if (virtual_bytes == 0) return;
    if (!is_supported(device))
        throw std::runtime_error("CUDA virtual memory management is unsupported on this device");
    const std::size_t gran = granularity(device);
    if (gran == 0) throw std::runtime_error("CUDA VMM returned zero allocation granularity");

    segment_bytes_ = round_up(std::max(segment_bytes, gran), gran);
    fixed_bytes_   = std::min(round_up(fixed_bytes, gran), round_up(virtual_bytes, gran));
    virtual_bytes_ = std::max(fixed_bytes_, round_up(virtual_bytes, gran));

    CudaDeviceScope scope(device);
    const auto& f = vmm_fns();
    impl_         = std::make_unique<Impl>();
    impl_->prop   = make_prop(device.index());
    impl_->access.location = impl_->prop.location;
    impl_->access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    const CUresult res_err = f.reserve(&impl_->base, virtual_bytes_, gran, 0, 0);
    if (res_err != CUDA_SUCCESS) {
        impl_.reset();
        throw DeviceAllocationError("cuMemAddressReserve", virtual_bytes_);
    }
    data_ = reinterpret_cast<void*>(impl_->base);

    const auto map_segment = [&](Impl::Segment& seg) {
        CUresult err = f.create(&seg.handle, seg.bytes, &impl_->prop, 0);
        if (err == CUDA_ERROR_OUT_OF_MEMORY) throw DeviceAllocationError("cuMemCreate", seg.bytes);
        if (err != CUDA_SUCCESS)
            throw std::runtime_error(std::string("cuMemCreate failed: ") + cu_error_name(err));
        err = f.map(impl_->base + seg.offset, seg.bytes, 0, seg.handle, 0);
        if (err != CUDA_SUCCESS) {
            (void)f.release(seg.handle);
            seg.handle = 0;
            throw std::runtime_error(std::string("cuMemMap failed: ") + cu_error_name(err));
        }
        err = f.set_access(impl_->base + seg.offset, seg.bytes, &impl_->access, 1);
        if (err != CUDA_SUCCESS) {
            (void)f.unmap(impl_->base + seg.offset, seg.bytes);
            (void)f.release(seg.handle);
            seg.handle = 0;
            throw std::runtime_error(std::string("cuMemSetAccess failed: ") + cu_error_name(err));
        }
        seg.mapped = true;
        mapped_bytes_ += seg.bytes;
    };

    try {
        if (fixed_bytes_ > 0) {
            Impl::Segment seg{.offset = 0, .bytes = fixed_bytes_};
            map_segment(seg);
            impl_->fixed_segments.push_back(seg);
        }
        for (std::size_t off = fixed_bytes_; off < virtual_bytes_; off += segment_bytes_) {
            const std::size_t seg_bytes = std::min(segment_bytes_, virtual_bytes_ - off);
            Impl::Segment seg{.offset = off, .bytes = seg_bytes};
            map_segment(seg);
            impl_->tail_segments.push_back(seg);
        }
    } catch (...) {
        release();
        throw;
    }
}

void VmmBuffer::release() noexcept {
    if (!impl_) return;
    try {
        CudaDeviceScope scope(device_);
        const auto& f = vmm_fns();
        for (auto& seg : impl_->tail_segments) {
            if (seg.mapped) {
                (void)f.unmap(impl_->base + seg.offset, seg.bytes);
                (void)f.release(seg.handle);
                seg.mapped = false;
                seg.handle = 0;
            }
        }
        for (auto& seg : impl_->fixed_segments) {
            if (seg.mapped) {
                (void)f.unmap(impl_->base + seg.offset, seg.bytes);
                (void)f.release(seg.handle);
                seg.mapped = false;
                seg.handle = 0;
            }
        }
        if (impl_->base) (void)f.address_free(impl_->base, virtual_bytes_);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA VMM cleanup failed: %s\n", e.what());
    }
    impl_.reset();
    data_          = nullptr;
    virtual_bytes_ = 0;
    fixed_bytes_   = 0;
    segment_bytes_ = 0;
    mapped_bytes_  = 0;
}

VmmBuffer::~VmmBuffer() { release(); }

VmmBuffer::VmmBuffer(VmmBuffer&& other) noexcept
    : impl_(std::move(other.impl_)), data_(std::exchange(other.data_, nullptr)),
      virtual_bytes_(std::exchange(other.virtual_bytes_, 0)),
      fixed_bytes_(std::exchange(other.fixed_bytes_, 0)),
      segment_bytes_(std::exchange(other.segment_bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)), device_(other.device_) {}

VmmBuffer& VmmBuffer::operator=(VmmBuffer&& other) noexcept {
    if (this != &other) {
        release();
        impl_          = std::move(other.impl_);
        data_          = std::exchange(other.data_, nullptr);
        virtual_bytes_ = std::exchange(other.virtual_bytes_, 0);
        fixed_bytes_   = std::exchange(other.fixed_bytes_, 0);
        segment_bytes_ = std::exchange(other.segment_bytes_, 0);
        mapped_bytes_  = std::exchange(other.mapped_bytes_, 0);
        device_        = other.device_;
    }
    return *this;
}

std::size_t VmmBuffer::shrink(std::size_t keep_bytes) {
    if (!impl_) return 0;
    const std::size_t floor_bytes = std::max(fixed_bytes_, keep_bytes);
    CudaDeviceScope scope(device_);
    const auto& f = vmm_fns();
    for (auto it = impl_->tail_segments.rbegin(); it != impl_->tail_segments.rend(); ++it) {
        auto& seg = *it;
        if (!seg.mapped) continue;
        if (seg.offset < floor_bytes) break;
        (void)f.unmap(impl_->base + seg.offset, seg.bytes);
        (void)f.release(seg.handle);
        seg.mapped = false;
        seg.handle = 0;
        mapped_bytes_ -= seg.bytes;
    }
    return mapped_bytes_;
}

std::size_t VmmBuffer::grow(std::size_t target_bytes) {
    if (!impl_) return 0;
    const std::size_t goal = std::min(virtual_bytes_, target_bytes);
    CudaDeviceScope scope(device_);
    const auto& f = vmm_fns();
    for (auto& seg : impl_->tail_segments) {
        if (seg.offset >= goal) break;
        if (seg.mapped) continue;
        CUresult err = f.create(&seg.handle, seg.bytes, &impl_->prop, 0);
        if (err == CUDA_ERROR_OUT_OF_MEMORY) break;
        if (err != CUDA_SUCCESS)
            throw std::runtime_error(std::string("cuMemCreate grow failed: ") + cu_error_name(err));
        err = f.map(impl_->base + seg.offset, seg.bytes, 0, seg.handle, 0);
        if (err != CUDA_SUCCESS) {
            (void)f.release(seg.handle);
            seg.handle = 0;
            throw std::runtime_error(std::string("cuMemMap grow failed: ") + cu_error_name(err));
        }
        err = f.set_access(impl_->base + seg.offset, seg.bytes, &impl_->access, 1);
        if (err != CUDA_SUCCESS) {
            (void)f.unmap(impl_->base + seg.offset, seg.bytes);
            (void)f.release(seg.handle);
            seg.handle = 0;
            throw std::runtime_error(std::string("cuMemSetAccess grow failed: ") +
                                     cu_error_name(err));
        }
        seg.mapped = true;
        mapped_bytes_ += seg.bytes;
    }
    return mapped_bytes_;
}

} // namespace ninfer
