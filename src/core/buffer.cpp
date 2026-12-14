#include "core/buffer.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <psapi.h>
#endif

namespace ninfer {
namespace {

std::atomic<bool> g_lp_attempted{false};
std::atomic<bool> g_lp_granted{false};
std::atomic<std::size_t> g_lp_bytes{0};
std::atomic<unsigned long> g_lp_error{0};

#if defined(_WIN32)
std::mutex& working_set_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

bool enable_privilege(const wchar_t* name, unsigned long& error_out) noexcept {
    HANDLE token = nullptr;
    if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        error_out = ::GetLastError();
        return false;
    }
    TOKEN_PRIVILEGES priv{};
    priv.PrivilegeCount           = 1;
    priv.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    bool ok = ::LookupPrivilegeValueW(nullptr, name, &priv.Privileges[0].Luid) != FALSE;
    if (ok) {
        ::SetLastError(ERROR_SUCCESS);
        (void)::AdjustTokenPrivileges(token, FALSE, &priv, 0, nullptr, nullptr);
        error_out = ::GetLastError();
        ok        = error_out == ERROR_SUCCESS;
    } else {
        error_out = ::GetLastError();
    }
    ::CloseHandle(token);
    return ok;
}

bool ensure_lock_memory_privilege(unsigned long& error_out) noexcept {
    static std::once_flag once;
    static bool granted   = false;
    static unsigned long err = 0;
    std::call_once(once, [&] { granted = enable_privilege(L"SeLockMemoryPrivilege", err); });
    error_out = err;
    return granted;
}

void ensure_increase_ws_privilege() noexcept {
    static std::once_flag once;
    std::call_once(once, [] {
        unsigned long ignored = 0;
        (void)enable_privilege(L"SeIncreaseWorkingSetPrivilege", ignored);
    });
}

SIZE_T current_working_set() noexcept {
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    return ::GetProcessMemoryInfo(::GetCurrentProcess(), &counters, sizeof(counters))
               ? counters.WorkingSetSize
               : 0;
}

std::size_t lock_virtual_range(void* ptr, std::size_t bytes) noexcept {
    if (bytes < (1ULL << 20)) return 0;
    const std::lock_guard<std::mutex> lock(working_set_mutex());
    ensure_increase_ws_privilege();
    SIZE_T minimum = 0, maximum = 0;
    DWORD flags    = 0;
    if (!::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &minimum, &maximum, &flags)) return 0;
    constexpr SIZE_T kSlack  = SIZE_T{64} << 20;
    const SIZE_T grow        = static_cast<SIZE_T>(bytes) + (minimum == 0 ? kSlack : 0);
    const SIZE_T wanted      = minimum + grow;
    const SIZE_T new_maximum = std::max({maximum, wanted + kSlack, current_working_set() + kSlack});
    if (!::SetProcessWorkingSetSizeEx(::GetCurrentProcess(), wanted, new_maximum,
                                      QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
        return 0;
    }
    constexpr std::size_t kPiece = std::size_t{1} << 30;
    auto* base                   = static_cast<std::byte*>(ptr);
    for (std::size_t done = 0; done < bytes; done += kPiece) {
        if (!::VirtualLock(base + done, std::min(kPiece, bytes - done))) {
            (void)::VirtualUnlock(base, done);
            (void)::SetProcessWorkingSetSizeEx(::GetCurrentProcess(), minimum, maximum, flags);
            return 0;
        }
    }
    return grow;
}

void unlock_working_set(std::size_t raised) noexcept {
    if (raised == 0) return;
    const std::lock_guard<std::mutex> lock(working_set_mutex());
    SIZE_T minimum = 0, maximum = 0;
    DWORD flags    = 0;
    if (::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &minimum, &maximum, &flags) &&
        minimum > raised) {
        (void)::SetProcessWorkingSetSizeEx(::GetCurrentProcess(), minimum - raised, maximum, flags);
    }
}
#endif

} // namespace

HostLargePageStatus host_large_page_status() noexcept {
    return {g_lp_attempted.load(std::memory_order_relaxed),
            g_lp_granted.load(std::memory_order_relaxed),
            g_lp_bytes.load(std::memory_order_relaxed),
            g_lp_error.load(std::memory_order_relaxed)};
}

HostBuffer::HostBuffer(std::size_t bytes, std::size_t alignment)
    : bytes_(bytes), alignment_(alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("host alignment must be a nonzero power of two");
    }
    alignment_ = std::max(alignment, alignof(std::max_align_t));
    if (bytes == 0) return;

#if defined(_WIN32)
    const std::size_t large_page = ::GetLargePageMinimum();
    if (large_page != 0 && bytes >= large_page && alignment_ <= large_page) {
        g_lp_bytes.store(large_page, std::memory_order_relaxed);
        g_lp_attempted.store(true, std::memory_order_relaxed);
        unsigned long priv_err = 0;
        if (ensure_lock_memory_privilege(priv_err)) {
            const std::size_t rounded = (bytes + large_page - 1) / large_page * large_page;
            void* p = ::VirtualAlloc(nullptr, rounded,
                                     MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p != nullptr) {
                data_ = p;
                kind_ = Kind::LargePages;
                g_lp_granted.store(true, std::memory_order_relaxed);
                g_lp_error.store(0, std::memory_order_relaxed);
                return;
            }
            g_lp_error.store(::GetLastError(), std::memory_order_relaxed);
        } else {
            g_lp_error.store(priv_err, std::memory_order_relaxed);
        }
    }
    if (alignment_ <= 65536) {
        void* p = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p == nullptr) throw std::bad_alloc();
        data_      = p;
        kind_      = Kind::Virtual;
        raised_ws_ = lock_virtual_range(p, bytes);
        return;
    }
    data_ = ::_aligned_malloc(bytes, alignment_);
    if (data_ == nullptr) throw std::bad_alloc();
    kind_ = Kind::AlignedHeap;
#else
    data_ = ::operator new(bytes, std::align_val_t{alignment_});
    kind_ = Kind::AlignedHeap;
#endif
}

HostBuffer::~HostBuffer() {
    if (data_ == nullptr) return;
#if defined(_WIN32)
    switch (kind_) {
    case Kind::Virtual:
    case Kind::LargePages:
        (void)::VirtualFree(data_, 0, MEM_RELEASE);
        unlock_working_set(raised_ws_);
        break;
    case Kind::AlignedHeap:
        ::_aligned_free(data_);
        break;
    case Kind::None:
        break;
    }
#else
    ::operator delete(data_, std::align_val_t{alignment_});
#endif
}

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      alignment_(other.alignment_), raised_ws_(std::exchange(other.raised_ws_, 0)),
      kind_(std::exchange(other.kind_, Kind::None)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
    if (this != &other) {
        HostBuffer previous(std::move(*this));
        data_      = std::exchange(other.data_, nullptr);
        bytes_     = std::exchange(other.bytes_, 0);
        alignment_ = other.alignment_;
        raised_ws_ = std::exchange(other.raised_ws_, 0);
        kind_      = std::exchange(other.kind_, Kind::None);
    }
    return *this;
}

} // namespace ninfer
