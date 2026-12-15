#if defined(_WIN32)

#    include "core/io/file.h"

#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>

#    include <algorithm>
#    include <bit>
#    include <limits>
#    include <stdexcept>
#    include <system_error>
#    include <utility>

namespace ninfer::io {
namespace {

HANDLE to_handle(std::intptr_t value) noexcept { return reinterpret_cast<HANDLE>(value); }

std::intptr_t from_handle(HANDLE handle) noexcept { return reinterpret_cast<std::intptr_t>(handle); }

bool valid_handle(std::intptr_t value) noexcept {
    return value != -1 && to_handle(value) != INVALID_HANDLE_VALUE && to_handle(value) != nullptr;
}

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation,
                       DWORD error = ::GetLastError()) {
    throw std::system_error(static_cast<int>(error), std::system_category(),
                            path.string() + ": " + operation);
}

std::size_t query_sector_alignment(HANDLE handle) noexcept {
    FILE_STORAGE_INFO storage_info{};
    if (::GetFileInformationByHandleEx(handle, FileStorageInfo, &storage_info,
                                       sizeof(storage_info))) {
        const std::size_t sector = std::max<std::size_t>(
            storage_info.LogicalBytesPerSector, storage_info.PhysicalBytesPerSectorForAtomicity);
        if (sector != 0 && std::has_single_bit(sector)) {
            return std::max<std::size_t>(sector, 4096);
        }
    }
    return 4096;
}

} // namespace

ReadOnlyFile::ReadOnlyFile(const std::filesystem::path& path, ReadMode mode)
    : path_(std::make_unique<std::filesystem::path>(path)) {
    if (mode != ReadMode::Buffered && mode != ReadMode::Direct) {
        throw std::invalid_argument("invalid file read mode");
    }
    const DWORD flags =
        FILE_ATTRIBUTE_NORMAL | (mode == ReadMode::Direct ? FILE_FLAG_NO_BUFFERING : 0);
    HANDLE handle = ::CreateFileW(path_->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail(*path_, "CreateFileW");

    view_.native_handle = from_handle(handle);
    view_.path          = path_.get();
    view_.mode          = mode;

    try {
        BY_HANDLE_FILE_INFORMATION info{};
        if (!::GetFileInformationByHandle(handle, &info)) fail(*path_, "GetFileInformationByHandle");
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            fail(*path_, "expected regular file", ERROR_INVALID_PARAMETER);
        }
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(handle, &size) || size.QuadPart < 0) {
            fail(*path_, "GetFileSizeEx");
        }
        view_.bytes = static_cast<std::uint64_t>(size.QuadPart);
        if (mode == ReadMode::Direct) {
            const std::size_t align = query_sector_alignment(handle);
            view_.memory_alignment  = align;
            view_.offset_alignment  = align;
        }
    } catch (...) {
        ::CloseHandle(handle);
        view_.native_handle = -1;
        throw;
    }
}

ReadOnlyFile::~ReadOnlyFile() {
    if (valid_handle(view_.native_handle)) {
        ::CloseHandle(to_handle(view_.native_handle));
        view_.native_handle = -1;
    }
}

ReadOnlyFile::ReadOnlyFile(ReadOnlyFile&& other) noexcept
    : path_(std::move(other.path_)), view_(std::exchange(other.view_, {})) {}

ReadOnlyFile& ReadOnlyFile::operator=(ReadOnlyFile&& other) noexcept {
    if (this != &other) {
        if (valid_handle(view_.native_handle)) {
            ::CloseHandle(to_handle(view_.native_handle));
        }
        path_ = std::move(other.path_);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

void ReadOnlyFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (view_.mode != ReadMode::Buffered || !valid_handle(view_.native_handle)) {
        throw std::invalid_argument("read_exact requires a buffered file");
    }
    if (offset > view_.bytes || destination.size() > view_.bytes - offset) {
        fail(*path_, "read exceeds file length", ERROR_HANDLE_EOF);
    }
    HANDLE handle = to_handle(view_.native_handle);
    while (!destination.empty()) {
        const DWORD count = static_cast<DWORD>(
            std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32U);
        DWORD read    = 0;
        if (!::ReadFile(handle, destination.data(), count, &read, &ov)) {
            fail(*path_, "ReadFile");
        }
        if (read == 0) fail(*path_, "unexpected EOF", ERROR_HANDLE_EOF);
        offset += read;
        destination = destination.subspan(read);
    }
}

void validate_direct_read(FileView file, std::uint64_t offset, std::span<std::byte> destination) {
    if (!valid_handle(file.native_handle) || file.mode != ReadMode::Direct ||
        !std::has_single_bit(file.memory_alignment) ||
        !std::has_single_bit(file.offset_alignment) || offset % file.offset_alignment ||
        destination.size() % file.offset_alignment ||
        (!destination.empty() &&
         (!destination.data() ||
          reinterpret_cast<std::uintptr_t>(destination.data()) % file.memory_alignment)) ||
        destination.size() > static_cast<std::size_t>(std::numeric_limits<DWORD>::max())) {
        throw std::invalid_argument("invalid direct read range or alignment");
    }
}

std::size_t ReadOnlyFile::read_direct(std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    validate_direct_read(view_, offset, destination);
    if (destination.empty()) return 0;
    if (offset >= view_.bytes) return 0;

    HANDLE handle = to_handle(view_.native_handle);
    OVERLAPPED ov{};
    ov.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    DWORD read    = 0;
    if (!::ReadFile(handle, destination.data(), static_cast<DWORD>(destination.size()), &read,
                    &ov)) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_HANDLE_EOF) return read;
        fail(*path_, "direct ReadFile", err);
    }
    return read;
}

DirectReadWindow direct_read_window(FileView file, std::uint64_t offset, std::size_t bytes) {
    if (!valid_handle(file.native_handle) || file.mode != ReadMode::Direct || !bytes ||
        !std::has_single_bit(file.offset_alignment) || offset > file.bytes ||
        bytes > file.bytes - offset) {
        throw std::invalid_argument("invalid direct read window");
    }
    const auto alignment = file.offset_alignment;
    const auto prefix    = offset % alignment;
    if (bytes > std::numeric_limits<std::size_t>::max() - prefix - (alignment - 1)) {
        throw std::overflow_error("direct read window size overflow");
    }
    const auto required = bytes + prefix;
    const auto count    = (required + alignment - 1) / alignment * alignment;
    return {offset - prefix, count, prefix, required};
}

MappedFile::MappedFile(const std::filesystem::path& path)
    : path_(std::make_unique<std::filesystem::path>(path)) {
    HANDLE file = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) fail(path, "CreateFileW");
    file_handle_ = from_handle(file);

    LARGE_INTEGER size{};
    if (!::GetFileSizeEx(file, &size)) {
        const DWORD err = ::GetLastError();
        close();
        fail(path, "GetFileSizeEx", err);
    }
    if (size.QuadPart < 0 ||
        static_cast<std::uint64_t>(size.QuadPart) > std::numeric_limits<std::size_t>::max()) {
        close();
        fail(path, "invalid mapped file size", ERROR_INVALID_PARAMETER);
    }
    if (size.QuadPart == 0) { return; }

    HANDLE mapping = ::CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        const DWORD err = ::GetLastError();
        close();
        fail(path, "CreateFileMappingW", err);
    }
    mapping_handle_ = from_handle(mapping);

    void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        const DWORD err = ::GetLastError();
        close();
        fail(path, "MapViewOfFile", err);
    }
    data_  = static_cast<const std::byte*>(view);
    bytes_ = static_cast<std::size_t>(size.QuadPart);
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)), data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      file_handle_(std::exchange(other.file_handle_, -1)),
      mapping_handle_(std::exchange(other.mapping_handle_, -1)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_           = std::move(other.path_);
        data_           = std::exchange(other.data_, nullptr);
        bytes_          = std::exchange(other.bytes_, 0);
        file_handle_    = std::exchange(other.file_handle_, -1);
        mapping_handle_ = std::exchange(other.mapping_handle_, -1);
    }
    return *this;
}

void MappedFile::close() noexcept {
    if (data_) {
        ::UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    bytes_ = 0;
    path_.reset();
    if (valid_handle(mapping_handle_)) {
        ::CloseHandle(to_handle(mapping_handle_));
        mapping_handle_ = -1;
    }
    if (valid_handle(file_handle_)) {
        ::CloseHandle(to_handle(file_handle_));
        file_handle_ = -1;
    }
}

void prefetch_memory(const void* address, std::size_t bytes) noexcept {
    if (!address || !bytes) return;
    WIN32_MEMORY_RANGE_ENTRY entry{const_cast<void*>(address), bytes};
    (void)::PrefetchVirtualMemory(::GetCurrentProcess(), 1, &entry, 0);
}

void prefetch_memory_batch(std::span<const PrefetchRange> ranges) noexcept {
    if (ranges.empty()) return;
    constexpr std::size_t kStackEntries = 256;
    WIN32_MEMORY_RANGE_ENTRY stack_entries[kStackEntries];
    std::size_t count = 0;
    for (const auto& r : ranges) {
        if (!r.address || !r.bytes) continue;
        stack_entries[count++] = {const_cast<void*>(r.address), r.bytes};
        if (count == kStackEntries) {
            (void)::PrefetchVirtualMemory(::GetCurrentProcess(), static_cast<ULONG>(count),
                                          stack_entries, 0);
            count = 0;
        }
    }
    if (count > 0) {
        (void)::PrefetchVirtualMemory(::GetCurrentProcess(), static_cast<ULONG>(count),
                                      stack_entries, 0);
    }
}

} // namespace ninfer::io

#endif // _WIN32
