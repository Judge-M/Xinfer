#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer::io {

enum class ReadMode { Buffered, Direct };

struct FileView {
    int descriptor                    = -1;
    std::intptr_t native_handle       = -1;
    const std::filesystem::path* path = nullptr;
    std::uint64_t bytes               = 0;
    ReadMode mode                     = ReadMode::Buffered;
    std::size_t memory_alignment      = 1;
    std::size_t offset_alignment      = 1;
};

// One immutable regular-file handle. Views borrow it; all I/O completes before destruction.
class ReadOnlyFile {
public:
    ReadOnlyFile(const std::filesystem::path& path, ReadMode mode = ReadMode::Buffered);
    ~ReadOnlyFile();
    ReadOnlyFile(ReadOnlyFile&&) noexcept;
    ReadOnlyFile& operator=(ReadOnlyFile&&) noexcept;
    ReadOnlyFile(const ReadOnlyFile&)            = delete;
    ReadOnlyFile& operator=(const ReadOnlyFile&) = delete;

    [[nodiscard]] FileView view() const noexcept { return view_; }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return *path_; }

    [[nodiscard]] std::uint64_t bytes() const noexcept { return view_.bytes; }

    // Buffered exact read. A missing required byte is an error.
    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    // One aligned direct read, including a possible short final block.
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;

private:
    std::unique_ptr<std::filesystem::path> path_;
    FileView view_;
};

// One read-only zero-copy memory mapping of an entire regular file.
class MappedFile {
public:
    MappedFile() noexcept = default;
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(MappedFile&&) noexcept;
    MappedFile& operator=(MappedFile&&) noexcept;
    MappedFile(const MappedFile&)            = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    [[nodiscard]] std::span<const std::byte> span() const noexcept { return {data_, bytes_}; }

    [[nodiscard]] const std::byte* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

    [[nodiscard]] const std::filesystem::path* path() const noexcept { return path_.get(); }

private:
    void close() noexcept;

    std::unique_ptr<std::filesystem::path> path_;
    const std::byte* data_ = nullptr;
    std::size_t bytes_     = 0;
#if defined(_WIN32)
    std::intptr_t file_handle_    = -1;
    std::intptr_t mapping_handle_ = -1;
#else
    int descriptor_ = -1;
#endif
};

// Best-effort OS page-cache prefetch for a virtual address range (used on file-mapped offload).
struct PrefetchRange {
    const void* address = nullptr;
    std::size_t bytes   = 0;
};

void prefetch_memory(const void* address, std::size_t bytes) noexcept;
void prefetch_memory_batch(std::span<const PrefetchRange> ranges) noexcept;

struct DirectReadWindow {
    std::uint64_t offset;
    std::size_t bytes;
    std::size_t prefix;   // Requested bytes start here within the aligned buffer.
    std::size_t required; // Minimum returned byte count covering the requested range.
};

// Maps a nonempty in-file range to one enclosing aligned read. Its end may exceed EOF.
[[nodiscard]] DirectReadWindow direct_read_window(FileView file, std::uint64_t offset,
                                                  std::size_t bytes);
void validate_direct_read(FileView file, std::uint64_t offset, std::span<std::byte> destination);

} // namespace ninfer::io
