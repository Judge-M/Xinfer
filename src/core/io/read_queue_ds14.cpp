#if defined(_WIN32)

#    include "core/io/read_queue.h"

#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>

#    include <dstorage.h>
#    include <wrl/client.h>

#    include <algorithm>
#    include <array>
#    include <cerrno>
#    include <exception>
#    include <limits>
#    include <stdexcept>
#    include <system_error>
#    include <vector>

namespace ninfer::io {
namespace {

using Microsoft::WRL::ComPtr;

} // namespace

struct DirectReadQueue::Impl {
    struct Slot {
        DirectRead request{};
        std::uint32_t expected_bytes = 0;
        bool busy                    = false;
        bool submitted               = false;
    };

    bool closed            = false;
    std::uint32_t capacity = 0;
    std::size_t pending    = 0;
    std::size_t staged     = 0;
    std::vector<FileView> files;
    std::vector<MemorySpan> buffers;
    std::vector<Slot> slots;
    std::vector<std::uint32_t> pending_order;

    ComPtr<IDStorageFactory1> factory;
    ComPtr<IDStorageQueue4> queue;
    ComPtr<IDStorageStatusArray> status_array;
    std::vector<ComPtr<IDStorageFile>> ds_files;

    HANDLE completion_event = nullptr;
    HANDLE wake_event       = nullptr;

    ~Impl() {
        if (queue) queue->Close();
        for (auto& f : ds_files) {
            if (f) f->Close();
        }
        if (completion_event) ::CloseHandle(completion_event);
        if (wake_event) ::CloseHandle(wake_event);
    }
};

DirectReadQueue::DirectReadQueue(std::span<const FileView> files,
                                 std::span<const MemorySpan> buffers, std::uint32_t capacity)
    : impl_(std::make_unique<Impl>()) {
    if (!capacity || capacity > buffers.size() || files.empty() ||
        files.size() > std::numeric_limits<int>::max() || buffers.size() > 65535 ||
        capacity > DSTORAGE_MAX_QUEUE_CAPACITY - 2U) {
        throw std::invalid_argument("invalid direct read queue capacity");
    }
    auto& p    = *impl_;
    p.capacity = capacity;
    p.files.assign(files.begin(), files.end());
    p.buffers.assign(buffers.begin(), buffers.end());
    p.slots.resize(buffers.size());

    if (::LoadLibraryW(L"dstorage.dll") == nullptr) {
        throw std::runtime_error("dstorage.dll was not found next to the executable");
    }

    for (const auto file : files) {
        if (file.mode != ReadMode::Direct || file.native_handle == -1 || file.path == nullptr) {
            throw std::invalid_argument("read queue requires direct files");
        }
    }
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        const auto buffer = buffers[i];
        validate_memory(buffer);
        if (buffer.device != Device::cpu() || !buffer.bytes ||
            buffer.bytes > std::numeric_limits<unsigned>::max()) {
            throw std::invalid_argument("read queue requires nonempty Host buffers");
        }
        for (const auto file : files) {
            validate_direct_read(file, 0, {static_cast<std::byte*>(buffer.data), buffer.bytes});
        }
        const auto begin = reinterpret_cast<std::uintptr_t>(buffer.data);
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(buffers[j].data);
            if (begin < other + buffers[j].bytes && other < begin + buffer.bytes) {
                throw std::invalid_argument("read queue buffers overlap");
            }
        }
    }

    if (FAILED(DStorageGetFactory(IID_PPV_ARGS(&p.factory))) || !p.factory) {
        throw std::runtime_error("DirectStorage 1.4 factory unavailable");
    }

    DSTORAGE_QUEUE_DESC1 desc{};
    desc.SourceType               = DSTORAGE_REQUEST_SOURCE_FILE;
    desc.Capacity                 = DSTORAGE_MAX_QUEUE_CAPACITY;
    desc.Priority                 = DSTORAGE_PRIORITY_NORMAL;
    desc.Name                     = "NInferDS14ReadQueue";
    desc.Device                   = nullptr;
    desc.CompressionFormat        = DSTORAGE_COMPRESSION_FORMAT_ZSTD;
    desc.UsesGaclShuffleTransform = FALSE;
    if (FAILED(p.factory->CreateQueue1(&desc, IID_PPV_ARGS(&p.queue))) || !p.queue) {
        throw std::runtime_error("DirectStorage 1.4 host read queue creation failed");
    }

    if (FAILED(p.factory->CreateStatusArray(static_cast<UINT32>(buffers.size()),
                                            "NInferDS14ReadStatus",
                                            IID_PPV_ARGS(&p.status_array))) ||
        !p.status_array) {
        throw std::runtime_error("DirectStorage status array creation failed");
    }

    p.ds_files.resize(files.size());
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (FAILED(p.factory->OpenFile(files[i].path->wstring().c_str(),
                                       IID_PPV_ARGS(&p.ds_files[i]))) ||
            !p.ds_files[i]) {
            throw std::runtime_error("DirectStorage failed to open file: " +
                                     files[i].path->string());
        }
    }

    p.completion_event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    p.wake_event       = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!p.completion_event || !p.wake_event) {
        throw std::runtime_error("failed to create DirectReadQueue notification events");
    }
}

DirectReadQueue::~DirectReadQueue() {
    try {
        close();
        drain();
    } catch (...) { std::terminate(); }
}

ReadAdmission DirectReadQueue::try_enqueue(DirectRead request) {
    auto& p = *impl_;
    if (p.closed) return ReadAdmission::Closed;
    if (p.pending == p.capacity) return ReadAdmission::Full;
    if (request.file_index >= p.files.size() || request.buffer_index >= p.buffers.size() ||
        !request.bytes) {
        throw std::invalid_argument("invalid direct read request");
    }
    auto& slot        = p.slots[request.buffer_index];
    const auto buffer = p.buffers[request.buffer_index];
    if (slot.busy || request.bytes > buffer.bytes) {
        throw std::invalid_argument("direct read buffer is busy or too small");
    }
    const auto& file = p.files[request.file_index];
    validate_direct_read(file, request.file_offset,
                         {static_cast<std::byte*>(buffer.data), request.bytes});

    const std::uint64_t remaining =
        request.file_offset < file.bytes ? file.bytes - request.file_offset : 0;
    const std::uint32_t clamped = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(request.bytes, remaining));

    if (clamped > 0) {
        DSTORAGE_REQUEST ds_req{};
        ds_req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
        ds_req.Options.GaclTransformType = DSTORAGE_GACL_SHUFFLE_TRANSFORM_NONE;
        ds_req.Options.SourceType        = DSTORAGE_REQUEST_SOURCE_FILE;
        ds_req.Options.DestinationType   = DSTORAGE_REQUEST_DESTINATION_MEMORY;
        ds_req.Source.File.Source        = p.ds_files[request.file_index].Get();
        ds_req.Source.File.Offset        = request.file_offset;
        ds_req.Source.File.Size          = clamped;
        ds_req.Destination.Memory.Buffer = buffer.data;
        ds_req.Destination.Memory.Size   = clamped;
        ds_req.UncompressedSize          = clamped;
        ds_req.CancellationTag           = request.buffer_index;
        p.queue->EnqueueRequest(&ds_req);
    }
    p.queue->EnqueueStatus(p.status_array.Get(), request.buffer_index);

    slot.request        = request;
    slot.expected_bytes = clamped;
    slot.busy           = true;
    slot.submitted      = false;
    p.pending_order.push_back(request.buffer_index);
    ++p.pending;
    ++p.staged;
    if (p.staged >= (DSTORAGE_MAX_QUEUE_CAPACITY / 3U)) {
        submit();
    }
    return ReadAdmission::Accepted;
}

void DirectReadQueue::submit() {
    auto& p = *impl_;
    if (p.staged == 0) return;
    p.queue->EnqueueSetEvent(p.completion_event);
    p.queue->Submit();
    for (const auto idx : p.pending_order) {
        p.slots[idx].submitted = true;
    }
    p.staged = 0;
}

std::size_t DirectReadQueue::poll(std::span<ReadCompletion> output) {
    auto& p           = *impl_;
    std::size_t count = 0;
    std::size_t idx   = 0;
    while (idx < p.pending_order.size() && count < output.size()) {
        const std::uint32_t buf_idx = p.pending_order[idx];
        auto& slot                  = p.slots[buf_idx];
        if (!slot.submitted || !p.status_array->IsComplete(buf_idx)) {
            ++idx;
            continue;
        }
        const HRESULT hr = p.status_array->GetHResult(buf_idx);
        const int err    = SUCCEEDED(hr) ? 0 : EIO;
        output[count++]  = {slot.request.tag, buf_idx, SUCCEEDED(hr) ? slot.expected_bytes : 0U,
                            err};
        slot.busy        = false;
        slot.submitted   = false;
        --p.pending;
        p.pending_order.erase(p.pending_order.begin() + static_cast<std::ptrdiff_t>(idx));
    }
    return count;
}

ReadWake DirectReadQueue::wait() {
    auto& p = *impl_;
    const std::array<HANDLE, 2> handles{p.completion_event, p.wake_event};
    const DWORD result = ::WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(),
                                                  FALSE, INFINITE);
    if (result == WAIT_OBJECT_0 + 1) {
        return ReadWake::Signalled;
    }
    if (result == WAIT_OBJECT_0) {
        return ReadWake::Completion;
    }
    throw std::runtime_error("DirectReadQueue WaitForMultipleObjects failed");
}

void DirectReadQueue::wake() {
    if (impl_->wake_event) {
        (void)::SetEvent(impl_->wake_event);
    }
}

void DirectReadQueue::close() {
    impl_->closed = true;
    submit();
}

void DirectReadQueue::drain() {
    submit();
    std::array<ReadCompletion, 128> completions;
    while (impl_->pending) {
        if (!poll(completions)) (void)wait();
    }
}

std::size_t DirectReadQueue::outstanding() const noexcept { return impl_->pending; }

} // namespace ninfer::io

#endif // _WIN32
