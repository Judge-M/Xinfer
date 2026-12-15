#include "models/common/moe/offload/execution.h"
#include "models/common/moe/offload/host_cache.h"

#include "core/io/file.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "core/transfer.h"
#include "ninfer/ops/sum_contributions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::moe::offload {
namespace {

using Subset = ops::ExpertSubsetKind;

Subset cpu_subset(Subset gpu) {
    switch (gpu) {
    case Subset::All:
        return Subset::None;
    case Subset::None:
        return Subset::All;
    case Subset::MaskOnes:
        return Subset::MaskZeros;
    default:
        throw std::invalid_argument("MoE GPU subset must be All, None or MaskOnes");
    }
}

struct FrameLayout {
    TensorRegion host_input, shared, gpu_partial, device_cpu_partial, host_partial;
    LayoutRegion device_routes, host_routes;
    std::int32_t top_k, tokens;
    std::size_t device_bytes, pinned_bytes;

    FrameLayout(const ops::MoeProfile& profile, std::int32_t columns)
        : top_k(profile.routed.top_k), tokens(columns) {
        const auto h = profile.routed.ffn.hidden;
        LayoutBuilder device, host;
        const auto coefficients_offset = (std::size_t(top_k) * tokens * 4 + 15) / 16 * 16;
        const auto route_bytes         = coefficients_offset + std::size_t(top_k) * tokens * 4;
        device_routes                  = device.add(route_bytes, 16, "MoE Device routes");
        host_routes                    = host.add(route_bytes, 16, "MoE Host routes");
        host_input  = host.add_tensor(DType::BF16, {h, tokens}, 16, "MoE Host input");
        shared      = device.add_tensor(DType::FP32, {tokens}, 4, "MoE shared coefficients");
        gpu_partial = device.add_tensor(DType::FP32, {h, tokens}, 16, "MoE GPU contribution");
        device_cpu_partial =
            device.add_tensor(DType::FP32, {h, tokens}, 16, "MoE Device CPU contribution");
        host_partial = host.add_tensor(DType::FP32, {h, tokens}, 16, "MoE Host contribution");
        device_bytes = device.finish(256);
        pinned_bytes = host.finish(256);
    }

    Frame bind(MemorySpan device, MemorySpan host) const {
        const auto routes = [&](MemorySpan storage) {
            const auto bytes               = std::size_t(top_k) * tokens * 4;
            const auto coefficients_offset = (bytes + 15) / 16 * 16;
            return ops::ExpertRoutes{
                Tensor(storage.subspan(0, bytes), DType::I32, {top_k, tokens}),
                Tensor(storage.subspan(coefficients_offset, bytes), DType::FP32, {top_k, tokens})};
        };
        const auto dr = device_routes.bind(device), hr = host_routes.bind(host);
        return {host_input.bind(host),
                routes(dr),
                routes(hr),
                dr,
                hr,
                shared.bind(device),
                gpu_partial.bind(device),
                device_cpu_partial.bind(device),
                host_partial.bind(host)};
    }
};

MemorySpan bytes(const Tensor& tensor, bool pinned = false) {
    return {tensor.data, tensor.bytes(), tensor.device, pinned};
}

void validate_inputs(const Tensor& hidden, const Tensor& output, const ops::MoeProfile& profile,
                     Device device) {
    const auto h = profile.routed.ffn.hidden;
    for (const auto* tensor : {&hidden, &output}) {
        if (tensor->device != device || tensor->dtype != DType::BF16 || tensor->ne[0] != h ||
            tensor->ne[1] != hidden.ne[1] || tensor->ne[1] <= 0 || tensor->ne[2] != 1 ||
            tensor->ne[3] != 1 || !tensor->is_contiguous() || tensor->data == nullptr ||
            reinterpret_cast<std::uintptr_t>(tensor->data) % 16) {
            throw std::invalid_argument(
                "MoE hidden/output must be aligned contiguous CUDA BF16 [H,T]");
        }
    }
    const auto a = reinterpret_cast<std::uintptr_t>(hidden.data);
    const auto b = reinterpret_cast<std::uintptr_t>(output.data);
    if ((a <= b ? b - a : a - b) < hidden.bytes()) {
        throw std::invalid_argument("MoE hidden and output overlap");
    }
}

void outside_capture(CudaExecutionView execution) {
    cudaStreamCaptureStatus status;
    const auto error = cudaStreamIsCapturing(execution.stream(), &status);
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("MoE capture query: ") + cudaGetErrorString(error));
    }
    if (status != cudaStreamCaptureStatusNone) {
        throw std::logic_error("cached MoE handoff must execute outside CUDA Graph capture");
    }
}


} // namespace

ops::ExpertSubset PartitionView::gpu() const noexcept { return {gpu_kind, device_mask}; }

ops::ExpertSubset PartitionView::cpu() const noexcept {
    const auto kind = gpu_kind == Subset::All    ? Subset::None
                      : gpu_kind == Subset::None ? Subset::All
                                                 : Subset::MaskZeros;
    return {kind, host_mask};
}

void ExecutionRequirements::include(const ExecutionRequirements& other) noexcept {
    device_frame_bytes  = std::max(device_frame_bytes, other.device_frame_bytes);
    pinned_frame_bytes  = std::max(pinned_frame_bytes, other.pinned_frame_bytes);
    cpu_workspace_bytes = std::max(cpu_workspace_bytes, other.cpu_workspace_bytes);
    gpu_workspace_bytes = std::max(gpu_workspace_bytes, other.gpu_workspace_bytes);
}

ExecutionRequirements describe_execution(const ops::MoeProfile& profile, Subset gpu_subset,
                                         ops::MoeEpilogue epilogue, std::int32_t first,
                                         std::int32_t last,
                                         const ops::SigmoidRouteProfile* sigmoid_routing) {
    if (epilogue != ops::MoeEpilogue::Write && epilogue != ops::MoeEpilogue::AddResidual)
        throw std::invalid_argument("MoE output epilogue is invalid");
    const auto cpu = cpu_subset(gpu_subset);
    if (gpu_subset == Subset::All) {
        return {0, 0, 0,
                workspace_bytes(profile, epilogue, first, last, ops::ExpertSubsetKind::All,
                                sigmoid_routing)};
    }
    const bool has_shared = profile.shared.intermediate > 0;
    if (sigmoid_routing && has_shared && epilogue != ops::MoeEpilogue::Write)
        throw std::invalid_argument("MoE offload: sigmoid shared offload requires Write epilogue");
    const ops::RouteProfile route{profile.routed.ffn.hidden, profile.routed.experts,
                                  profile.routed.top_k};
    const auto route_bytes =
        sigmoid_routing
            ? ops::topk_sigmoid_route_workspace_capacity_bytes(*sigmoid_routing, first, last)
            : ops::topk_softmax_route_workspace_capacity_bytes(route, first, last);
    const auto gpu_bytes =
        has_shared && !sigmoid_routing
            ? ops::routed_swiglu_workspace_capacity_bytes(
                  profile.routed, profile.shared, gpu_subset, DType::FP32,
                  ops::MoeEpilogue::Write, first, last)
            : std::max(ops::routed_swiglu_workspace_capacity_bytes(
                           profile.routed, gpu_subset, DType::FP32, ops::MoeEpilogue::Write, first,
                           last),
                       has_shared ? ops::swiglu_workspace_capacity_bytes(profile.shared, first, last)
                                  : std::size_t{0});
    const auto cpu_bytes =
        ops::routed_swiglu_workspace_capacity_bytes(profile.routed, cpu, first, last);
    const FrameLayout frame(profile, last);
    return {frame.device_bytes, frame.pinned_bytes, cpu_bytes, std::max(route_bytes, gpu_bytes)};
}

PreparedExecution prepare_execution(const Parameters& parameters, PartitionView partition,
                                    const ExpertBankSource& source,
                                    const ExpertBankDeviceView& bank, ops::MoeEpilogue epilogue,
                                    std::int32_t tokens, ExecutionView execution) {
    const auto& profile = parameters.profile;
    if (partition.bank != parameters.bank || partition.experts != profile.routed.experts)
        throw std::invalid_argument("MoE partition/source does not match the layer bank");
    if (bank.device != execution.cuda.device() || bank.count != std::uint32_t(partition.experts))
        throw std::invalid_argument("MoE cache bank does not match the execution device/profile");
    const auto requirements = describe_execution(
        profile, partition.gpu_kind, epilogue, tokens, tokens,
        parameters.sigmoid_routing ? &*parameters.sigmoid_routing : nullptr);
    Frame frame;
    if (partition.gpu_kind != Subset::All) {
        if (!execution.host) throw std::invalid_argument("mixed MoE requires Host resources");
        auto& host = *execution.host;
        if (host.transfer.device() != execution.cuda.device() ||
            host.transfer.stream() == execution.cuda.stream() ||
            host.device_frame.device != execution.cuda.device() ||
            host.host_frame.device != Device::cpu() || !host.host_frame.host_pinned ||
            host.workspace.device() != Device::cpu())
            throw std::invalid_argument("MoE bridge resources have incompatible locations/streams");
        if (!source.gate_up.parent || !source.down.parent ||
            source.gate_up.parent->device != Device::cpu() ||
            source.down.parent->device != Device::cpu())
            throw std::invalid_argument("mixed MoE requires native CPU expert sources");
        frame = FrameLayout(profile, tokens).bind(host.device_frame, host.host_frame);
    }
    return {parameters, partition, source, bank, epilogue, tokens, execution, frame, requirements};
}

void enqueue_gpu(const Tensor& hidden, const PreparedExecution& call, Tensor& output,
                 ops::MoeTokenValidity validity, MemoryArena& workspace, GpuSubmission submission,
                 const ops::MoeExecutionHints& hints) {
    const auto& p        = call.parameters;
    const auto execution = call.execution.cuda;
    if (submission == GpuSubmission::Eager) {
        outside_capture(execution);
        if (call.execution.host) outside_capture(call.execution.host->transfer);
    }
    validate_inputs(hidden, output, p.profile, execution.device());
    if (hidden.ne[1] != call.tokens)
        throw std::invalid_argument("MoE prepared token count differs from input");
    if (call.partition.gpu_kind == Subset::All) {
        moe::execute(hidden, p, call.bank, call.epilogue, output, validity, workspace, execution,
                     hints);
        return;
    }
    auto scope = workspace.scope();
    MemoryArena scratch(workspace.alloc_bytes(call.requirements.gpu_workspace_bytes));
    auto frame       = call.frame;
    const auto& host = *call.execution.host;
    // A separate captured D2H branch may be scheduled behind the GPU experts. Put
    // the input copy first so CPU work can start while those experts are running.
    const bool parallel_copy = call.tokens > 8 && submission == GpuSubmission::Eager;
    const auto transfer      = parallel_copy ? host.transfer : execution;
    const ops::RouteProfile route{p.profile.routed.ffn.hidden, p.profile.routed.experts,
                                  p.profile.routed.top_k};
    ops::MoeExecutionHints route_hints = hints;
    if (call.partition.gpu_kind != Subset::All && call.route_prior > 0.0F) {
        const auto* prior_ptr = call.partition.prior_mask.data
                                    ? call.partition.prior_mask.data
                                    : (call.partition.gpu_kind == Subset::MaskOnes
                                           ? call.partition.device_mask.data
                                           : nullptr);
        if (prior_ptr) {
            route_hints.route_resident_mask = static_cast<const std::int32_t*>(prior_ptr);
            route_hints.route_prior         = call.route_prior;
        }
    }
    if (p.sigmoid_routing) {
        ops::topk_sigmoid_route(hidden, *p.sigmoid_routing, p.control, p.correction_bias,
                                frame.device_routes, validity, scratch, execution, route_hints);
    } else {
        ops::topk_softmax_route(hidden, route, p.control, frame.device_routes, frame.shared,
                                validity, scratch, execution, route_hints);
    }
    if (call.partition.gpu_kind == Subset::MaskOnes && call.route_tail_skip > 0) {
        ops::route_tail_skip(frame.device_routes,
                             static_cast<const std::int32_t*>(call.partition.device_mask.data),
                             p.profile.routed.experts, call.route_tail_skip, execution, true);
    }
    if (parallel_copy) {
        host.route_ready.record(execution.stream());
        host.route_ready.wait(transfer.stream());
    }
    copy_bytes_async(bytes(frame.host_input, true), bytes(hidden), transfer);
    copy_bytes_async(frame.host_route_bytes, frame.device_route_bytes, transfer);
    if (submission == GpuSubmission::Capture)
        host.host_ready.record_external(transfer.stream());
    else
        host.host_ready.record(transfer.stream());
    if (p.profile.shared.intermediate > 0 && !p.sigmoid_routing) {
        ops::routed_swiglu(hidden, p.profile.routed, {call.bank, p.activation_calibration},
                           frame.device_routes, call.partition.gpu(), {p.shared, frame.shared},
                           ops::MoeEpilogue::Write, frame.gpu_partial, scratch, execution);
    } else {
        ops::routed_swiglu(hidden, p.profile.routed, {call.bank, p.activation_calibration},
                           frame.device_routes, call.partition.gpu(), ops::MoeEpilogue::Write,
                           frame.gpu_partial, scratch, execution);
        if (p.profile.shared.intermediate > 0)
            ops::swiglu(hidden, p.profile.shared, p.shared, output, scratch, execution);
    }
}

bool compute_cpu(const PreparedExecution& call) {
    const auto& frame = call.frame;
    const auto& p     = call.parameters;
    const auto* ids   = static_cast<const std::int32_t*>(frame.host_routes.ids.data);
    const auto* mask  = static_cast<const std::int32_t*>(call.partition.host_mask.data);
    const auto kind   = call.partition.gpu_kind;
    if (kind == Subset::All) return false;
    const auto assignments     = std::size_t(p.profile.routed.top_k) * call.tokens;
    const auto cpu_assignments = std::count_if(ids, ids + assignments, [&](auto id) {
        return id >= 0 && (kind == Subset::None || mask[id] == 0);
    });
    if (!cpu_assignments) return false;
    const auto t_start = std::chrono::steady_clock::now();
    std::array<std::int32_t, 512> unique_ids{};
    std::size_t unique_count = 0;
    if (cpu_assignments <= 512) {
        for (std::size_t a = 0; a < assignments; ++a) {
            const auto id = ids[a];
            if (id < 0 || (kind != Subset::None && mask[id] != 0)) continue;
            if (std::find(unique_ids.begin(), unique_ids.begin() + unique_count, id) !=
                unique_ids.begin() + unique_count) {
                continue;
            }
            if (unique_count < unique_ids.size()) { unique_ids[unique_count++] = id; }
        }
    }

    std::span<const ops::CpuExpertPlanes> gu_overrides;
    std::span<const ops::CpuExpertPlanes> dn_overrides;
    if (call.host_cache && call.host_cache->enabled() && unique_count > 0) {
        call.host_cache->resolve_layer(p.bank, {unique_ids.data(), unique_count}, gu_overrides,
                                       dn_overrides);
    }

    if (cpu_assignments <= 512) {
        std::array<io::PrefetchRange, 2048> prefetch_ranges{};
        std::size_t range_count = 0;
        const auto append_bank  = [&](const WeightBankView& bank, std::uint32_t expert) noexcept {
            for (const auto& plane : {bank.layout.codes, bank.layout.high, bank.layout.scales}) {
                if (!plane.expert_bytes || range_count >= prefetch_ranges.size()) continue;
                const auto span = bank.plane(plane, expert);
                if (span.data && span.bytes) prefetch_ranges[range_count++] = {span.data, span.bytes};
            }
        };
        for (std::size_t u = 0; u < unique_count; ++u) {
            const auto expert = static_cast<std::uint32_t>(unique_ids[u]);
            if (expert < gu_overrides.size() && gu_overrides[expert].codes != nullptr) continue;
            append_bank(call.source.gate_up, expert);
            append_bank(call.source.down, expert);
        }
        if (range_count > 0) {
            io::prefetch_memory_batch({prefetch_ranges.data(), range_count});
        }
    }
    const auto t_mid = std::chrono::steady_clock::now();
    const auto& host = *call.execution.host;
    auto scope       = host.workspace.scope();
    MemoryArena scratch(host.workspace.alloc_bytes(call.requirements.cpu_workspace_bytes));
    auto destination = frame.host_partial;
    nvtx::ScopedRange cpu(nvtx::Name::MoeCpu, nvtx::Category::Moe, cpu_assignments);
    ops::routed_swiglu(
        frame.host_input, p.profile.routed,
        {call.source.gate_up, call.source.down, gu_overrides, dn_overrides},
        frame.host_routes, call.partition.cpu(), destination, scratch, host.cpu);
    const auto t_end = std::chrono::steady_clock::now();
    static const bool profile_host = []() {
        const char* v = std::getenv("NINFER_PROFILE_HOST");
        return v && *v == '1';
    }();
    if (profile_host) {
        struct Stats {
            std::atomic<std::uint64_t> calls{0}, prefill_calls{0}, decode_calls{0};
            std::atomic<std::uint64_t> decode_assigns{0}, decode_unique{0};
            std::atomic<std::uint64_t> prefill_prefetch_ns{0}, prefill_compute_ns{0};
            std::atomic<std::uint64_t> decode_prefetch_ns{0}, decode_compute_ns{0};
            HostExpertCache::Stats last_cache{};
            std::size_t cache_cap = 0, cache_slots = 0, cache_preloaded = 0;
            ~Stats() {
                const auto dc = decode_calls.load();
                const auto pc = prefill_calls.load();
                std::fprintf(stderr,
                    "\n[HOST PROFILE] total_calls=%llu (prefill=%llu decode=%llu)\n"
                    "  prefill: resolve+io=%.2f ms, routed_swiglu=%.2f ms\n"
                    "  decode : resolve+io=%.2f ms, routed_swiglu=%.2f ms, assigns=%llu, unique=%llu\n",
                    static_cast<unsigned long long>(calls.load()),
                    static_cast<unsigned long long>(pc),
                    static_cast<unsigned long long>(dc),
                    prefill_prefetch_ns.load() / 1e6, prefill_compute_ns.load() / 1e6,
                    decode_prefetch_ns.load() / 1e6, decode_compute_ns.load() / 1e6,
                    static_cast<unsigned long long>(decode_assigns.load()),
                    static_cast<unsigned long long>(decode_unique.load()));
                if (cache_slots) {
                    std::fprintf(stderr,
                        "  l2_cache: capacity=%.2f GiB (%zu slots, preloaded=%zu) hits=%llu misses=%llu read=%.2f GiB io=%.2f ms\n",
                        cache_cap / (1024.0 * 1024.0 * 1024.0), cache_slots,
                        cache_preloaded, static_cast<unsigned long long>(last_cache.hits),
                        static_cast<unsigned long long>(last_cache.misses),
                        last_cache.bytes_read / (1024.0 * 1024.0 * 1024.0), last_cache.io_ns / 1e6);
                }
            }
        };
        static Stats stats;
        if (call.host_cache && call.host_cache->enabled()) {
            stats.cache_cap       = call.host_cache->capacity_bytes();
            stats.cache_slots     = call.host_cache->slot_count();
            stats.cache_preloaded = call.host_cache->preloaded_slots();
            stats.last_cache      = call.host_cache->stats();
        }
        const auto p_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_mid - t_start).count());
        const auto c_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_mid).count());
        stats.calls.fetch_add(1, std::memory_order_relaxed);
        if (call.tokens == 1) {
            stats.decode_calls.fetch_add(1, std::memory_order_relaxed);
            stats.decode_assigns.fetch_add(cpu_assignments, std::memory_order_relaxed);
            stats.decode_unique.fetch_add(unique_count, std::memory_order_relaxed);
            stats.decode_prefetch_ns.fetch_add(p_ns, std::memory_order_relaxed);
            stats.decode_compute_ns.fetch_add(c_ns, std::memory_order_relaxed);
        } else {
            stats.prefill_calls.fetch_add(1, std::memory_order_relaxed);
            stats.prefill_prefetch_ns.fetch_add(p_ns, std::memory_order_relaxed);
            stats.prefill_compute_ns.fetch_add(c_ns, std::memory_order_relaxed);
        }
    }
    return true;
}

void enqueue_finish(const PreparedExecution& call, Tensor& output, ops::MoeTokenValidity validity,
                    bool cpu_work) {
    if (call.partition.gpu_kind == Subset::All) return;
    const auto& frame      = call.frame;
    const auto execution   = call.execution.cuda;
    const Tensor* residual =
        (call.epilogue == ops::MoeEpilogue::AddResidual ||
         (call.parameters.sigmoid_routing && call.parameters.profile.shared.intermediate > 0))
            ? &output
            : nullptr;
    if (cpu_work) {
        const auto& host         = *call.execution.host;
        const bool parallel_copy = call.tokens > 8;
        const auto transfer      = parallel_copy ? host.transfer : execution;
        copy_bytes_async(bytes(frame.device_cpu_partial), bytes(frame.host_partial, true),
                         transfer);
        if (parallel_copy) {
            host.partial_ready.record(transfer.stream());
            host.partial_ready.wait(execution.stream());
        }
        const std::array contributions{frame.gpu_partial, frame.device_cpu_partial};
        ops::sum_contributions(contributions, residual, output, validity.valid_columns,
                               validity.tokens_per_row, execution);
    } else {
        const std::array contributions{frame.gpu_partial};
        ops::sum_contributions(contributions, residual, output, validity.valid_columns,
                               validity.tokens_per_row, execution);
    }
}

void enqueue_discard(const PreparedExecution& call) {
    if (call.partition.gpu_kind != Subset::All)
        call.execution.host->host_ready.wait(call.execution.cuda.stream());
}

std::optional<bool> try_complete(const PreparedExecution& call, Tensor& output,
                                 ops::MoeTokenValidity validity) {
    if (call.partition.gpu_kind == Subset::All) return false;
    if (!call.execution.host->host_ready.ready()) return std::nullopt;
    const bool cpu_work = compute_cpu(call);
    enqueue_finish(call, output, validity, cpu_work);
    return cpu_work;
}

} // namespace ninfer::models::moe::offload
