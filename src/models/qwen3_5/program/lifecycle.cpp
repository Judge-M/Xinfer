#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/disk_kv_profile.h"
#include "models/qwen3_5/execution/text.h"
#include "core/io/disk_kv_bridge.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

RankProgramImpl::RankProgramImpl(const execution::Parameters& values, const SequencePlanImpl& plan,
                                 DeviceContext& context, const StartupObserver& observer)
    : parameters(values), device(context), capacity(plan.capacity),
      max_concurrency(plan.max_concurrency), batch_execution(plan.batch_execution),
      decode_routes(plan.decode_routes), prefill_chunk(plan.prefill_chunk),
      draft_window(plan.draft_window), backend(plan.speculative_backend),
      proposal_head(plan.proposal_head), use_cuda_graph(plan.use_cuda_graph),
      kv_storage(plan.kv_storage), workspace_plan(plan.workspace),
      resources(context, plan.persistent, plan.workspace, observer),
      context_counts(plan.persistent.pinned_context_counts_bytes()),
      residencies(plan.max_concurrency), validation_marks(plan.max_concurrency),
      result_ready(context), drafts_ready(context), compute_retired(context),
      context_ready(context), prefill_timer(context), gpu_timer(context, plan.gpu_timing) {
    if (parameters.profile != plan.profile || parameters.profile->options != plan.features)
        throw std::invalid_argument("Qwen3.5 rank parameters differ from the prepared plan");
    std::vector<context::ContextTableStorage> tables{{0, &resources.decoder.text_kv.tables()}};
    if (auto* cache = resources.backend_kv()) tables.push_back({1, &cache->tables()});
    storage = std::make_unique<context::ContextStorage>(resources.context.span(),
                                                        resources.host_context.span(), tables);
    compute_actions =
        std::make_unique<context::ContextMigration>(device, *storage, device.execution_view());
    context_actions = std::make_unique<context::ContextMigration>(device, *storage);
    if (plan.moe) {
        std::vector<const moe::Parameters*> layers;
        for (const auto& block : parameters.text.layers)
            if (const auto* layer = std::get_if<moe::Parameters>(&block.ffn))
                layers.push_back(layer);
        resources.moe = plan.moe->create(layers, parameters.model.expert_banks(), device,
                                         plan.graph_probe ? moe::ResourcePurpose::GraphCalibration
                                                          : moe::ResourcePurpose::Execution);
    }
    if (!plan.graph_probe && plan.context_cache.enabled && !plan.context_cache.disk_path.empty()) {
        const std::size_t state_stride   = resources.context_records.at(0).bytes;
        const std::size_t main_stride    = resources.context_records.at(1).bytes;
        const std::size_t backend_stride = resources.context_records.size() > 2
                                               ? resources.context_records.at(2).bytes
                                               : 0U;
        const auto profile_dir = disk_kv_profile_directory(
            plan.context_cache.disk_path, plan.kv_storage, plan.linear_state_dtype,
            plan.speculative_backend, plan.proposal_head, main_stride, backend_stride, state_stride);
        disk_kv = std::make_unique<io::DiskKVBridge>(io::DiskKVBridge::Options{
            .base_path           = profile_dir.string(),
            .main_page_stride    = main_stride,
            .backend_page_stride = backend_stride,
            .state_page_stride   = state_stride,
            .capacity_bytes      = plan.context_cache.disk_capacity_bytes
                                       ? plan.context_cache.disk_capacity_bytes
                                       : (64ULL << 30),
            .verify_crc          = true,
            .direct_storage      = plan.context_cache.disk_direct_storage,
            .enable_zstd         = plan.context_cache.disk_zstd,
        });
        const std::size_t max_bytes = std::max({state_stride, main_stride, backend_stride});
        if (max_bytes) disk_spill_staging = PinnedHostBuffer(max_bytes);
    }
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (...) {
        device.bind_to_current_thread_noexcept();
        (void)cudaStreamSynchronize(device.stream());
        (void)cudaStreamSynchronize(device.transfer_stream());
    }
}

void RankProgramImpl::install_residencies(const ContextWork& work) {
    const auto vocabulary = static_cast<std::size_t>(parameters.profile->public_tokens);
    for (auto id : work.releases) {
        auto& residency = residencies[id.lane.value];
        if (!residency.installed || residency.id != id)
            throw std::logic_error("Qwen3.5 release no longer matches its residency");
        if (resources.vision) {
            const auto* active = resources.vision->current();
            if (active && active->owner.residency == residency.id)
                resources.vision->release(active->id);
        }
        residency.installed = false;
    }
    auto* counts = static_cast<std::int32_t*>(context_counts.data());
    for (const auto& binding : work.bindings) {
        const auto lane = binding.member.residency.lane.value;
        auto& residency = residencies[lane];
        if (resources.vision) {
            const auto* active = resources.vision->current();
            if (active && active->owner.residency == residency.id)
                resources.vision->release(active->id);
        }
        residency.id        = binding.member.residency;
        residency.sequence  = binding.member.sequence;
        residency.installed = true;
        residency.penalties =
            binding.sampling.presence_penalty != 0.0F || binding.sampling.frequency_penalty != 0.0F;
        if (!resources.token_counts.data || !residency.penalties) continue;
        Tensor destination = resources.token_counts.slice(1, static_cast<int>(lane), 1);
        if (binding.counts.empty()) {
            CUDA_CHECK(cudaMemsetAsync(destination.data, 0, destination.bytes(),
                                       device.transfer_stream()));
            continue;
        }
        binding.counts.restore({counts, vocabulary});
        CUDA_CHECK(cudaMemcpyAsync(destination.data, counts, vocabulary * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.transfer_stream()));
    }
}

void RankProgramImpl::execute_disk_work(const ContextWork& work) {
    if (!disk_kv || (work.disk_restores.empty() && work.disk_spills.empty())) return;
    const auto to_kind = [](std::uint8_t k) -> io::DiskKVKind {
        switch (k) {
        case 0:
            return io::DiskKVKind::MainKV;
        case 1:
            return io::DiskKVKind::BackendKV;
        default:
            return io::DiskKVKind::StateImage;
        }
    };
    if (!work.disk_restores.empty()) {
        std::array<std::vector<io::DiskKVRestoreTarget>, 3> batches;
        for (const auto& entry : work.disk_restores) {
            const auto dst = storage->range(entry.destination);
            batches[std::min<std::size_t>(entry.kind, 2)].push_back(io::DiskKVRestoreTarget{
                .id =
                    io::DiskKVIdentity{
                        .lo       = entry.hash_lo,
                        .hi       = entry.hash_hi,
                        .tag      = entry.page_index ^ entry.family_salt,
                        .frontier = entry.prefix_tokens,
                    },
                .destination = dst.data,
                .bytes       = dst.bytes,
            });
        }
        // Two-phase overlapped submit/finish across all non-empty DiskKV families
        // so NVMe DMA + GPU Zstd decompression overlap before D2D scatter.
        std::array<std::optional<io::DiskKVBridge::PendingDeviceBatch>, 3> pending;
        for (std::size_t k = 0; k < batches.size(); ++k) {
            if (batches[k].empty()) continue;
            pending[k] = disk_kv->submit_restore_batch_to_device(
                to_kind(static_cast<std::uint8_t>(k)), batches[k]);
        }
        for (std::size_t k = 0; k < batches.size(); ++k) {
            if (batches[k].empty()) continue;
            const auto kind = to_kind(static_cast<std::uint8_t>(k));
            const bool ok   = pending[k] &&
                            disk_kv->finish_restore_batch_to_device(*pending[k],
                                                                    device.transfer_stream());
            if (!ok) {
                for (const auto& t : batches[k]) {
                    std::vector<std::byte> host_buf(t.bytes);
                    if (!disk_kv->restore_page_to_host(t.id, kind, host_buf)) {
                        throw std::runtime_error("DiskKVBridge restore failed for cached prefix");
                    }
                    CUDA_CHECK(cudaMemcpyAsync(t.destination, host_buf.data(), t.bytes,
                                               cudaMemcpyHostToDevice, device.transfer_stream()));
                    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream()));
                }
            }
        }
    }
    if (!work.disk_spills.empty()) {
        bool synchronized = false;
        for (const auto& entry : work.disk_spills) {
            const io::DiskKVIdentity id{
                .lo       = entry.hash_lo,
                .hi       = entry.hash_hi,
                .tag      = entry.page_index ^ entry.family_salt,
                .frontier = entry.prefix_tokens,
            };
            const auto kind = to_kind(entry.kind);
            if (disk_kv->contains(id, kind)) continue;
            const auto src = storage->range(entry.source);
            if (src.device == Device::cpu()) {
                (void)disk_kv->spill_page_wait(
                    id, kind,
                    std::span<const std::byte>(static_cast<const std::byte*>(src.data), src.bytes),
                    std::chrono::milliseconds(30000));
            } else {
                if (!synchronized) {
                    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream()));
                    synchronized = true;
                }
                if (src.bytes > disk_spill_staging.size()) continue;
                CUDA_CHECK(cudaMemcpyAsync(disk_spill_staging.data(), src.data, src.bytes,
                                           cudaMemcpyDeviceToHost, device.transfer_stream()));
                CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream()));
                (void)disk_kv->spill_page_wait(
                    id, kind,
                    std::span<const std::byte>(
                        static_cast<const std::byte*>(disk_spill_staging.data()), src.bytes),
                    std::chrono::milliseconds(30000));
            }
        }
    }
}

void RankProgramImpl::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    if (request.ticket.frame.kind == runtime::FrameKind::Context) {
        if (context_operation) throw std::logic_error("Qwen3.5 context frame is occupied");
        context_operation =
            std::make_unique<ContextOperation>(ContextOperation{std::move(request), {}});
        context_operation->last_command = context_operation->request.command;
        context_actions->submit(context_operation->request.work.context);
        const auto& ctx_work = std::get<ContextWork>(context_operation->request.work.operation);
        install_residencies(ctx_work);
        execute_disk_work(ctx_work);
        context_ready.record(device.transfer_stream());
    } else {
        if (compute) throw std::logic_error("Qwen3.5 compute frame is occupied");
        gpu_timer.begin();
        compute = std::make_unique<ComputeOperation>(std::move(request));
        compute_actions->submit(compute->request.work.context);
        initialize_inputs(*compute);
    }
    progress();
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& input) {
    auto& operation             = require_compute(ticket);
    operation.last_command      = command;
    operation.decision          = std::move(input);
    operation.decision_supplied = true;
    progress();
}

void RankProgramImpl::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             Commit&& value) {
    auto& operation = require_compute(ticket);
    gpu_timer.resolve();
    operation.last_command = command;
    operation.commit       = std::move(value);
    operation.stage        = ComputeStage::Commit;
    progress();
}

void RankProgramImpl::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    auto& operation = require_compute(ticket);
    gpu_timer.resolve();
    operation.last_command = command;
    operation.cancelled    = true;
    progress();
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgramImpl::poll() {
    progress();
    if (events.empty()) return std::nullopt;
    auto event = std::move(events.front());
    events.pop_front();
    return event;
}

void RankProgramImpl::drain() {
    std::exception_ptr failure;
    const auto attempt = [&](auto&& action) {
        try {
            action();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    };
    attempt([&] { device.bind_to_current_thread(); });
    if (compute && compute->text) attempt([&] { compute->text->cancel(); });
    if (compute && compute->graph_target) attempt([&] { compute->graph_target->cancel(); });
    if (resources.moe) {
        attempt([&] { resources.moe->cancel(); });
        attempt([&] { resources.moe->synchronize(); });
    }
    attempt([&] { compute_actions->drain(); });
    attempt([&] { context_actions->drain(); });
    if (disk_kv) {
        attempt([&] {
            disk_kv->wait_idle();
            disk_kv->flush_indexes();
        });
    }
    const auto wait_stream = [](cudaStream_t stream) {
        const auto status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Qwen3.5 stream drain: ") +
                                     cudaGetErrorString(status));
    };
    attempt([&] { wait_stream(device.transfer_stream()); });
    attempt([&] { wait_stream(device.stream()); });
    compute.reset();
    context_operation.reset();
    events.clear();
    if (resources.vision)
        if (const auto* active = resources.vision->current()) resources.vision->release(active->id);
    if (failure) std::rethrow_exception(failure);
}

} // namespace ninfer::models::qwen3_5::detail
