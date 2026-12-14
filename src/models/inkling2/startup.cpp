#include "models/inkling2/startup.h"

#include "core/platform.h"
#include "models/inkling2/program/graph_inputs.h"
#include "models/inkling2/work.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ninfer::models::inkling2 {

namespace {
bool can_narrow_dspark_targets(const EngineOptions& options) noexcept {
    return options.use_cuda_graph && options.purpose == EnginePurpose::Generation &&
           options.speculative.backend == SpeculativeBackend::DSpark &&
           options.speculative.length_policy == SpeculativeLengthPolicy::Adaptive &&
           options.speculative.draft_tokens >= 2;
}

std::vector<std::uint32_t> target_widths_for(const EngineOptions& options) {
    if (!can_narrow_dspark_targets(options)) return {};
    std::vector<std::uint32_t> widths;
    for (const auto width : {2U, 4U})
        if (width <= options.speculative.draft_tokens) widths.push_back(width);
    widths.push_back(options.speculative.draft_tokens + 1);
    return widths;
}

std::shared_ptr<const moe::Plan> describe_moe_plan(const ModelDefinition& source,
                                                   const execution::ModelProfile& profile) {
    std::vector<ExpertBankCacheSpec> banks;
    banks.reserve(source.expert_banks().size());
    for (const auto& bank : source.expert_banks())
        banks.push_back({bank.gate_up.layout, bank.down.layout, /*resident=*/false});

    std::vector<moe::LayerSpec> layers;
    layers.reserve(profile.text.layers.size());
    for (const auto& lp : profile.text.layers) {
        const auto& mp = lp.moe_passes.at(0);
        moe::LayerSpec spec{
            .bank            = mp.bank,
            .profile         = {mp.routed, {}},
            .epilogue        = ops::MoeEpilogue::Write,
            .hybrid          = {64, 15},
            .sigmoid_routing = mp.routing,
        };
        spec.priority.resize(mp.routed.experts);
        std::iota(spec.priority.begin(), spec.priority.end(), 0U);
        layers.push_back(std::move(spec));
    }

    std::vector<ExpertBankId> traversal;
    traversal.reserve(profile.config.text.logical_layers.size());
    for (const auto& logical : profile.config.text.logical_layers) {
        traversal.push_back(profile.text.layers.at(logical.physical_layer)
                                .moe_passes.at(logical.pass_index)
                                .bank);
    }
    return moe::describe_plan(banks, layers, traversal);
}

BatchExecutionSpec batch_spec(const EngineOptions& options) {
    return make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation);
}

} // namespace

RankPreparation::RankPreparation(const artifact::Reader& reader, RankLoadRequest request,
                                 DeviceContext& device)
    : device_(device), options_(std::move(request.options)), control_owner_(request.control_owner) {
    if (request.artifact != reader.artifact_id())
        throw artifact::ArtifactError("Inkling2 worker artifact differs from coordinator");
    auto definition = read_definition(reader, load_options(options_));
    load_.emplace(
        resolve_rank_load(reader, std::move(definition), std::move(request.rank), device.device()));
    memory_      = {load_->materialization().device_capacity_bytes,
                    load_->materialization().host_capacity_bytes, request.host_reservation_bytes};
    auto profile = execution::describe_model(load_->definition(), load_->weight_data(),
                                             load_->expert_data(), load_->rank_plan());
    plan_        = plan_execution(std::move(profile), options_, device.multiprocessor_count(),
                                  std::move(request.batches));
    capacity_    = describe_execution_capacity(plan_);
}

RankPreparation::~RankPreparation() = default;

runtime::PreparationMemory RankPreparation::memory() const { return memory_; }

void RankPreparation::materialize() {
    if (!load_) throw std::logic_error("Inkling2 rank weights are already materialized");
    instance_ = std::make_unique<Instance>(
        materialize_model(std::move(*load_), device_, &options_.startup_observer), plan_.profile);
    load_.reset();
}

runtime::RankPreparationReport RankPreparation::report(std::size_t available) const {
    if (!instance_) throw std::logic_error("Inkling2 parameters have not been materialized");
    const auto& model  = *instance_->model;
    const auto& s      = model.storage_stats();
    const auto reserve = graph_memory_.rebuild_estimate_bytes;
    return {.capacity             = {capacity_, available > reserve ? available - reserve : 0},
            .weight_bytes         = s.device_capacity_bytes + model.metadata_bytes(),
            .host_weight_bytes    = s.host_capacity_bytes,
            .staging_bytes        = s.peak_staging_bytes,
            .read_bytes           = s.read_bytes,
            .upload_bytes         = s.h2d_bytes,
            .load_seconds         = s.upload_seconds,
            .device_objects       = s.device_object_count,
            .host_objects         = s.host_object_count,
            .preparation_required = plan_.use_cuda_graph,
            .control_owner        = control_owner_};
}

void RankPreparation::prepare_probe() {
    if (!plan_.use_cuda_graph) return;
    create_probe(detail::graph_context_bytes(plan_));
}

void RankPreparation::prepare_rebuild_probe() {
    if (!plan_.use_cuda_graph) return;
    create_probe(capacity_.minimum_capacity().device_bytes);
}

void RankPreparation::create_probe(std::size_t context_bytes) {
    auto plan                               = plan_;
    plan.capacity                           = {};
    plan.capacity.device_bytes              = context_bytes;
    plan.capacity.runtime_reservation_bytes = plan.reservation_bytes();
    auto resources                          = std::make_unique<Resources>(std::move(plan), device_);
    probe_ = std::make_unique<RankProgram>(instance_->parameters, std::move(resources), device_);
}

void RankPreparation::calibrate() {
    if (!probe_) return;
    graph_memory_ = begin_graph_calibration(
        device_, [&](GraphPreparationMode mode) { return probe_->prepare_execution(mode); },
        [&] { probe_->release_execution(); });
    probe_.reset();
    device_.synchronize();
}

void RankPreparation::calibrate_rebuild() {
    if (!probe_) return;
    complete_graph_calibration(
        graph_memory_, device_,
        [&](GraphPreparationMode mode) { return probe_->prepare_execution(mode); },
        [&] { probe_->release_execution(); });
    probe_.reset();
    device_.synchronize();
}

void RankPreparation::prepare_execution() {
    instance_->program->prepare_execution(GraphPreparationMode::Capture);
}

void RankPreparation::prepare(runtime::ContextCapacity capacity, std::size_t available,
                              std::size_t available_host) {
    if (!instance_ || instance_->program)
        throw std::logic_error(
            "Inkling2 resource allocation requires weights and an empty resource slot");
    const auto reserve  = graph_memory_.rebuild_estimate_bytes;
    available           = available > reserve ? available - reserve : 0;
    const auto reserved = capacity_.reservation_bytes(capacity);
    const auto control =
        control_owner_ && NINFER_SHARED_PHYSICAL_MEMORY ? capacity_.control_bytes(capacity) : 0;
    if (reserved > available || control > available - reserved) {
        const auto required = reserved + control;
        throw std::runtime_error("Inkling2 rank allocation budget exceeded: required " +
                                 std::to_string(required) + " bytes, available " +
                                 std::to_string(available) + " bytes, shortfall " +
                                 std::to_string(required - available) + " bytes");
    }
    auto plan     = plan_;
    plan.capacity = runtime::resolve_context_capacity(
        ContextCapacityPolicy::explicit_capacity(capacity.device_bytes), capacity_, available,
        available_host, NINFER_SHARED_PHYSICAL_MEMORY != 0, control_owner_);
    auto resources = std::make_unique<Resources>(std::move(plan), device_);
    instance_->program =
        std::make_unique<RankProgram>(instance_->parameters, std::move(resources), device_);
}

void RankPreparation::release_resources() {
    if (instance_ && instance_->program) {
        instance_->program->drain();
        if (const auto graph = instance_->program->resource_budget().graphs)
            graph_memory_.rebuild_estimate_bytes =
                std::max(graph_memory_.rebuild_estimate_bytes, graph->preparation_peak_bytes);
        instance_->program.reset();
    }
}

void RankPreparation::select_narrow_targets(bool enabled, GraphMemorySummary measured) {
    if ((enabled && (!plan_.use_cuda_graph || !can_narrow_dspark_targets(options_))) ||
        (instance_ && instance_->program))
        throw std::logic_error("Inkling2 cannot change the decode graph catalog");
    probe_.reset();
    plan_.shape.narrow_dspark_targets = enabled;
    plan_.decode_routes               = make_decode_routes(plan_.shape, *plan_.batches);
    graph_memory_                     = measured;
}

PreparedRankDescription RankPreparation::describe() const {
    if (!instance_ || !instance_->program)
        throw std::logic_error("Inkling2 resources have not been prepared");
    const auto& p = instance_->program->plan();
    const auto& c = p.capacity;
    PreparedRankDescription out{{.rank    = p.profile->local.rank,
                                 .shape   = p.shape,
                                 .batches = p.batches->spec(),
                                 .state   = describe_state(p.state),
                                 .context = describe_context(p)}};
    out.observation.rank     = out.rank;
    out.observation.hardware = device_.properties().name;
    out.observation.memory   = instance_->program->observe_resources();

    out.budget = {.runtime_reservation_bytes         = c.runtime_reservation_bytes,
                  .minimum_runtime_reservation_bytes = c.minimum_runtime_reservation_bytes,
                  .context_capacity_bytes            = c.device_bytes,
                  .minimum_context_capacity_bytes    = c.minimum_device_bytes,
                  .context_control_budget_bytes      = c.control_reservation_bytes,
                  .available_after_weights_bytes     = c.available_after_weights_bytes,
                  .planned_slack_bytes               = c.planned_slack_bytes};
    if (plan_.use_cuda_graph) {
        auto observed     = instance_->program->resource_budget().graphs;
        out.budget.graphs = graph_memory_;
        if (observed) {
            out.budget.graphs->preparation_increment_bytes = observed->preparation_increment_bytes;
            out.budget.graphs->preparation_peak_bytes      = observed->preparation_peak_bytes;
        }
    }
    out.caches.push_back(p.main.page.geometry);
    if (p.dspark) out.caches.push_back(p.dspark->page.geometry);
    if (p.workspace.vision) out.vision_max_features = p.workspace.vision->max_features;
    return out;
}

std::unique_ptr<RankPreparation::Instance> RankPreparation::finish() && {
    if (!instance_ || !instance_->program)
        throw std::logic_error("Inkling2 execution resources have not been prepared");
    return std::move(instance_);
}

Frontend create_frontend(const ModelDefinition& definition, const EngineOptions& o) {
    return make_frontend(definition.resources(),
                         {o.chat_template_path, o.grammar_cache_bytes,
                          definition.config().vision.has_value(), o.max_context,
                          o.media_cache_bytes, o.media_live_bytes, o.media_preprocess_threads});
}

Startup::Startup(const artifact::Reader& reader, const artifact::Reader& rank,
                 const EngineOptions& options, Device device)
    : reader_(reader), definition_(read_definition(reader, load_options(options))),
      embedding_host_(options.embedding_host) {
    if (reader.artifact_id() != rank.artifact_id())
        throw artifact::ArtifactError("Inkling2 local artifact differs from coordinator");
    rank_ = options.deployment ? plan_parallel(*definition_, *options.deployment).ranks.at(0)
                               : plan_single_rank(*definition_);
    if (rank_.size != 1) throw std::invalid_argument("Inkling2 local startup requires one rank");

    const auto resident = resolve_rank_load(reader_, definition_, rank_, device, device,
                                            embedding_host_);
    profile             = execution::describe_model(*definition_, resident.weight_data(),
                                                    resident.expert_data(), resident.rank_plan());
    offload_            = describe_moe_plan(*definition_, *profile);
    placements_.push_back({WeightPlacement::Resident,
                           resident.materialization().device_capacity_bytes,
                           resident.materialization().resident_host_capacity_bytes});
    if (offload_ && !offload_->description().layers.empty()) {
        const auto host = resolve_rank_load(reader_, definition_, rank_, device, Device::cpu(),
                                            embedding_host_);
        placements_.push_back({WeightPlacement::HostExperts,
                               host.materialization().device_capacity_bytes,
                               host.materialization().resident_host_capacity_bytes});
    }
}

Frontend Startup::frontend(const EngineOptions& options) const {
    return create_frontend(*definition_, options);
}

bool Startup::narrow_targets(const EngineOptions& options) const noexcept {
    return can_narrow_dspark_targets(options);
}

std::vector<std::uint32_t> Startup::narrow_target_widths(const EngineOptions& options,
                                                         WeightPlacement) const {
    return target_widths_for(options);
}

std::optional<Startup::ExecutionPlan>
Startup::plan(DeviceContext& device, const EngineOptions& options, WeightPlacement placement,
              std::size_t available, std::size_t available_host_bytes,
              std::span<const std::uint32_t> target_widths) const {
    const bool host_experts      = placement == WeightPlacement::HostExperts;
    const auto& policy           = options.context_capacity;
    constexpr bool shared_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    const auto batches_spec      = batch_spec(options);
    const bool narrow            = !target_widths.empty();
    auto prototype               = host_experts ? offload_ : std::shared_ptr<const moe::Plan>{};

    auto base = plan_execution(profile, options, device.multiprocessor_count(), batches_spec,
                               prototype, /*graph_probe=*/false, narrow);
    const auto base_capacity    = describe_execution_capacity(base);
    const auto required_context = policy.mode == ContextCapacityMode::Explicit
                                      ? runtime::ContextCapacity{policy.explicit_bytes}
                                      : base_capacity.minimum_capacity();
    const auto required_bytes   = base_capacity.reservation_bytes(required_context) +
                                (shared_memory ? base_capacity.control_bytes(required_context) : 0);
    if (required_bytes > available) return std::nullopt;

    if (!host_experts) {
        auto resolution = runtime::resolve_context_capacity(policy, base_capacity, available,
                                                            available_host_bytes, shared_memory);
        base.capacity   = resolution;
        return Startup::ExecutionPlan{
            std::move(base),
            resolution,
            placement,
            base.shape.prefill_chunk,
            {{target_widths.begin(), target_widths.end()}, {}},
        };
    }

    const BatchExecutionPlan batches(batches_spec);
    auto geometries = moe::decode_geometries(batches, options.speculative.draft_tokens + 1);
    for (const auto width :
         target_widths.first(target_widths.empty() ? 0 : target_widths.size() - 1)) {
        for (const auto rows : batches.graph_rows())
            geometries.push_back(moe::decode_geometry(batches, rows, width));
    }
    const auto max_tokens = std::max<std::int32_t>(
        dimension(base.shape.prefill_chunk),
        dimension((options.speculative.draft_tokens + 1U) * options.max_concurrency));
    auto moe = offload_->resolve(
        available - required_bytes, max_tokens, geometries, options.moe.cpu_workers,
        options.moe.cpu_cores,
        moe::make_schedule_runtime_options(options, definition_->artifact_id()));
    if (!moe) return std::nullopt;

    auto final_plan = plan_execution(profile, options, device.multiprocessor_count(), batches_spec,
                                     moe, /*graph_probe=*/false, narrow);
    const auto final_capacity = describe_execution_capacity(final_plan);
    if (final_capacity.reservation_bytes(required_context) +
            (shared_memory ? final_capacity.control_bytes(required_context) : 0) >
        available)
        return std::nullopt;

    auto resolution     = runtime::resolve_context_capacity(policy, final_capacity, available,
                                                            available_host_bytes, shared_memory);
    final_plan.capacity = resolution;
    return Startup::ExecutionPlan{
        std::move(final_plan),
        resolution,
        placement,
        final_plan.shape.prefill_chunk,
        {{target_widths.begin(), target_widths.end()}, std::move(moe)},
    };
}

std::size_t Startup::upper_context_bytes(DeviceContext& device, const EngineOptions& options,
                                         const ExecutionPlan& candidate, std::size_t available,
                                         std::size_t available_host_bytes) const {
    const auto baseline =
        plan(device, options, candidate.placement, available, available_host_bytes);
    return baseline ? baseline->capacity.device_bytes : 0;
}

std::unique_ptr<ModelShard> Startup::materialize(DeviceContext& device, WeightPlacement placement,
                                                 const StartupObserver& observer) {
    auto resolved = resolve_rank_load(
        reader_, definition_, rank_, device.device(),
        placement == WeightPlacement::HostExperts ? Device::cpu() : device.device(),
        embedding_host_);
    return materialize_model(std::move(resolved), device, &observer);
}

GraphPreparationPlan Startup::graph_plan(const EngineOptions& options,
                                         const ExecutionPreparation& prep) const {
    return describe_graph_preparation(options, prep.moe.get(), prep.target_widths);
}

Startup::Calibration Startup::calibrate(const execution::Parameters& parameters,
                                        DeviceContext& device, const EngineOptions& options,
                                        const ExecutionPreparation& prep) const {
    return calibrate_graphs(parameters, device, options, prep.moe, prep.target_widths);
}

std::unique_ptr<RankPreparation> Startup::preparation(const artifact::Reader& reader,
                                                      const EngineOptions& options,
                                                      DeviceContext& device) const {
    return std::make_unique<RankPreparation>(
        reader,
        RankLoadRequest{.artifact = definition_->artifact_id(),
                        .rank     = rank_,
                        .options  = options,
                        .batches  = make_batch_execution_spec(
                            options.max_concurrency, 1,
                            options.use_cuda_graph && options.purpose == EnginePurpose::Generation),
                        .host_reservation_bytes =
                            options.enable_vision ? options.media_live_bytes : 0,
                        .control_owner = true},
        device);
}

PreparedSession Startup::session(const PreparedRankDescription& rank,
                                 std::uint32_t interval) const {
    ParallelPlan group;
    group.ranks.push_back(rank_);
    const RankResourceDescription& context = rank;
    return prepare_session(definition_, prepare_context(group, {&context, 1}), interval,
                           rank.vision_max_features);
}

std::string Startup::prefill_signature(std::uint32_t chunk) const {
    const auto& c = definition_->config().text;
    return "inkling2:h=" + std::to_string(c.hidden) +
           ";logical=" + std::to_string(c.logical_layer_count()) +
           ";chunk=" + std::to_string(chunk);
}

std::string Startup::prefill_signature(const ExecutionPreparation& prep,
                                       std::uint32_t chunk) const {
    auto out = prefill_signature(chunk);
    if (prep.moe) out += ";offload=" + std::to_string(prep.moe->description().cache_bytes);
    return out;
}

} // namespace ninfer::models::inkling2
