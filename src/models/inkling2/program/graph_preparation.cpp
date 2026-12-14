#include "models/inkling2/program/graph_preparation.h"

#include "core/startup.h"
#include "models/inkling2/program/graph_inputs.h"
#include "models/inkling2/program/planning.h"
#include "models/inkling2/program/program.h"

namespace ninfer::models::inkling2 {
namespace {

ExecutionPlan make_graph_probe_plan(std::shared_ptr<const execution::ModelProfile> profile,
                                    DeviceContext& device, const EngineOptions& options,
                                    std::shared_ptr<const moe::Plan> moe,
                                    std::span<const std::uint32_t> target_widths,
                                    bool startup_working_set) {
    auto batches = make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation);
    auto plan = plan_execution(std::move(profile), options, device.multiprocessor_count(),
                               std::move(batches), std::move(moe), /*graph_probe=*/true,
                               /*narrow_dspark=*/!target_widths.empty());
    plan.capacity              = {};
    plan.capacity.device_bytes = startup_working_set
                                     ? describe_execution_capacity(plan).minimum_capacity().device_bytes
                                     : detail::graph_context_bytes(plan);
    plan.capacity.runtime_reservation_bytes = plan.reservation_bytes();
    return plan;
}

} // namespace

GraphPreparationPlan describe_graph_preparation(const EngineOptions& options, const moe::Plan* moe,
                                                std::span<const std::uint32_t> target_widths) {
    GraphPreparationPlan out;
    if (!options.use_cuda_graph || options.purpose != EnginePurpose::Generation) return out;
    out.target_widths.assign(target_widths.begin(), target_widths.end());
    if (out.target_widths.empty() && options.speculative.backend == SpeculativeBackend::DSpark)
        out.target_widths.push_back(options.speculative.draft_tokens + 1);
    if (!moe) return out;
    out.segmented = true;
    const BatchExecutionPlan batches(make_batch_execution_spec(options.max_concurrency, 1, true));
    for (const auto batch : batches.graph_rows()) {
        for (const auto& layer : moe->description().layers) {
            out.layers_by_batch.push_back(
                moe->graph_plan(layer.bank, moe::decode_geometry(batches, batch, 1)));
            for (const auto width : out.target_widths)
                out.layers_by_batch.push_back(
                    moe->graph_plan(layer.bank, moe::decode_geometry(batches, batch, width)));
        }
    }
    return out;
}

GraphCalibration calibrate_graphs(const execution::Parameters& parameters, DeviceContext& device,
                                  const EngineOptions& options,
                                  std::shared_ptr<const moe::Plan> moe,
                                  std::span<const std::uint32_t> target_widths) {
    GraphCalibration result;
    result.plan = describe_graph_preparation(options, moe.get(), target_widths);
    if (!options.use_cuda_graph || options.purpose != EnginePurpose::Generation) return result;
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaGraphCalibration);

    auto probe = create_rank_program(
        parameters,
        make_graph_probe_plan(parameters.profile, device, options, moe, target_widths, false),
        device);
    result.memory = begin_graph_calibration(
        device, [&](GraphPreparationMode mode) { return probe->prepare_execution(mode); },
        [&] { probe->release_execution(); });
    probe.reset();
    device.synchronize();

    probe = create_rank_program(
        parameters,
        make_graph_probe_plan(parameters.profile, device, options, moe, target_widths, true),
        device);
    complete_graph_calibration(
        result.memory, device,
        [&](GraphPreparationMode mode) { return probe->prepare_execution(mode); },
        [&] { probe->release_execution(); });
    probe.reset();
    device.synchronize();
    phase.complete();
    return result;
}

} // namespace ninfer::models::inkling2
