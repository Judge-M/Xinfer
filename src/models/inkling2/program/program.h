#pragma once

#include "core/startup.h"
#include "models/common/graph_preparation.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/program/resources.h"
#include "models/inkling2/work.h"

#include <memory>
#include <optional>

namespace ninfer::models::inkling2 {
namespace detail {
class RankProgramImpl;
}

class RankProgram {
public:
    RankProgram(const execution::Parameters&, std::unique_ptr<Resources>, DeviceContext&);
    ~RankProgram();
    RankProgram(const RankProgram&)            = delete;
    RankProgram& operator=(const RankProgram&) = delete;

    [[nodiscard]] static constexpr runtime::ExecutionCapacity capacity() noexcept { return {1, 1}; }

    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    void prepare_commit(runtime::ExecutionTicket, Commit&) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();
    GraphPreparationSample prepare_execution(GraphPreparationMode = GraphPreparationMode::Complete);
    void release_execution();
    [[nodiscard]] const ExecutionPlan& plan() const;
    [[nodiscard]] MemorySpan input_storage();
    [[nodiscard]] RankMemoryUsage observe_resources() const;
    [[nodiscard]] RankMemoryBudget resource_budget() const;
    [[nodiscard]] std::optional<GraphMemorySummary> graph_memory_observation() const {
        return resource_budget().graphs;
    }
    void reset_measurement_peaks() noexcept;
    std::size_t adjust_vram_budget(std::size_t target_bytes);

private:
    std::unique_ptr<detail::RankProgramImpl> impl_;
};

[[nodiscard]] inline std::unique_ptr<RankProgram>
create_rank_program(const execution::Parameters& parameters, ExecutionPlan&& plan,
                    DeviceContext& device, const StartupObserver& = {},
                    std::optional<GraphPreparationMode> graph_mode = std::nullopt) {
    const bool use_graphs = plan.use_cuda_graph;
    auto resources        = std::make_unique<Resources>(std::move(plan), device, &parameters);
    auto program          = std::make_unique<RankProgram>(parameters, std::move(resources), device);
    if (use_graphs && graph_mode) (void)program->prepare_execution(*graph_mode);
    return program;
}

} // namespace ninfer::models::inkling2
