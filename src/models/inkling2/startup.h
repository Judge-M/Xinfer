#pragma once

#include "models/common/moe/schedule.h"
#include "models/common/startup.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/load.h"
#include "models/inkling2/parallel/preparation.h"
#include "models/inkling2/program/graph_preparation.h"
#include "models/inkling2/program/resources.h"
#include "models/inkling2/runtime_types.h"
#include "models/registry.h"
#include "runtime/executor/preparation.h"
#include "runtime/executor/rank_worker.h"

namespace ninfer::models::inkling2 {

struct PreparedRankDescription : RankResourceDescription {
    std::uint32_t vision_max_features = 0;
};

class RankPreparation {
public:
    using Types    = RuntimeTypes;
    using Instance = runtime::RankModelInstance<Types>;

    RankPreparation(const artifact::Reader&, RankLoadRequest, DeviceContext&);
    ~RankPreparation();
    RankPreparation(const RankPreparation&)            = delete;
    RankPreparation& operator=(const RankPreparation&) = delete;

    [[nodiscard]] runtime::PreparationMemory memory() const;
    [[nodiscard]] runtime::RankPreparationReport report(std::size_t available_bytes) const;
    void materialize();
    void prepare_probe();
    void calibrate();
    void prepare_rebuild_probe();
    void calibrate_rebuild();
    void prepare_execution();
    void prepare(runtime::ContextCapacity, std::size_t available_bytes,
                 std::size_t available_host_bytes);
    void release_resources();
    void select_narrow_targets(bool enabled, GraphMemorySummary measured = {});

    [[nodiscard]] GraphMemorySummary graph_memory() const noexcept { return graph_memory_; }

    [[nodiscard]] PreparedRankDescription describe() const;
    [[nodiscard]] std::unique_ptr<Instance> finish() &&;

private:
    void create_probe(std::size_t context_bytes);

    DeviceContext& device_;
    EngineOptions options_;
    runtime::PreparationMemory memory_;
    bool control_owner_ = true;
    std::optional<ResolvedLoadPlan> load_;
    ExecutionPlan plan_;
    runtime::ContextCapacityPlan capacity_;
    std::unique_ptr<Instance> instance_;
    std::unique_ptr<RankProgram> probe_;
    GraphMemorySummary graph_memory_;
};

struct ExecutionPreparation {
    std::vector<std::uint32_t> target_widths;
    std::shared_ptr<const moe::Plan> moe;
};

class Startup {
public:
    using Types         = RuntimeTypes;
    using Preparation   = RankPreparation;
    using ExecutionPlan = models::ExecutionPlan<inkling2::ExecutionPlan, ExecutionPreparation>;
    using Calibration   = GraphCalibration;

    Startup(const artifact::Reader&, const artifact::Reader& rank, const EngineOptions&, Device);

    [[nodiscard]] const auto& definition() const { return definition_; }

    [[nodiscard]] Frontend frontend(const EngineOptions&) const;
    [[nodiscard]] std::unique_ptr<Preparation>
    preparation(const artifact::Reader&, const EngineOptions&, DeviceContext&) const;
    [[nodiscard]] bool narrow_targets(const EngineOptions&) const noexcept;
    [[nodiscard]] PreparedSession session(const PreparedRankDescription&,
                                          std::uint32_t checkpoint_interval) const;

    [[nodiscard]] std::optional<ExecutionPlan>
    plan(DeviceContext&, const EngineOptions&, WeightPlacement, std::size_t available,
         std::size_t available_host_bytes, std::span<const std::uint32_t> target_widths = {}) const;
    [[nodiscard]] std::vector<std::uint32_t> narrow_target_widths(const EngineOptions&,
                                                                  WeightPlacement) const;
    [[nodiscard]] std::size_t upper_context_bytes(DeviceContext&, const EngineOptions&,
                                                  const ExecutionPlan&, std::size_t available,
                                                  std::size_t available_host_bytes) const;
    [[nodiscard]] std::unique_ptr<ModelShard> materialize(DeviceContext&, WeightPlacement,
                                                          const StartupObserver&);
    [[nodiscard]] GraphPreparationPlan graph_plan(const EngineOptions&,
                                                  const ExecutionPreparation&) const;
    [[nodiscard]] Calibration calibrate(const execution::Parameters&, DeviceContext&,
                                        const EngineOptions&, const ExecutionPreparation&) const;
    [[nodiscard]] std::span<const WeightCandidate> placements() const { return placements_; }

    [[nodiscard]] Architecture architecture() const noexcept { return Architecture::Inkling2; }

    [[nodiscard]] std::string prefill_signature(std::uint32_t chunk) const;
    [[nodiscard]] std::string prefill_signature(const ExecutionPreparation&,
                                                std::uint32_t chunk) const;

    std::shared_ptr<const execution::ModelProfile> profile;

private:
    const artifact::Reader& reader_;
    std::shared_ptr<const ModelDefinition> definition_;
    RankPlan rank_;
    bool embedding_host_ = false;
    std::vector<WeightCandidate> placements_;
    std::shared_ptr<const moe::Plan> offload_;
};

[[nodiscard]] Frontend create_frontend(const ModelDefinition&, const EngineOptions&);

} // namespace ninfer::models::inkling2
