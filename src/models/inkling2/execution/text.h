#pragma once

#include <limits>

#include "models/common/moe/schedule.h"
#include "models/common/vision/execution.h"
#include "models/inkling2/execution/loop_residual.h"
#include "models/inkling2/execution/relative_attention.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace ninfer::models::inkling2::execution {

struct TextExecution {
    MemoryArena& workspace;
    AttentionExecution attention;
    moe::Schedule* experts = nullptr;
};

class TextRun {
public:
    TextRun(const Parameters&, TextExecution, BatchView, StateUpdate, CudaExecutionView);

    void stem(std::optional<models::vision::EmbeddingView> visual = {});
    void begin_forward(Tensor& final_hidden, Tensor aux = {});
    [[nodiscard]] bool advance_visit(const FullAttentionSubmit& submit = {});
    void forward(Tensor& final_hidden, const FullAttentionSubmit& submit = {}, Tensor aux = {});

    void begin_graph(Tensor final_hidden, Tensor aux = {});
    [[nodiscard]] Tensor moe_out() const noexcept { return roots_.moe_out; }
    void graph_mixer(std::size_t visit, const FullAttentionSubmit& submit = {});
    void graph_moe(std::size_t visit, const moe::GpuCall& call);
    void graph_feature(std::size_t visit);

    // Computes the exact FullAttentionReadout bindings for batched CUDA Graph capture.
    [[nodiscard]] std::vector<FullAttentionReadout>
    plan_full_readouts(ops::ContextBucketRange buckets) const;

private:
    enum class VisitPhase { BeforeLayer, PollMoe };

    [[nodiscard]] RelativeAttentionRun attention_run(const LogicalLayerConfig&) const;
    void reset_residual(Tensor final_hidden, Tensor aux);
    void run_attention(const LogicalLayerConfig&, const FullAttentionSubmit&);

    const Parameters& parameters_;
    TextExecution execution_;
    BatchView batch_;
    StateUpdate update_;
    CudaExecutionView cuda_;
    std::int32_t columns_;
    MemoryArena::Scope scope_;
    workspace::MainRoots roots_;
    std::optional<LoopResidualRun> residual_;
    std::optional<moe::Schedule::Activity> expert_activity_;
    std::optional<MemoryArena::Scope> visit_scope_;
    Tensor final_hidden_;
    Tensor mlp_in_;
    std::size_t visit_ = 0;
    VisitPhase phase_  = VisitPhase::BeforeLayer;
    std::size_t graph_visit_ = std::numeric_limits<std::size_t>::max();
    LoopResidualRun::State graph_mixer_state_{};
    LoopResidualRun::State graph_moe_state_{};
};

} // namespace ninfer::models::inkling2::execution
