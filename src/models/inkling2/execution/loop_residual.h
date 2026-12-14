#pragma once

#include "models/inkling2/execution/batch.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/execution/workspace.h"
#include "models/inkling2/state/context.h"

namespace ninfer::models::inkling2::execution {

class LoopResidualRun {
public:
    struct State {
        std::uint32_t num_blocks     = 0;
        std::uint32_t prelude_blocks = 0;
        bool prelude_dests_ready     = false;
    };

    LoopResidualRun(const Parameters&, workspace::MainRoots&, const BatchView&, const StateViews&,
                    const ops::RaggedSequenceView*, const RecordWindow*, Tensor aux,
                    std::optional<std::uint32_t> final_aux_slot, MemoryArena&, CudaExecutionView);

    [[nodiscard]] State state() const noexcept {
        return {num_blocks_, prelude_blocks_, prelude_dests_ready_};
    }
    void restore(State saved) noexcept {
        num_blocks_          = saved.num_blocks;
        prelude_blocks_      = saved.prelude_blocks;
        prelude_dests_ready_ = saved.prelude_dests_ready;
    }

    void begin_visit(const LogicalLayerConfig& logical, std::size_t visit_index);
    void after_attention(const LogicalLayerConfig& logical, const Tensor& attn_proj,
                         Tensor& mlp_in_bf16);
    void after_mlp(const LogicalLayerConfig& logical, std::size_t visit_index,
                   const Tensor& moe_out, Tensor& final_hidden);

private:
    [[nodiscard]] bool at_core_start(const LogicalLayerConfig&) const;
    [[nodiscard]] bool starts_block(const LogicalLayerConfig&) const;
    [[nodiscard]] Tensor stack_slot(std::uint32_t slot) const;
    [[nodiscard]] Tensor view_tokens(const Tensor&) const;
    void capture_aux(std::uint32_t, const Tensor&);
    void restart(const PhysicalLayerParameters&);
    void blend_attention(const LogicalLayerConfig&, const PhysicalLayerParameters&);
    void initial_attention_norm(const LogicalLayerConfig&, const PhysicalLayerParameters&);

    const TextParameters& parameters_;
    const TextConfig& config_;
    const TextProfile& profile_;
    workspace::MainRoots& roots_;
    const BatchView& batch_;
    const StateViews& states_;
    const ops::RaggedSequenceView* ragged_;
    const RecordWindow* records_;
    Tensor aux_;
    std::optional<std::uint32_t> final_aux_slot_;
    MemoryArena& arena_;
    CudaExecutionView cuda_;
    std::uint32_t num_blocks_     = 0;
    std::uint32_t prelude_blocks_ = 0;
    bool prelude_dests_ready_     = false;
};

} // namespace ninfer::models::inkling2::execution
