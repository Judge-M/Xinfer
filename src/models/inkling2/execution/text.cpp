#include "models/inkling2/execution/text.h"

#include "core/nvtx.h"
#include "models/inkling2/execution/moe.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/rmsnorm.h"

#include <stdexcept>
#include <thread>

namespace ninfer::models::inkling2::execution {
namespace {

std::int32_t text_columns(const BatchView& batch, const StateUpdate& update) {
    const auto* packed = std::get_if<PackedPrefillUpdate>(&update);
    if (batch.tokens < 1 || batch.rows < 1 ||
        (packed && (batch.rows != 1 || packed->ragged.total_tokens() != batch.tokens)) ||
        (std::holds_alternative<SequenceUpdate>(update) && batch.rows != 1) ||
        (std::holds_alternative<StepUpdate>(update) && batch.tokens != 1))
        throw std::invalid_argument("Inkling2 forward has inconsistent state-write extents");
    return dimension(std::uint64_t(batch.tokens) * batch.rows);
}

ops::MoeTokenValidity moe_validity(const BatchView& batch, const StateUpdate& update) {
    return std::holds_alternative<PackedPrefillUpdate>(update)
               ? ops::MoeTokenValidity{}
               : ops::MoeTokenValidity{batch.valid_columns, batch.tokens};
}

} // namespace

TextRun::TextRun(const Parameters& parameters, TextExecution execution, BatchView batch,
                 StateUpdate update, CudaExecutionView cuda)
    : parameters_(parameters), execution_(execution), batch_(batch), update_(std::move(update)),
      cuda_(cuda), columns_(text_columns(batch_, update_)), scope_(execution_.workspace.scope()),
      roots_(workspace::main_roots(execution_.workspace, *parameters_.profile, columns_)) {}

void TextRun::stem(std::optional<models::vision::EmbeddingView> visual) {
    const auto& config = parameters_.profile->config.text;
    const int hidden   = dimension(config.hidden);
    auto slot0         = roots_.stack.slice(2, 0, 1).view({hidden, columns_});
    {
        auto scope = execution_.workspace.scope();
        auto emb   = execution_.workspace.alloc(DType::BF16, {hidden, columns_});
        ops::embedding(batch_.ids.view({columns_}), parameters_.text.embedding, emb, cuda_);
        ops::rmsnorm(emb, parameters_.text.embed_norm, config.norm_epsilon, /*unit_offset=*/false,
                     slot0, cuda_);
    }
    if (visual) {
        for (const auto& slice : visual->slices)
            if (slice.features.numel() != 0)
                ops::scatter(slice.features, slice.columns, slot0, cuda_);
    }
}

RelativeAttentionRun TextRun::attention_run(const LogicalLayerConfig& logical) const {
    return RelativeAttentionRun(parameters_, logical, batch_, execution_.attention,
                                roots_.attn_in_bf16, roots_.attn_proj, execution_.workspace, cuda_,
                                std::get_if<RecordWindow>(&update_));
}

std::vector<FullAttentionReadout>
TextRun::plan_full_readouts(ops::ContextBucketRange buckets) const {
    if (std::holds_alternative<PackedPrefillUpdate>(update_))
        throw std::logic_error("Inkling2 graph readouts require batched execution");

    const auto& config = parameters_.profile->config.text;
    std::vector<FullAttentionReadout> readouts;
    readouts.reserve(config.full_layers);
    for (const auto& logical : config.logical_layers) {
        if (logical.is_swa) continue;
        auto attention = attention_run(logical);
        readouts.push_back(attention.readout(buckets));
    }
    return readouts;
}

void TextRun::reset_residual(Tensor final_hidden, Tensor aux) {
    const auto* packed = std::get_if<PackedPrefillUpdate>(&update_);
    const auto* ragged = packed ? &packed->ragged : nullptr;
    residual_.emplace(parameters_, roots_, batch_, execution_.attention.states, ragged,
                      std::get_if<RecordWindow>(&update_), aux,
                      parameters_.dspark ? parameters_.profile->config.dspark->final_aux_slot
                                         : std::nullopt,
                      execution_.workspace, cuda_);
    final_hidden_ = final_hidden;
    visit_        = 0;
    phase_        = VisitPhase::BeforeLayer;
}

void TextRun::run_attention(const LogicalLayerConfig& logical,
                            const FullAttentionSubmit& submit) {
    const auto* packed = std::get_if<PackedPrefillUpdate>(&update_);
    if (packed) {
        relative_attention_ragged(parameters_, logical, batch_, packed->ragged,
                                  execution_.attention, roots_.attn_in_bf16, roots_.attn_proj,
                                  execution_.workspace, cuda_);
    } else {
        auto attention = attention_run(logical);
        attention.execute(submit);
    }
}

void TextRun::begin_graph(Tensor final_hidden, Tensor aux) {
    expert_activity_.reset();
    visit_scope_.reset();
    graph_visit_       = std::numeric_limits<std::size_t>::max();
    graph_mixer_state_ = {};
    graph_moe_state_   = {};
    reset_residual(final_hidden, aux);
}

void TextRun::graph_mixer(std::size_t visit, const FullAttentionSubmit& submit) {
    const auto& logical = parameters_.profile->config.text.logical_layers.at(visit);
    // LayerGraphDefinition captures mixer first, then each subset and an optional steady pass
    // for the same layer; reset LoopResidualRun to this layer's entry state on retries.
    if (visit != graph_visit_) {
        graph_mixer_state_ = residual_->state();
        graph_visit_       = visit;
    } else {
        residual_->restore(graph_mixer_state_);
    }
    residual_->begin_visit(logical, visit);
    run_attention(logical, submit);
    graph_moe_state_ = residual_->state();
}

void TextRun::graph_moe(std::size_t visit, const moe::GpuCall& call) {
    const auto& config  = parameters_.profile->config.text;
    const auto& logical = config.logical_layers.at(visit);
    const int hidden    = dimension(config.hidden);
    auto& arena         = execution_.workspace;
    auto scope          = arena.scope();
    if (visit != graph_visit_)
        throw std::logic_error("Inkling2 graph_moe called before graph_mixer for layer");
    residual_->restore(graph_moe_state_);
    auto mlp_in = arena.alloc(DType::BF16, {hidden, columns_, 1});
    residual_->after_attention(logical, roots_.attn_proj, mlp_in);
    call(mlp_in.view({hidden, columns_}), roots_.moe_out, moe_validity(batch_, update_), arena, {});
}

void TextRun::graph_feature(std::size_t visit) {
    const auto& logical = parameters_.profile->config.text.logical_layers.at(visit);
    residual_->after_mlp(logical, visit, roots_.moe_out, final_hidden_);
}

void TextRun::begin_forward(Tensor& final_hidden, Tensor aux) {
    visit_scope_.reset();
    expert_activity_.reset();
    reset_residual(final_hidden, aux);
    if (execution_.experts) {
        if (auto activity = execution_.experts->begin(columns_, batch_.active_tokens))
            expert_activity_.emplace(std::move(*activity));
    }
}

bool TextRun::advance_visit(const FullAttentionSubmit& submit) {
    const auto& config = parameters_.profile->config.text;
    const int hidden   = dimension(config.hidden);
    auto& arena        = execution_.workspace;
    const auto validity = moe_validity(batch_, update_);

    while (visit_ < config.logical_layers.size()) {
        const auto& logical = config.logical_layers[visit_];
        const auto& mp_prof =
            parameters_.profile->text.layers.at(logical.physical_layer).moe_passes.at(
                logical.pass_index);
        if (phase_ == VisitPhase::BeforeLayer) {
            if (execution_.experts && !execution_.experts->try_before_layer(mp_prof.bank))
                return false;
            nvtx::ScopedRange range(nvtx::Name::TextLayer, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(visit_));
            residual_->begin_visit(logical, visit_);
            run_attention(logical, submit);
            visit_scope_.emplace(arena.scope());
            mlp_in_ = arena.alloc(DType::BF16, {hidden, columns_, 1});
            residual_->after_attention(logical, roots_.attn_proj, mlp_in_);
            if (execution_.experts) {
                const auto& offload = parameters_.text.layers.at(logical.physical_layer)
                                          .moe_passes.at(logical.pass_index)
                                          .offload.value();
                if (!execution_.experts->start(mp_prof.bank, mlp_in_.view({hidden, columns_}),
                                               roots_.moe_out, validity, arena, {}, &offload)) {
                    phase_ = VisitPhase::PollMoe;
                    return false;
                }
            } else {
                routed_moe(parameters_, logical, mlp_in_.view({hidden, columns_}), validity,
                           roots_.moe_out, arena, cuda_);
            }
        } else {
            if (!execution_.experts->poll()) return false;
        }
        residual_->after_mlp(logical, visit_, roots_.moe_out, final_hidden_);
        visit_scope_.reset();
        phase_ = VisitPhase::BeforeLayer;
        ++visit_;
    }

    expert_activity_.reset();
    residual_.reset();
    return true;
}

void TextRun::forward(Tensor& final_hidden, const FullAttentionSubmit& submit, Tensor aux) {
    begin_forward(final_hidden, aux);
    while (!advance_visit(submit)) std::this_thread::yield();
}

} // namespace ninfer::models::inkling2::execution
