#include "models/glm5next/program/internal.h"

#include "core/transfer.h"

#include <algorithm>
#include <vector>

namespace ninfer::models::glm5next::detail {
Tensor RankProgramImpl::draft_proposals(int batch, int columns) {
    const auto& region = frame.speculative->drafts;
    return parameters.mtp ? resources.packed(region, {batch, columns}).permute({1, 0, 2, 3})
                          : resources.packed(region, {columns, batch});
}

void RankProgramImpl::prepare_speculative() {
    auto& f           = *compute;
    const auto& work  = std::get<SpeculativeWork>(f.request.work.operation);
    const auto& io    = frame;
    const auto rank   = parameters.profile->local.rank;
    const auto& route = *work.speculative;
    const int b = work.rows.size(), d = static_cast<int>(route.mtp_steps),
              width = dimension(route.verify_width);
    f.physical      = work.batch;
    f.tokens        = width;
    f.sequence      = false;
    std::vector<std::uint32_t> valid(b);
    for (int i = 0; i < b; ++i) valid[i] = work.draft_extents[i] + 1;
    prepare_inputs(work.rows, f.physical, width, {valid.data(), work.rows.size()});
    const auto i32 = [&](const TensorRegion& r) {
        return static_cast<std::int32_t*>(host(r).data);
    };
    const auto physical_rows = f.batch.rows;
    std::fill_n(i32(io.speculative->extents), physical_rows, 0);
    if (io.mtp)
        for (const auto& step : io.mtp->draft_steps) {
            std::fill_n(i32(step.positions), physical_rows, 0);
            std::fill_n(i32(step.valid_columns), physical_rows, 0);
        }
    f.draft_visible.assign(parameters.mtp ? d : int(route.head_columns != 0), 0);
    for (int i = 0; i < b; ++i) {
        const auto logical              = f.physical.members[i];
        const auto& r                   = work.rows[logical];
        i32(io.speculative->extents)[i] = work.draft_extents[logical];
        if (parameters.draft && work.draft_extents[logical]) {
            // Active rows always run the full masked proposal block.
            const auto end     = r.main_frontier + shape.draft_tokens + 1;
            f.draft_visible[0] = std::max(f.draft_visible[0], end);
        }
        if (parameters.mtp)
            for (int s = 0; s < d; ++s) {
                const auto& step  = io.mtp->draft_steps[s];
                const bool active = std::uint32_t(s) < work.draft_extents[logical];
                i32(step.positions)[i] =
                    r.mtp_frontier + std::min<std::uint32_t>(s, work.draft_extents[logical]);
                i32(step.valid_columns)[i] = active;
                if (active && r.attention_rank == rank)
                    f.draft_visible[s] = std::max(f.draft_visible[s], r.mtp_frontier + s + 1);
            }
    }
    if (parameters.mtp)
        for (const auto& step : io.mtp->draft_steps)
            fill_local_metadata(step, 1, f.batch.attention.rows);
    f.hidden               = target_hidden(f.batch);
    const bool read_drafts = !f.decision;
    const int steps = parameters.mtp ? dimension(shape.draft_tokens) : static_cast<int>(route.head_columns);
    bool all_preset = false, any_preset = false;
    if (!work.preset_drafts.empty()) {
        all_preset = true;
        for (int i = 0; i < b; ++i) {
            const auto logical = f.physical.members[i];
            if (!work.draft_extents[logical]) continue;
            if (!work.preset_drafts[logical].empty())
                any_preset = true;
            else
                all_preset = false;
        }
    }
    const auto upload_preset = [&] {
        const auto& drafts_region = io.speculative->drafts;
        const std::size_t bytes   = std::size_t(b) * steps * sizeof(TokenId);
        auto pinned               = output(drafts_region);
        auto* pinned_ids          = static_cast<TokenId*>(pinned.data);
        auto* conf                = io.draft_confidences
                                        ? static_cast<float*>(output(*io.draft_confidences).data)
                                        : nullptr;
        std::vector<TokenId> staging(std::size_t(b) * steps);
        if (all_preset) {
            std::fill_n(pinned_ids, std::size_t(b) * steps, TokenId{0});
            if (conf) std::fill_n(conf, std::size_t(b) * steps, 0.0F);
        }
        bool need_sparse_q = false;
        for (int i = 0; i < b; ++i) {
            const auto logical = f.physical.members[i];
            const auto& preset = work.preset_drafts[logical];
            if (preset.empty()) continue;
            need_sparse_q |= !parameters.mtp && work.rows[logical].sampling.temperature > 0.0F;
            for (int s = 0; s < steps; ++s) {
                const TokenId id = std::size_t(s) < preset.size() ? preset[s] : TokenId{0};
                const auto index = parameters.mtp ? std::size_t(s) * b + i : std::size_t(i) * steps + s;
                pinned_ids[index] = id;
                staging[index]    = id;
                if (conf) conf[parameters.mtp ? s * route.physical_rows + i : i * steps + s] = 0.0F;
            }
        }
        if (all_preset) {
            upload_region(frame.ingress, frame.ingress.bytes);
            copy_bytes_async(drafts_region.region.bind(resources.fixed()).subspan(0, bytes),
                             pinned.subspan(0, bytes), cuda);
        } else {
            auto dev_span = drafts_region.region.bind(resources.fixed());
            if (parameters.mtp) {
                copy_bytes(dev_span.subspan(0, bytes),
                           ConstMemorySpan{staging.data(), bytes, Device::cpu()}, cuda);
            } else {
                for (int i = 0; i < b; ++i) {
                    const auto logical = f.physical.members[i];
                    if (work.preset_drafts[logical].empty()) continue;
                    const auto off  = std::size_t(i) * steps * sizeof(TokenId);
                    const auto span = std::size_t(steps) * sizeof(TokenId);
                    copy_bytes_async(dev_span.subspan(off, span), pinned.subspan(off, span), cuda);
                }
            }
        }
        if (need_sparse_q && io.dflash) {
            const int k = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
            const auto elems = std::size_t(k) * steps * b;
            std::vector<TokenId> cand_ids(elems, 0);
            std::vector<float> cand_q(elems, 0.0F);
            for (int i = 0; i < b; ++i) {
                const auto& preset = work.preset_drafts[f.physical.members[i]];
                for (std::size_t s = 0; s < preset.size() && s < std::size_t(steps); ++s) {
                    const auto base = (std::size_t(i) * steps + s) * k;
                    cand_ids[base]  = preset[s];
                    cand_q[base]    = 1.0F;
                }
            }
            copy_bytes(io.dflash->candidate_ids.region.bind(resources.fixed())
                           .subspan(0, elems * sizeof(TokenId)),
                       ConstMemorySpan{cand_ids.data(), elems * sizeof(TokenId), Device::cpu()},
                       cuda);
            copy_bytes(io.dflash->proposal_q.region.bind(resources.fixed())
                           .subspan(0, elems * sizeof(float)),
                       ConstMemorySpan{cand_q.data(), elems * sizeof(float), Device::cpu()}, cuda);
        }
    };
    const auto drafts = draft_proposals(b, steps);
    if (graphs) {
        const auto& graph_route =
            f.graph_route.emplace(f.physical.shape, route.verify_width, route.mtp_steps,
                                  route.head_columns, route.graph_entry);
        std::vector<ops::ContextBucket> draft_buckets;
        draft_buckets.reserve(f.draft_visible.size());
        for (const auto bound : f.draft_visible)
            draft_buckets.push_back(ops::select_context_bucket(std::max(1U, bound)));
        const auto main_bucket =
            ops::select_context_bucket(std::max(1U, f.batch.attention.max_visible_tokens));
        const ProposalReplay proposal{.buckets = draft_buckets, .readback = read_drafts};
        const auto replay_active = active_tokens(f.batch);
        models::TargetProgress progress = models::TargetProgress::Complete;
        if (graph_route.width > 1 &&
            graphs->topology() == models::ProposalTopology::SplitProposal) {
            if (all_preset) {
                upload_preset();
                if (read_drafts) drafts_done.record(cuda.stream());
            } else {
                graphs->launch_proposal(graph_route, proposal);
                if (any_preset) upload_preset();
            }
            progress = graphs->start_target(
                graph_route,
                {.bucket = main_bucket, .head = true, .active_tokens = replay_active});
        } else {
            progress = graphs->start_target(graph_route,
                                            {.bucket        = main_bucket,
                                             .head          = true,
                                             .active_tokens = replay_active,
                                             .proposal      = proposal});
        }
        if (progress == models::TargetProgress::WaitingLayer) {
            f.phase = ComputePhase::AwaitTargetGraph;
            return;
        }
    } else if (all_preset) {
        upload_preset();
        if (read_drafts) drafts_done.record(cuda.stream());
        if (resources.experts) {
            begin_target(f.batch, false);
            prepare_verify_inputs(f.batch, drafts);
            start_main_layers(f.batch, target_update(f.batch.tokens), f.hidden, std::nullopt, false,
                              true, true, false);
            return;
        }
        upload_region(frame.ingress, frame.ingress.bytes);
        if (parameters.mtp) gather_decode_state(f.batch);
        prepare_verify_inputs(f.batch, drafts);
        execute_target(f.batch, true);
    } else if (resources.experts) {
        execute_proposal(f.batch, f.draft_visible, route.head_columns, read_drafts);
        if (any_preset) {
            upload_preset();
            prepare_verify_inputs(f.batch, drafts);
        }
        begin_target(f.batch, false);
        start_main_layers(f.batch, target_update(f.batch.tokens), f.hidden, std::nullopt, false,
                          true, true, false);
        return;
    } else {
        execute_proposal(f.batch, f.draft_visible, route.head_columns, read_drafts);
        if (any_preset) {
            upload_preset();
            prepare_verify_inputs(f.batch, drafts);
        }
        execute_target(f.batch, true);
    }
    f.head_ready = true;
    f.phase      = ComputePhase::Decision;
    decide();
}

void RankProgramImpl::accept_speculative(int rows, int width, int head_columns) {
    if (parameters.mtp)
        accept_mtp(rows, width);
    else
        accept_dflash(rows, width, head_columns);
}
} // namespace ninfer::models::glm5next::detail
