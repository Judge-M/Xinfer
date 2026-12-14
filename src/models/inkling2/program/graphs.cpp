#include "models/inkling2/program/internal.h"

#include "models/inkling2/program/graph_inputs.h"
#include "ninfer/ops/indexing.h"

#include <memory>
#include <stdexcept>

namespace ninfer::models::inkling2::detail {
namespace {

ResidentTargetCapture bind_target(RankProgramImpl& p, ops::ContextBucketRange buckets,
                                  const execution::BatchView& main) {
    const auto hidden = p.target_hidden(main);
    const auto sms    = p.device.execution_view().multiprocessor_count();
    ResidentTargetCapture capture;
    auto run      = p.text_run(main, p.target_update(main));
    auto expected = run.plan_full_readouts(buckets);
    capture.readouts.reserve(expected.size());
    for (const auto& call : expected) {
        capture.readouts.push_back({
            buckets,
            [call, sms](ops::ContextBucket b) { return call.profile(b, sms); },
            [call](ops::ContextBucket b, CudaExecutionView cuda) { call.execute(b, cuda); },
        });
    }
    capture.body = [&p, main, hidden, expected = std::move(expected)](
                       const ReadoutRecorder& record, const GraphBody&, const GraphBody& head,
                       const StreamSectionRecorder&) {
        p.begin_target(main, /*capture=*/true);
        std::size_t next = 0;
        p.target_forward(main, hidden, [&](const execution::FullAttentionReadout& actual) {
            const auto& exp = expected.at(next++);
            if (exp.inputs.q.data != actual.inputs.q.data || exp.out.data != actual.out.data ||
                exp.scratch.data != actual.scratch.data)
                throw std::logic_error(
                    "Inkling2 Graph readout binding differs from execution layout");
            record([actual](ops::ContextBucket b, CudaExecutionView cuda) {
                actual.execute(b, cuda);
            });
        });
        head();
        p.timer.end_target(true);
    };
    capture.head = [&p, hidden, main] {
        p.project_head(hidden.view({hidden.ne[0], main.tokens * main.rows}));
    };
    return capture;
}

OffloadedTargetCapture bind_offloaded(RankProgramImpl& p, ops::ContextBucketRange buckets,
                                      const execution::BatchView& main) {
    const auto& config = p.parameters.profile->config.text;
    const auto hidden  = p.target_hidden(main);
    const auto sms     = p.device.execution_view().multiprocessor_count();
    const int h        = dimension(config.hidden);
    const int cols     = dimension(std::uint64_t(main.tokens) * main.rows);
    auto run           = std::make_shared<execution::TextRun>(p.text_run(main, p.target_update(main)));
    auto expected      = run->plan_full_readouts(buckets);
    auto aux           = p.target_aux(main, /*ragged=*/false);

    OffloadedTargetCapture capture;
    capture.output          = run->moe_out();
    capture.physical_tokens = cols;
    capture.prefix          = [&p, main, run, hidden, aux]() mutable {
        p.begin_target(main, /*capture=*/true);
        run->stem();
        run->begin_graph(hidden, aux);
    };
    capture.layers.reserve(config.logical_layers.size());
    std::size_t readout_index = 0;
    for (std::size_t v = 0; v < config.logical_layers.size(); ++v) {
        const auto& logical  = config.logical_layers[v];
        const auto& mp_prof  = p.parameters.profile->text.layers.at(logical.physical_layer)
                                  .moe_passes.at(logical.pass_index);
        const auto& mp_param = p.parameters.text.layers.at(logical.physical_layer)
                                   .moe_passes.at(logical.pass_index);

        OffloadedLayerCapture layer;
        layer.bank       = mp_prof.bank;
        layer.geometry   = moe::decode_geometry(*p.resources.plan.batches,
                                                static_cast<std::uint32_t>(main.rows),
                                                static_cast<std::uint32_t>(main.tokens));
        layer.parameters = &mp_param.offload.value();
        if (!logical.is_swa) {
            const auto& call = expected.at(readout_index);
            layer.mixer.readouts.push_back({
                buckets,
                [call, sms](ops::ContextBucket b) { return call.profile(b, sms); },
                [call](ops::ContextBucket b, CudaExecutionView cuda) { call.execute(b, cuda); },
            });
            const auto exp = expected.at(readout_index++);
            layer.mixer.body = [run, v, exp](const ReadoutRecorder& record) {
                run->graph_mixer(v, [&](const execution::FullAttentionReadout& actual) {
                    if (exp.inputs.q.data != actual.inputs.q.data ||
                        exp.out.data != actual.out.data ||
                        exp.scratch.data != actual.scratch.data)
                        throw std::logic_error(
                            "Inkling2 Graph readout binding differs from execution layout");
                    record([actual](ops::ContextBucket b, CudaExecutionView cuda) {
                        actual.execute(b, cuda);
                    });
                });
            };
        } else {
            layer.mixer.body = [run, v](const ReadoutRecorder&) { run->graph_mixer(v); };
        }
        layer.gpu     = [run, v](const moe::GpuCall& call) { run->graph_moe(v, call); };
        layer.feature = [run, v] { run->graph_feature(v); };
        capture.layers.push_back(std::move(layer));
    }
    capture.suffix = [&p, main, hidden, aux] {
        if (main.tokens == 1)
            ops::scatter(hidden.view({hidden.ne[0], main.rows}),
                         p.resources.states.hidden(main.destination_offsets), main.live_rows, p.cuda);
        if (p.parameters.dspark && main.tokens == 1) {
            const auto e = p.dspark_execution();
            execution::dspark_append_context(p.parameters, e, main, aux, main.valid_columns, p.cuda);
            auto scope = e.arena.scope();
            auto frnn  = e.arena.alloc(DType::BF16, {aux.ne[0], main.rows});
            execution::dspark_mix_frnn(p.parameters, aux, frnn, p.cuda);
            ops::scatter(frnn, e.states.dspark_f_rnn(main.destination_offsets), main.live_rows,
                         p.cuda);
        }
    };
    capture.head = [&p, hidden, main] {
        p.project_head(hidden.view({hidden.ne[0], main.tokens * main.rows}));
    };
    capture.after_head = [&p] { p.timer.end_target(true); };
    return capture;
}

ProposalCapture bind_proposal(RankProgramImpl& p, ops::ContextBucketRange buckets,
                              const execution::BatchView& main, int steps) {
    ProposalCapture capture;
    const auto inputs = p.proposal(main, steps);
    auto expected     = execution::plan_dspark_readouts(p.parameters, p.dspark_execution(), main,
                                                        inputs, buckets, p.cuda);
    ReadoutCapture forward;
    for (const auto& call : expected)
        forward.readouts.push_back({
            buckets,
            [call](ops::ContextBucket b) { return call.profile(b); },
            [call](ops::ContextBucket b, CudaExecutionView cuda) { call.execute(b, cuda); },
        });
    forward.body = [&p, main, inputs, buckets,
                    expected = std::move(expected)](const ReadoutRecorder& record) {
        std::size_t next = 0;
        execution::propose_dspark(
            p.parameters, p.dspark_execution(), main, inputs, buckets, buckets.first, p.cuda,
            [&](const execution::DSparkReadout& actual) {
                const auto& exp = expected.at(next++);
                if (exp.q.data != actual.q.data || exp.k.data != actual.k.data ||
                    exp.v.data != actual.v.data || exp.out.data != actual.out.data ||
                    exp.scratch.data != actual.scratch.data)
                    throw std::logic_error(
                        "Inkling2 DSpark Graph readout binding differs from execution");
                record([actual](ops::ContextBucket b, CudaExecutionView cuda) {
                    actual.execute(b, cuda);
                });
            });
    };
    capture.steps.push_back({.forward = std::move(forward)});
    capture.prefix = [&p] {
        p.upload_region(p.frame.ingress, p.frame.ingress.bytes);
        p.timer.begin_draft(true);
    };
    capture.before_readback = [&p] { p.timer.end_draft(true); };
    capture.readback        = [&p, main, steps] { p.readback_proposal(main.rows, steps, true); };
    capture.drafts_ready    = [&p] { p.drafts_done.record_external(p.cuda.stream()); };
    capture.verify_ids      = [&p, main, steps] { p.prepare_verify(main, steps); };
    return capture;
}

} // namespace

GraphPreparationSample RankProgramImpl::prepare_graphs(GraphPreparationMode mode) {
    if (!resources.plan.use_cuda_graph || graphs) return {};
    if (mode == GraphPreparationMode::Complete) {
        prepare_graphs(GraphPreparationMode::Warmup);
        return prepare_graphs(GraphPreparationMode::Capture);
    }
    GraphPreparation observation(device, mode);
    graph_inputs = std::make_unique<GraphInputs>(*this);
    graph_inputs->prepare();
    graphs = std::make_unique<models::DecodeGraphSuite>(device, resources.workspace,
                                                        shape.speculative, false, nullptr,
                                                        resources.experts.get());

    const auto buckets = ops::ContextBucketRange::through(shape.max_context);
    execution::BatchView main;
    DecodeGraphBindings bindings;
    bindings.stage = [&](const speculative::RoundRoute& route) {
        const int rows  = dimension(route.shape.rows);
        const int width = dimension(route.width);
        graph_inputs->set(rows, width, extent(route.head_columns));
        main = decode_batch(width, rows, shape.max_context,
                            static_cast<std::uint32_t>(width) * rows);
        return TargetReplay{.bucket        = buckets.last,
                            .active_tokens = static_cast<std::int32_t>(main.active_tokens),
                            .proposal      = {.buckets = {&buckets.last, 1}}};
    };
    bindings.warmup_target   = [&](const speculative::RoundRoute&) { execute_target(main, true); };
    bindings.warmup_proposal = [&](const speculative::RoundRoute& route) {
        execute_proposal(main, extent(route.head_columns), buckets.last, false);
    };
    bindings.proposal = [&](const speculative::RoundRoute& route) {
        return bind_proposal(*this, buckets, main, extent(route.head_columns));
    };
    bindings.decision = [&](const speculative::RoundRoute& route) {
        if (route.width > 1)
            accept_dspark(main.rows, main.tokens, extent(route.head_columns));
        else
            sample(main.rows, SampleKind::NextToken);
        copy_result(main.rows, main.tokens);
    };
    bindings.target = [&](const speculative::RoundRoute& route) -> TargetCapture {
        if (resources.experts) return bind_offloaded(*this, buckets, main);
        auto capture     = bind_target(*this, buckets, main);
        capture.decision = [&, route] { bindings.decision(route); };
        return capture;
    };
    if (parameters.dspark) {
        bindings.commit = [&](const speculative::RoundRoute&, const SectionRecorder&,
                              const SectionRecorder& counts) {
            execute_speculative_commit(main, true, counts);
        };
    }

    graphs->prepare(*resources.plan.batches, *resources.plan.decode_routes, observation, bindings);
    observation.checkpoint();
    graph_inputs.reset();
    const auto result = observation.sample();
    if (observation.capturing()) {
        graph_memory.preparation_increment_bytes = result.increment_bytes;
        graph_memory.preparation_peak_bytes      = result.peak_bytes;
    } else {
        graphs.reset();
        graph_memory.warmup_increment_bytes = result.increment_bytes;
    }
    return result;
}

void RankProgramImpl::release_graphs() {
    device.synchronize();
    graphs.reset();
    graph_inputs.reset();
}

} // namespace ninfer::models::inkling2::detail
