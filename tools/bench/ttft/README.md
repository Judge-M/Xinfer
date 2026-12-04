# Serve TTFT and scheduling measurement

The runner sends public HTTP requests to a running server, recording first output, subsequent stream
events, completion, and cancellation. The campaign controller separately manages startup
configuration and per-sample server lifecycle; neither calls internal model interfaces.

## Measurement contract

Request JSON and media encoding are prepared before timing begins, and each request uses an already
connected HTTP connection. TTFT starts immediately before writing the request and ends at the first
non-empty text, reasoning, or tool-argument delta. Response headers, role announcements, and empty
deltas do not count as first output; failures before first output have no TTFT, while failures
afterward retain the measured value.

TTFT includes upload, preparation, queueing, and first computation. Subsequent telemetry reports
stream gaps, completion, cancellation, and transport closure. SSE events do not equal tokens:
speculative decoding can publish multiple tokens at once, and networking can also coalesce events.

Four outcomes are interpreted separately: whether the request graph was constructed as specified, the
request outcome, whether the required mechanism was actually observed, and performance numbers.
`not_observed` differs from `unavailable`, and slow or failed constructed scenarios remain valid
evidence. Throughput uses actual successful outputs and complete makespan rather than estimating
tokens from byte or event counts when `usage` is missing.

## Workloads and resources

[Cases](cases.py) defines request graphs, [profiles](profiles.py) defines server configurations, and
[frozen corpus](../../../bench/fixtures/ttft/README.md) defines input identity and token facts.
Built-in profiles target Qwen3.8-27B NVFP4/FP8; switching models requires verifying the model's
tokenizer/template and actual resource layout.

Scenarios include cold/warm continuation, shared prefixes, working-set changes, Host rotation,
preemption/Replay, Vision, agent history, and mixed arrivals. The exact catalog is maintained in
code; scenario names do not guarantee that a specific victim under an old policy will still occur.
Resource pressure is judged by actual allocations, State, history, and references in the shared
Context rather than restoring legacy fixed-slot assumptions.

Fixed arrivals record scheduled time and actual send delay, and outputs honor EOS; workloads driven
by generated history or pressure events are tagged as conditional scenarios. After changing a
request graph or measurement contract, new samples cannot be merged directly with old samples.

## Run a campaign

```bash
python tools/bench/run_serve_ttft_campaign.py \
  --serve build/rtx5090-dev/bin/xinfer-serve \
  --artifact /explicit/qwen3_8_27b_nvfp4.ninfer \
  --campaign resource --samples 1 --output-dir .agent-tmp/ttft/run
```

Select scenarios via repeated `--case`; see `--help` for the full catalog and parameters.
`--profile-config` replaces the built-in parameter table using JSON `common_args` and `profiles`,
and the manifest records the exact command. When comparing versions, explicitly match physical
budgets, artifact, backend, observations, and hardware conditions.

Each sample uses a fresh process, and warmup completes before measurement. Outputs include the
manifest, raw client JSON, progress, Serve logs, request JSONL, and summary; failures retain
already-collected measurements. Raw inputs and outputs are saved for later identity analysis, and
media data URLs are deduplicated after measurement.

Target an independently managed server:

```bash
python tools/bench/run_serve_ttft.py \
  --base-url http://127.0.0.1:18080 --case shared-fanout \
  --profile-label shared-prefix \
  --request-log-jsonl .agent-tmp/ttft/server.jsonl \
  --output .agent-tmp/ttft/shared-fanout.json
```

The profile label is a recording tag and does not validate the server's actual configuration.

## Interpretation and comparisons

```bash
python tools/bench/summarize_serve_ttft.py .agent-tmp/ttft/candidate \
  --baseline .agent-tmp/ttft/baseline
```

Client measurements and server-side observations are correlated by actual wire IDs rather than
subtracting absolute clocks across processes. Server first-output snapshots explain preparation,
queueing, binding, pauses, residency, and HTTP residuals; broken-down GPU/Host/transfer times can
overlap and must not be added onto wall time again. Missing data stays `unavailable`, and negative
residuals are preserved as inconsistent measurements.

Startup resources retain ranks and total allocations independently of whether runtime intervals are
captured. Periodic occupancy is a sampled maximum; only the allocator's true high-water mark is
called `peak`. Unfinished destinations still hold reservations, and a request's own Replay does not
count as a cross-request cache hit.

When analyzing a miss, first verify the actual input and whether a complete checkpoint exists before
examining selection and eviction. A longest identical token prefix does not prove recurrent State
existed at that position; the semantic reuse upper bound and actual retainable recovery points are
interpreted separately.

Comparisons preserve per-sample values, dispersion, failures, and unconstructed scenarios. A single
sample only shows a trace; significant anomalies warrant deeper investigation, while tiny deltas do
not independently prove regressions. Exact State/KV, lease, and transaction boundaries are verified
by [behavior tests](../../../tests/README.md), while HTTP measurements supply real scheduling and
latency evidence.
