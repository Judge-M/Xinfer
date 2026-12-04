# Observability and Logging

Observability describes the work, resources, and timing that actually occurred. Producers own the facts, common types carry handoffs, and the product layer decides presentation.
Pretty logs, JSONL, metrics, monitor APIs, and Engine benchmarks consume shared typed observations.

## Ownership

Engine records request lifecycles, scheduling work, and coordinator-side execution boundaries; models/Executor record true work and participating rank completion; `RankProgram` records device phases and resources; storage owners report allocations and transfers. Consumers use these shared observations directly rather than inferring a second set of facts from model names or phase durations.

Type entry points: [Execution Observability](../../include/ninfer/observability/execution.h), [Resource Observability](../../include/ninfer/observability/resources.h), and [Snapshot](../../include/ninfer/observability/snapshot.h). Fields and serialization are maintained alongside these headers.

## Timing Boundaries

| Metric | Explanation |
|---|---|
| Server-side TTFT | From request preparation start to the first committed generated token, including preparation, queuing, and binding |
| First output | Publication boundary of the first non-empty text or tool-argument delta, recorded separately from the first token |
| Execution Result | From submission until results are readable by the control side |
| Resolution | Interpretation, decision, and commit-handoff interval after results become available |
| Retirement | Subsequent device commit and final resource-retirement interval |
| GPU stream time | Corresponding device event interval; may overlap with Host or another stream |
| Host work time | Wall-clock time across mutually exclusive coordinator calls, including executor flush, with scheduler yield/relock accounted separately |

Distributed execution group duration comes from the complete finish boundary; per-rank device times are reported individually and never summed as group latency.
Prefill chunks and decode steps use execution samples. A single execution unit in multi-request packed Prefill can advance multiple requests simultaneously, so `ExecutionCounters[Prefill].rows` may exceed `units`; per-request `prefill_seconds`, like Decode, reflects shared latency exposure and cannot be summed directly across concurrent requests. Decode is grouped by actual batch—never use average batch size to interpret latency at a target concurrency. Speculative actual acceptance is separated from execution time, and token/s cannot substitute for per-step compute cost.

Decode row steps with speculation enabled are mutually exclusively accounted into `rounds`, `bypass_steps`, or `fallback_steps` per [Verification Length and Grants](speculative-decoding.md#per-round-verification-length-and-capacity-grants). `proposed_tokens` counts candidates before narrowing, while `drafted_tokens` counts candidates actually submitted for verification.

First token, result return, commit acceptance, and final consumer exit are distinct moments.
When batched requests finish, settled snapshots are published before notifying request completion; each request settles Host exposure at its own completion point.
Replay accounts work separately without double-counting public outputs; cancellation retains work costs already incurred.
CPU grammar, GPU forward, and communication may overlap, so sub-phase durations cannot be unconditionally summed into total wall time.

When timing is disabled or has no samples, it is marked unmeasured; a zero value is meaningful only when valid samples exist.
Client network TTFT and server-side TTFT keep separate boundaries, and SSE event counts must not be treated as token counts.

## Resource Boundaries

Explicit allocations, logical usage, and physical memory snapshots are reported separately. Vision sub-regions inside workspace, registered Host sources, expert ready/target bytes, and Context relocation are subsets of their parent items and must not be double-counted.

Context capacity is backing shared between KV and State. Token capacity displays estimates using model-provided reference working sets and the capacity model to indicate the order of magnitude sustainable under that config—it is neither a dedicated pure-KV quota nor a guarantee of full-length concurrency.
Independent ADP owner capacities and shared TP sharding constraints are aggregated by the model; presentation layers do not sum or take minimums on their own.

Materialized live records are partitioned mutually exclusively by usage into `in_use` and `cached`. Records with active request or execution references count toward `in_use`, whereas records held only by the cache count toward `cached`; shared records are counted once, using the same rules for KV and State.
`live = in_use + cached`. Reserved, pending-retirement, and layout space are accounted separately and never mixed into `live`.
Primary dashboard percentages use `in_use / capacity`, alongside breakdowns for `cached`, `free`, and per-rank details.

Startup budgets itemize consumable headroom, required reserved Host capacity, and planning slack. Final available physical memory is not planning slack, and the two are not interchangeable. Memory growth during Graph/communication preparation includes driver and lazy resources; portions still resident after Graph release are already included in the new snapshot and must not be counted again as full allocations requiring rebuild.

Multi-rank setups preserve per-side observations alongside required totals. Missing ranks, missing resources, or absent valid time windows must be represented explicitly rather than disguised as normal data with empty objects or zeros.

## Measurement Windows

Engine's `begin`/`end` measurement and peak resets execute on the control worker. Boundaries wait for existing requests, Context transactions, and the last asynchronous consumers to finish before the actual CUDA owner controls profilers/counters; multi-rank runs wait for all confirmations.
Normal retirement work left over after request results return is not treated as an illegal busy state.

Input preparation, Graph preparation, and warmup remain outside formal windows. Ending covers the final commit, and failure cleanup stops any started profiler while preserving the original error. Windows may reuse naturally warmed caches and do not implicitly destroy runtime resources outside requests.

For usage, see [bench](../../bench/README.md); for implementation, see [Engine Measurement Boundaries](../../src/runtime/engine/engine_schedule.inl) and [Rank Measurement](../../src/runtime/executor/measurement.h).

## Log Presentation

The product layer owns the logging runtime and sinks, while lower layers report facts via typed events/callbacks without depending on the product logger.
Product results, machine measurements, operational logs, and low-level emergency diagnostics each serve distinct purposes. Normal paths never parse pretty-printed text.

Startup progress carries rank/node, attempt, and phase identity, with durations provided by producers; nested phases explain parent phases and must not be summed onto them. Forwarding is bounded, failures retain the final cause, and exceptions in log callbacks never alter engine preparation results.
Adaptive length calibration reports progress in the `SpeculativeCalibration` phase. When a speculative backend is enabled, `StartupReport::speculative` provides the length policy, calibration results, and prepared target widths.

Logs include required identifiers, counts, and causes without printing credentials, prompts, generated content, or media payloads.
Expected request rejections, recoverable issues, and instance failures are classified by actual impact—never use a higher log level as a substitute for proper error attribution.
Machine request terminal states and subsequent response-transport errors are kept separate to avoid producing two contradictory settlements for one request.

Presentation and resource-emission entry points live in [product](../../src/product/) and [serve](../../src/serve/).

## External Monitoring

`xinfer-serve`'s `/monitor/info` provides instance configuration and startup resources, `/monitor/snapshot` provides the current Engine/Service snapshot, and `/monitor/events` provides a bounded live event stream. They share production observations with Prometheus `/metrics`; for the HTTP contract, see [Serve Guide](../serving.md#monitoring-api).

Long-term sampling, window aggregation, and historical storage are owned by observers. The standalone [Dashboard](../../dashboard/README.md) handles continuous collection and SQLite history, while the Engine maintains only execution-required state, cumulative counters, and bounded distributions.
