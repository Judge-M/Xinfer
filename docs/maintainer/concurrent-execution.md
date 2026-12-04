# Concurrency, Physical Batches, and Execution Storage

This document records the concurrency contracts among the Engine, models, and Ops. Exact fields, supported geometry ranges, and kernel dispatch are governed by the owning source code.

## Capacity and Ownership

| Symbol | Meaning | Owning Module |
|---|---|---|
| C | Real request residency capacity allowed by the Engine | Startup configuration and resource planning |
| B | Number of real compute members in the current round | Selected by Engine; members frozen by Session |
| P | Global physical row count in the current round | Model `BatchExecutionPlan` |
| L | Local Attention row count shared across ADP ranks | Same model plan |
| W | Token column count of the current mathematical phase | Model/backend |

Concurrency capacity is given by configuration; resource planning validates the actual working set; Ops are responsible for their own math and representation ranges.
Callers do not duplicate these limits. C is residency capacity, not per-round compute volume, and does not promise that all requests can simultaneously reach maximum context length.

The runtime handles logical members, tickets, and lifecycles without deciding Graph buckets or ADP row layouts. A Session's model `Work` holds the selected physical shapes and mappings; `RankProgram` consumes these values and must not re-select shapes on an individual rank.
`ContextWork` describes only storage actions and carries no compute batch. Its bind contract covers one request, while it may free multiple requests at once.

## Graph Geometry

The shared [BatchExecutionPlan](../../src/models/common/batch.h) manages buckets, rounding, and feasible geometries, while each model retains its own math composition and Graph organization. Small batches use exact buckets, and large capacities use sparse buckets covering up to C; specific bucketing policies are maintained in the [implementation](../../src/models/common/batch.cpp).
When Graphs are disabled, Decode uses exact geometry; Packed Prefill remains Eager and packs dynamically according to valid segment lengths; Replay, Score, and Control retain their respective exact geometries.

Qwen Decode uses P; GLM's ADP Decode uses `(P,L)`. P rounds up from B, and L rounds up from the actual maximum owner member count. The Graph catalog only keeps `(P,L)` pairs selectable by valid real distributions and does not enumerate owner vectors.
Capture and warmup use a real representative distribution capable of selecting that bucket, then pad the remainder—never treat all P physical slots as real requests.

Graph variants express physical geometry and required compute bodies. Sampling parameters, request identity, draft extent, and accepted length enter as data inputs rather than adding variant axes. Context changes update Attention/Indexer kernel parameter slices inside a flat graph by `ContextBucket` while keeping the outer communication order unchanged. Adaptive verification can select different physical target widths.
Boundaries requiring Host grammar, CPU experts, or acceptance results retain explicit handoffs.

## Packed Prefill

Multi-request text Prefill packs the input suffixes of multiple concurrent requests contiguously along a 1D token axis on the Eager path, describing `S >= 1` non-empty segments (each of length `L_s >= 1`) and total columns `N` via [RaggedSequenceView](../../include/ninfer/ops/ragged.h):

- Scheduling allocates budget fairly across placements via water-filling according to the model-declared `PrefillBudgetPolicy` (global token cap, per-placement cap, block alignment, and maximum sequences per step). Vision Prefill, Replay, and stalled progress during pressure turns retain exclusive single-request execution.
- Zero-token rows hitting an exact prefix cache skip forward compute in Main packed segments and, using `continuation_hidden` from their source State, join other prompt-completing rows in batched sampling at the end of the step.
- The primary request uses a hard reservation, while piggybacked requests only use immediately available headroom and never trigger preemption or migration due to packing; a single step can mix rows ready to sample with intermediate continuation rows, sharing the same frozen membership and commit transaction.
- GLM's ADP packed Prefill first stably groups by attention owner before compacting the global token axis: TP/KDA layers consume the unified global `ragged` stream, while each rank's MLA/Indexer layers execute in parallel over the contiguous local segments owned by that rank (`local_mla_ragged`).

## Logical Members and Physical Rows

`Work` owns and freezes real members, generation, shapes, and row mappings before submit, persisting until the last consumer retires.
Engine `Flight` and Session transactions must not borrow Scheduler scratch that will be overwritten in the next round.

Qwen logical member order corresponds to physical `[0,B)`. GLM first stably groups by owner, still compacting global real rows into `[0,B)` and each owner's real local rows into `[0,owner_count)`. The global tail `[B,P)` and local tail `[owner_count,L)` are padding. Global matrices stay at P rows rather than expanding to `rank_count * L`.

GLM's local-to-global and gather mappings derive from the same frozen grouping. An empty owner rank has no valid local Attention requests yet still participates in collectives of the same size and order for the round's L; global TP KDA/FFN still process real global members.
Mapping construction completes via member counts, prefix sums, and stable fills without scanning all other members per member.

Decision, Result, Commit, and external statistics use logical `[0,B)`. Program restores logical order before handing off to Executor.
Partial cancellation, zero acceptance, or early termination of a row does not alter the current Work's membership or shape, only affecting adoption decisions; re-batching happens in the next round.

## Valid Domain and Padding

`live`, phase valid column count, draft extent, and commit length express distinct facts. Existing metadata is reused when sufficient to define unaccessed rows; operators that still need to copy state on zero acceptance, as well as sampling/acceptance entry points, receive `live` flags separately.
Host row flags use contiguous bytes and Device row flags use `I32`; ordinary scalar booleans are unaffected by this convention.

| Case | Behavior |
|---|---|
| Padding | Do not access that row's State/KV/records; produce no sampling, expert assignment, or state commit |
| Real request, zero phase valid length | Handle per the owning Op's math contract; `selectors` must be valid when state retention is required |
| Real request, zero accepted length | Preserve original zero-acceptance semantics, including required tail/history copies |
| Real request, adopted prefix | Model converts logical commits into the mathematical frontiers of each state type |

When all real requests have zero draft extent, an ordinary Work is used; when only some are zero, it remains the same speculative Work.
The DFlash proposal window and target verify valid lengths carry distinct semantics and cannot substitute for each other.

Each submission initializes `live`, lengths, positions, mappings, selectors, sampling parameters, and commit counts across the selected physical range.
Padding selectors are `-1`, with zero lengths and counts; valid-domain checks precede access to selected data.
Stateless dense contractions may read initialized finite padding inputs. Invalid records need not be zeroed in full, and consumers must not read their undefined regions. MoE skips invalid-token assignments along fused, TP/EP, and offload paths, ensuring padding never loads extra experts or adds CPU expert work.

## Frame and Lifecycle

Each model owns a frame layout and corresponding views. Actual peak backing is allocated at startup and shared across Graph buckets; buckets hold only lightweight layouts and views without duplicating logits, records, or workspace. Resource index domains remain explicit:

- Resident token counts, conditioning, etc. are indexed by C and accessed via real residency identity.
- Current-round logits, hidden states, proposals, and control data form views by P/L/W.
- Layer stride for `ReplaySSM` records comes from allocated capacity; the current P/L only slices within that layer and must not rewrite inter-layer strides.
- Persistent State/page selectors belong to the Context owner; physical row indices are never treated as persistent slots.

Control regions use a compact layout for the current P/L/W, with Host/Device views and copy ranges generated together by the frame owner.
Small B uploads only the current round's control data. Context bind staging is allocated per bind transaction, while the Device residency count table covers C.
Different Graph buckets may use different control offsets on the same backing while respecting frame-reuse boundaries.

The PLE producer window holds capacity-sized metadata; real identities have only B entries, while embedding views cover P/W.
The producer neither reads from SSD nor generates identities for padding, and the pipeline retains the window until the last consumer finishes.

`ResultReady`, `CommitReceipt`, and `DeviceRetired` each advance distinct facts. Cancellation does not prematurely free DMA, Graphs, Host producers, or source borrows, and lane reuse must not alter the statistical attribution of older tickets. Failure cleanup stops new submissions, finishes active consumers, and then frees owning backing—never substitute step-by-step full-device synchronization for lifecycle management.

## Planning, Scheduling, and Observability

Model planning combines the true overlapping peaks of roots, records, workspace, communication, and Context; Op capacity interfaces cover non-monotonic dispatch across their supported range. GLM computes the high-water mark for local Attention capacity separately from global roots to avoid re-enumerating every global/local combination per layer. Vision uses a shared bounded window rather than duplicating encoder workspace per request across C.

Session holds member identity and in-flight state, while Engine holds requests and placement load. Per-step admission-scan work is decoupled from C to preserve fair progress; at batch completion, members and snapshots are settled before notifying requests, each retaining its own independent timing cutoff.
Cache sources and eviction follow the [Context policy](context-management.md), with complexity evaluated by actual candidates and actions.

Models declare upper bounds for full Work/Decision/Commit payloads, and Executor prepares independent Transport send, continuation, and receive credits based on frame count and rank count. Credits represent a bounded transport contract rather than immediate allocation of max-sized buffers; default bootstrap credits do not constitute a model concurrency cap.

External decode-by-batch, acceptance rates, and request statistics use real B. Executor prepares count domains sized by C, recording only the actual B each request participated in and restoring public indexing form upon publication. P/L/W explain compute volume and padding without altering product throughput or step metrics. Measurements are bounded by full commit and retirement—storage still in use must not be reused immediately upon result return.
