# Engine Architecture

Xinfer organizes model execution through a common Engine. CLI (`xinfer`), Serve (`xinfer-serve`), inference benchmarks, and PPL (`xinfer-perplexity`) share the same entry point; native models retain their own layer order, state math, and Op compositions. Checkpoint names and quantization recipes do not create a separate execution architecture.
This document describes cross-module relationships; exact types and behaviors are governed by the contracts in their owning code.

## Ownership

```mermaid
flowchart TD
    A["Product: protocol & input acquisition"] --> F["Frontend: input prep & output interpretation"]
    F --> E["Engine: requests & scheduling"]
    E --> R["ResourceManager: sources & retention policy"]
    E --> S["Model Session: frontiers & transactions"]
    R --> S
    S --> D["ContextDirectory: identity, refs & reservations"]
    S --> X["Executor: submission & completion"]
    X --> P["RankProgram: resources & device execution"]
    P --> O["Model compute & Ops"]
```

| Owner | Decisions and Held State |
|---|---|
| Product Layer | Protocol, input acquisition, connections, startup config presentation, and result encoding |
| Frontend | Tokenizer, templates, media preparation, input identity; per-request output parsing and grammar state |
| Engine / Scheduler | Request lifecycle, output budget, execution membership, fairness, cancellation, and suspend/resume opportunities |
| ResourceManager | Recovery sources, prefix index, cache retention value, and eviction authority |
| Model Session | Token ledger, Main/backend frontiers, work requirements, checkpoints, and generation transactions |
| ContextDirectory | Logical State/history/page identity, content coverage, references, allocation reservations, and migration transactions |
| Executor | Frame credits, tickets, command ordering, decision handoffs, and completion conditions across participating ranks |
| RankProgram | Context backing, frames, workspace, Graphs, native computation, and physical storage actions |
| ModelDefinition / ModelShard | Global config and binding descriptions / immutable weights for this rank and their backing |
| Ops / Core | Math and local state transforms / generic storage, device execution, and transport mechanisms |

Config parsing interprets only its own structure. Model preparation entry points interpret parallel strategies; loaders interpret storage representations; Ops determine whether concrete geometries and compute representations are supported. Callers organize inputs and propagate error causes through contracts without maintaining a duplicate lower-level support matrix.

`Session`, `Work`, and `RankProgram` preserve native model types. Executor abstraction sits at the boundary of a single execution and its lifecycle; per-layer computation is still invoked directly by the model calling Ops. Single-rank runs use an in-process `LocalExecutor`, while multi-rank runs use [Distributed Execution](distributed-execution.md), sharing commit and completion semantics.

## Startup and Resource Preparation

Startup builds a device-weightless `ModelDefinition` from the artifact, and the model plan then determines local weights, state layout, and execution resources.
The division of labor across conversion, binding, and shard materialization is covered in [Weights and Loading](weights-and-loading.md).

The model supplies record layouts, required working sets, and execution resource demands; the common startup layer selects capacities accordingly. The required working set covers single-request maximum context, baseline concurrency, and the execution peak of the selected backend without promising that all concurrent requests can reach maximum length simultaneously.
State and KV use [Unified Context Capacity](context-management.md), while static weights, workspace, records, Vision windows, and communication resources are accounted for separately by their respective owners. Mutually exclusive scratch is sized by peak, whereas data surviving across stages is accounted for by true overlap.

Startup budgeting distinguishes three items:

- Planning headroom reserves slack for startup growth not precisely accounted for and may be consumed during formal preparation.
- Required reserved Host capacity protects declared runtime demands such as media and must remain satisfied after initialization.
- The final budget check covers actual total instance occupancy; it must not require planning headroom to remain completely free afterward.

Capacity solving receives the net budget after subtracting reserved allocations. Preparation allocations draw from a budget permitted to consume headroom, avoiding double deductions.
Discrete-GPU targets account for Device and Host separately; shared-physical-memory targets count Host backing, control metadata, and media quotas against the same physical budget. Capacities may differ across ranks—never use the sum of memory across two machines to prove a single rank's working set is feasible.

After weights and required communication resources are ready, the actual Graph set is prepared with a small legal Context binding: warm up, capture, and release first, then measure rebuild-capture growth; after release, take a fresh snapshot and use the rebuild estimate to plan formal capacity. Memory still retained by the driver is already in the snapshot and must not be deducted twice. After formal resources and the coordinator directory are created, the total budget is re-verified; automatic capacity allows bounded correction, whereas explicit capacity preserves the requested requirement. Model, Op, and actual allocation errors retain their original causes.

Adaptive speculative startup gates narrow target Graphs against a full-width baseline during Graph planning to preserve Context capacity.
After formal Program and Context preparation and before admitting requests, `StartupPhase::SpeculativeCalibration` calibrates execution cost on a temporary COW Context branch. Gating and measurement rules are covered in [Speculative Execution](speculative-decoding.md#physical-cost-model-startup-calibration-and-narrow-graph-gating).

Implementation entry points: [Startup Memory](../../src/runtime/engine/startup_memory.h), [Context Capacity](../../src/runtime/engine/context_capacity.h), and [Graph Preparation](../../src/models/common/graph_preparation.h).

## Requests and Execution

Frontend produces a `PreparedPrompt` that owns its inputs and media lifetimes; each request exclusively owns an `OutputSession`.
The Engine's control worker is the sole mutator of scheduling state, cache policies, and Sessions. Ingress, output consumers, and network threads hand off through queues, cancellation flags, and completion events without directly manipulating model storage.

Requests may wait, bind, execute, suspend, resume, and complete. A single execution freezes sequence, residency, and batch row mappings; lane reuse never changes the membership of older tickets. Suspension saves the request's output session, ledger, budget, and recovery target; resumption may bind a new lane. Replay reconstructs mathematical state without republishing old outputs, re-sampling, or charging generation budgets.

Scheduling consumes completion and terminal events first, secures execution permits for required recoveries and already-resident requests, and then admits new requests with remaining capacity.
Control, compact Decode, multi-request packed Prefill, and exclusive Replay share this lifecycle.
Multi-request Prefill allocates the current step's token budget via placement fair water-filling according to the model-declared `PrefillBudgetPolicy`: the primary request holds a hard Context reservation, while additional text Prefill requests piggyback into the batch only when immediately available capacity exists, without triggering cache eviction, migration, or preemption; when the primary request has not filled the budget and a new request is binding without transfers, a short bounded wait window is permitted to merge batches.
Vision Prefill and Replay retain exclusive single-request execution steps; media and mathematical segmentation within a single request are advanced by the model without automatically forming new scheduling turns.
For cache and preemption rules, see [Context Management](context-management.md); for packed-batch contracts, see [Concurrent Execution](concurrent-execution.md#packed-prefill).

A Session combines Context reservations with Executor credits before entering irrevocable directory preparation. Permits include the resources needed for subsequent decisions, commits, or discards—never compute first and compete for commit space afterward. Uncommitted standalone reservations may be rolled back, whereas already-accepted COWs, mappings, and transfers must run through to their completion boundary.

## Commit, Publication, and Retirement

| Execution Fact | Meaning |
|---|---|
| `Submitted` | Executor takes ownership of the owned `Work` and frame |
| `ResultReady` | Candidate results are readable by the control side; commit data and frame are still in use |
| `CommitReceipt` | Final commit has been accepted in order; Session may adopt logical results |
| `DeviceRetired` | Last consumer has finished; leases may be settled and storage reused |

Generation first produces provisional results. Frontend preview determines the actual prefix satisfying EOS, stop, budget, and cancellation rules; once the model accepts the commit, Session updates the ledger and frontier, and only then does `OutputSession` formally accept and publish the output.
Multi-request packed Prefill allows mixing "rows completing their prompt suffix and sampling a first token" with "continuation rows advancing only intermediate chunks" within the same frozen-membership transaction, sharing a single commit and retirement boundary. A commit failure must never leave externally published tokens unsupported by model state.

Accepted length drives State folds, history coverage, conditioning, and count updates. Unadopted suffixes may still leave physical bytes behind, but do not become recoverable content. Observable result return, logical adoption, and final asynchronous retirement each have distinct boundaries; [Observability and Measurement](observability.md) follows these facts.

Context transactions publish copies or bindings after copies, mappings, and required participant retirements finish. Cancellation revokes the intent to adopt results without prematurely ending DMA, Graphs, Host producers, or source borrows. Unrecoverable device, communication, or ledger errors fail the instance; cleanup preserves the first cause, halts commits, drains in-flight consumers, and only then frees resources.

## Device Execution and Graphs

Device views pass downward from the owning `DeviceContext`; `Tensor`, `Weight`, and `Arena` express actual locations and borrows.
Host scope exit does not imply device completion. Storage reuse across streams establishes explicit dependencies via its owner.
The CPU task pool handles independent tasks, while the CPU collective team serves arithmetic; model scheduling owns handoffs between them and CUDA.

Eager and Graph execution share the same mathematical composition. Graphs bind stable backing, frames, and execution tables, while concrete requests enter via offsets, positions, valid lengths, and row mappings. Graph variants express only required physical geometries and compute bodies; sampling configs, actual adopted lengths, and request identities enter as data inputs. As Attention/Indexer vary with `ops::ContextBucket`, `ContextBucketSite` updates `DecodeGraphKernelSlice` kernel parameters inside the flat `DecodeGraphSuite` graph while preserving outer topology and collective order. Dual-slot Host producer/hook handoffs use `SlotPatchSite` to update child graphs.

Boundaries requiring Host grammar, CPU experts, or final acceptance results perform explicit handoffs. Capturable contiguous device segments remain intact, and PLE data origin itself does not dictate Main graph splitting. Graphs, events, and registered views are destroyed before the backing they borrow.
For batch capacity, physical buckets, empty rows, and storage strides, see [Concurrent Execution Contracts](concurrent-execution.md).
For model-specific composition differences, see the model documents and [Speculative Execution](speculative-decoding.md).

## Maintainer Entry Points

- [Runtime](../../src/runtime/engine/) maintains lifecycle, startup, scheduling, and publication.
- [Executor](../../src/runtime/executor/) maintains execution and completion contracts.
- [Models](../../src/models/) each maintain configuration, bindings, Session, Program, and layer compute.
- [Frontend](frontend.md), [Context](context-management.md), [Distributed](distributed-execution.md), and [Observability](observability.md) maintain cross-module designs.

`CausalScoring` uses the same model and execution foundation, but runs with a separate purpose and serial scoring lifecycle, using temporary contexts without entering generation scheduling or prefix-retention policies.
