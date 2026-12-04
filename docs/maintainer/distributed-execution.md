# Distributed Execution

An execution instance generates scheduling plans centrally and executes them across a group of ranks. Single-rank runs invoke execution directly in-process, whereas multi-rank runs use separate worker processes; model math, Context ownership, and commit semantics follow the [Engine Architecture](engine-architecture.md).

## Processes and Plans

The coordinator process holds Frontend, Scheduler, ResourceManager, model Session, and ContextDirectory.
Each worker holds its local CUDA environment, weights, RankProgram, and communication resources. Workers execute according to the plan and do not re-select requests, cache sources, or logical pages.

Local processes launch via `posix_spawn`, and remote processes launch via non-interactive SSH. Bootstrap delivers rank, node, device, and environment before CUDA initialization. SSH handles startup and process logs; persistent control connections carry commands and results; device data passes through the common communication interface to the selected Native or NCCL backend.

The model `ParallelPlan` derives weight shards, local geometry, state placement, communication roles, and topology from the global config and bindings. The global config is never altered into local head counts. Parameter sharding, output combination, and State/history must all derive from the same plan.

TP, EP, DP, and ADP describe distinct divisions of labor, and roles may share physical ranks/groups:

- TP splits model computation; EP splits whole experts, whereas expert TP splits each expert's intermediate dimension.
- DP denotes full model replicas advancing independently.
- ADP denotes per-request attention-owner assignment within one instance while other layers may still use TP/EP.

DP and ADP do not share configuration semantics. Current centrally executed model plans use one complete replica; being able to express a parallelism degree in config does not imply a concrete model already supports it. Supported combinations are determined by the model preparation entry point. For ADP admission and migration, see [Context Management](context-management.md#attention-dp).

## Startup and Failure

Preparation sequentially sets up the execution group, model plan, weights, and required communication resources, then coordinates Graph calibration, capacity selection, and formal preparation.
Each rank reports its local preparation result first, and only after the coordinator collects all reports may execution enter stages involving collectives.
Never allow one side to exit after a preparation failure while another side proceeds into the next collective on its own.

Resources are reported per rank; shared-physical-memory targets also count the coordinator node's own control and Frontend overhead.
Context capacity may be asymmetric; the model declares the full working set required per placement, and public capacity solving uses these facts.
Budgeting and Graph rebuild accounting are covered in [Startup Resources](engine-architecture.md#startup-and-resource-preparation).

Startup events carry rank/node and phase identity, and progress forwarding is bounded and coalescing-friendly. Terminal states preserve final progress, and display failures do not affect engine startup control. Original loading causes reported by a worker take precedence over subsequently observed connection closures or exit codes; the coordinator supplements origin details rather than overwriting concrete causes with generic process errors.

Normal shutdown awaits completion of existing work and consumers before destroying Graphs and storage. Upon communication or execution-group failure, new submissions stop, communication terminates, and remaining processes are cleaned up—never wait for a normal collective completion condition that can no longer be satisfied.

Implementation entry points: [ExecutionGroup](../../src/distributed/bootstrap.h), [Preparation Orchestration](../../src/runtime/executor/preparation.h), and [Rank Preparation](../../src/runtime/executor/rank_preparation.h).

## Commands and Completion

Control messages encode owned data field-by-field and never pass process pointers or C++ object memory. The execution group uses a single internal contract with no cross-version compatibility layer. Message ordering, tickets, and frame generations prevent late results from affecting new requests.

Before accepting work, Executor guarantees credits for subsequent supply, commit, discard, and completion events. Ordinary work filling the queue must never block existing tickets from finishing. Large media inputs transfer through separate bounded input channels; Context actions are delivered in batches while retaining sources and destinations for the entire transaction. Control descriptions do not expand with the entire physical pool capacity.

Compute results are delivered by the designated result rank, and retirement covers all required participants; Context publication likewise awaits the full participating set.
Each rank may perform different local actions and use different addresses while ultimately adopting the same logical prefix. Host decision inputs belong to the original ticket, and their consumption and transport lifetimes are independent of Host function return.

[Executor Contract](../../src/runtime/executor/contract.h) maintains event meanings, and [Model Context Actions](../../src/models/common/context/contract.h) maintains local and peer-scope handoffs.

## Communication and Graphs

The model defines where full results, partial contributions, or per-row gathers are needed; collective Ops and communication backends realize the corresponding mathematical and stream effects. Ops do not hold request scheduling, and communication backends do not interpret layer order, cache value, or speculative frontiers.

Models declare groups, collective dtype/count ranges, and peer transfer requirements. Communication preparation gathers each rank's capabilities, selects a route jointly covering those requirements according to target policy, and connects and warms up only after consensus. Execution uses only the prepared route.
Dual-rank Spark auto-policy prefers Native; other requirements select NCCL according to capability. Backend selection and support checks belong to [communication](../../src/distributed/communication.h), and models do not hardcode a library or copy message-size thresholds.

Native uses RDMA links, device kernels, and Host progress threads for transfers and reductions; NCCL implements the same contract.
Execution resources are built only for the selected backend, preparing capacity and warmup operations per declared requirements. Communication resources are owned by the execution group and preserved across Program and Graph rebuilds; all device and network consumers are finished before destruction.
For network device selection, see [Startup Configuration](../startup-configuration.md#environment-controls).

Within a single execution, all participants must match communication order, count, dtype, and roles. Even if a side has no local experts or attention rows, it still fulfills scheduled collectives. Relative submission order across multiple communicators is also part of the model execution contract.
Host enqueueing, network progress, and device completion are handled separately, with subsequent work advancing along actual stream dependencies.

Compute and communication may be captured together. When context buckets change, Attention/Indexer local kernel parameter slices are updated by `ContextBucket` inside a fixed outer graph while keeping communication nodes and buffers stable. Graph variants are created only when different compute geometries or communication shapes are genuinely required—never enumerate Graphs by owner vector, sampling mode, or per-row accepted length.

Multi-request Packed Prefill remains Eager: GLM ADP arranges members by attention owner during the frozen grouping stage so each rank's MLA/Indexer processes only the packed view of locally owned segments (`local_mla_ragged`) in parallel, while KDA, mHC, and FFN still consume the unified global packed token stream over the TP group; under TP2, DFlash2 packed context features are gathered once from rank-local slices and broadcast before materializing local context KV for all segments in one pass.

Ordinary Linear/MoE contributions after weight sharding follow existing output numerical contracts without uniformly forcing FP32 in the distributed layer.
When routers, selection, and token decisions require a common discrete result, the model ensures consistent production and consumption.

For model placement, see [Qwen4Exp](qwen4_exp-model.md#parallelism-and-placement) and [GLM5Next](glm5next-model.md#parallelism-and-placement); for communication code, see [distributed](../../src/distributed/) and [collective Ops](../../include/ninfer/ops/collective.h).
