# Op Development Guidelines

An Op is a mathematical and local-state contract over explicit inputs. A kernel is one implementation or internal stage of it.
This document preserves cross-family design and verification methods; exact interfaces are governed by `include/ninfer/ops/`.

## Semantic Boundaries

An Op completely defines its inputs, outputs, and allowed state mutations, independent of model call order. Models own layer wiring, request frontiers,
acceptance lengths, checkpoints, and communication handoffs; Ops do not accept those policy objects to infer what they should do.
Pure address-and-byte copies belong to Core, while operations with indexing, casting, transpose, or scatter math belong to the corresponding Op.

Families are organized by computational and maintenance relationships. Multiple computations in the same model layer do not automatically form one family;
having only one caller, one shape, or one optimization target does not prevent forming a semantically complete Op.
Fused entry points define the complete composition and observable representation boundaries, sharing kernels internally rather than stitching public Op calls one by one.

The legal range of the Text/MTP token axis is determined by the semantic contract. Private tiles, grids, and route thresholds cannot tighten the public range;
implementations may split legal calls. Host envelopes only promise the range of Device values; exact math is still governed by device inputs.

Attention/Indexer's public [`ContextBucket` / `OpGraphProfile`](../../include/ninfer/ops/context_bucket.h)
contract allows callers to update kernel parameter slices inside a flat CUDA Graph as context grows. Callers determine which buckets can share patches
from the profile returned by the Op, while internal selectors are maintained by the Op.

## Code Organization

| Responsibility | Contents |
|---|---|
| Entry | Interpret and validate public inputs, borrow workspace, call implementation |
| Selector / dispatch | Choose implementation by representation, geometry, extent, and device facts |
| Shape policy | Production instances and tuning intervals for a geometry |
| Launcher | Bind templates, arguments, and launch resources |
| Kernel | Numerical computation, data movement, synchronization, and writes |

These are responsibilities, not a requirement for five files. Simple Ops can be expressed completely in a single `.cu` file; only complex families split out selectors,
launch bindings, and shared templates. Do not create empty abstractions or forwarding files for a small helper.

Linear contraction templates may be shared, while projection, split, add, SwiGLU, etc. each own their tuning records and
dispatch even when current parameters match. Common codecs, device math, and memory-access primitives go in `ops/common` or Core;
private shape selection does not enter shared files. Models only include semantic headers, never private kernels or selectors.

Target-private tuning is selected in the corresponding target's directory and source manifest; shared math entry points do not accept a target key.
Compile targets, ISA, and RDC constraints are maintained by the [Build System](build-system.md). Missing implementations are reported as errors by the owning Op;
upper layers do not duplicate shape/support lists.

Naming expresses math and responsibility: `select_*` for selection, `*_dispatch` for dispatch, `launch_*` for submission.
Kernel names, model tags, and lifecycle phases do not serve as the basis for organizing semantic entry points.

## Headers and Resources

Each Op or closely related overload maintains a single place for necessary documentation: formula, represented inputs, output/state effects, valid read/write domains,
aliasing, and resource requirements. Actual registered shapes are maintained in the implementation. Headers do not record tuning history, test recipes, or kernel details,
and docs do not duplicate these declarations.

Observable intermediate rounding is part of the contract; private accumulators, reduction trees, staging, and execution decomposition are determined by the implementation.
Stochastic Ops explicitly accept seed, logical positions, and required probability inputs. Exact transforms/codecs and explicitly declared exact
write domains (such as convolution history words, zero tails, and untouched slots) are specified in their dedicated contracts and cannot be generalized as bit-exact across all floating-point implementations.

CUDA Ops receive a `CudaExecutionView` passed down from the owning `DeviceContext`, and CPU Ops borrow a `CpuExecutionView`.
Validate actual operands and workspace locations; do not assemble an execution environment ad hoc from tensors and raw streams at call sites.
CPU workers do not call CUDA; asynchronous submission, cross-stream reuse, and long-term storage belong to the caller.

Workspace is provided by the caller; Ops only borrow it within scope without hiding device allocations or retaining scratch after return.
Entry points with scratch provide a capacity query covering the public extent interval, sharing selection and layout rules with execution.
Non-monotonic route high-water marks must be covered rather than testing only the interval upper bound. Fixed zero-scratch entry points omit arenas and queries.
Host scope exit does not end GPU usage; reuse still respects stream and consumer lifetimes.

### Ragged / Varlen Contract

Stateful operators supporting multi-request packed Prefill integrate via the common [RaggedSequenceView](../../include/ninfer/ops/ragged.h),
processing `S = num_seqs() >= 1` non-empty segments (each of length `L_s >= 1`) along a 1D compact token axis, with total columns `N = total_tokens()`:

- `host_cu_seqlens` has length `S + 1`, strictly increasing from `0` to `N`; callers guarantee device-side contiguous `I32` metadata
  `cu_seqlens`, `seq_lengths`, and `token_to_seq` match the Host layout, and operators consume them directly on the execution stream without D2H readback.
- Ragged entry points with workspace provide `*_ragged_workspace_capacity_bytes(..., min_tokens, max_tokens, min_segments, max_segments)`
  capacity queries covering peak demand across any legal segment combination in the interval (including mixed short/long segment routing).
- Ragged Prefill entry points run on the Eager path and do not merge into Decode CUDA Graphs; native multi-segment kernels must maintain an equivalent
  performance baseline for single-segment (`S = 1`) compared to existing dense single-request implementations and avoid per-segment host-loop launches.
- Independent mathematical verification reproduces the full formula and covers `S = 1`, uniform/variable-length multi-segment, cross-page and tile boundaries, and `distinct/alias/permuted/shared-source`
  state offsets; common construction is in [ragged_fixture.h](../../tests/ops/ragged_fixture.h).

## Numerical Verification

Verify public contracts and actual production entry points. Mathematical Ops use independent FP32/FP64 references that decode weights from public represented inputs
and execute the full formula; do not replicate the production route's activation quantization, internal casts, reductions, or workspace precision.
Fused references compute the complete formula rather than chaining rounded outputs of several production Ops. Normal model outputs or agreement between two implementations cannot substitute for a mathematical reference.

Exact transforms/codecs use independent exact references. ReplaySSM's readout and fold state are validated against an independent
numerical reference on mathematical semantics, checking trajectories across consecutive multi-round adoptions from the same initial state; convolution history and untouched write domains are still checked as exact words,
with detailed contracts in [Speculative Execution](speculative-decoding.md#replayssm).

Criteria are determined by public numerical policy or representation, never by target, private precision, T, or a specific case.
Linear-family `A16Only`, `AllowA8`, and `AllowA4` use A16, A8, and A4 requirements respectively,
without switching standards even if a particular execution uses higher precision. Criteria specify non-finite rules; reductions and matrix ops typically use
normwise error with a bounded gross pointwise cap, while exact write domains are checked bit-for-bit.

Finite case selection covers affected entry points, representations, production route boundaries, and real risks: state history, aliasing, strides, page boundaries,
invalid rows, zero commit, untouched regions, and Graph updates. Do not duplicate performance sweeps into persistent test Cartesian products.
Metadata filtering precedes large fixture/device initialization; immutable fixtures of the same representation may be reused.
State composition and resource lifetimes are checked in model/runtime tests; private files or launcher names are not test targets.
Commands and runner organization are in [tests](../../tests/README.md).

## Tuning and Measurement

Establish the real workload, timing boundaries, cache conditions, and hardware baseline before comparing candidates.
SIMT/MMA is an execution mechanism, and small-T/large-T are workload regimes—the two are not tied together. Activation quantization required by low-bit MMA is part of
the complete route; do not report contraction time alone or ignore extra launches/workspace.

When the candidate space is known, build a meaningful candidate x extent set once and sample/compare uniformly; avoid iteratively tweaking one template,
recompiling, and measuring a few points. Temporary forced routes and experimental entry points stay in task artifacts; once selected, converge onto the production selector,
and confirm final math and full cost through the public entry point.

For Linear, latency focuses on T=1, 4, 8 and covers practical combinations produced by concurrency and drafts.
During tuning, inspect point-by-point curves across 1..128 with 512/1024 as throughput anchors; include scales such as 2048/4096 when actual Prefill uses them.
Other Ops select axes based on their real batch, history, state, or routing distributions rather than blindly copying Linear's T.

Evaluate core points individually and prefer a small number of reusable policies for other intervals. Dense measurements do not require exact-T dispatch;
a minor jitter does not justify adding template instances. Inspect route boundaries, full curves, and compile-instance cost,
judging changes by measured error rather than hiding clearly inefficient regions behind single points or weighted averages.

Roofline uses the necessary effective bytes, useful FLOPs, and corresponding hardware reference of the real production route.
Weight traffic includes codes/scales; MoE uses the actually touched expert set and assignments; attention/SSM uses actual history,
state, and necessary workspace. Logical throughput is not DRAM counters or executed instruction counts, nor does activation permission prove a given MMA ran.
Hot reuse, cold/warm cache, state restoration, and timing methodology must be explicit.

Op benchmarks prove Op performance; end-to-end gains require product measurements on the same model workload.
New capabilities without a prior implementation report absolute performance and roofline rather than fabricating an improvement baseline. Gains and regressions use the same evidence standard,
preserving relevant anomalies and unmet target intervals.

Long-term benchmarks call only public Ops by default. GDN's existing stage/crossover measurement is an intentionally retained internal diagnostic entry point
whose results must state the measurement scope and cannot represent the full Op. Other private candidate sweeps do not enter long-term tools.
Commands, profiles, and report fields are in [bench](../../bench/README.md).
