# Benchmarks

Choose the layer that matches the question: `ninfer_bench` measures public Engine execution and
resources, Op benchmarks measure complete math entry points, [Serve runners](../tools/bench/README.md)
measure fixed-corpus and HTTP concurrency, and [TTFT](../tools/bench/ttft/README.md) measures request
arrival, caching, and streaming latency.
Numerical correctness is verified by tests; see [Op development](../docs/maintainer/op-development.md#tuning-and-measurement)
for tuning methodology.

## Build and entry points

Use a development preset that includes benchmarks:

```bash
cmake --preset rtx5090-dev
cmake --build build/rtx5090-dev -j
./build/rtx5090-dev/bin/ninfer_bench --help
```

Use `dgx-spark-dev` on Spark; distributed configurations require enabling distributed builds.
`*-ops` builds only the corresponding base and Op benches.
Parameters and supported cases are maintained in each executable's `--help` and source files.
Temporary inputs, CSVs, reports, and profiler outputs are written under `.agent-tmp/<task>/`.

## Engine microbenchmarks

`ninfer_bench` uses the public startup configuration and normal requests, without private model
loops or state-recovery interfaces. Select the model via a positional artifact or `--config`, and
pass prompt/messages via the command line:

```bash
./build/rtx5090-dev/bin/ninfer_bench --config xinfer.local.toml \
  --messages .agent-tmp/bench/input.json --max-tokens 128 \
  --concurrency 4 --warmup 1 --repetitions 3 \
  --output json --output-file .agent-tmp/bench/result.json
```

`--prompt` and `--messages` can be repeated: one input is replicated across `C` requests, while
multiple inputs must match the concurrency count. Message files use the CLI conversation format.
The TOML file provides engine and generation settings and does not read its `[cli]` input as the
corpus. KV, Vision, backend, draft, proposal head, Graph, and deployment inherit the shared startup
options. `--concurrency` sets the submitted request batch size, and `--max-concurrency` sets the
Engine's resident capacity; when unset, `--max-concurrency` follows the submitted batch size. When
configured capacity is smaller, requests advance through normal queueing and scheduling.

`--max-tokens 1` exercises Prefill; larger values measure normal generation. The output cap is not a
decode step count and still honors EOS. Each repetition starts normal requests from the same inputs
and sampling seeds while retaining runtime cache warmup. Before Decode measurement, all `C` inputs
first complete a normal single-token request, and then all formal requests are submitted together to
utilize existing prefix cache entries. This neither forces the scheduler to reach batch size `C` nor
guarantees that all rows remain active simultaneously. Prefill-only disables prefix reuse by default
unless explicitly configured.

Reports focus on Prefill chunks and decode steps at actual batch sizes: sample count, mean/max,
Result, Resolution, and Retirement; target batch sizes with no samples are left explicitly empty.
Native GPU/Host observations, speculative work, and resources are reported alongside without
extrapolating target-concurrency performance from mean batch size. Individual repetitions and
summaries are retained in JSON. See [Observability](../docs/maintainer/observability.md) for timing
boundaries.

### External profiling

`--profile-measured` requires `--repetitions 1` and toggles the profiler through the Engine on the
actual executing ranks. Input preparation, full generation warmup, and cache warmup for all `C`
inputs remain outside the window, and the end of the window waits for final asynchronous retirement.
On a single machine:

```bash
nsys profile --capture-range=cudaProfilerApi \
  --output=.agent-tmp/bench/decode \
  ./build/rtx5090-dev/bin/ninfer_bench --config xinfer.local.toml \
  --messages .agent-tmp/bench/input.json --max-tokens 16 \
  --warmup 1 --repetitions 1 --profile-measured
```

On dual-node setups, capture separately on each worker process; `nsys` on the coordinator does not
automatically record remote CUDA activity. API measurement boundaries are broadcast uniformly by the
Engine, while captured processes and output files remain determined by how the external profiler is
launched.

## Op benchmarks

Op benchmarks invoke public entry points along with their workspace queries, keeping preparation,
initialization, and state restoration outside timing. Inputs are generated in their actual
representations, and control arguments and expert distributions preserve their declared meanings.
In-place Ops start each measurement from an appropriate initial state rather than mutating state
repeatedly within a single Graph and treating the iterations as independent repetitions.

Cold mode evicts L2 by reading a buffer before timing; warm mode is reported separately. Graph launch
timing and graph body event timing have different boundaries; multiple calls inside a single graph
can reuse cache and cannot be called cold reads per call. Fix cache mode, timer, call count,
warmup/repeats, and actual GPU before comparing numbers.

Linear example:

```bash
./build/rtx5090-dev/bin/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 6144 --k 5120 --sweep 1:128:1 \
  --execution graph --graph-timer body --cache cold \
  --warmup 3 --repeat 20 --csv-out .agent-tmp/linear/latency.csv
```

Use `--t` for a single exact point; profiling should capture only the required public calls.
Long-lived tools do not mandate private kernels. Operator benchmarks that support multi-request
packed Prefill (CausalConv, KDA input projection, PLE, GDN/KDA recurrence, Causal Softmax Attention,
QSA, Kpool MLA) share [ragged_workload.h](ops/ragged_workload.h) and accept `--ragged` for segment
length distributions (`len1,len2` or `countxlen`, semicolon-separated for sweeps) and `--state-form`
(`distinct|alias|mixed|permuted|shared-source`) to evaluate native varlen performance.
GDN stage/crossover diagnostics retain explicit exceptions; results on prepare, recurrence, or
pre-normalized inputs cannot substitute for a full Op. Check each entry point directly for semantics,
modes, and default samples across other families:

| Topic | Code entry point |
|---|---|
| Linear, split, and fused projections | [Linear benches](ops/) and each executable's `--help` |
| GDN/KDA update, record, fold, and chunked | [Linear attention](ops/linear_attention/) |
| GQA/QSA/Kpool prepare, indexer, attention, and composite chains | [Softmax attention](ops/softmax_attention/) |
| Routing distributions, expert TP/EP, and full MoE | [MoE](ops/moe/) |
| Model components and resource cost | [Model benches](models/) and [Context cost](context_cost/) |

## Hardware references

[roofline.h](common/roofline.h) maintains hardware references for compiled targets; new sources or
calibrations are recorded only there and in supporting evidence. Effective GB/s and useful TFLOP/s
use logical work, which does not equal DRAM counters or actual executed instructions. Tensor Core
references must match the inputs and accumulators of the actual production path; SIMT or unknown
paths leave TC utilization unpopulated.

Weight traffic counts consumed codes and scales; MoE accounts for traffic over the deduplicated set
of active experts; recurrent paths account for State reads and writes; chunked paths also account
for required workspace. Cold/warm modes and repeated reads affect interpretation; low-bit storage
compression ratios alone cannot be claimed as speedups. `max(bytes/bandwidth, FLOPs/compute)` is an
ideal lower bound under the stated definitions, not a proven achievable schedule.

Reports preserve actual point-by-point curves, key regimes, actual conditions, and unresolved
anomalies. Unless a performance report is requested, extra chart documents are not required for every
change. Existing published numbers are in [Performance](../docs/performance.md).
