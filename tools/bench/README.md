# Serve measurement tools

This directory provides fixed-corpus serving benchmarks and an external TTFT client. For
fine-grained Engine chunk/step and Op costs, use
[ninfer_bench and Op benches](../../bench/README.md). Each tool preserves real requests and timing
boundaries without deriving one layer's performance from another layer's throughput.

## Serving corpus benchmark

[run_serve_corpus.py](run_serve_corpus.py) sends serial requests from a fixed corpus, explicitly
selecting `LABEL=PATH` artifacts, the Serve executable, backend/mode, sampling, and KV
representation. It starts the server and saves request results, summaries, and server logs. Exact
arguments, defaults, and result schema versions are maintained by the script.

```bash
python tools/bench/run_serve_corpus.py --help
```

Reports consume server TTFT directly from production logs. Vision stream time must be interpreted
together with sample count; unmeasured values must not be recorded as zero. Host exposure is a
per-request latency component and cannot be summed directly across concurrent requests as worker
workload. See [Serving methodology](../../docs/performance/methodology.md) for public comparison
corpora and aggregation rules.

## Concurrent serving benchmark

[run_serve_concurrency.py](run_serve_concurrency.py) provides `decode-saturation` and
`corpus-makespan`. Each concurrency point launches a corresponding server instance; concurrency,
context, chunk, KV, and proposal head are recorded explicitly. Resource reports retain per-rank
values and totals, marking missing startup observations explicitly as `unavailable`.

```bash
python tools/bench/run_serve_concurrency.py \
  --serve build/rtx5090-dev/bin/xinfer-serve \
  --artifact model=/explicit/model.ninfer --kv-dtype fp8 \
  --mode mtp3 --suite corpus-makespan --concurrency 1 --concurrency 4 \
  --output .agent-tmp/serve-bench/corpus
```

The two suites have different workloads and timing boundaries; reports use actually completed
outputs and request outcomes. The corpus affects expert activation and speculative acceptance;
repetitive text cannot be claimed to have no effect without measurement.

## External Serve TTFT

[TTFT documentation](ttft/README.md) defines public HTTP first-output, stream-gap, cancellation, and
cache diagnostics. The runner uses the frozen corpus while the campaign controller handles server
configuration and per-sample isolation:

```bash
python tools/bench/run_serve_ttft_campaign.py \
  --serve build/rtx5090-dev/bin/xinfer-serve \
  --artifact /explicit/model.ninfer --campaign resource --samples 1
```

A single sample illustrates that single trace rather than establishing a distribution. Unobserved
mechanisms, unavailable data, request failures, and high latency are reported separately.

## Token corpus tool

[make_bench_corpus.py](make_bench_corpus.py) generates offline corpora for tests or experiments that
require token-ID fixtures, using an explicit local tokenizer. It is no longer an input interface for
`ninfer_bench`, which uses prompt/messages.

```bash
python tools/bench/make_bench_corpus.py --check
```

When rebuilding, specify tokenizer, source text, and output path per `--help`. Temporary data,
request results, traces, and performance reports go under `.agent-tmp/<task>/`.
