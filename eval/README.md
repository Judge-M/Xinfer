# Capability Evaluation

`ninfer_eval` is the repository's capability evaluation coordinator, calling served endpoints through
configured API targets. The coordinator manages jobs, concurrency, progress, and resumption;
backends manage datasets and scoring. EvalScope and the network-free mock share the same backend
boundary so evaluator implementations are never coupled into the inference engine.

## Environment

Use the selected Python 3.11+ environment (for example `%LOCALAPPDATA%\Xinfer\venv\Scripts\python.exe`
on Windows or `python3` on Linux), with dependency versions defined in
[requirements.txt](requirements.txt). Commands run the repository package via `PYTHONPATH=eval`.
Dependency installation, dataset caching, and model serving are managed separately; running
evaluations does not implicitly convert `.ninfer` weights.

## Configuration

[configs](configs/) holds task configurations; [capability-suite](configs/capability-suite.yaml) and
[mock-suite](configs/mock-suite.yaml) provide structural examples. Targets define endpoint, model,
credential environment variable, timeout, and concurrency; `generation` defines generation
parameters, and `backend_args` defines dataset-specific settings. Exact fields are maintained in
[config.py](ninfer_eval/config.py).

Concurrency is split into simultaneously running jobs, total target request quota, and per-job
requested quota. When multiple jobs share a target, they must not exceed the server's actual
capacity, and long-output KV pressure must also be factored into task configuration. API keys are
read from environment variables and are not written into saved effective configs.

For ad-hoc evaluations, explicitly set `runtime.runs_dir` to `.agent-tmp/<task>/runs`. Provenance
for existing published results is maintained in the corresponding [model cards](../model-cards/); do
not claim reproduction of historical scores without re-running in the current environment.

## Commands

```bash
PYTHONPATH=eval python -m ninfer_eval plan \
  --config eval/configs/capability-suite.yaml --suite reasoning
PYTHONPATH=eval python -m ninfer_eval validate \
  --config eval/configs/capability-suite.yaml --suite reasoning
PYTHONPATH=eval python -m ninfer_eval run \
  --config .agent-tmp/eval/suite.yaml --suite reasoning
```

`plan` displays workload and preconditions, with `--check-runtime` additionally checking
dependencies and configured credentials; `validate` checks runtime dependencies. How the service
is started is specified by the task or a managed script; the evaluation framework assumes no specific
model or parallelism scheme. Scripts such as
[run_qwen3_8_27b_reasoning.sh](run_qwen3_8_27b_reasoning.sh) record launch recipes for specific
workloads—inspect choices with `--plan` first and do not copy legacy machine capacity numbers as
universal defaults.

```bash
PYTHONPATH=eval python -m ninfer_eval status --run .agent-tmp/eval/runs/RUN
PYTHONPATH=eval python -m ninfer_eval resume --run .agent-tmp/eval/runs/RUN
PYTHONPATH=eval python -m ninfer_eval summarize --run .agent-tmp/eval/runs/RUN
```

Resume verifies the effective config and backend, skips completed jobs, and reuses available
prediction caches without silently altering sampling, questions, or scoring conditions.

## Results and extension

The run directory stores the effective config, manifest, state, events, logs, raw backend
artifacts, and summary. Raw responses, truncations, failures, and incomplete jobs are preserved;
unknown totals never fabricate progress, and partial runs are not reported as complete official
scores. Different benchmarks are reported independently rather than synthesized into an undefined
cross-dataset average.

Ordinary new datasets are added via job configuration; different evaluators implement the
[backend protocol](ninfer_eval/backends/base.py), retaining raw artifacts and returning normalized
results. Control and resumption semantics are verified by [tests](tests/) and the mock backend, while
real model quality continues to be established by full actual evaluations.
