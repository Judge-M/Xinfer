# Tests

Tests protect public behavior, math, state, and lifecycle. See
[Op development](../docs/maintainer/op-development.md#numerical-verification) for Op numerical
methodology, and [Engine architecture](../docs/maintainer/engine-architecture.md) for cross-module
ownership.

## Organization

Tests are organized by observable risk rather than mirroring every source file. Op suites hold
independent references and bounded cases; model tests check native compute combinations and state
transactions; runtime tests check scheduling, caching, and resources; product tests check protocols
and telemetry consumers; artifact/converter tests check representations, bindings, and cross-language
read/write. Actual registration is maintained by each directory's CMake files.

An Op case is a reproducible input or complete state/Graph sequence. Case declaration and filtering
occur before device initialization and large fixtures; related cases may share immutable weights.
Independent oracles are not split into separate math standards by execution target. Capabilities
truly specific to one target are organized in that target's suite, without duplicating ordinary cases
for tuning differences.

Shared guards, uploads, and comparisons live in `ops/` test support; criteria and references remain
in the semantic suite. Private selectors, filenames, launchers, and code structure are not acceptance
targets.

## Build and filtering

Prepare the required test dependencies in your chosen Python environment, and use a development
preset (for example `rtx5080-win-dev` on Windows or `rtx5090-dev` on Linux):

```bash
cmake --preset rtx5090-dev
cmake --build build/rtx5090-dev -j
ctest --test-dir build/rtx5090-dev -N
ctest --test-dir build/rtx5090-dev -R 'ninfer_context_capacity' --output-on-failure
```

Use `dgx-spark-dev` on Spark; `*-ops` presets register the corresponding base and Op suites.
The Python interpreter is selected explicitly in the local CMake preset. See the
[Build system](../docs/maintainer/build-system.md) for full target and linking rules.

Op runners support metadata listing and intersection filtering, for example:

```bash
./build/rtx5090-dev/bin/ninfer_linear_projection_test --list --format q4
./build/rtx5090-dev/bin/ninfer_linear_projection_test --format q4 --policy a16
```

Use `--help` for current filters and `--case` to select a stable case ID; a Graph/state sequence runs
as a single unit. Multi-format Op suites split into per-format CTest entries via
`ninfer_add_op_test(... FORMATS ...)` with `PROCESSORS` and `COST` properties for parallel `ctest -j`
scheduling; heavyweight fixture construction and independent CPU oracles execute in parallel within
a single test. The default test set covers real production risks rather than turning every tuning
sweep into a permanent case. New checks should target boundaries that could alter results or corrupt
state, rather than exhaustively enumerating all configuration combinations for coverage counts.

## Real models and distributed execution

Real-model checks use explicit artifacts supplied via environment variables or parameters defined by
their entry point; weights are never downloaded automatically. GPU integration tests run serially to
avoid resource contention.

- [Qwen3.5](models/qwen3_5/tests.cmake): loading, generation, MTP/DFlash, prefixes, and pressure recovery.
- [Qwen4Exp](models/qwen4_exp/tests.cmake): loading, PLE, native transactions, and model combinations.
- [GLM5Next](models/glm5next/tests.cmake): resources, Frontend, parallelism, Main/MTP/DFlash2/Vision, and Graph execution.
- [Distributed](distributed/): execution groups, messaging, all-rank completion, and failure cleanup.

With `NINFER_ENABLE_DISTRIBUTED` enabled, standalone execution-group tests can be run. The
deployment TOML uses the [ninfer.example.toml](../ninfer.example.toml) structure, pointing each node
worker to that machine's corresponding test executable:

```bash
./build/dgx-spark-dev/bin/ninfer_distributed_execution_test --config distributed.local.toml
```

This entry point uses production transport, Executor, and communication backends, with small
Programs providing an independent compute reference; it does not prove a real model is integrated
correctly. Model verification is completed via existing native checks and the public Engine/product
entry points.

## Verification boundaries

Different legal floating-point routes of a model can produce different logits/tokens; mathematical
correctness is verified by Op oracles. Model checks focus on combinations, frontiers, adopted
prefixes, cache contents, cancellation, and resource lifetimes rather than substituting plausible-looking
output for those facts.

Prefix reuse is not guaranteed to hit after arbitrary workload sequences. Cache tests must fix
sources, retention eligibility, and resource preconditions, then verify what remains recoverable—not
massage prompts or add warmup to force assertions to pass.

Failure injection uses only existing interpose support inside the relevant test executables; no test
hooks are added to production code. Performance is proved only by the corresponding
benchmark/product measurements; deterministic work-count checks guard against algorithmic complexity
regressions without replacing latency measurements. Ad-hoc experiments and logs belong under
`.agent-tmp/<task>/`.
