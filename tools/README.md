# Tools

Tools take explicit artifacts, executables, and output directories; Python does not provide an
alternative model inference path. The maintained environment is Python 3.11+ (on Windows, Xinfer
Desktop installs this under `%LOCALAPPDATA%\Xinfer\venv\Scripts\python.exe`), and each tool uses the
selected environment according to its own requirements without implicitly downloading models at
runtime. Temporary logs and experimental outputs belong under `.agent-tmp/<task>/`; `out/` is
reserved for weights.

| Task | Entry point |
|---|---|
| Weight conversion | [convert](convert/) and [Weight conversion](../docs/weight-conversion.md) |
| Artifact inspection | [artifact.inspect](artifact/inspect.py) |
| Existing v2 artifact upgrade | [upgrade_ninfer_v2_to_v3.py](upgrade_ninfer_v2_to_v3.py) |
| Engine and Op microbenchmarks | [bench](../bench/README.md) |
| Fixed corpus, concurrency, and TTFT | [tools/bench](bench/README.md) |
| Running server protocol checks | [serve_contract](smoke/serve_contract.py) |
| Thinking/history scenarios | [serve_thinking_preservation](smoke/serve_thinking_preservation.py) |

See [Weights and loading](../docs/maintainer/weights-and-loading.md) for artifact representation and
materialization relationships. Command options are governed by `--help`; managed runners own the
server processes they launch, while resident runners only connect to a given address.

## Memory bandwidth probe

The sustained bandwidth probe is a CMake benchmark target built for the selected architecture:

```bash
cmake --build build/rtx5090-dev -j --target ninfer_memory_bandwidth_bench
./build/rtx5090-dev/bin/ninfer_memory_bandwidth_bench
```

Substitute the corresponding build directory on Spark or Windows (`build\rtx5080-win-dev\bin\`).
See [Benchmarks](../bench/README.md#hardware-references) for bandwidth definitions and fixed
hardware references.
