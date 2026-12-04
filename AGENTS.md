# AGENTS.md

## Project Overview

**Xinfer** is a Windows-first C++/CUDA LLM & VLM inference engine, OpenAI/Anthropic model-switching proxy (`xinfer-swap`), and Tauri v2 Desktop GUI (`xinfer-desktop`), forked from upstream `Neroued/ninfer` (Apache 2.0) and tailored for mainstream Windows PCs (12–16 GiB NVIDIA Blackwell GPUs, ~32 GiB system RAM, and Microsoft DirectStorage 1.4.0).

- Keep architecture dispatch, weight binding, and execution explicit: checkpoints sharing a mathematical architecture and weight representation route through a single architecture entry point rather than registering ad-hoc paths by checkpoint name.
- `.ninfer` (v3) is the C++ engine's binary artifact format. Single-shot CLI generation (`xinfer`), perplexity evaluation (`xinfer-perplexity`), HTTP serving (`xinfer-serve`), and multi-model swapping (`xinfer-swap`) all execute through the shared C++ Engine; there is no separate Python inference backend or exported C++ SDK.
- Focus implementation on real hardware constraints and local workflows—avoiding speculative abstractions or enterprise-only deployment complexity.

## Module Ownership & Contracts

- Each module owns its semantics, support matrix, runtime decisions, state, and device/host resources, collaborating across clear public contracts.
- Callers prepare inputs against public interfaces and check only responsibilities within their layer; capability checks and rejection of unsupported configurations belong to the implementing module rather than being duplicated in callers.
- Derive shared facts from a single authoritative source when planning, preparing, or executing workloads instead of maintaining parallel interpretations.
- Every resource allocation, mutation, borrow, synchronization point, and release must have explicit ownership and a well-defined lifetime.
- Modules report failures when they cannot satisfy their contract; callers preserve root-cause errors, add context, and perform their own cleanup, cancellation, or user reporting.

## Implementation & Changes

- Clarify ownership, interfaces, and resource lifetimes before modifying code. When a boundary is missing functionality, extend the owning interface rather than pushing implementation logic into callers.
- Audit normal execution, failure, and teardown paths for leaks or dangling state.
- Organize abstractions around shared semantics while leaving room for specialized high-performance kernels; never silently hide device allocations or hidden weight repacking on hot paths.
- Internal contracts do not carry legacy compatibility shims once replaced—remove superseded branches and dead tests, while keeping external HTTP contracts (OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/models`, and Anthropic `/v1/messages`) strictly compliant with protocol tests.
- Write concise, clear commit messages describing what changed and why.

## Verification & Numerical Rules

- Choose verification targeting the exact contracts modified (`xinfer_ds14_test.exe`, `xinfer_swap_test.exe`, targeted engine/CPU unit tests, and `tools.convert` smoke checks).
- Validate numerical ops against independent mathematical references rather than guessing correctness from plausible-looking output text.
- Floating-point addition is non-associative across thread counts, reductions, batch shapes, and speculative vs. non-speculative paths. Verify correctness against defined numerical tolerances without artifically crippling fast kernels solely to force bit-identical tokens across execution paths.
- Scope performance conclusions to their exact measurement setup (hardware, quantization format, KV cache configuration, speculative mode, and context length) and report exact measured numbers transparently.

## Documentation & Maintenance

- Keep this file focused on durable engineering conventions rather than transient task lists or status updates.
- Keep one authoritative home per rule and link related specs from [docs/README.md](docs/README.md).
- Product usage, Easy Start instructions, and screenshots live in [README.md](README.md) and `--help` output.

## Key References

- [Engine Architecture](docs/maintainer/engine-architecture.md) — read before modifying execution or resource ownership.
- [Op Development](docs/maintainer/op-development.md) — read before modifying CUDA kernels or numerical ops.
- [Build System](docs/maintainer/build-system.md) — targets, CMake presets, DirectStorage 1.4.0, and dependencies.
- [Documentation Index](docs/README.md) — specs, CLI/serving contracts, and model notes.
- [Tests](tests/README.md) & [Benchmarks](bench/README.md) — test suites and microbenchmark commands.

## Local Environment (Windows)

- Build via MSVC 2022 + CUDA Toolkit + Ninja + vcpkg (`scripts\win-build.cmd` -> `build\rtx5080-win-dev\bin\`).
- Converter & Python tooling run inside `%LOCALAPPDATA%\Xinfer\venv\Scripts\python.exe` (Python 3.12 with PyTorch CUDA, `numpy`, `safetensors`) or the active Python environment after verifying version and packages.
- Use explicit artifact paths rather than implicit globs when running verification or conversion tools, and treat large upstream model downloads/conversions as explicit user-requested operations.
- Store temporary scripts/artifacts cleanly outside tracked source directories and delete scratch files when done.
