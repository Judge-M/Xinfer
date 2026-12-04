# Xinfer documentation

Start with the [project README](../README.md) to build Xinfer, download a published artifact, and
run the CLI, `xinfer-serve`, or `xinfer-swap`.

## User guides

| Document | Purpose |
|---|---|
| [Startup configuration](startup-configuration.md) | shared CLI/serve TOML schema, defaults, overrides, resource controls and startup display |
| [Deployment configurations](../examples/configs/) | RTX 5080/5090, `xinfer-swap`, single Spark and dual-Spark TOML examples |
| [CLI](cli.md) | text, chat-history, image/video input, output streams, sampling, speculative decoding, and common runtime options |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, state, streaming, token counting, authentication, and tool calls |
| [Dashboard](../dashboard/README.md) | independent monitoring service, shared history, deployment and display semantics |
| [Performance](performance.md) | RTX 5090 measurement coverage, per-model serving results, methodology, and publication rules |
| [Weight conversion](weight-conversion.md) | official recipes, custom formats and sources, conversion methods, optional components and artifact output |
| [Perplexity](perplexity.md) | fixed-corpus and custom-text causal perplexity, comparison rules, progress, and reports |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

The executable `--help` output is the exact source for command-line option spelling and defaults.

Published artifact downloads are listed in the [project README](../README.md).
[Versioned model cards](../model-cards/) own each artifact's identity, provenance and evaluation results.

## Internal architecture

Internal documentation records cross-module design, key numerical trade-offs, and development
methodology. Exact types, interfaces, supported geometries, and codecs are defined by the owning
code and are not duplicated in documentation.

| Document | Responsibility |
|---|---|
| [Engine architecture](maintainer/engine-architecture.md) | ownership, startup budgets, request and execution transactions, commit, and retirement |
| [Concurrent execution](maintainer/concurrent-execution.md) | resident capacity, logical members, Graph buckets, ADP row mapping, and padding |
| [Distributed execution](maintainer/distributed-execution.md) | centralized scheduling, rank preparation, control and data communication, all-rank completion, and failure |
| [Context management](maintainer/context-management.md) | unified KV/State capacity, identity, reservations, prefix policies, ADP, and recovery |
| [Frontend](maintainer/frontend.md) | model policies and shared text/media foundation, input identity, output, and grammar transactions |
| [Weights and loading](maintainer/weights-and-loading.md) | representation, binding, conversion, value-preserving sharded materialization, and backing |
| [Qwen3.5](maintainer/qwen3_5-model.md) | Dense/MoE, Main/MTP/DFlash, Vision, and state combinations |
| [Qwen4Exp](maintainer/qwen4_exp-model.md) | Flash Next, HC/QSA/PLE, quantization, TP/EP, and execution combinations |
| [GLM5Next](maintainer/glm5next-model.md) | KDA/MLA/mHC, weight representation, ADP, MTP/DFlash2, Vision, and Graph |
| [Inkling2](maintainer/inkling2-model.md) | Looped Block-AttnRes, short-convolution relative attention, NVFP4_MUL/MXFP8 MoE, DSpark, PE-Lang Vision, and Graph |
| [Speculative execution](maintainer/speculative-decoding.md) | adaptive verification length and startup calibration, MTP alignment, ReplaySSM, DFlash/DFlash2 and DSpark distributions, and accepted prefixes |
| [Expert cache](maintainer/expert-weight-cache.md) | pinned and streaming cache, CPU/GPU division of work, upload, and consumption lifetime |
| [Observability](maintainer/observability.md) | time and resource definitions, measurement windows, rank statistics, and log boundaries |
| [Op development](maintainer/op-development.md) | semantics, implementation organization, numerical verification, and tuning methodology |
| [Build system](maintainer/build-system.md) | targets, compilation and linking, and source/dependency ownership |

## Development tools

- [Tests](../tests/README.md): test organization, filtering, and real-model checks.
- [Benchmarks](../bench/README.md): Engine/Op microbenchmarks, roofline, and external profiling.
- [Tools](../tools/README.md): conversion inspection, Serve runners, and bandwidth tool entry points.
- [Capability evaluation](../eval/README.md): API evaluation, concurrency, and result recovery.

## Open work

[Open issues](issue-checklist.md) tracks pending issues and MLA performance work.
Qwen4-27B's [architecture and quantization](designs/qwen4-27b-rtx5090.md) preserves the geometry assumptions and representation choices from an independent feasibility study.
Inkling-2-Mini's [extended op spec](designs/inkling2-extended-ops-rtx5090.md), [new op spec](designs/inkling2-new-ops-rtx5090.md), and [model integration plan](designs/inkling2-model-integration-rtx5090.md) preserve RTX 5090 operator contracts and integration design records; see [Inkling2](maintainer/inkling2-model.md) for the implemented architecture.

Qwen3.8-Flash-Next uses Qwen4Exp; Qwen3.8-27B uses Qwen3.5; Inkling-2-Mini uses Inkling2.
