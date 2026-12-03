# NInfer (Windows RTX 5080 + DirectStorage 1.4.0)

> Native C++/CUDA LLM & VLM inference engine for **Windows x64 (`CUDA 13.5`, `sm_120a`)**, tuned for the **16 GiB NVIDIA GeForce RTX 5080**, RTX 5090, and DGX Spark, featuring **Microsoft DirectStorage 1.4.0** (`DSTORAGE_SDK_VERSION == 400`) GPU Zstd weight streaming and persistent L3 NVMe Disk KV caching.

This repository ports upstream [Neroued/ninfer](https://github.com/Neroued/ninfer) to native Windows (`MSVC` + `CUDA 13.5` Blackwell `sm_120a`) while preserving **every upstream model architecture**—including large MoE models with CPU expert offload (`Qwen3.8-Flash-Next`, `Qwen3.6-35B-A3B`), `GLM-5.3-Flash`, and `Inkling-2-Mini`—alongside **16 GiB RTX 5080** support for **Qwen3.6-27B** and **Qwen3.8-27B**.

NInfer runs text and multimodal (image/video) inference through a standalone CLI (`ninfer`), OpenAI- and Anthropic-compatible HTTP server (`ninfer-serve`), and offline perplexity evaluator (`ninfer-perplexity`), with CUDA Graph decode, speculative decoding (`MTP`, `DFlash`, `DFlash2`, `DSpark`), grammar/JSON-schema/regex constrained generation, and cross-request prefix reuse.

---

## Key Features & RTX 5080 / DirectStorage 1.4.0 Additions

- **Full Multi-Architecture Codebase Preserved**:
  - `Qwen3.6-27B` & `Qwen3.8-27B` (`qwen3_5`), `Qwen3.6-35B-A3B` (`qwen3_5_moe`), `Qwen3.8-Flash-Next` (`qwen4_exp`), `GLM-5.3-Flash` (`glm5next`), and `Inkling-2-Mini` (`inkling2`).
  - Automatic `HostExperts` CPU offload + GPU expert LRU caching for MoE models (`Qwen3.6-35B-A3B` and `Qwen3.8-Flash-Next`), plus disk/device paged NF4 PLE streaming (`Qwen3.8-Flash-Next`).
- **16 GiB RTX 5080 Dense-27B Support (`Q3` / `Q4` / `Q5` / `Q8`)**:
  - Dedicated `qwen3_6_27b_5080` and `qwen3_8_27b_5080` mixed-precision recipes (~3.95 BPW: `Q3_G64_FP16` MLP `gate_up`, `Q4_G64_FP16` MLP `down` / output heads / sensitive attention & GDN projections, `Q5_G64_FP16` / `Q8_G32_FP16` remaining projections and MTP).
  - `--embedding-host`: Pins the ~795 MiB `Q5_G64_FP16` text token embedding table in host RAM (UVA/zero-copy CUDA kernels), freeing ~795 MiB of dedicated RTX 5080 VRAM for KV cache.
  - High-density quantized KV options: `--kv-dtype nvfp4` (with CLI aliases `q4` / `int4`) and `--kv-dtype k8v4`, enabling 128K+ context windows on 16 GiB cards without neutering model weights.
  - Windows WDDM `cudaMemGetInfo()` throttling fallback and eager DirectStorage staging release after model load so KV/Graph planning can use physical free VRAM safely.
- **DirectStorage 1.4.0 (`DSTORAGE_SDK_VERSION == 400`)**:
  - **NVMe-to-VRAM Zstd Weight Streaming (`--weight-zstd-cache DIR`)**: Builds 16 MiB Zstd chunks (`.ds14zst`) on first load using DirectStorage's Zstd codec and streams directly into CUDA VRAM via `DirectStorage14Engine` + D3D12-CUDA shared memory + external semaphore synchronization.
  - **Persistent L3 NVMe Disk KV Cache (`--disk-kv-path DIR`)**: Persists Zstd-compressed KV pages and GDN/SSM state checkpoints (`.dckpt`) across RAM eviction and process restarts, restoring pages directly to GPU VRAM via DirectStorage 1.4.0.
  - **Windows Host Async I/O (`DirectReadQueue`)**: Uses `IDStorageQueue4` via `IDStorageFactory1::CreateQueue1` in place of Linux `io_uring`.

---

## Supported Models & Deployments

| Model | Architecture | Deployment Target | Speculative Backends |
|---|---|---|---|
| **Qwen3.6-27B / Qwen3.8-27B (`5080`)** | Qwen3.5 Dense | **RTX 5080 (16 GiB)** with `--embedding-host --kv-dtype nvfp4` (`q4`), or RTX 5090 | `mtp`; `dflash2` (Qwen3.8-27B with companion weights) |
| **Qwen3.6-27B / Qwen3.8-27B (`groupwise-int` / `nvfp4`)** | Qwen3.5 Dense | RTX 5090 (32 GiB) or RTX 5080 (reduced context) | `mtp`; `dflash2` (Qwen3.8-27B) |
| **Qwen3.6-35B-A3B** | Qwen3.5 MoE | **RTX 5080 (CPU expert offload)** / RTX 5090 (resident or CPU offload) | `mtp` or `dflash` |
| **Qwen3.8-Flash-Next** | Qwen4Exp (512 experts, PLE) | **RTX 5080 / RTX 5090** (CPU expert offload + disk PLE; requires large system RAM) / 1–2 DGX Sparks | `mtp` |
| **GLM-5.3-Flash** | GLM5Next | Two DGX Sparks (`TP2 + attention DP2`, optional `EP2`) | `mtp` or `dflash2` |
| **Inkling-2-Mini** | Inkling2 | **RTX 5080** / RTX 5090 (`nvfp4_mul` / `mxfp8`) | `dspark` (`K=7`) |

All models support text generation, Vision (`--vision`; image-only on Inkling-2-Mini), tool calling, structured/constrained decoding, and offline perplexity (`ninfer-perplexity`). Vision and speculative components must be present in the `.ninfer` artifact and enabled at startup.

---

## Build Instructions

### Windows x64 (RTX 5080 / Blackwell `sm_120a` + DirectStorage 1.4.0)

**Prerequisites**:
- Visual Studio 2022 Build Tools (`MSVC` C++20) + Windows 11 SDK
- CUDA Toolkit 13.5 (`sm_120a`), CMake 3.28+, Ninja
- [vcpkg](https://github.com/microsoft/vcpkg) (`x64-windows` manifest in `vcpkg.json`: `curl`, `libjpeg-turbo`, `ffmpeg[zlib]`, `zlib`, `pkgconf`)
- Microsoft DirectStorage 1.4.0 SDK (vendored under `third_party/directstorage-1.4.0/`)

```powershell
git clone https://github.com/Judge-M/ninfer-windows-ds14.git
cd ninfer-windows-ds14

# Configure and build from an x64 Native Tools Command Prompt (or use the helper scripts):
scripts\win-configure.cmd
scripts\win-build.cmd --target ninfer ninfer-serve ninfer-perplexity ninfer_ds14_test

# Or via CMake presets directly:
# cmake --preset rtx5080-win-dev
# cmake --build build/rtx5080-win-dev --target ninfer ninfer-serve ninfer-perplexity ninfer_ds14_test

# Verify DirectStorage 1.4.0 GPU Zstd weight cache + L3 Disk KV on your GPU:
.\build\rtx5080-win-dev\bin\ninfer_ds14_test.exe
```

Executables and required DLLs (`dstorage.dll`, `dstoragecore.dll`, and vcpkg runtime DLLs) are staged in `build\rtx5080-win-dev\bin\`:
- `ninfer.exe` — Single-request CLI
- `ninfer-serve.exe` — OpenAI/Anthropic HTTP server + `/monitor/*` dashboard API
- `ninfer-perplexity.exe` — Offline perplexity evaluator
- `ninfer_ds14_test.exe` — DirectStorage 1.4.0 hardware & L3 Disk KV test suite

Use the `rtx5080-win-release` CMake preset to build product binaries without test targets.

### Linux (RTX 5090 and DGX Spark)

```bash
cmake --preset rtx5090-release   # or dgx-spark-release
cmake --build build/rtx5090-release -j
```

For two-node DGX Spark distributed deployments, add `-DNINFER_ENABLE_DISTRIBUTED=ON` (with NCCL + `libibverbs-dev`). See [docs/startup-configuration.md](docs/startup-configuration.md#distributed-deployment).

---

## Models, Conversion & Upgrading v2 Artifacts

### Official Pre-Converted v3 Downloads

Artifacts use the v3 `.ninfer` format (keep any `.part-*` shard files beside the entry `.ninfer` file and pass only the entry path to NInfer):

| Model | Recipe / Precision | Entry File | Source Link |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | `qwen3_6_27b.ninfer` | [Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) |
| Qwen3.6-27B | `nvfp4` | `qwen3_6_27b_nvfp4.ninfer` | [Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| Qwen3.8-27B | `groupwise-int` | `qwen3_8_27b.ninfer` | [Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) |
| Qwen3.8-27B | `nvfp4` | `qwen3_8_27b_nvfp4.ninfer` | [Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) |
| Qwen3.6-35B-A3B | `groupwise-int` | `qwen3_6_35b_a3b.ninfer` | [Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) |
| Qwen3.8-Flash-Next | Mixed NVFP4/Q8/NF4 | `qwen3_8_flash_next.ninfer` (+ 3 parts) | [Qwen3.8-Flash-Next-NInfer](https://huggingface.co/neroued/Qwen3.8-Flash-Next-NInfer) |
| GLM-5.3-Flash | Mixed NVFP4/Q8 | `glm5_3_flash.ninfer` (+ 5 parts) | [GLM-5.3-Flash-NInfer](https://huggingface.co/neroued/GLM-5.3-Flash-NInfer) |
| Inkling-2-Mini | Native NVFP4_MUL/MXFP8 | `inkling2_mini.ninfer` | [Inkling-2-Mini-NInfer](https://huggingface.co/neroued/Inkling-2-Mini-NInfer) |

Example download with `hf` CLI:

```powershell
# Download an MoE artifact (keep all parts in the same folder):
hf download neroued/Qwen3.6-35B-A3B-NInfer qwen3_6_35b_a3b.ninfer --local-dir models
hf download neroued/Qwen3.8-Flash-Next-NInfer --include "qwen3_8_flash_next.ninfer*" --local-dir models\Qwen3.8-Flash-Next
```

### Converting Models from Hugging Face / Safetensors (`python -m tools.convert`)

Requires Python 3.11+ with PyTorch (`cuda` or `--device cpu`) and NumPy. All recipes are defined in [tools/convert/official_recipes.py](tools/convert/official_recipes.py):

| Recipe | Target Model | Precision & Usage |
|---|---|---|
| `qwen3_6_27b_5080` | Qwen3.6-27B | **16 GiB RTX 5080** mixed `Q3/Q4/Q5/Q8` (~3.95 BPW) |
| `qwen3_8_27b_5080` | Qwen3.8-27B | **16 GiB RTX 5080** mixed `Q3/Q4/Q5/Q8` (~3.95 BPW) |
| `qwen3_6_27b` | Qwen3.6-27B | Standard `Q4/Q5` projections, `Q6` vocab |
| `qwen3_8_27b` | Qwen3.8-27B | Standard `Q4/Q5` projections, `Q8` vocab |
| `qwen3_6_27b_nvfp4` | Qwen3.6-27B | Imported NVFP4 + `Q8` vocab (`--source quantized=PATH`) |
| `qwen3_8_27b_nvfp4` | Qwen3.8-27B | Imported NVFP4/FP8 + FP8 embedding (`--source quantized=PATH`) |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | `Q4/Q5/Q6` MoE experts + `Q8` projections |
| `qwen3_8_flash_next` | Qwen3.8-Flash-Next | `Q8` projections, NVIDIA NVFP4 experts, NF4 PLE (`--source nvidia=PATH`) |
| `glm5next` | GLM-5.3-Flash | NVIDIA NVFP4 experts/MLP + `Q8` KDA/MLA |
| `glm5next_fp4_local` | GLM-5.3-Flash | Native multiplier NVFP4/CSF + MXFP8 |
| `inkling2` | Inkling-2-Mini | Native `nvfp4_mul` / `mxfp8` experts + DSpark |

Example converting Qwen3.8-27B for 16 GiB RTX 5080:

```powershell
python -m tools.convert `
  --model C:\AI\Qwen3.8-27B `
  --recipe qwen3_8_27b_5080 `
  --components text,vision,mtp `
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja `
  --proposal `
  --name qwen3.8-27b `
  --out C:\AI\ninfer-output\qwen3_8_27b_5080.ninfer
```

See [docs/weight-conversion.md](docs/weight-conversion.md) for companion components (`dflash`, `dflash2`, `dspark`) and custom recipes.

### Upgrading Existing v2 `.ninfer` Artifacts to v3 (Lossless)

If you have existing NInfer v2 artifacts (including existing 16 GiB RTX 5080 `groupwise-int-5080` builds with `Q3G64_F16S` weights, `qwen3.6-27b`, `qwen3.8-27b`, or `qwen3.6-35b-a3b`), upgrade them locally with zero re-quantization using the standard-library script:

```powershell
python tools\upgrade_ninfer_v2_to_v3.py C:\AI\ninfer-output\qwen3_8_27b_uncensored.ninfer C:\AI\ninfer-output\qwen3_8_27b_5080_v3.ninfer
```

All quantized weight bytes are preserved bit-for-bit and the updated chat template is installed automatically.

---

## Usage Examples

### 1. RTX 5080 (16 GiB) — Qwen3.6 / Qwen3.8-27B (Up to 128K+ Context + DirectStorage)

On a 16 GiB RTX 5080, combine the `5080` mixed-precision artifact with `--embedding-host` (moves the ~795 MiB `Q5` embedding table to pinned host RAM) and `--kv-dtype nvfp4` (or alias `--kv-dtype q4`):

```powershell
.\build\rtx5080-win-dev\bin\ninfer.exe C:\AI\ninfer-output\qwen3_8_27b_5080_v3.ninfer `
  --prompt "Explain speculative decoding and continuous batching cleanly." `
  --embedding-host `
  --kv-dtype nvfp4 `
  --linear-state-dtype bf16 `
  --max-context 65536 `
  --memory-headroom 256MiB `
  --max-tokens 1024 `
  --weight-zstd-cache C:\AI\ninfer-wcache `
  --disk-kv-path C:\AI\ninfer-disk-kv --disk-kv-capacity 64GiB
```

> **Pushing context on 16 GiB RTX 5080 without neutering precision**: Combining `--embedding-host` (~797 MiB host-pinned `Q5` embeddings), `--kv-dtype nvfp4` (alias `q4`), and `--linear-state-dtype bf16` leaves ~2.41 GiB for KV/State even alongside a Windows desktop GPU budget (~14.6 GiB available, yielding ~127K total KV tokens in the pool; add `--spec mtp --draft-tokens 3` when trading some KV capacity for faster decode). Pushing far beyond ~128K simultaneous active tokens in 16 GiB VRAM would require heavier quantization that degrades reasoning quality; instead, enable `--disk-kv-path` + `--prefix-reuse` with DirectStorage 1.4.0 to spill and restore long multi-turn conversation prefixes and checkpoints from NVMe SSD.

### 2. MoE Models with CPU Expert Offload (`Qwen3.6-35B-A3B` & `Qwen3.8-Flash-Next`)

`Qwen3.6-35B-A3B` and `Qwen3.8-Flash-Next` automatically place routed experts in pinned host memory (`HostExperts`) with a GPU expert cache whenever resident weights exceed the GPU budget. Optionally cap GPU budget explicitly with `NINFER_VRAM_BUDGET_MIB`:

```powershell
# Qwen3.6-35B-A3B on 16 GiB RTX 5080 (auto CPU expert offload + GPU expert LRU cache):
.\build\rtx5080-win-dev\bin\ninfer.exe models\qwen3_6_35b_a3b.ninfer `
  --prompt "Explain how a compiler lowers SSA form." `
  --max-context 16384 --max-tokens 1024 --kv-dtype fp8 `
  --spec mtp --draft-tokens 3

# Qwen3.8-Flash-Next (512 experts in host RAM + disk-backed NF4 PLE):
.\build\rtx5080-win-dev\bin\ninfer.exe models\Qwen3.8-Flash-Next\qwen3_8_flash_next.ninfer `
  --prompt "Summarize modern GPU tensor core scheduling." `
  --max-context 16384 --max-tokens 1024 --kv-dtype fp8
```

### 3. Vision, Thinking & Constrained Decoding (`ninfer`)

- **Multimodal input (`--messages FILE --vision`)**: Local image/video paths inside JSON are resolved relative to the `--messages` file.
- **Thinking controls**: `--thinking` / `--no-thinking`, `--reasoning-effort none|minimal|low|medium|high|xhigh|max`, `--thinking-budget N|none`, `--preserve-thinking`.
- **Constrained output**: `--grammar-file FILE` (GBNF), `--json-schema-file FILE`, `--json-object`, `--regex PATTERN`, or repeated `--choice TEXT`.
- **Perplexity (`ninfer-perplexity`)**:
  ```powershell
  .\build\rtx5080-win-dev\bin\ninfer-perplexity.exe models\qwen3_8_27b_5080_v3.ninfer `
    --corpus corpus.txt --max-context 4096 --kv-dtype nvfp4
  ```

Run `ninfer.exe --help` for the complete CLI flag reference, or inspect [ninfer.example.toml](ninfer.example.toml) and [examples/configs/](examples/configs/) for TOML startup configuration.

---

## HTTP Server & API Reference (`ninfer-serve`)

Launch the server (OpenAI + Anthropic + Monitoring APIs on `127.0.0.1:8080` by default):

```powershell
.\build\rtx5080-win-dev\bin\ninfer-serve.exe C:\AI\ninfer-output\qwen3_8_27b_5080_v3.ninfer `
  --host 127.0.0.1 --port 8080 `
  --embedding-host --kv-dtype nvfp4 --linear-state-dtype bf16 `
  --max-context 65536 --memory-headroom 256MiB --max-concurrency 2 `
  --weight-zstd-cache C:\AI\ninfer-wcache `
  --disk-kv-path C:\AI\ninfer-disk-kv --disk-kv-capacity 64GiB `
  --disk-kv-directstorage --disk-kv-zstd
```

### HTTP Endpoints

| Method & Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE, tool calls, reasoning, structured outputs) |
| `POST /v1/responses` | OpenAI Responses API (stateful/stateless items, tool calls, SSE) |
| `POST /v1/responses/input_tokens` | Token count for Responses API inputs |
| `GET` / `DELETE /v1/responses/{id}` | Retrieve or delete a stored Response |
| `GET /v1/responses/{id}/input_items` | List normalized input items for a stored Response |
| `POST /v1/messages` | Anthropic Messages API (streaming SSE, thinking blocks, tools) |
| `POST /v1/messages/count_tokens` | Input token count compatible with Anthropic clients |
| `GET /v1/models` & `GET /v1/models/{id}` | Advertised model ID and `max_model_len` |
| `GET /health` | Engine readiness (`200 ok` / `503 unavailable`) |
| `GET /metrics` | Prometheus metrics |
| `GET /monitor/info`, `/monitor/snapshot`, `/monitor/events` | Instance telemetry & live SSE stream for the [Monitoring Dashboard](dashboard/README.md) |

Example OpenAI Chat Completions request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 512
  }'
```

For LAN access, pass `--host 0.0.0.0 --api-key YOUR_KEY`. See [docs/serving.md](docs/serving.md) for full schemas and tool-calling examples.

---

## Benchmarks & Upstream Reference

Upstream RTX 5090 and DGX Spark throughput, latency, and accuracy benchmarks are omitted here because they were not measured on this Windows RTX 5080 fork. Refer to upstream **[Neroued/ninfer](https://github.com/Neroued/ninfer)** (and [docs/performance.md](docs/performance.md)) for upstream RTX 5090 and DGX Spark benchmark results.

---

## Documentation

- [CLI Reference](docs/cli.md)
- [HTTP Serving & Monitoring API](docs/serving.md) & [Dashboard](dashboard/README.md)
- [Startup Configuration & Distributed Deployment](docs/startup-configuration.md)
- [Weight Conversion & Custom Recipes](docs/weight-conversion.md)
- [Perplexity Tool](docs/perplexity.md)
- [Full Example Configuration (`ninfer.example.toml`)](ninfer.example.toml)

---

## License

NInfer is licensed under the [Apache License 2.0](LICENSE). Upstream model weights and third-party dependencies (including DirectStorage 1.4.0 under `third_party/directstorage-1.4.0/`) retain their respective licenses.
