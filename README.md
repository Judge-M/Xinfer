# NInfer (Windows 16 GB Blackwell + 32 GB RAM + DirectStorage 1.4.0)

> Native C++/CUDA LLM & VLM inference engine built for **Windows x64 (`CUDA 13.5`, `sm_120a`) gaming PCs** equipped with **16 GiB NVIDIA Blackwell GPUs (RTX 5080, RTX 5070 Ti, RTX 5060 Ti 16GB)** and **32 GiB of system RAM**, powered by **Microsoft DirectStorage 1.4.0** (`DSTORAGE_SDK_VERSION == 400`).

This fork ports upstream [Neroued/ninfer](https://github.com/Neroued/ninfer) to native Windows (`MSVC` + `CUDA 13.5` `sm_120a`) and tunes it around **16 GiB VRAM + 32 GiB RAM consumer PCs**—enabling both compressed **27B dense models** and **CPU-offloaded large MoE models** without requiring a 32 GiB RTX 5090 or 128 GiB workstation RAM, while keeping upstream support for all model architectures (`Qwen3.6/3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen3.8-Flash-Next`, `GLM-5.3-Flash`, `Inkling-2-Mini`), RTX 5090, and DGX Spark.

---

## Why DirectStorage 1.4.0 Matters on a 16 GiB VRAM / 32 GiB RAM PC

Running flagship dense and Mixture-of-Experts (MoE) models on a mainstream gaming PC hits two hard memory walls simultaneously: **16 GiB of GPU VRAM** (minus ~1–1.5 GiB used by Windows WDDM/desktop apps) and **32 GiB of host RAM** (shared with Windows and offloaded MoE experts). Adding **Microsoft DirectStorage 1.4.0** directly removes the bottlenecks that make large MoEs and long contexts painful on consumer Windows hardware:

1. **Run Large MoEs on 32 GiB System RAM Without Choking on KV Cache (`--disk-kv-path`)**:
   - Models like **`Qwen3.6-35B-A3B`** automatically place routed experts in pinned/registered host RAM (`HostExperts`, ~18 GiB) while keeping shared/attention layers + an active **GPU LRU expert cache** + KV cache in your 16 GiB GPU.
   - Because offloaded MoE weights and Windows already occupy most of a **32 GiB RAM** pool, NInfer cannot afford to waste 8+ GiB of RAM pinning multi-turn KV/state caches in CPU memory. **DirectStorage 1.4.0 L3 NVMe Disk KV Cache** compresses KV pages and GDN/SSM checkpoints (`.dckpt`) with Zstd onto your NVMe SSD and restores them **straight into GPU VRAM with GPU Zstd shader decompression** (`IDStorageQueue4`)—giving 32–64+ GiB of persistent multi-turn prefix reuse without exhausting 32 GiB RAM.
   - Server startup (`ninfer-serve`) also automatically scales its default L2 host context allocation to stay safely inside free RAM on 32 GiB systems.
2. **Stream Compressed Weights Directly from NVMe into 16 GiB VRAM (`--weight-zstd-cache`)**:
   - First load packs 16 MiB device-weight chunks (`.ds14zst`) using DirectStorage's Zstd codec; subsequent runs stream compressed chunks straight from NVMe into CUDA VRAM via `DirectStorage14Engine` (D3D12-CUDA shared memory + external semaphore sync + GPU Zstd decompression), then eagerly free the 128 MiB D3D12 staging buffer before KV/Graph calibration so every MiB of 16 GiB VRAM stays available for context.
3. **High-Throughput Windows Async NVMe I/O (`DirectReadQueue`)**:
   - Replaces Linux `io_uring` with DirectStorage 1.4.0 (`IDStorageFactory1::CreateQueue1` -> `IDStorageQueue4`), enabling asynchronous NVMe reads across disk-backed components such as **NF4 Per-Layer Embeddings (PLE)** on `Qwen3.8-Flash-Next` (`ple::Placement::Disk`) and uncached model loads without thrashing the Windows page cache.

---

## 16 GiB Blackwell (RTX 5080 / 5070 Ti / 5060 Ti 16GB) & 32 GiB RAM Tuning

- **Mixed-Precision 27B Support (`qwen3_6_27b_5080`, `qwen3_8_27b_5080`)**: ~3.95 BPW recipes combining `Q3_G64_FP16` MLP `gate_up`, `Q4_G64_FP16` MLP `down` / output heads / sensitive attention & GDN splits, and `Q5_G64_FP16` / `Q8_G32_FP16` remaining projections (~11.6–12.4 GiB total GPU weights).
- **`--embedding-host`**: Keeps the ~795 MiB `Q5_G64_FP16` token embedding table in pinned host RAM (zero-copy UVA CUDA lookup), freeing ~795 MiB of 16 GiB VRAM for KV cache and speculative buffers.
- **`--kv-dtype nvfp4` (CLI aliases `q4`, `int4`) & `--linear-state-dtype bf16`**: Packs up to **~127K total KV tokens** into the remaining ~2.41 GiB context pool on a desktop Windows 16 GiB card alongside `256 MiB` planning headroom (or ~28K KV tokens with `--spec mtp --draft-tokens 3`).
- **Windows WDDM Memory Fallback**: Safely plans remaining dedicated VRAM even when Windows WDDM clamps `cudaMemGetInfo()` after large multi-GiB transfers, so 16 GiB cards utilize their full physical budget cleanly.
- **Budget-Aware `ninfer-serve` Host Context**: Leaves a 4 GiB OS/worker reserve and bounds automatic L2 pinned host cache on 32 GiB systems (tightening further when `--disk-kv-path` is active) instead of blindly demanding `8 GiB + 8 * StateImages`.

---

## Supported Models & Hardware Fit

| Model | Architecture | 16 GiB Blackwell + 32 GiB RAM Fit | Notes / Speculative Backends |
|---|---|---|---|
| **Qwen3.6-27B / Qwen3.8-27B (`5080` recipes)** | Qwen3.5 Dense | **Recommended (~11.6 GiB VRAM w/ `--embedding-host`)** | Up to ~127K NVFP4 KV pool (`mtp` or `dflash2` on Qwen3.8-27B) |
| **Qwen3.6-35B-A3B** | Qwen3.5 MoE | **Runs via `HostExperts` (~3–4 GiB dense + LRU expert cache in VRAM, ~18 GiB experts in RAM)** | Pair with `--disk-kv-path` so 32 GiB RAM isn't consumed by host KV cache (`mtp` / `dflash`) |
| **Inkling-2-Mini** | Inkling2 | **Fits 16 GiB VRAM (`nvfp4_mul` / `mxfp8`)** | `dspark` (`K=7`) |
| **Qwen3.6-27B / Qwen3.8-27B (`groupwise-int` / `nvfp4`)** | Qwen3.5 Dense | Tight/RTX 5090 target (use `_5080` recipes on 16 GiB) | `mtp`; `dflash2` (Qwen3.8-27B) |
| **Qwen3.8-Flash-Next** | Qwen4Exp (512 experts, Disk PLE) | Streams NF4 PLE from NVMe via DirectStorage 1.4.0; **requires >64 GiB RAM** (512 NVFP4 experts ~68 GiB) or 1–2 DGX Sparks | Supported in codebase (`mtp`), omitted only on 32 GiB RAM PCs due to 512-expert host footprint |
| **GLM-5.3-Flash** | GLM5Next | Two DGX Sparks (`TP2 + attention DP2`, optional `EP2`) | `mtp` or `dflash2` |

All models support text generation (`ninfer`), OpenAI/Anthropic HTTP serving (`ninfer-serve`), offline perplexity (`ninfer-perplexity`), Vision (`--vision`), tool calling, and GBNF/JSON-Schema/regex constrained decoding.

---

## Build Instructions

### Windows x64 (RTX 5080 / RTX 5070 Ti / RTX 5060 Ti 16GB + DirectStorage 1.4.0)

**Prerequisites**:
- Visual Studio 2022 Build Tools (`MSVC` C++20) + Windows 11 SDK
- CUDA Toolkit 13.5 (`sm_120a`), CMake 3.28+, Ninja
- [vcpkg](https://github.com/microsoft/vcpkg) (`x64-windows` manifest in `vcpkg.json`: `curl`, `libjpeg-turbo`, `ffmpeg[zlib]`, `zlib`, `pkgconf`)
- Microsoft DirectStorage 1.4.0 SDK (vendored under `third_party/directstorage-1.4.0/`)

```powershell
git clone https://github.com/Judge-M/ninfer-windows-ds14.git
cd ninfer-windows-ds14

# Configure and build from an x64 Native Tools Command Prompt (or via helper scripts):
scripts\win-configure.cmd
scripts\win-build.cmd --target ninfer ninfer-serve ninfer-perplexity ninfer_ds14_test

# Or using CMake presets directly (use rtx5080-win-release to skip test binaries):
# cmake --preset rtx5080-win-dev
# cmake --build build/rtx5080-win-dev --target ninfer ninfer-serve ninfer-perplexity ninfer_ds14_test

# Verify DirectStorage 1.4.0 GPU Zstd weight streaming + L3 Disk KV on your GPU:
.\build\rtx5080-win-dev\bin\ninfer_ds14_test.exe
```

All built executables and runtime DLLs (`dstorage.dll`, `dstoragecore.dll`, vcpkg DLLs) are staged in `build\rtx5080-win-dev\bin\`.

### Linux (RTX 5090 & DGX Spark)

```bash
cmake --preset rtx5090-release   # or dgx-spark-release
cmake --build build/rtx5090-release -j
```

For two-node DGX Spark distributed execution, pass `-DNINFER_ENABLE_DISTRIBUTED=ON` (`NCCL` + `libibverbs-dev`). See [docs/startup-configuration.md](docs/startup-configuration.md#distributed-deployment).

---

## Models, Conversion & Upgrading v2 Artifacts

<a id="get-weights"></a>
### Pre-Converted v3 Artifacts (Upstream Hugging Face)

Pass only the main `.ninfer` entry file to NInfer (keep any `.part-*` files in the same folder):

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

> On a **16 GiB GPU**, use the **`qwen3_6_27b_5080`** / **`qwen3_8_27b_5080`** recipes below for 27B dense models, or download **`qwen3_6_35b_a3b.ninfer`** (`hf download neroued/Qwen3.6-35B-A3B-NInfer --include "qwen3_6_35b_a3b.ninfer*" --local-dir C:\AI\models`) to run the 35B MoE via CPU offload + DirectStorage.

### Uncensored / Low-Refusal Variants (Community Abliterated & Heretic)

In addition to the standard upstream checkpoints above, NInfer's converter works directly with architecture-matching community abliterated / "heretic" Hugging Face Safetensors releases (GGUF/MLX builds are **not** converter inputs—use the Safetensors / NVFP4 repositories below):

| Base Model | Community Uncensored Source (Hugging Face) | NInfer Recipe | 16 GiB Blackwell + 32 GiB RAM / Notes |
|---|---|---|---|
| **Qwen3.8-27B** | [huihui-ai/Huihui-Qwen3.8-27B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) | `qwen3_8_27b_5080` | **Fits 16 GiB VRAM** (`~11.6 GiB` w/ `--embedding-host`; MTP & Vision intact) |
| **Qwen3.6-27B** | [llmfan46/Qwen3.6-27B-uncensored-heretic-v2](https://huggingface.co/llmfan46/Qwen3.6-27B-uncensored-heretic-v2) | `qwen3_6_27b_5080` | **Fits 16 GiB VRAM** (`~11.6 GiB` w/ `--embedding-host`; MPOA abliteration) |
| **Qwen3.6-35B-A3B** | [huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated) (or [llmfan46/Qwen3.6-35B-A3B-uncensored-heretic](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic)) | `qwen3_6_35b_a3b` | **Runs on 16 GiB VRAM + 32 GiB RAM** via `HostExperts` + DirectStorage L3 KV |
| **Inkling-2-Mini** | [huihui-ai/Huihui-Inkling-2-Mini-abliterated](https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated) (or [OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored)) | `inkling2` | Native expert formats (`nvfp4_mul`/`mxfp8`) fit 16 GiB VRAM; BF16-repacked variants require larger RAM/VRAM |
| **Qwen3.8-Flash-Next** | [windowsxp811203/Qwen3.8-Flash-Next-Abliterated](https://huggingface.co/windowsxp811203/Qwen3.8-Flash-Next-Abliterated) + NVIDIA ModelOpt NVFP4 experts | `qwen3_8_flash_next` | Requires BF16 base + `--source nvidia=PATH` (ModelOpt NVFP4 experts) and **>64 GiB RAM** / DGX Spark |
| **GLM-5.3-Flash** | Abliteration subspace edits applied to ModelOpt NVFP4 / FP4-Local checkpoints (e.g., [mrfakename/GLM-5.3-Flash-abliterated-GGUF](https://huggingface.co/mrfakename/GLM-5.3-Flash-abliterated-GGUF) `abliteration-edit.npz`) | `glm5next` / `glm5next_fp4_local` | Two DGX Sparks target; NInfer requires ModelOpt NVFP4 or native FP4-Local Safetensors |

Example downloading & converting an uncensored model (`Huihui-Qwen3.6-35B-A3B-abliterated` or `Huihui-Qwen3.8-27B-abliterated`):

```powershell
# Dense 27B uncensored for 16 GiB Blackwell GPUs:
hf download huihui-ai/Huihui-Qwen3.8-27B-abliterated --local-dir C:\AI\models\huihui-qwen3.8-27b
python -m tools.convert `
  --model C:\AI\models\huihui-qwen3.8-27b `
  --recipe qwen3_8_27b_5080 `
  --components text,vision,mtp `
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja `
  --proposal --name qwen3.8-27b `
  --out C:\AI\models\qwen3_8_27b_uncensored_v3.ninfer

# 35B MoE uncensored for 16 GiB Blackwell + 32 GiB RAM (HostExperts + DirectStorage):
hf download huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated --local-dir C:\AI\models\huihui-qwen3.6-35b-a3b
python -m tools.convert `
  --model C:\AI\models\huihui-qwen3.6-35b-a3b `
  --recipe qwen3_6_35b_a3b `
  --components text,mtp `
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja `
  --proposal --name qwen3.6-35b-a3b `
  --out C:\AI\models\qwen3_6_35b_a3b_uncensored_v3.ninfer
```

> Pass `--components text` if a community checkpoint omits Vision or MTP weights.

### Converting for 16 GiB Blackwell GPUs (`python -m tools.convert`)

Requires Python 3.11+ with PyTorch (`cuda` or `--device cpu`) and NumPy. All recipes live in [tools/convert/official_recipes.py](tools/convert/official_recipes.py):

- **16 GiB Blackwell dense 27B (~3.95 BPW)**: `qwen3_6_27b_5080`, `qwen3_8_27b_5080`
- **MoE & workstation recipes**: `qwen3_6_35b_a3b`, `qwen3_8_flash_next`, `qwen3_6_27b`, `qwen3_8_27b`, `qwen3_6_27b_nvfp4`, `qwen3_8_27b_nvfp4`, `glm5next`, `glm5next_fp4_local`, `inkling2`

```powershell
python -m tools.convert `
  --model C:\AI\Qwen3.8-27B `
  --recipe qwen3_8_27b_5080 `
  --components text,vision,mtp `
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja `
  --proposal `
  --name qwen3.8-27b `
  --out C:\AI\models\qwen3_8_27b_5080.ninfer
```

### Lossless v2 -> v3 Artifact Upgrade

If you already have NInfer v2 `.ninfer` files (including 16 GiB `groupwise-int-5080` builds with `Q3G64_F16S` weights, `qwen3.6-27b`, `qwen3.8-27b`, or `qwen3.6-35b-a3b`), upgrade them locally with zero re-quantization:

```powershell
python tools\upgrade_ninfer_v2_to_v3.py C:\AI\ninfer-output\qwen3_8_27b_uncensored.ninfer C:\AI\models\qwen3_8_27b_5080_v3.ninfer
```

---

## Ready-to-Use 16 GiB GPU / 32 GiB RAM Configs & CLI Examples

Ready-to-edit TOML presets live under [examples/configs/](examples/configs/):
- [examples/configs/rtx5080-qwen3_8-27b-5080.toml](examples/configs/rtx5080-qwen3_8-27b-5080.toml) — Dense 27B tuned for 16 GiB Blackwell + 32 GiB RAM + DirectStorage
- [examples/configs/rtx5080-qwen3_6-35b-a3b-moe.toml](examples/configs/rtx5080-qwen3_6-35b-a3b-moe.toml) — `Qwen3.6-35B-A3B` MoE CPU offload + DirectStorage 1.4.0 L3 Disk KV

### 1. MoE CPU Offload + DirectStorage 1.4.0 (`Qwen3.6-35B-A3B` on 16 GiB VRAM + 32 GiB RAM)

```powershell
.\build\rtx5080-win-dev\bin\ninfer.exe C:\AI\models\qwen3_6_35b_a3b.ninfer `
  --prompt "Explain how DirectStorage overlaps NVMe reads with GPU execution." `
  --max-context 32768 --max-tokens 1024 --kv-dtype fp8 `
  --memory-headroom 256MiB --spec mtp --draft-tokens 3 `
  --weight-zstd-cache C:\AI\ninfer-wcache `
  --disk-kv-path C:\AI\ninfer-disk-kv --disk-kv-capacity 32GiB --prefix-reuse
```

> Use `--no-vision` (default on CLI) on 32 GiB PCs when you don't need image/video inputs to avoid reserving 1 GiB VRAM + 2 GiB host RAM for media staging. Use `NINFER_VRAM_BUDGET_MIB` if you want to cap GPU VRAM explicitly.

### 2. Dense 27B (`qwen3_6_27b_5080` / `qwen3_8_27b_5080`, up to ~127K NVFP4 KV Pool + DirectStorage)

```powershell
.\build\rtx5080-win-dev\bin\ninfer.exe C:\AI\models\qwen3_8_27b_5080_v3.ninfer `
  --prompt "Explain speculative decoding cleanly." `
  --embedding-host --kv-dtype nvfp4 --linear-state-dtype bf16 `
  --max-context 65536 --memory-headroom 256MiB --max-tokens 1024 `
  --weight-zstd-cache C:\AI\ninfer-wcache `
  --disk-kv-path C:\AI\ninfer-disk-kv --disk-kv-capacity 64GiB --prefix-reuse
```

> Adding `--embedding-host` + `--kv-dtype nvfp4` + `--linear-state-dtype bf16` leaves ~2.41 GiB VRAM (`~127K` KV tokens with `--spec none`, or add `--spec mtp --draft-tokens 3` for faster decode with ~28K KV tokens). Combine with `--disk-kv-path` + `--prefix-reuse` to persist long multi-turn sessions on NVMe via DirectStorage 1.4.0 instead of spending 32 GiB host RAM.

### 3. Vision, Thinking, Constrained Output & Perplexity

- **Multimodal (`--vision --messages FILE`)**: Image/video paths inside JSON are relative to `--messages`.
- **Thinking**: `--thinking` / `--no-thinking`, `--reasoning-effort none|minimal|low|medium|high|xhigh|max`, `--thinking-budget N|none`, `--preserve-thinking`.
- **Constrained output**: `--grammar-file FILE` (GBNF), `--json-schema-file FILE`, `--json-object`, `--regex PATTERN`, `--choice TEXT`.
- **Perplexity (`ninfer-perplexity`)**:
  ```powershell
  .\build\rtx5080-win-dev\bin\ninfer-perplexity.exe C:\AI\models\qwen3_8_27b_5080_v3.ninfer `
    --corpus corpus.txt --max-context 4096 --kv-dtype nvfp4
  ```

Run `ninfer.exe --help` for all flags, or inspect [ninfer.example.toml](ninfer.example.toml).

---

## HTTP Server & API Reference (`ninfer-serve`)

Launch with a config file (`ninfer-serve.exe --config ninfer.local.toml`) or CLI flags:

```powershell
.\build\rtx5080-win-dev\bin\ninfer-serve.exe --config examples\configs\rtx5080-qwen3_6-35b-a3b-moe.toml
```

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

See [docs/serving.md](docs/serving.md) for full request schemas, authentication (`--api-key`), and streaming tool-call examples.

---

## Benchmarks & Upstream Reference

Upstream RTX 5090 and DGX Spark throughput, latency, and accuracy benchmarks are omitted here because they were not measured on this Windows 16 GiB Blackwell / 32 GiB RAM fork. Refer to upstream **[Neroued/ninfer](https://github.com/Neroued/ninfer)** (and [docs/performance.md](docs/performance.md)) for upstream workstation/Spark numbers.

---

## Disclaimer: Uncensored & Low-Refusal Models (Pros & Cons)

> **Disclaimer**: NInfer is an inference engine only and is not affiliated with third-party abliterated, "heretic," or uncensored model releases. Downloading and running low-refusal or uncensored checkpoints is at your sole discretion and risk. You are responsible for complying with applicable laws, upstream model licenses and Acceptable Use Policies, and for adding appropriate input/output guardrails, authentication (`--api-key`), and execution sandboxing if exposed to untrusted prompts, external documents, or tool-calling agents.

**Pros:**
- **Fewer False Refusals on Benign Dual-Use Work**: Reduces over-active moralizing or false-positive blocks on authorized security research, defensive malware/exploit analysis, historical or medical topics, red-teaming evaluations, and creative writing.
- **Full Local Control & Privacy**: Keeps sensitive proprietary code, medical/legal notes, or unfiltered research completely local on your Windows PC with zero cloud moderation logging or external telemetry.
- **Stronger Instruction & Role Compliance**: Follows explicit formatting, system prompts, and custom policy personas without boilerplate preambles.

**Cons & Trade-Offs:**
- **No Built-In Safety Net**: Because refusal directions have been orthogonalized/removed, the model will attempt to answer harmful, illegal, or unsafe requests verbatim unless external filtering is applied.
- **Subtle Capability & Reasoning Drift**: Aggressive abliteration—especially when paired with lower-bit `Q3`/`Q4` quantization—can slightly degrade math, complex coding, calibration (higher confidence on hallucinations), or long-context coherence compared to the unablated base model.
- **Higher Agentic & Prompt-Injection Risk**: When wired to local tools (shell, filesystem, browser, HTTP MCPs), low-refusal models are significantly more susceptible to following untrusted instructions embedded in web pages, files, or tool outputs.
- **Inconsistent Community Packaging**: Community fine-tunes sometimes alter `chat_template.jinja`, break special reasoning tags, or omit MTP/Vision heads—verify outputs carefully before relying on them in production workflows.

---

## Documentation & License

- [CLI Reference](docs/cli.md) · [HTTP Serving](docs/serving.md) · [Dashboard](dashboard/README.md) · [Startup & Config](docs/startup-configuration.md) · [Weight Conversion](docs/weight-conversion.md) · [Perplexity](docs/perplexity.md) · [Example TOML Configs](examples/configs/README.md)
- Licensed under the [Apache License 2.0](LICENSE). Upstream model weights and third-party dependencies (including DirectStorage 1.4.0 under `third_party/directstorage-1.4.0/`) retain their respective licenses.
