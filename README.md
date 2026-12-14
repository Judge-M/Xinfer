# Xinfer — Windows Blackwell LLM & VLM Engine + Model Switcher

> Local C++/CUDA LLM & VLM engine, OpenAI/Anthropic model-switching proxy, and Windows Desktop GUI built specifically for **Windows Gaming PCs (~32 GiB system RAM)** equipped with **16 GiB NVIDIA Blackwell GPUs (RTX 5080, RTX 5070 Ti, RTX 5060 Ti 16GB — plus consumer cards such as RTX 5070 12GB via offload)** and **Microsoft DirectStorage 1.4.0** (`DSTORAGE_SDK_VERSION == 400`).

**Xinfer** is forked from upstream **[Neroued/ninfer](https://github.com/Neroued/ninfer)** (Apache 2.0), with automatic multi-model hot-swapping inspired by **[mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap)** and Windows desktop/installer UX inspired by **[Niko1221/Strata](https://github.com/Niko1221/Strata)**. It brings workstation-class MoE and 27B models to everyday Windows gaming rigs without needing a terminal workflow, multi-GPU workstation hardware, or massive host RAM.

---

## Easy Start (Windows — No Terminal Required)

Want to try local 27B–35B models on your Windows gaming PC without compiling C++/CUDA or memorizing CLI flags?

1. **Download & Install**: Grab **`Xinfer-win-x64-setup.exe`** (or `Xinfer-win-x64-portable.zip`) from [**GitHub Releases (Latest)**](https://github.com/Judge-M/Xinfer/releases/latest) and run the installer.
2. **Open Xinfer Desktop**: Launch **Xinfer** from the Start Menu or Desktop shortcut (`xinfer-desktop.exe`). The top status strip automatically detects your GPU VRAM, 32 GiB RAM budget, DirectStorage 1.4.0, and `xinfer-swap`.
3. **1-Click Model Install (`Models & Swap`)**:
   - **Zero-Python option**: Click **1-Click Install** on any **`Ready .xinfer`** card (`Qwen3.8-27B`, `Qwen3.6-27B`, `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Inkling-2-Mini`, `Qwen3.8-Flash-Next`, `GLM-5.3-Flash`, `Qwen3.5-9B`, `Qwen3.5-4B`, `Qwen3.5-2B`, and their uncensored variants)—Xinfer downloads `< 4 GB` `.xinfer` shards from [`huggingface.co/Xinfer`](https://huggingface.co/Xinfer) via built-in `libcurl` and registers them automatically.
   - **Custom / Safetensors option**: Click **Setup Converter Runtime** (or click **1-Click Install** on source models) to auto-install Python 3.12 + PyTorch CUDA + `safetensors` into `%LOCALAPPDATA%\Xinfer\venv`, convert to `.xinfer` / `.ninfer`, and register automatically.
   - **Already have `.ninfer` files?** Enter your folder (default `C:\AI\models`) and click **Scan Folder** -> **Register**.
4. **Start Chatting**: Switch to **Chat Playground** inside Xinfer, or copy the **`http://127.0.0.1:8080/v1`** endpoint from **API & Agents** into Open WebUI, Cursor, Continue, or Claude Code (`xinfer-swap` loads and swaps models on demand).

### Live Desktop UI & Test Verification (RTX 5080 + DirectStorage 1.4.0 + PyTorch `2.11.0+cu128`)

![Xinfer Desktop — Models & Swap, DirectStorage 1.4.0, and 1-Click Model Catalog](docs/screenshots/xinfer-desktop-models.png)

![Xinfer Verification Suite — DirectStorage 1.4.0, xinfer-swap, and PyTorch CUDA](docs/screenshots/xinfer-testing-results.png)

---

## Automatic Model Switching (`xinfer-swap`)

`xinfer-swap.exe` is an OpenAI- and Anthropic-compatible reverse proxy inspired by **[mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap)**. Point Open WebUI, Cursor, Continue, Claude Code, or any local client at **`http://127.0.0.1:8080/v1`**, and Xinfer automatically loads whichever model is requested, safely unloads the previous backend so only one model holds your 16 GiB VRAM / 32 GiB RAM at a time, and streams the response through:

```powershell
# Launch with the example gaming-PC multi-model config:
.\build\rtx5080-win-dev\bin\xinfer-swap.exe --config examples\configs\xinfer-swap.example.toml

# Or point directly at a folder of .ninfer models (auto-registers every model found):
.\build\rtx5080-win-dev\bin\xinfer-swap.exe --models-dir C:\AI\models --ttl 900
```

- **Request-Driven Switching**: Inspects `"model": "<id-or-alias>"` on `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages`, and token-count endpoints; supports custom `${PORT}` launch commands, aliases, JSON & TOML configs ([`examples/configs/xinfer-swap.example.toml`](examples/configs/xinfer-swap.example.toml)), and idle TTL auto-unload to free VRAM/RAM when idle.
- **Control & UI Endpoints**: `GET /v1/models`, `GET /swap/status`, `POST /swap/load`, `POST /swap/unload`, `POST /swap/models`, `DELETE /swap/models/{id}`, `GET /api/hardware`, `POST /api/scan-models`, and `GET`/`POST /api/tasks`.

---

## Why DirectStorage 1.4.0 Matters on a 32 GiB RAM + 16 GiB Blackwell PC

Running larger Mixture-of-Experts (MoE) and 27B dense models on a mainstream gaming PC hits two simultaneous walls: **~16 GiB of GPU VRAM** (shared with Windows WDDM/games/browser) and **~32 GiB of system RAM** (shared with Windows and CPU-offloaded MoE experts). Adding **Microsoft DirectStorage 1.4.0** unlocks three capabilities designed specifically for this setup:

1. **Run Large MoEs on 32 GiB System RAM Without Exhausting RAM on KV Cache (`--disk-kv-path`)**:
   - MoE models keep attention/shared layers + a **GPU LRU expert cache** in VRAM while offloading routed experts into host memory (`HostExperts`).
   - Because Windows and offloaded experts already use much of a **32 GiB RAM** pool, storing large multi-turn KV/state caches solely in RAM would OOM or swap-thrash. **DirectStorage 1.4.0 L3 NVMe Disk KV Cache** Zstd-compresses KV pages and GDN/SSM checkpoints (`.dckpt`) onto your NVMe SSD and restores them **directly into GPU VRAM with GPU Zstd shader decompression** (`IDStorageQueue4`)—giving 32–64+ GiB of persistent multi-turn prefix reuse while keeping 32 GiB RAM safe.
   - `xinfer-serve` / `xinfer-swap` also automatically cap L2 pinned host context allocations on 32 GiB systems.
2. **Fast Compressed Weight Streaming Directly into VRAM (`--weight-zstd-cache`)**:
   - First load packs 16 MiB weight chunks (`.ds14zst`) using DirectStorage Zstd compression; subsequent loads stream chunks straight from NVMe into CUDA VRAM via `DirectStorage14Engine` (D3D12–CUDA shared memory + external semaphore sync + GPU decompression), then free the 128 MiB D3D12 staging buffer before KV allocation so maximum VRAM remains available for context.
3. **High-Throughput Async NVMe I/O (`DirectReadQueue`)**:
   - Replaces Linux `io_uring` with DirectStorage 1.4.0 (`IDStorageFactory1::CreateQueue1` -> `IDStorageQueue4`), enabling fast asynchronous NVMe reads for disk-backed components such as **NF4 Per-Layer Embeddings (PLE)** on `Qwen3.8-Flash-Next` (`ple::Placement::Disk`) and large uncached loads without bogging down Windows system responsiveness.

---

## Consumer Blackwell + 32 GiB RAM Tuning

- **Mixed-Precision 27B Recipes (`qwen3_6_27b_5080`, `qwen3_8_27b_5080`)**: ~3.95 BPW recipes (`Q3_G64_FP16` MLP `gate_up`, `Q4_G64_FP16` MLP `down` / heads / attention & GDN splits, `Q5_G64_FP16` / `Q8_G32_FP16` remaining weights) totaling **~11.6–12.4 GiB** so a full 27B dense model + generous context fits comfortably on 16 GiB cards (RTX 5080, RTX 5070 Ti, RTX 5060 Ti 16GB).
- **`--embedding-host`**: Places the ~795 MiB `Q5_G64_FP16` token embedding table in pinned host RAM (zero-copy UVA lookup), freeing ~795 MiB of VRAM for KV cache and speculative buffers.
- **`--kv-dtype nvfp4` (aliases `q4`, `int4`) & `--linear-state-dtype bf16`**: Packs up to **~127K total KV tokens** into the remaining ~2.41 GiB context pool on a desktop Windows 16 GiB GPU alongside `256 MiB` planning headroom (or ~28K KV tokens with `--spec mtp --draft-tokens 3`).
- **`--vram-elastic` & `/vram`**: Backs the mutable MoE GPU expert cache with CUDA VMM segments so VRAM allocation can shrink/grow dynamically when desktop/GPU apps compete for memory.
- **`--spec auto --draft-tokens auto` & `--ngram-draft-tokens auto`**: Automatically selects the native speculative backend (`mtp`, `dspark`, `dflash`, `dflash2`) and draft window, plus N-gram copy drafting (`tools` / `chat`).
- **`--expert-stripe DIR1,DIR2` & `tools/stripe_parts.py`**: Stripes multi-part `.xinfer` continuation shards across multiple NVMe drives to scale aggregate offload read bandwidth.
- **MCP & Interactive Artifacts**: Built-in stdio MCP server (`tools/xinfer_mcp.py`), `GET /v1/mcp`, `POST /api/connect-check` in **API & Agents**, and a collapsible sandboxed HTML/SVG artifact preview drawer in **Chat Playground**.
- **Windows MFlashKV (`PureLRU` & Double-Buffered DirectStorage 1.4.0)**: MIT-licensed cooperative GPU `PureLRU` cache directory ([`src/core/pure_lru.h`](src/core/pure_lru.h)) for CUDA Graph-safe eviction/lookup, plus two-phase overlapped `submit` / `finish` waves (`DirectStorageDeviceWave`, `2 x 32 MiB` VRAM staging windows) across `DirectStorage14Engine` and `DiskKVBridge`.
- **Windows WDDM Memory & Host Commit Planning**: Safely calculates remaining dedicated VRAM even when Windows WDDM clamps `cudaMemGetInfo()`, and accounts for Windows virtual commit (`ullAvailPageFile`) for large pageable `HostExperts` models on 32 GiB RAM PCs.
- **Budget-Aware Host Context**: Reserves 4 GiB for Windows/workers and scales automatic L2 host KV cache safely on 32 GiB RAM PCs (shrinking further when `--disk-kv-path` is active).

---

## Supported Models (Targeted for Consumer Blackwell + 32 GiB RAM)

All model architectures below run in Xinfer with text generation (`xinfer`), OpenAI/Anthropic HTTP serving (`xinfer-serve` / `xinfer-swap`), offline perplexity (`xinfer-perplexity`), optional Vision (`--vision`), tool calling, and GBNF/JSON-Schema/regex constrained decoding:

| Model | Architecture | Consumer Blackwell + 32 GiB RAM Execution | Speculative Backends / Notes |
|---|---|---|---|
| **Qwen3.8-27B (`qwen3_8_27b_5080`)** | Qwen3.5 Dense | **Full GPU (~11.6 GiB VRAM w/ `--embedding-host`)** | Up to ~127K NVFP4 KV pool (`mtp` or `dflash2`) |
| **Qwen3.6-27B (`qwen3_6_27b_5080`)** | Qwen3.5 Dense | **Full GPU (~11.6 GiB VRAM w/ `--embedding-host`)** | Up to ~127K NVFP4 KV pool (`mtp`) |
| **Qwen3.6-35B-A3B** | Qwen3.5 MoE | **16 GiB/12 GiB GPU + 32 GiB RAM (`HostExperts` + GPU LRU expert cache + `--disk-kv-path`)** | Keeps active layers in VRAM and KV cache on NVMe via DirectStorage (`mtp` / `dflash`) |
| **Qwen4-35B-A3B (`qwen4_35b_a3b`)** | Qwen4Moe (`Qwen4Exp`, 256 experts + Disk PLE) | **16 GiB/12 GiB GPU + 32 GiB RAM (`Q4`/`Q5` `HostExperts` + DirectStorage NF4 PLE on NVMe + `--disk-kv-path`)** | Native 1M context architecture; MTP & Vision supported cleanly |
| **Inkling-2-Mini** | Inkling2 MoE | **8 GiB / 12 GiB / 16 GiB GPU + 32 GiB RAM (`HostExperts` + `--embedding-host`; `2.82 GiB` dense GPU weights)** | Sparse 26.4B / 3.4B active w/ `dspark` (`K=7`) & CUDA Graphs |
| **Qwen3.8-Flash-Next** | Qwen4Exp (512 experts, Disk PLE) | **Runs via DirectStorage 1.4.0 NVMe Disk PLE + Host/NVMe offload on 32 GiB RAM + 16 GiB/12 GiB Blackwell (RTX 5080/5070 Ti/5060 Ti 16GB/5070)** | `mtp`; pair with `--weight-zstd-cache` & `--disk-kv-path` on fast NVMe SSD |
| **GLM-5.3-Flash** | GLM5Next MoE | **16 GiB GPU + 32 GiB RAM (`HostExperts` + `--embedding-host` + `--spec none`, NVMe-mapped `NVFP4` experts; `glm5next` / `glm5next_5080`)** | `--spec auto` skips 6.84 GiB MTP on 16 GiB GPUs; use `mtp`/`dflash2` on 24 GB+ |

> Upstream `groupwise-int` and `nvfp4` higher-BPW presets (`qwen3_8_27b`, `qwen3_8_27b_nvfp4`, etc.) remain supported too for cards with extra VRAM; on 16 GiB cards, use `qwen3_8_27b_5080` and `qwen3_6_27b_5080`.

<a id="get-weights"></a>
### Ready `.xinfer` v1 Artifacts (Hugging Face [`Xinfer/*`](https://huggingface.co/Xinfer))

Zero-Python 1-Click Install packages in `< 4 GB` DirectStorage-packed `.xinfer` v1 shards (keep all `.part-*` files alongside the entry `.xinfer` file):

| Model | Tier | Recipe & Components | Size | Hugging Face Repo |
|---|---|---|---|---|
| **Qwen3.8-27B** | 16 GB | `qwen3_8_27b_5080` (`text,vision,mtp`) | `13.26 GiB` (4 shards) | [Xinfer/Qwen3.8-27B-5080-Xinfer](https://huggingface.co/Xinfer/Qwen3.8-27B-5080-Xinfer) |
| **Huihui-Qwen3.8-27B-abliterated** | 16 GB | `qwen3_8_27b_5080` (`text,vision,mtp`) | `13.26 GiB` (4 shards) | [Xinfer/Huihui-Qwen3.8-27B-abliterated-5080-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.8-27B-abliterated-5080-Xinfer) |
| **Qwen3.6-27B** | 16 GB | `qwen3_6_27b_5080` (`text,vision,mtp`) | `13.26 GiB` (4 shards) | [Xinfer/Qwen3.6-27B-5080-Xinfer](https://huggingface.co/Xinfer/Qwen3.6-27B-5080-Xinfer) |
| **Qwen3.6-27B-uncensored-heretic-v2** | 16 GB | `qwen3_6_27b_5080` (`text,vision`) | `12.67 GiB` (4 shards) | [Xinfer/Qwen3.6-27B-uncensored-heretic-v2-5080-Xinfer](https://huggingface.co/Xinfer/Qwen3.6-27B-uncensored-heretic-v2-5080-Xinfer) |
| **Qwen3.6-35B-A3B** | 12–16 GB + 32 GB RAM | `qwen3_6_35b_a3b` (`text,mtp`) | `20.46 GiB` (6 shards) | [Xinfer/Qwen3.6-35B-A3B-Xinfer](https://huggingface.co/Xinfer/Qwen3.6-35B-A3B-Xinfer) |
| **Huihui-Qwen3.6-35B-A3B-abliterated** | 12–16 GB + 32 GB RAM | `qwen3_6_35b_a3b` (`text,mtp`) | `20.46 GiB` (6 shards) | [Xinfer/Huihui-Qwen3.6-35B-A3B-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.6-35B-A3B-abliterated-Xinfer) |
| **Qwen4-35B-A3B** | 12–16 GB + 32 GB RAM | `qwen4_35b_a3b` (`text,mtp`) | `32.28 GiB` (9 shards) | [Xinfer/Qwen4-35B-A3B-Xinfer](https://huggingface.co/Xinfer/Qwen4-35B-A3B-Xinfer) |
| **Qwen4-35B-A3B-Uncensored** | 12–16 GB + 32 GB RAM | `qwen4_35b_a3b` (`text,mtp`) | `32.28 GiB` (9 shards) | [Xinfer/Qwen4-35B-A3B-Uncensored-Xinfer](https://huggingface.co/Xinfer/Qwen4-35B-A3B-Uncensored-Xinfer) |
| **Inkling-2-Mini** | 8–16 GB + 32 GB RAM | `inkling2` (`text,dspark`) | `18.81 GiB` (6 shards) | [Xinfer/Inkling-2-Mini-Xinfer](https://huggingface.co/Xinfer/Inkling-2-Mini-Xinfer) |
| **Huihui-Inkling-2-Mini-abliterated** | 8–16 GB + 32 GB RAM | `inkling2` (`text,dspark`) | `18.45 GiB` (5 shards) | [Xinfer/Huihui-Inkling-2-Mini-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Inkling-2-Mini-abliterated-Xinfer) |
| **Qwen3.8-Flash-Next** | 16 GB + 32 GB RAM + NVMe | `qwen3_8_flash_next` (`text,vision,mtp`) | `101.00 GiB` (28 shards) | [Xinfer/Qwen3.8-Flash-Next-Xinfer](https://huggingface.co/Xinfer/Qwen3.8-Flash-Next-Xinfer) |
| **Huihui-Qwen3.8-Flash-Next-abliterated** | 16 GB + 32 GB RAM + NVMe | `qwen3_8_flash_next` (`text,vision,mtp`) | `101.00 GiB` (28 shards) | [Xinfer/Huihui-Qwen3.8-Flash-Next-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.8-Flash-Next-abliterated-Xinfer) |
| **GLM-5.3-Flash** | 16 GB+ + 32 GB RAM + NVMe | `glm5next` (`text,vision,mtp`; `--spec none` on 16 GB) | `178.14 GiB` (89 shards) | [Xinfer/GLM-5.3-Flash-Xinfer](https://huggingface.co/Xinfer/GLM-5.3-Flash-Xinfer) |
| **GLM-5.3-Flash-abliterated** | 16 GB+ + 32 GB RAM + NVMe | `glm5next` (`text,vision,mtp`; `--spec none` on 16 GB) | `178.22 GiB` (89 shards) | [Xinfer/GLM-5.3-Flash-abliterated-Xinfer](https://huggingface.co/Xinfer/GLM-5.3-Flash-abliterated-Xinfer) |
| **Qwen3.5-9B** | 12 GB | `qwen3_5_9b_12gb` (`text,vision,mtp`) | `6.27 GiB` (2 shards) | [Xinfer/Qwen3.5-9B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-9B-Xinfer) |
| **Huihui-Qwen3.5-9B-abliterated** | 12 GB | `qwen3_5_9b_12gb` (`text,vision,mtp`) | `6.27 GiB` (2 shards) | [Xinfer/Huihui-Qwen3.5-9B-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.5-9B-abliterated-Xinfer) |
| **Qwen3.5-4B** | 8 GB | `qwen3_5_4b_8gb` (`text,vision,mtp`) | `3.53 GiB` (1 file) | [Xinfer/Qwen3.5-4B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-4B-Xinfer) |
| **Huihui-Qwen3.5-4B-abliterated** | 8 GB | `qwen3_5_4b_8gb` (`text,vision`) | `3.30 GiB` (1 file) | [Xinfer/Huihui-Qwen3.5-4B-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.5-4B-abliterated-Xinfer) |
| **Qwen3.5-2B** | 8 GB | `qwen3_5_2b_8gb` (`text,vision,mtp`) | `2.30 GiB` (1 file) | [Xinfer/Qwen3.5-2B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-2B-Xinfer) |

Additional upstream `neroued/*` `.ninfer` v3 artifacts (`Qwen3.8-Flash-Next-NInfer`, `GLM-5.3-Flash-NInfer`, `Inkling-2-Mini-NInfer`) remain supported directly too:

| Model | Recipe / Precision | Entry File | Source Link |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | `qwen3_6_27b.ninfer` | [Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) |
| Qwen3.6-27B | `nvfp4` | `qwen3_6_27b_nvfp4.ninfer` | [Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| Qwen3.8-27B | `groupwise-int` | `qwen3_8_27b.ninfer` | [Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) |
| Qwen3.8-27B | `nvfp4` | `qwen3_8_27b_nvfp4.ninfer` | [Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) |
| Qwen3.6-35B-A3B | `groupwise-int` | `qwen3_6_35b_a3b.ninfer` | [Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) |
| Qwen3.8-Flash-Next | Mixed NVFP4/Q8/NF4 | `qwen3_8_flash_next.ninfer` (+ parts) | [Qwen3.8-Flash-Next-NInfer](https://huggingface.co/neroued/Qwen3.8-Flash-Next-NInfer) |
| GLM-5.3-Flash | Mixed NVFP4/Q8 | `glm5_3_flash.ninfer` (+ parts) | [GLM-5.3-Flash-NInfer](https://huggingface.co/neroued/GLM-5.3-Flash-NInfer) |
| Inkling-2-Mini | Native NVFP4_MUL/MXFP8 | `inkling2_mini.ninfer` | [Inkling-2-Mini-NInfer](https://huggingface.co/neroued/Inkling-2-Mini-NInfer) |

---

### Uncensored / Low-Refusal Variants (Community Abliterated & Heretic)

Xinfer's converter works directly with architecture-matching community abliterated / "heretic" Hugging Face Safetensors repositories (GGUF/MLX builds are **not** converter inputs—use Safetensors / NVFP4 repositories below):

| Base Model | Community Uncensored Source (Hugging Face) | Xinfer Recipe | Notes |
|---|---|---|---|
| **Qwen3.8-27B** | [huihui-ai/Huihui-Qwen3.8-27B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) | `qwen3_8_27b_5080` | **~11.6 GiB VRAM** w/ `--embedding-host`; MTP & Vision intact |
| **Qwen3.6-27B** | [llmfan46/Qwen3.6-27B-uncensored-heretic-v2](https://huggingface.co/llmfan46/Qwen3.6-27B-uncensored-heretic-v2) | `qwen3_6_27b_5080` | **~11.6 GiB VRAM** w/ `--embedding-host`; MPOA abliteration |
| **Qwen3.6-35B-A3B** | [huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated) (or [llmfan46/Qwen3.6-35B-A3B-uncensored-heretic](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic)) | `qwen3_6_35b_a3b` | `HostExperts` + GPU expert cache + DirectStorage L3 Disk KV on 32 GiB RAM |
| **Qwen4-35B-A3B** | [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) (or [kitaniai/Qwen4-35B-A3B-Uncensored](https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored)) | `qwen4_35b_a3b` | `Q4`/`Q5` `HostExperts` + DirectStorage NF4 Disk PLE + `qwen4_35b_a3b.jinja` |
| **Inkling-2-Mini** | [huihui-ai/Huihui-Inkling-2-Mini-abliterated](https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated) (or [OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored)) | `inkling2` | Native expert formats (`nvfp4_mul`/`mxfp8`) |
| **Qwen3.8-Flash-Next** | [huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) + [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | `qwen3_8_flash_next` | Open non-gated source (`--source nvidia=PATH` for NVFP4 experts); pre-packed as `Xinfer/Huihui-Qwen3.8-Flash-Next-abliterated-Xinfer` |
| **GLM-5.3-Flash** | [dealignai/GLM-5.3-Flash-UNCENSORED-FP8](https://huggingface.co/dealignai/GLM-5.3-Flash-UNCENSORED-FP8) or abliteration subspace edits (e.g. [mrfakename/GLM-5.3-Flash-abliterated-GGUF](https://huggingface.co/mrfakename/GLM-5.3-Flash-abliterated-GGUF) `abliteration-edit.npz`) on NVFP4 / FP4-Local | `glm5next` / `glm5next_fp4_local` | Requires ModelOpt NVFP4 or native FP4-Local Safetensors inputs |

Example downloading and converting uncensored checkpoints (or launch directly from Xinfer Desktop's **Download & Convert** tab):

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

# Qwen4-35B-A3B (official or uncensored) for 16 GiB Blackwell + 32 GiB RAM + DirectStorage Disk PLE:
hf download Qwen/Qwen4-35B-A3B --local-dir C:\AI\models\Qwen4-35B-A3B
python -m tools.convert `
  --model C:\AI\models\Qwen4-35B-A3B `
  --recipe qwen4_35b_a3b `
  --components text,mtp `
  --resource chat_template.jinja=tools/chat_templates/qwen4_35b_a3b.jinja `
  --proposal --name qwen4-35b-a3b `
  --out C:\AI\models\qwen4_35b_a3b.ninfer

# 35B MoE uncensored (Qwen3.6-35B-A3B) for 16 GiB Blackwell + 32 GiB RAM (HostExperts + DirectStorage):
hf download huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated --local-dir C:\AI\models\huihui-qwen3.6-35b-a3b
python -m tools.convert `
  --model C:\AI\models\huihui-qwen3.6-35b-a3b `
  --recipe qwen3_6_35b_a3b `
  --components text,mtp `
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja `
  --proposal --name qwen3.6-35b-a3b `
  --out C:\AI\models\qwen3_6_35b_a3b_uncensored_v3.ninfer
```

> Pass `--components text` if a community checkpoint omits Vision or MTP weights. All recipes live in [tools/convert/official_recipes.py](tools/convert/official_recipes.py).

### Curated Selection for 8 GB & 12 GB Blackwell GPUs

Consumer 8 GB (`RTX 5060`, `RTX 5060 Ti 8 GB`, `RTX 5060`/`5070` Laptop; `7168 MiB` / `7.00 GiB` tested budget) and 12 GB (`RTX 5070 12 GB`, `RTX 5070 Ti` Laptop; `11264 MiB` / `11.00 GiB` tested budget) cards run pre-quantized `.xinfer` v1 packages directly out of the box:

#### 8 GB Blackwell Tier

| Pick | Hugging Face Repo (Ready `.xinfer`) | Role | Components / Size | Verified 8 GB (`7168 MiB`) Performance |
|---|---|---|---|---|
| **Best All-Around (Multimodal + Fast)** | [Xinfer/Qwen3.5-4B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-4B-Xinfer) *(from `Qwen/Qwen3.5-4B`)* | Everyday chat, coding, vision | `text,vision,mtp` · `3.53 GiB` (1 file) | `3.15–3.35 GiB` VRAM, `~182K–276K` NVFP4 KV, `409–455 tok/s` (`73.9%` MTP) |
| **8 GB Uncensored** | [Xinfer/Huihui-Qwen3.5-4B-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.5-4B-abliterated-Xinfer) *(from `huihui-ai/Huihui-Qwen3.5-4B-abliterated`)* | Low-refusal chat / creative / security | `text,vision` · `3.30 GiB` (1 file) | `3.08–3.28 GiB` VRAM, `~232K–348K` NVFP4 KV, `221–222 tok/s` |
| **Ultra-Light / Max-Context** | [Xinfer/Qwen3.5-2B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-2B-Xinfer) *(from `Qwen/Qwen3.5-2B`)* | Instant load, huge context, laptop efficiency | `text,vision,mtp` · `2.30 GiB` (1 file) | `1.96–2.16 GiB` VRAM, `~737K–987K` NVFP4 KV, `623–652 tok/s` |
| **8 GB Stretch (Text-Only Reasoning)** | [Xinfer/Qwen3.5-9B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-9B-Xinfer) *(w/ `--embedding-host` + no `--vision`)* | Stronger reasoning on 8 GB text-only | `text,vision,mtp` · `6.27 GiB` (2 shards) | Tight text-only fit w/ host embeddings (`12 GB` recommended for Vision) |
| **8 GB MoE Offload (+32 GB RAM)** | [Xinfer/Inkling-2-Mini-Xinfer](https://huggingface.co/Xinfer/Inkling-2-Mini-Xinfer) *(w/ `--embedding-host` + CUDA Graph)* | 26.4B sparse MoE (3.4B active) on 8 GB VRAM + 32 GB RAM | `text,dspark` · `18.81 GiB` (6 shards) | `2.82 GiB` dense GPU weights, `~16K` FP8 KV, up to `98.4 tok/s` w/ `--spec auto` on RTX 5080 |

#### 12 GB Blackwell Tier

| Pick | Hugging Face Repo (Ready `.xinfer`) | Role | Components / Size | Verified 12 GB (`11264 MiB`) / Offload Profile |
|---|---|---|---|---|
| **Sweet-Spot Dense + Vision** | [Xinfer/Qwen3.5-9B-Xinfer](https://huggingface.co/Xinfer/Qwen3.5-9B-Xinfer) *(from `Qwen/Qwen3.5-9B`)* | Best native GPU speed + Vision + CUDA Graph + 65K+ context | `text,vision,mtp` · `6.27 GiB` (2 shards) | `5.72–5.99 GiB` VRAM, `~325K–434K` NVFP4 KV, `274–280 tok/s` (`74.7%` MTP) |
| **12 GB Uncensored Dense** | [Xinfer/Huihui-Qwen3.5-9B-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.5-9B-abliterated-Xinfer) *(from `huihui-ai/Huihui-Qwen3.5-9B-abliterated`)* | Low-refusal 9B multimodal/text | `text,vision,mtp` · `6.27 GiB` (2 shards) | `5.72–5.99 GiB` VRAM, `~325K–434K` NVFP4 KV, `275–279 tok/s` (`74.7%` MTP) |
| **12 GB Sparse MoE Offload (+32 GB RAM)** | [Xinfer/Inkling-2-Mini-Xinfer](https://huggingface.co/Xinfer/Inkling-2-Mini-Xinfer) *(w/ `--embedding-host` + CUDA Graph)* | 26.4B sparse MoE (3.4B active) + 32K FP8 KV | `text,dspark` · `18.81 GiB` (6 shards) | `2.82 GiB` dense GPU weights (`10.2 GiB` expert cache on RTX 5080), up to `98.4 tok/s` w/ `--spec auto` (`dspark`) |
| **High-IQ MoE Offload (+32 GB RAM)** | [Xinfer/Qwen4-35B-A3B-Xinfer](https://huggingface.co/Xinfer/Qwen4-35B-A3B-Xinfer) | Frontier 35B-A3B capability on 12–16 GB VRAM + 32 GB RAM + NVMe | `text,mtp` · `32.28 GiB` (9 shards) | `3.92 GiB` dense GPU weights + Disk PLE + GPU expert cache + L3 Disk KV |
| **Uncensored MoE Offload (+32 GB RAM)** | [Xinfer/Qwen4-35B-A3B-Uncensored-Xinfer](https://huggingface.co/Xinfer/Qwen4-35B-A3B-Uncensored-Xinfer) | Uncensored 35B-A3B on 12–16 GB VRAM + 32 GB RAM + NVMe | `text,mtp` · `32.28 GiB` (9 shards) | `3.92 GiB` dense GPU weights + Disk PLE + GPU expert cache |
| **Alternative 35B MoE (+32 GB RAM)** | [Xinfer/Qwen3.6-35B-A3B-Xinfer](https://huggingface.co/Xinfer/Qwen3.6-35B-A3B-Xinfer) & [Xinfer/Huihui-Qwen3.6-35B-A3B-abliterated-Xinfer](https://huggingface.co/Xinfer/Huihui-Qwen3.6-35B-A3B-abliterated-Xinfer) | Gated-DeltaNet MoE without Disk PLE | `text,mtp` · `20.46 GiB` (6 shards) | `3.15 GiB` dense GPU weights + `HostExperts` + GPU expert cache (~96–101 tok/s w/ MTP=3) |

> **Notes on 8 GB / 12 GB exclusions:** `Qwen3.8` and `Qwen4` do not currently publish official `2B`/`4B`/`9B` dense checkpoints (`Qwen3.8` starts at 27B, `Qwen4` starts at `35B-A3B`). Dense 27B builds (`~11.9–12.6 GiB` weights), `Qwen3.8-Flash-Next`, and `GLM-5.3-Flash` require 16 GB+ GPUs or multi-GPU/workstation setups.

### Lossless v2 -> v3 Artifact Upgrade

If you already have NInfer v2 `.ninfer` files (`groupwise-int-5080` builds with `Q3G64_F16S` weights, `qwen3.6-27b`, `qwen3.8-27b`, or `qwen3.6-35b-a3b`), upgrade them locally with zero re-quantization:

```powershell
python tools\upgrade_ninfer_v2_to_v3.py C:\AI\ninfer-output\qwen3_8_27b_uncensored.ninfer C:\AI\models\qwen3_8_27b_5080_v3.ninfer
```

---

## Build From Source

### Engine, CLI, `xinfer-serve` & `xinfer-swap` (Windows x64)

**Prerequisites**:
- Visual Studio 2022 Build Tools (`MSVC` C++20) + Windows 11 SDK
- CUDA Toolkit 12.9+ / 13.5 (`sm_120a`), CMake 3.28+, Ninja
- [vcpkg](https://github.com/microsoft/vcpkg) (`x64-windows` manifest in `vcpkg.json`: `curl`, `libjpeg-turbo`, `ffmpeg[zlib]`, `zlib`, `pkgconf`)
- Microsoft DirectStorage 1.4.0 SDK (vendored under `third_party/directstorage-1.4.0/`)

```powershell
git clone https://github.com/Judge-M/Xinfer.git
cd Xinfer

# Configure and build CLI + Server + Model Switcher + Tests:
scripts\win-configure.cmd
scripts\win-build.cmd --target xinfer xinfer-serve xinfer-swap xinfer-perplexity xinfer_swap_test ninfer_ds14_test

# Run automated swap & DirectStorage 1.4.0 tests:
.\build\rtx5080-win-dev\bin\xinfer_swap_test.exe
.\build\rtx5080-win-dev\bin\xinfer_ds14_test.exe
```

All executables (`xinfer.exe`, `xinfer-serve.exe`, `xinfer-swap.exe`, `xinfer-perplexity.exe`) and runtime DLLs (`dstorage.dll`, `dstoragecore.dll`, vcpkg DLLs) are staged in `build\rtx5080-win-dev\bin\`.

### Desktop GUI & Windows Installer (`desktop/` & `installer/xinfer.iss`)

To build the Tauri v2 + React GUI (`desktop/`) and Windows Setup EXE locally (requires Node.js 20+, Rust, and Inno Setup 6):

```powershell
cd desktop
npm install
npx tauri build --no-bundle
cd ..
pwsh -File scripts\stage-release.ps1
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\xinfer.iss
```

This outputs `dist\xinfer-win-x64\` (portable bundle) and `dist\Xinfer-win-x64-setup.exe`.

---

## CLI, Config & HTTP API Examples

Ready-to-edit TOML presets live under [examples/configs/](examples/configs/):
- [`examples/configs/xinfer-swap.example.toml`](examples/configs/xinfer-swap.example.toml) — Multi-model hot-swap config for `xinfer-swap`
- [`examples/configs/rtx5080-qwen3_8-27b-5080.toml`](examples/configs/rtx5080-qwen3_8-27b-5080.toml) — Dense 27B tuned for 16 GiB Blackwell + 32 GiB RAM + DirectStorage
- [`examples/configs/rtx5080-qwen3_6-35b-a3b-moe.toml`](examples/configs/rtx5080-qwen3_6-35b-a3b-moe.toml) — `Qwen3.6-35B-A3B` MoE CPU offload + DirectStorage 1.4.0 L3 Disk KV
- [`examples/configs/rtx5080-qwen4-35b-a3b-moe.toml`](examples/configs/rtx5080-qwen4-35b-a3b-moe.toml) — `Qwen4-35B-A3B` MoE CPU offload + DirectStorage 1.4.0 Disk PLE + L3 Disk KV

### 1. DirectStorage 1.4.0 MoE (`Qwen3.6-35B-A3B`) & Dense 27B CLI

```powershell
# MoE with HostExperts + GPU LRU expert cache + NVMe DirectStorage Disk KV:
.\build\rtx5080-win-dev\bin\xinfer.exe C:\AI\models\qwen3_6_35b_a3b.ninfer `
  --prompt "Explain how DirectStorage overlaps NVMe reads with GPU execution." `
  --max-context 32768 --max-tokens 1024 --kv-dtype fp8 `
  --memory-headroom 256MiB --spec mtp --draft-tokens 3 `
  --weight-zstd-cache C:\AI\xinfer-wcache `
  --disk-kv-path C:\AI\xinfer-disk-kv --disk-kv-capacity 32GiB --prefix-reuse

# Dense 27B (up to ~127K NVFP4 KV tokens with --embedding-host):
.\build\rtx5080-win-dev\bin\xinfer.exe C:\AI\models\qwen3_8_27b_5080_v3.ninfer `
  --prompt "Explain speculative decoding cleanly." `
  --embedding-host --kv-dtype nvfp4 --linear-state-dtype bf16 `
  --max-context 65536 --memory-headroom 256MiB --max-tokens 1024 `
  --weight-zstd-cache C:\AI\xinfer-wcache `
  --disk-kv-path C:\AI\xinfer-disk-kv --disk-kv-capacity 64GiB --prefix-reuse
```

- **Multimodal (`--vision --messages FILE`)**: Image/video paths inside JSON are relative to `--messages`.
- **Thinking**: `--thinking` / `--no-thinking`, `--reasoning-effort none|minimal|low|medium|high|xhigh|max`, `--thinking-budget N|none`, `--preserve-thinking`.
- **Constrained output**: `--grammar-file FILE` (GBNF), `--json-schema-file FILE`, `--json-object`, `--regex PATTERN`, `--choice TEXT`.
- **Perplexity (`xinfer-perplexity.exe`)**:
  ```powershell
  .\build\rtx5080-win-dev\bin\xinfer-perplexity.exe C:\AI\models\qwen3_8_27b_5080_v3.ninfer `
    --corpus corpus.txt --max-context 4096 --kv-dtype nvfp4
  ```

### 2. HTTP Endpoints (`xinfer-serve` & `xinfer-swap`)

| Method & Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE, tool calls, reasoning, structured outputs; auto-swaps model in `xinfer-swap`) |
| `POST /v1/responses`, `/input_tokens` | OpenAI Responses API & token counting |
| `POST /v1/messages`, `/count_tokens` | Anthropic Messages API (streaming SSE, thinking blocks, tools) |
| `GET /v1/models`, `GET /v1/mcp` | Lists active/configured models and MCP server tool metadata |
| `POST /api/connect-check` | Live OpenAI-compatible health & round-trip verification (`API & Agents`) |
| `GET /swap/status`, `POST /swap/load`, `/unload` | Inspect active backend, load/swap models, free VRAM/RAM immediately (`xinfer-swap`) |
| `GET /api/hardware`, `POST /api/scan-models`, `GET` / `POST /api/tasks` | Hardware telemetry, `.ninfer` auto-discovery & HF convert tasks (`xinfer-swap`) |
| `GET /health` & `GET /metrics` | Readiness probe and Prometheus metrics |
| `GET /monitor/info`, `/monitor/snapshot`, `/monitor/events` | Instance telemetry & live SSE stream (`xinfer-serve`) |

---

## Benchmarks & Upstream Attribution

Upstream throughput, latency, and accuracy benchmarks live at **[Neroued/ninfer](https://github.com/Neroued/ninfer)** (and [docs/performance.md](docs/performance.md)) and are omitted here because those numbers were not measured on this Windows DirectStorage fork.

- **Engine Foundation**: Upstream [Neroued/ninfer](https://github.com/Neroued/ninfer) (Apache License 2.0)
- **Model Switching Proxy Design**: Inspired by [mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap)
- **Windows Desktop UX & Installer Concept**: Inspired by [Niko1221/Strata](https://github.com/Niko1221/Strata)

---

## Disclaimer: Uncensored & Low-Refusal Models (Pros & Cons)

> **Disclaimer**: Xinfer is a local inference engine only and is not affiliated with third-party abliterated, "heretic," or uncensored model releases. Downloading and running low-refusal or uncensored checkpoints is at your sole discretion and risk. You are responsible for complying with applicable laws, upstream model licenses and Acceptable Use Policies, and for adding appropriate input/output guardrails, authentication (`--api-key`), and execution sandboxing if exposed to untrusted prompts, external documents, or tool-calling agents.

**Pros:**
- **Fewer False Refusals on Benign Dual-Use Work**: Reduces over-active moralizing or false-positive blocks on authorized security research, defensive malware/exploit analysis, historical or medical topics, red-teaming evaluations, and creative writing.
- **Full Local Control & Privacy**: Keeps sensitive proprietary code, medical/legal notes, or unfiltered research completely local on your Windows PC with zero cloud moderation logging or external telemetry.
- **Stronger Instruction & Role Compliance**: Follows explicit formatting, system prompts, and custom policy personas without boilerplate preambles.

**Cons & Trade-Offs:**
- **No Built-In Safety Net**: Because refusal directions have been orthogonalized/removed, the model will attempt to answer harmful, illegal, or unsafe requests verbatim unless external filtering is applied.
- **Subtle Capability & Reasoning Drift**: Aggressive abliteration—especially when paired with lower-bit `Q3`/`Q4` quantization—can slightly degrade math, complex coding, calibration (higher confidence on hallucinations), or long-context coherence compared to the unablated base model.
- **Higher Agentic & Prompt-Injection Risk**: When wired to local tools (shell, filesystem, browser, HTTP MCPs), low-refusal models are significantly more susceptible to following untrusted instructions embedded in web pages, files, or tool outputs.
- **Inconsistent Community Packaging**: Community fine-tunes sometimes alter `chat_template.jinja`, break special reasoning tags, or omit MTP/Vision heads—verify outputs carefully before relying on them in workflows.

---

## Documentation & License

- [CLI Reference](docs/cli.md) · [HTTP Serving](docs/serving.md) · [Dashboard](dashboard/README.md) · [Startup & Config](docs/startup-configuration.md) · [Weight Conversion](docs/weight-conversion.md) · [Perplexity](docs/perplexity.md) · [Example TOML Configs](examples/configs/README.md) · [Contributing](CONTRIBUTING.md)
- Licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE) for upstream & third-party attributions). Upstream weights and third-party dependencies (including Microsoft DirectStorage 1.4.0 under `third_party/directstorage-1.4.0/`) retain their respective licenses.
