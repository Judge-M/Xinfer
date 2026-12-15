# Xinfer

**Windows C++/CUDA LLM & VLM inference engine, OpenAI/Anthropic hot-swap proxy, and Desktop App built for consumer NVIDIA Blackwell GPUs (8–16 GB VRAM) + ~32 GB system RAM + Microsoft DirectStorage 1.4.0.**

[![Latest Release](https://img.shields.io/github/v/release/Judge-M/Xinfer?label=Release)](https://github.com/Judge-M/Xinfer/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Xinfer%20Models-yellow)](https://huggingface.co/Xinfer)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

Xinfer brings dense 27B models and large NVMe-streamed MoEs to standard Windows gaming PCs without Linux, multi-GPU rigs, or workstation host memory.

- **Latest Installer:** [`Xinfer-win-x64-setup.exe`](https://github.com/Judge-M/Xinfer/releases/latest) · **Portable Zip:** [`Xinfer-win-x64-portable.zip`](https://github.com/Judge-M/Xinfer/releases/latest)
- **Pre-Packed Weights:** [`huggingface.co/Xinfer`](https://huggingface.co/Xinfer) (19 Ready `.xinfer` v1 repositories in `< 4 GB` shards)
- **Docs:** [CLI](docs/cli.md) · [HTTP Serving](docs/serving.md) · [Startup & Config](docs/startup-configuration.md) · [Weight Conversion](docs/weight-conversion.md) · [Configs](examples/configs/README.md) · [Windows Build Troubleshooting](docs/windows-build-troubleshooting.md) · [Windows DirectStorage](docs/windows-directstorage.md)

---

## Quick Start (Windows)

1. **Install:** Download and run [`Xinfer-win-x64-setup.exe`](https://github.com/Judge-M/Xinfer/releases/latest) (or extract `Xinfer-win-x64-portable.zip`).
2. **Launch Xinfer Desktop:** The top telemetry bar automatically checks your GPU VRAM, system RAM, DirectStorage 1.4.0 runtime, and local `xinfer-swap` proxy. Future updates can be installed in one click from the sidebar (**Check Updates / Update**).
3. **Install a Model:**
   - **Zero-Python (Recommended):** Open **Models & Swap**, filter by your VRAM tier (`8 GB`, `12 GB`, or `16 GB`), and click **1-Click Install** on any **Ready `.xinfer`** card.
   - **Custom Safetensors / Abliterated Repos:** Click **Setup Converter Runtime** (`%LOCALAPPDATA%\Xinfer\venv` with Python 3.12 + PyTorch CUDA) to convert and pack local Hugging Face checkpoints automatically.
   - **Existing Local Files:** Point **Scan Folder** (default `C:\AI\models`) at any directory of `.xinfer` or `.ninfer` files and click **Register**.
4. **Agentic Workbench & Clients:** Use the built-in **`assistant-ui` + Microsoft Agent Framework (`AG-UI`) Chat Playground**—defaulting to an isolated **Docker Container Sandbox** (with optional **Local Mode** + inline tool approval), **BYOK Cloud Providers** (OpenAI, Anthropic, Gemini, custom URLs), **Tier 1 Host Memory** (`MEMORY.md` + SQLite FTS5), **Tier 2 Obsidian Vault** search/read/inbox (`@tobilu/qmd` with `.obsidian/` hard-blocked), custom **MCP Servers**, and HTML/SVG artifact preview—or point Cursor, Continue, or Claude Code at **`http://127.0.0.1:8080/v1`**.

---

## Supported Models (`Ready .xinfer` Catalog)

All `19` models below ship in `< 4 GB` DirectStorage-packed `.xinfer` v1 shards under [`huggingface.co/Xinfer`](https://huggingface.co/Xinfer) and run in `xinfer`, `xinfer-serve`, and `xinfer-swap`.

### Dense GPUs (`8 GB` / `12 GB` / `16 GB` VRAM)

| Tier | Model | Variants (`Standard` / `Uncensored`) | Size | Key Notes |
|---|---|---|---|---|
| **8 GB** | **Qwen3.5-2B** | [Qwen3.5-2B](https://huggingface.co/Xinfer/Qwen3.5-2B-Xinfer) | `2.30 GiB` (1 file) | `text,vision,mtp` · `~1.96–2.16 GiB` VRAM, up to `~737K–987K` NVFP4 KV |
| **8 GB** | **Qwen3.5-4B** | [Qwen3.5-4B](https://huggingface.co/Xinfer/Qwen3.5-4B-Xinfer) / [Huihui-Abliterated](https://huggingface.co/Xinfer/Huihui-Qwen3.5-4B-abliterated-Xinfer) | `3.53 GiB` / `3.30 GiB` | `text,vision` (+ `mtp` on standard) · up to `~455 tok/s` |
| **12 GB** | **Qwen3.5-9B** | [Qwen3.5-9B](https://huggingface.co/Xinfer/Qwen3.5-9B-Xinfer) / [Huihui-Abliterated](https://huggingface.co/Xinfer/Huihui-Qwen3.5-9B-abliterated-Xinfer) | `6.27 GiB` (2 shards) | `text,vision,mtp` · `~5.7–6.0 GiB` VRAM, `~274–280 tok/s` *(also fits 8 GB text-only w/ `--embedding-host`)* |
| **16 GB** | **Qwen3.8-27B** | [Qwen3.8-27B](https://huggingface.co/Xinfer/Qwen3.8-27B-5080-Xinfer) / [Huihui-Abliterated](https://huggingface.co/Xinfer/Huihui-Qwen3.8-27B-abliterated-5080-Xinfer) | `13.26 GiB` (4 shards) | `qwen3_8_27b_5080` (`text,vision,mtp`) · `~11.6 GiB` VRAM w/ `--embedding-host`, up to `~127K` NVFP4 KV |
| **16 GB** | **Qwen3.6-27B** | [Qwen3.6-27B](https://huggingface.co/Xinfer/Qwen3.6-27B-5080-Xinfer) / [Heretic-v2](https://huggingface.co/Xinfer/Qwen3.6-27B-uncensored-heretic-v2-5080-Xinfer) | `13.26 GiB` / `12.67 GiB` | `qwen3_6_27b_5080` (`text,vision`, `mtp` on standard) · `~11.6 GiB` VRAM w/ `--embedding-host` |

### MoE Offload (`8–16 GB` VRAM + `32 GB` System RAM + NVMe)

| Min Tier | Model | Variants (`Standard` / `Uncensored`) | Size | Architecture & Streaming Notes |
|---|---|---|---|---|
| **8–16 GB + 32 GB** | **Inkling-2-Mini** | [Inkling-2-Mini](https://huggingface.co/Xinfer/Inkling-2-Mini-Xinfer) / [Huihui-Abliterated](https://huggingface.co/Xinfer/Huihui-Inkling-2-Mini-abliterated-Xinfer) | `18.81 GiB` (6 shards) / `18.45 GiB` (5 shards) | 26.4B / 3.4B active w/ `dspark` (`K=7`) · `2.82 GiB` dense GPU weights + `HostExperts` |
| **12–16 GB + 32 GB** | **Qwen3.6-35B-A3B** | [Qwen3.6-35B-A3B](https://huggingface.co/Xinfer/Qwen3.6-35B-A3B-Xinfer) / [Huihui-Abliterated](https://huggingface.co/Xinfer/Huihui-Qwen3.6-35B-A3B-abliterated-Xinfer) | `20.46 GiB` (6 shards) | `text,mtp` · `3.15 GiB` dense GPU weights + GPU expert LRU cache + `--disk-kv-path` |
| **12–16 GB + 32 GB** | **Qwen4-35B-A3B** | [Qwen4-35B-A3B](https://huggingface.co/Xinfer/Qwen4-35B-A3B-Xinfer) / [Uncensored](https://huggingface.co/Xinfer/Qwen4-35B-A3B-Uncensored-Xinfer) | `32.28 GiB` (9 shards) | 256 experts (`Qwen4Exp`) + DirectStorage NF4 Disk PLE + `--disk-kv-path` |
| **16 GB + 32 GB + NVMe** | **Qwen3.8-Flash-Next** | [Qwen3.8-Flash-Next](https://huggingface.co/Xinfer/Qwen3.8-Flash-Next-Xinfer) / [Huihui-Abliterated](https://huggingface.co/Xinfer/Huihui-Qwen3.8-Flash-Next-abliterated-Xinfer) | `101.00 GiB` (28 shards) | 512 experts (`Qwen4Exp`), Disk PLE, `MTP=2` + N-gram + tiered Host-RAM `route_prior` (`73.8 tok/s` coding / `83.9 tok/s` copy on RTX 5080) |
| **16 GB+ + 32 GB + NVMe** | **GLM-5.3-Flash** | [GLM-5.3-Flash](https://huggingface.co/Xinfer/GLM-5.3-Flash-Xinfer) / [Abliterated](https://huggingface.co/Xinfer/GLM-5.3-Flash-abliterated-Xinfer) | `175.70 GiB` (`88` shards) | Hybrid KDA/MLA MoE (`glm5next_5080`) · NVFP4 experts + `dflash2` + N-gram + tiered `route_prior` (`11.7 tok/s` coding / `19.9 tok/s` copy on RTX 5080) |

<details>
<summary>Custom Safetensors conversion, upstream <code>.ninfer</code> v3 repos, and v2->v3 upgrade notes</summary>

- **Convert local Hugging Face Safetensors** (see [`tools/convert/official_recipes.py`](tools/convert/official_recipes.py)):
  ```powershell
  python -m tools.convert `
    --model C:\AI\models\huihui-qwen3.8-27b `
    --recipe qwen3_8_27b_5080 `
    --components text,vision,mtp `
    --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja `
    --proposal --name qwen3.8-27b `
    --out C:\AI\models\qwen3_8_27b_uncensored_v3.ninfer
  ```
  GGUF/MLX files are not converter inputs; pass Safetensors / ModelOpt NVFP4 checkpoints (e.g. `--source nvidia=PATH` for split NVFP4 experts or `--recipe glm5next_5080` for lighter 16 GB dense GLM-5.3 weights).
- **Upstream [`neroued/*`](https://huggingface.co/neroued) `.ninfer` v3 artifacts** (`Qwen3.6-27B-NInfer`, `Qwen3.8-27B-NInfer`, `Qwen3.6-35B-A3B-NInfer`, `Qwen3.8-Flash-Next-NInfer`, `GLM-5.3-Flash-NInfer`, `Inkling-2-Mini-NInfer`) are also supported natively.
- **Upgrade legacy NInfer v2 `.ninfer` files cleanly (no re-quantization):**
  ```powershell
  python tools\upgrade_ninfer_v2_to_v3.py C:\AI\old_v2.ninfer C:\AI\models\upgraded_v3.ninfer
  ```

</details>

---

## How Xinfer Differs

| Aspect | Xinfer | Parent ninfer | llama.cpp | vLLM / similar |
|--------|--------|----------------|-----------|----------------|
| Primary target | Windows gaming PCs (Blackwell 8–16 GB VRAM + 32 GB RAM) | High-performance single/multi-GPU (RTX 5090, DGX Spark) | Broad cross-platform CPU/GPU | Linux multi-GPU / server |
| Weight loading | DirectStorage 1.4.0 async NVMe Zstd streaming (`.xinfer`) | Standard file / RDMA | mmap / GPU offload | GPU memory or tensor parallel |
| Large MoE support | Host-RAM + NVMe expert streaming + Disk KV | CPU expert offload / device PLE | Partial CPU offload | Mostly GPU-resident |
| Desktop / UX | Full Tauri desktop app + 1-click catalog + agentic workbench | CLI / HTTP focus | Mostly CLI / Open WebUI | Server-oriented |
| Hot-swap | Built-in OpenAI/Anthropic proxy with single-model hot-swap | Available | External (llama-swap etc.) | Limited |

Xinfer’s goal is usable interactive speeds for dense 27B and large streamed MoEs on a normal Windows gaming PC without requiring Linux, multi-GPU, or 64+ GB of host RAM.

### Expected Performance on 16 GB Blackwell (RTX 5080 class)

These are development-machine measurements. Real-user results on different NVMe drives, Windows builds, and driver versions are welcome (see [Reporting Results](#reporting-results)).

| Model | Approx size | Typical flags | Decode (tok/s) | Notes |
|-------|-------------|---------------|----------------|-------|
| Qwen3.5-4B | ~3.5 GiB | default | ~400–455 | Dense, fits comfortably |
| Qwen3.5-9B | ~6.3 GiB | `--embedding-host` | ~270–280 | Text or vision |
| Qwen3.8-27B / Qwen3.6-27B | ~13 GiB | `--embedding-host --kv-dtype nvfp4` | ~100–130 (short) | Near VRAM limit; long context benefits from disk KV |
| Qwen3.8-Flash-Next | ~101 GiB | `--vram-past-budget --embedding-host --kv-dtype fp8 --spec mtp` | ~70–84 coding | Heavy NVMe streaming |
| GLM-5.3-Flash | ~176 GiB | `--vram-past-budget --embedding-host --kv-dtype fp8 --spec dflash2` | ~12–20 | Extreme streaming case |

**Reproduction notes**
- Hardware: 16 GB Blackwell + 32 GB system RAM + fast NVMe.
- Use the exact flags shown in the CLI examples below.
- Measure with `xinfer` or `xinfer-serve` on a cold start and after warmup.
- Report GPU (exact model), Windows version, driver, NVMe model, and the full command line.

Upstream high-end numbers (RTX 5090 / DGX) live in [docs/performance.md](docs/performance.md).

---

## Windows + DirectStorage 1.4.0 Architecture

- **DirectStorage 1.4.0 (`IDStorageQueue4`):** Replaces Linux `io_uring` with async Windows NVMe I/O for compressed `.xinfer` GPU Zstd chunk streaming (plus `.ds14zst` fallback via `--weight-zstd-cache`), L3 NVMe Disk KV Cache (`--disk-kv-path`), and Disk Per-Layer Embeddings (`ple::Placement::Disk`). Multi-drive `.xinfer` part striping is supported via `--expert-stripe DIR1,DIR2` and [`tools/stripe_parts.py`](tools/stripe_parts.py). See [docs/windows-directstorage.md](docs/windows-directstorage.md) for more detail.
- **MFlashKV (`PureLRU` & Overlapped DirectStorage Waves):** Uses MiniMax-AI/MFlashKV's MIT-licensed CUDA `PureLRU` cache directory ([`src/core/pure_lru.h`](src/core/pure_lru.h)) for CUDA Graph-safe eviction/lookup, paired with double-buffered `2 x 32 MiB` DirectStorage staging windows (`DirectStorageDeviceWave`) and overlapped two-phase `submit`/`finish` restores in `DiskKVBridge`.
- **16 GB WDDM + 32 GB RAM Budgeting:** Tracks dedicated Windows WDDM VRAM accurately alongside virtual commit limits (`ullAvailPageFile`) for pageable `HostExperts`, supports `--vram-past-budget`, CUDA VMM `--vram-elastic` caches, zero-copy `--embedding-host`, `--kv-dtype nvfp4` / `fp8`, and `--spec auto` (automatically disabling oversized MTP buffers on `< 18 GB` GPUs).
- **Hot-Swap Proxy, Agent Framework & MCP (`xinfer-swap` + `tools/xinfer_agent`):** OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) compatible single-model hot-swapping proxy, `POST /chat-endpoint` AG-UI agent runtime (`agent-framework` + `agent-framework-ag-ui`) with Docker container sandbox (`tools/xinfer_agent/docker/Dockerfile`), host Tier 1 SQLite FTS5 / `MEMORY.md` & Tier 2 QMD Obsidian MCP (`tools/xinfer_agent/memory_mcp.py`), stdio MCP bridge ([`tools/xinfer_mcp.py`](tools/xinfer_mcp.py)), `POST /api/connect-check`, and live HTML/SVG artifact rendering.

---

## CLI & Server Usage

Ready-to-edit presets live in [`examples/configs/`](examples/configs/) (`xinfer-swap.example.toml`, `rtx5080-qwen3_8-27b-5080.toml`, `rtx5080-qwen3_6-35b-a3b-moe.toml`, `rtx5080-qwen4-35b-a3b-moe.toml`).

```powershell
# Hot-swapping OpenAI / Anthropic proxy (auto-discovers models in folder):
xinfer-swap.exe --models-dir C:\AI\models --ttl 900

# Dense 27B CLI (16 GB Blackwell + --embedding-host + NVFP4 KV + L3 Disk KV):
xinfer.exe C:\AI\models\qwen3_8_27b_5080.xinfer `
  --prompt "Explain DirectStorage 1.4.0 weight streaming." `
  --embedding-host --kv-dtype nvfp4 --linear-state-dtype bf16 `
  --max-context 65536 --memory-headroom 256MiB --max-tokens 1024 `
  --disk-kv-path C:\AI\xinfer-disk-kv --disk-kv-capacity 64GiB --prefix-reuse

# Qwen3.8-Flash-Next on RTX 5080 (MTP=2 + N-gram + Tiered route_prior):
xinfer.exe C:\AI\models\qwen3_8_flash_next.xinfer `
  --vram-past-budget --embedding-host --kv-dtype fp8 `
  --max-context 32768 --memory-headroom 256MiB `
  --spec mtp --draft-tokens 2 --ngram-draft-tokens 8 --ngram-min-match 6 `
  --route-prior 3.5 --route-tail-skip 2 --prompt "Hi"

# GLM-5.3-Flash on RTX 5080 (16 GB VRAM + 32 GB RAM + DFlash2 + N-gram):
xinfer.exe C:\AI\models\glm5_3_flash.xinfer `
  --vram-past-budget --embedding-host --kv-dtype fp8 `
  --max-context 8192 --memory-headroom 256MiB `
  --spec dflash2 --draft-tokens 1 --ngram-draft-tokens 7 --ngram-min-match 6 `
  --route-prior 0.75 --route-tail-skip 2 --prompt "Hi"

# Offline perplexity evaluation:
xinfer-perplexity.exe C:\AI\models\qwen3_8_27b_5080.xinfer --corpus corpus.txt --max-context 4096 --kv-dtype nvfp4
```

**Core HTTP Endpoints (`xinfer-serve` / `xinfer-swap`):** `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/models`, `/v1/mcp`, `/api/connect-check`, `/swap/status`, `/swap/load`, `/swap/unload`, `/swap/models`, `/api/hardware`, `/api/scan-models`, `/api/tasks`, `/health`, `/metrics`, `/monitor/events`.

---

## Build From Source (Windows x64)

**Prerequisites:** Visual Studio 2022 Build Tools (MSVC C++20) + Windows 11 SDK, CUDA Toolkit 12.9+ / 13.5 (`sm_120a`), CMake 3.28+, Ninja, [vcpkg](https://github.com/microsoft/vcpkg) (`vcpkg.json`: `curl`, `libjpeg-turbo`, `ffmpeg[zlib]`, `zlib`, `pkgconf`), plus Node.js 20+, Rust, and Inno Setup 6 for the Desktop GUI & installer.

See [docs/windows-build-troubleshooting.md](docs/windows-build-troubleshooting.md) for common issues.

```powershell
git clone https://github.com/Judge-M/Xinfer.git
cd Xinfer

# 1. Engine, CLI, Server, Packer & Tests
scripts\win-configure.cmd
scripts\win-build.cmd --target xinfer xinfer-serve xinfer-swap xinfer-perplexity xinfer-pack xinfer_swap_test ninfer_ds14_test ninfer_pure_lru_test
.\build\rtx5080-win-dev\bin\xinfer_swap_test.exe
.\build\rtx5080-win-dev\bin\ninfer_ds14_test.exe
.\build\rtx5080-win-dev\bin\ninfer_pure_lru_test.exe

# 2. Desktop GUI (Tauri v2) & Windows Installer
cd desktop
npm install
npx tauri build --no-bundle
cd ..
pwsh -File scripts\stage-release.ps1
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" installer\xinfer.iss
```

---

## Reporting Results

If you run the large MoEs (Qwen3.8-Flash-Next, GLM-5.3-Flash, etc.) on a 16 GB Blackwell card, please open a GitHub Discussion or Issue (use the performance report template) with:
- Exact GPU, RAM, NVMe model, Windows version, driver
- Full command line and model path
- Measured tok/s (and whether it was cold or warm)
- Any stability notes (OOM, stuttering, etc.)

This helps confirm real-world performance outside the development machines.

---

## Attribution, License & Safety

- **Engine Foundation:** Forked from [Neroued/ninfer](https://github.com/Neroued/ninfer) ([Apache License 2.0](LICENSE)).
- **Ecosystem Inspirations & Third-Party Components:** [mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap) (model proxy), [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) (MIT `PureLRU` + overlapped KV batching), [Niko1221/Strata](https://github.com/Niko1221/Strata) (Windows UX/installer), Microsoft DirectStorage 1.4.0 SDK (`third_party/directstorage-1.4.0/`). See [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md).
- Upstream benchmarks live at [Neroued/ninfer](https://github.com/Neroued/ninfer) and [docs/performance.md](docs/performance.md).

<details>
<summary>Disclaimer: Running uncensored / low-refusal checkpoints</summary>

Xinfer is an inference runtime only and is not affiliated with third-party abliterated or uncensored model releases. You are responsible for complying with applicable laws, upstream model licenses, and Acceptable Use Policies, and for adding input/output filtering, API authentication (`--api-key`), and sandboxing when wiring low-refusal models to files, shells, or MCP tools. Aggressive abliteration plus `Q3`/`Q4` quantization can also reduce math/coding calibration and increase susceptibility to prompt injection.

</details>
