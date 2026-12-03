# ninfer-windows-ds14

Windows x64 + **DirectStorage 1.4.0** fork of **NInfer**, targeted at running **RTX 5080 (16 GB, Blackwell / CUDA 13.5)** deployments and supporting the full NInfer `.ninfer` model family natively on Windows.

> [!NOTE]
> Benchmarks and performance numbers are omitted from this README because upstream results are not from this fork. For upstream benchmarks, evaluation suites, and historical release records, see the original repository: **[Neroued/ninfer](https://github.com/Neroued/ninfer)**.

---

## What this fork adds

- **Windows x64 + MSVC + CUDA 13.5 (`sm_120a`) port**: CMake presets (`rtx5080-win-release`, `rtx5080-win-dev`), build helpers (`scripts\win-configure.cmd`, `scripts\win-build.cmd`), Win32 shareable `MappedFile` handles (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`), and vcpkg integration (`ffmpeg`, `curl`, `utf8proc`, `zstd`).
- **DirectStorage 1.4.0 integration** (`third_party/directstorage-1.4.0/`):
  - NVMe-to-GPU weight streaming into CUDA device arenas with automatic WDDM memory-budget handling on Windows.
  - Optional GPU-decompressed Zstd weight cache (`--weight-zstd-cache` / `NINFER_WEIGHT_ZSTD_CACHE`).
  - Persistent L3 NVMe DirectStorage KV + GDN linear-attention state checkpointing across requests and process restarts (`--disk-kv-path`, `--disk-kv-capacity`, `--disk-kv-directstorage`, `--disk-kv-zstd`).
- **Expanded RTX 5080 16 GB support**:
  - **Qwen3.8-27B** (`groupwise-int-5080`) with Vision, MTP, and DFlash2 support.
  - **Qwen3.6-27B** (`groupwise-int-5080`) — ported to the same 16 GB mixed Q3/Q4/Q5/W8 layout in both the C++ runtime and Python converter (`--profile groupwise-int-5080`).

---

## Supported Models & Artifacts

NInfer runs self-contained **`.ninfer`** artifacts (not GGUF, Safetensors, or Hugging Face folders). Every compiled binary (`ninfer.exe`, `ninfer-serve.exe`) automatically dispatches from the artifact's embedded `identity.model_id` and `identity.weights_id`.

| Model | `model_id` | `weights_id` Profiles | Features | RTX 5080 (16 GB) Fit | How to Obtain |
|---|---|---|---|---|---|
| **Qwen3.8-27B** | `qwen3.8-27b` | `groupwise-int-5080` *(5080)*<br>`groupwise-int` *(24 GB+)*<br>`nvfp4` *(24 GB+)* | Text, Vision (Image/Video), Tools, Thinking, MTP, DFlash2 | **Yes** (`groupwise-int-5080` + `--kv-dtype q4 --embedding-host`) | Prebuilt: [ninfer-5080/Qwen3.8-27B-RTX5080](https://huggingface.co/ninfer-5080/Qwen3.8-27B-RTX5080)<br>24 GB+: [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) · [NVFP4](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer)<br>Or convert locally (see below) |
| **Qwen3.6-27B** | `qwen3.6-27b` | `groupwise-int-5080` *(5080, default in fork)*<br>`groupwise-int` *(24 GB+)*<br>`nvfp4` *(24 GB+)* | Text, Vision (Image/Video), Tools, Thinking, MTP | **Yes** (`groupwise-int-5080` + `--kv-dtype q4 --embedding-host`) | Convert locally with `tools.convert.qwen3_6_27b.convert --profile groupwise-int-5080`<br>24 GB+: [neroued/Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) · [NVFP4](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| **Qwen3.5-9B** | `qwen3.5-9b` | `groupwise-int` | Text, Vision (Image/Video), Tools, Thinking, MTP | **Yes** (fits comfortably with plenty of KV headroom) | Convert locally with `tools.convert.qwen3_5_9b.convert` |
| **Qwen3.6-35B-A3B** *(MoE)* | `qwen3.6-35b-a3b` | `groupwise-int` | Text, Vision (Image/Video), Tools, Thinking, MTP, DFlash *(text-only)* | **No** (exceeds 16 GB VRAM; for 24–32 GB+ GPUs such as RTX 5090) | Prebuilt: [neroued/Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer)<br>Or convert with `tools.convert.qwen3_6_35b_a3b.convert` |

> [!TIP]
> All registered models share a **262,144-token** native context architecture (`--max-context` up to 262,144 where VRAM allows). On a 16 GB RTX 5080 running Windows, use `groupwise-int-5080` artifacts with `--kv-dtype q4` and `--embedding-host` for 27B models.

---

## Converting Hugging Face Checkpoints to `.ninfer`

If you have local Hugging Face BF16 weights (e.g. standard Qwen releases or fine-tunes / uncensored derivatives), convert them to `.ninfer` with Python + PyTorch (`tools\convert\`).

### Qwen3.6-27B (RTX 5080 16 GB profile)

```cmd
python -m tools.convert.qwen3_6_27b.convert ^
  --model C:\path\to\Qwen3.6-27B ^
  --out C:\path\to\qwen3_6_27b_5080.ninfer ^
  --profile groupwise-int-5080
```

- `--profile groupwise-int-5080` is the default in this fork (mixed Q3/Q4/Q5/W8 layout sized for 16 GB VRAM).
- Pass `--profile groupwise-int` to build the standard higher-precision profile for >=24 GB GPUs.
- For Blackwell `nvfp4` (higher VRAM targets), use `python -m tools.convert.qwen3_6_27b.convert_nvfp4 --model ... --nvfp4-model ... --out ...`.

### Qwen3.8-27B (RTX 5080 16 GB profile)

```cmd
python -m tools.convert.qwen3_8_27b.convert ^
  --model C:\path\to\Qwen3.8-27B ^
  --dflash2-model C:\path\to\Qwen3.8-27B-DFlash2 ^
  --out C:\path\to\qwen3_8_27b_5080.ninfer
```

- If system RAM is constrained (<32 GB RAM), use the row-chunked low-memory converter (`convert_lowmem`), which produces byte-identical output on CPU or GPU:

```cmd
python -m tools.convert.qwen3_8_27b.convert_lowmem ^
  --model C:\path\to\Qwen3.8-27B ^
  --dflash2-model C:\path\to\Qwen3.8-27B-DFlash2 ^
  --out C:\path\to\qwen3_8_27b_5080.ninfer ^
  --device cpu
```

- For `nvfp4` (`Qwen3.8-27B`), use `python -m tools.convert.qwen3_8_27b.convert_nvfp4 --model ... --quantized-model ... --dflash2-model ... --out ...`.

### Qwen3.5-9B

```cmd
python -m tools.convert.qwen3_5_9b.convert ^
  --model C:\path\to\Qwen3.5-9B ^
  --out C:\path\to\qwen3_5_9b.ninfer
```

### Qwen3.6-35B-A3B (MoE, >16 GB VRAM)

```cmd
python -m tools.convert.qwen3_6_35b_a3b.convert ^
  --model C:\path\to\Qwen3.6-35B-A3B ^
  --dflash-model C:\path\to\Qwen3.6-35B-A3B-DFlash ^
  --out C:\path\to\qwen3_6_35b_a3b.ninfer
```

*(Conversion also writes a companion `<model>.ninfer.conversion.json` provenance manifest.)*

---

## Building on Windows x64

### Prerequisites

- **GPU**: NVIDIA RTX 5080 16 GB (or other Blackwell / CUDA-capable GPU) + current NVIDIA driver
- **CUDA Toolkit**: 13.5
- **Compiler / Tools**: Visual Studio 2022 (or Build Tools 2022) with Desktop development with C++, CMake 3.28+, Ninja, vcpkg (`VCPKG_ROOT` / manifest mode)
- **DirectStorage 1.4.0**: Bundled under `third_party\directstorage-1.4.0\`

### Configure, Build, and Test

```cmd
scripts\win-configure.cmd
scripts\win-build.cmd --target ninfer ninfer-serve ninfer_ds14_test ninfer_device_test
```

Or via CMake presets (`rtx5080-win-release` or `rtx5080-win-dev`):

```cmd
cmake --preset rtx5080-win-dev
cmake --build --preset rtx5080-win-dev --target ninfer ninfer-serve ninfer_ds14_test ninfer_device_test
```

Outputs are written to `build\rtx5080-win-dev\apps\` (`ninfer.exe`, `ninfer-serve.exe`, plus staged DirectStorage/CUDA/vcpkg DLLs) and `build\rtx5080-win-dev\tests\`.

Run the unit checks to verify CUDA and DirectStorage 1.4.0:

```cmd
build\rtx5080-win-dev\tests\ninfer_ds14_test.exe
build\rtx5080-win-dev\tests\ninfer_device_test.exe
```

---

## Runtime Concepts & RTX 5080 Memory Tuning

NInfer freezes all GPU allocations at Engine startup based on the flags you pass:

1. **Embedding placement (`--embedding-host`)**: Keeps the large vocabulary token-embedding table in pinned system RAM so CUDA kernels fetch needed rows over PCIe/UVA, freeing ~795 MiB of VRAM on 27B models for KV cache and Vision. Required for long-context 27B runs on 16 GB GPUs.
2. **KV cache format (`--kv-dtype`)**: Supports `bf16` (default), `int8`, and `q4` (`int4`). Use `--kv-dtype q4` for high context (`32768`–`131072`) on RTX 5080 16 GB.
3. **KV capacity (`--kv-capacity N|auto`)**: `--max-context N` sets the maximum logical sequence length; `--kv-capacity N` controls the shared physical paged KV pool (rounded to 64-token pages). Pass `--kv-capacity auto` to size the KV pool automatically from remaining GPU memory while keeping headroom unallocated.
4. **Vision (`--vision`, `--vision-max-tokens N`)**: Multimodal image/video support is **off by default** so text-only runs allocate zero Vision VRAM. Pass `--vision` to enable image/video input; `--vision-max-tokens 2048` bounds Vision scratch independently of text `--max-context`.
5. **Speculative decoding (`--spec mtp|dflash|dflash2 --draft-tokens N`, `--lm-head-draft`)**:
   - **Off by default** (smallest startup VRAM).
   - `--spec mtp --draft-tokens 3`: Works on Qwen3.5-9B, Qwen3.6-27B, Qwen3.8-27B, and Qwen3.6-35B-A3B (`1..5` draft tokens). Add `--lm-head-draft` to load the optimized proposal head.
   - `--spec dflash2 --draft-tokens 7`: Available on Qwen3.8-27B (cannot fit alongside 128K + heavy desktop VRAM on 16 GB GPUs; best used at shorter contexts or lower concurrency).
   - `--spec dflash --draft-tokens 7`: Text-only DFlash backend for Qwen3.6-35B-A3B (`1..15` draft tokens; mutually exclusive with `--vision`).
6. **DirectStorage 1.4.0 & L3 Disk KV**:
   - Weights stream directly from NVMe through DirectStorage 1.4.0 at startup.
   - `--weight-zstd-cache <DIR>` *(or env `NINFER_WEIGHT_ZSTD_CACHE`)* caches/reads GPU-Zstd-compressed weight blocks for faster cold loads.
   - `--disk-kv-path <DIR>` and `--disk-kv-capacity <MIB>` *(default `16384`)* spill KV pages + GDN linear-attention state checkpoints (`TurnClosure` and terminal checkpoints) to NVMe and restore prefix state via DirectStorage 1.4.0 + GPU Zstd decompression across requests and process restarts (`--disk-kv-directstorage` / `--no-disk-kv-directstorage`, `--disk-kv-zstd` / `--no-disk-kv-zstd`).

> [!IMPORTANT]
> On Windows, desktop applications (DWM compositor, browsers, IDEs) consume VRAM on your primary display GPU. Full 128K (`--max-context 131072 --kv-capacity 131072`) on a 16 GB RTX 5080 leaves minimal free VRAM headroom; if display apps are active, use `--kv-capacity auto`, step `--max-context` to `32768` or `65536`, or omit `--vision` / `--spec dflash2`.

---

## Using the CLI (`ninfer.exe`)

`ninfer.exe` runs a single request and streams answer tokens to `stdout`, while reasoning and diagnostics/timings go to `stderr`. Run `build\rtx5080-win-dev\apps\ninfer.exe --help` for the complete flag list.

### Basic Text Prompt

```cmd
build\rtx5080-win-dev\apps\ninfer.exe C:\path\to\qwen3_6_27b_5080.ninfer ^
  --prompt "Explain gated delta net attention cleanly." ^
  --max-context 16384 ^
  --kv-capacity 16384 ^
  --kv-dtype q4 ^
  --embedding-host ^
  --max-new 512
```

For very large prompts, use `--prompt-file C:\path\to\prompt.txt` instead of `--prompt`. Redirect answer vs diagnostics independently with `> answer.txt 2> run.log`.

### Structured Chat, Tools, Images & Video (`--messages`)

`--messages <file.json>` accepts either a JSON message array (`system`, `developer`, `user`, `assistant`, `tool`) or `{"messages": [...], "tools": [...]}` with local file paths, HTTP(S) URLs, or base64 data URIs for images/videos. Committed sample payloads live under [examples\cli\messages\](examples/cli/messages/):

```cmd
build\rtx5080-win-dev\apps\ninfer.exe C:\path\to\qwen3_8_27b_5080.ninfer ^
  --messages examples\cli\messages\image_chart.json ^
  --max-context 16384 ^
  --kv-dtype q4 ^
  --embedding-host ^
  --vision ^
  --vision-max-tokens 2048 ^
  --max-new 256
```

### Thinking, Sampling & DirectStorage CLI Options

| Flag | Purpose | Default / Notes |
|---|---|---|
| `--max-context N` | Maximum logical context length per sequence | `2048` |
| `--kv-capacity N\|auto` | Shared paged KV pool tokens or automatic sizing | Follows `--max-context` |
| `--prefill-chunk N` | Prefill chunk size (multiple of 128) | `1024` (use `896` or `1792` on 5080) |
| `--max-new N` | Maximum generated tokens | `128` |
| `--kv-dtype bf16\|int8\|q4` | KV cache storage format (`int4` aliases `q4`) | `bf16` (use `q4` on 16 GB RTX 5080) |
| `--embedding-host` | Keep embedding table in pinned host RAM | Off (recommended on for 27B on 5080) |
| `--vision`, `--vision-max-tokens N` | Enable image/video input & set Vision budget | Off (`0` = automatic) |
| `--spec mtp\|dflash\|dflash2`, `--draft-tokens N`, `--lm-head-draft` | Enable speculative decoding | Off |
| `--no-thinking`, `--reasoning-effort low\|medium\|xhigh` | Disable thinking or set template effort | Thinking enabled by default |
| `--greedy`, `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--seed` | Sampling overrides | Model/mode presets loaded from artifact |
| `--raw-output`, `--print-token-ids`, `--stop`, `--stop-token-id`, `--reasoning-stop` | Output formatting & custom stops | Formatted stdout / stderr split |
| `--weight-zstd-cache DIR` | Directory for GPU-decompressed Zstd weight cache | Off |
| `--disk-kv-path DIR`, `--disk-kv-capacity MIB` | Persistent L3 NVMe DirectStorage KV cache | `16384` MiB capacity |
| `--disk-kv-directstorage`, `--no-disk-kv-directstorage` | Toggle DirectStorage I/O for L3 disk KV restores | Enabled |
| `--disk-kv-zstd`, `--no-disk-kv-zstd` | Toggle GPU Zstd compression for L3 disk KV | Enabled |
| `--no-cuda-graph`, `--device N` | Disable CUDA Graph decode / pick GPU index | Graphs enabled, device `0` |

---

## Using the HTTP API Server (`ninfer-serve.exe`)

`ninfer-serve.exe` loads one `.ninfer` artifact and serves **OpenAI Chat Completions**, **OpenAI Responses Core**, and **Anthropic Messages** APIs simultaneously. Run `build\rtx5080-win-dev\apps\ninfer-serve.exe --help` for all options.

### Starting the Server on RTX 5080 (16 GB)

#### Recommended 16 GB RTX 5080 profile (`qwen3_6_27b_5080.ninfer` or `qwen3_8_27b_5080.ninfer`)

```cmd
build\rtx5080-win-dev\apps\ninfer-serve.exe C:\path\to\qwen3_6_27b_5080.ninfer ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --max-context 65536 ^
  --kv-capacity auto ^
  --prefill-chunk 896 ^
  --kv-dtype q4 ^
  --spec mtp ^
  --draft-tokens 3 ^
  --embedding-host ^
  --max-concurrency 1 ^
  --prefix-checkpoint-policy rolling-tool ^
  --disk-kv-path C:\path\to\kv-cache ^
  --disk-kv-capacity 16384 ^
  --vision ^
  --vision-max-tokens 2048
```

*(For full 128K context on an RTX 5080 with minimal desktop VRAM usage, pass `--max-context 131072 --kv-capacity 131072`. For `qwen3_5_9b.ninfer`, `qwen3_6_35b_a3b.ninfer` on >=24 GB GPUs, or NVFP4 artifacts, adjust `--max-concurrency`, `--kv-dtype int8`, or `--spec` accordingly.)*

### Supported HTTP Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /health` | Process health check |
| `GET /v1/models` | Lists configured model alias (`identity.model_id` or `--model-id`) |
| `GET /v1/models/{id}` | Model metadata lookup |
| `POST /v1/chat/completions` | OpenAI Chat Completions (text, streaming SSE, tools, thinking, images/videos) |
| `POST /v1/responses` | OpenAI Responses Core (`input`, `instructions`, `previous_response_id`, tools, SSE) |
| `POST /v1/responses/input_tokens` | Prompt token count using artifact template & media expansion |
| `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` | Manage locally stored Responses |
| `POST /v1/messages` | Anthropic Messages API (thinking blocks, tool use, streaming SSE, images) |
| `POST /v1/messages/count_tokens` | Anthropic-compatible prompt token count |

### API Usage Examples

#### OpenAI Chat Completions (`curl`)

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "Summarize how paged KV caching works."}
    ],
    "max_tokens": 256,
    "stream": true
  }'
```

*(Set `"model"` to match your loaded artifact's `identity.model_id` — e.g. `qwen3.6-27b`, `qwen3.8-27b`, `qwen3.5-9b`, `qwen3.6-35b-a3b` — or override it at startup with `--model-id my-model`. Reasoning streams in `reasoning_content` and final answers in `content`; set `"reasoning_effort": "none"` or `"enable_thinking": false` per request to disable thinking.)*

#### Python OpenAI SDK (`Responses API`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="Write a C++20 span example.",
    max_output_tokens=256,
)
print(resp.output_text)
```

#### Multimodal Request (`image_url` / `video_url`, requires `--vision`)

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "What is in this image?"}
      ]
    }],
    "max_tokens": 256
  }'
```

#### Anthropic Messages (`curl`)

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-27b",
    "max_tokens": 256,
    "messages": [
      {"role": "user", "content": "Explain prefix caching in one paragraph."}
    ]
  }'
```

### Notable Server-Only Flags

- `--host H`, `--port N`, `--api-key KEY`, `--cors`, `--model-id ID`: Bind address (default `127.0.0.1:8080`), Bearer/API-key auth, CORS, and public model alias override.
- `--max-concurrency N`, `--max-pending-requests N`, `--pending-timeout-ms N`: Request concurrency (`1..8`) and queueing bounds.
- `--default-max-tokens N`, `--default-thinking-budget N`, `--no-thinking`, `--preserve-thinking`: Server defaults for token budgets and multi-turn thinking history.
- `--prefix-checkpoint-policy stable-turn|rolling-tool`, `--no-prefix-reuse`: Controls in-memory & L3 disk KV checkpoint retention across agentic tool loops.
- `--media-cache-mib N`, `--media-live-mib N`, `--media-preprocess-threads N`: Bounds decoded/packed media caching for Vision requests.
- `--request-log-jsonl FILE`: Structured JSONL request log.

---

## Documentation & Upstream Reference

- **Repo-local guides**: [CLI Guide](docs/cli.md) · [HTTP Serving Guide](docs/serving.md) · [Memory Profile](docs/MEMORY_PROFILE.md) · [CLI Example Payloads](examples/cli/) · [Documentation Index](docs/README.md)
- **Upstream NInfer repository** (benchmarks, evaluations, and upstream history): **[https://github.com/Neroued/ninfer](https://github.com/Neroued/ninfer)**
- Preserve upstream copyright, license notices, and Qwen model licenses when redistributing source, binaries, or converted artifacts.
