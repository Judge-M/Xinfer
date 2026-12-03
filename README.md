# ninfer-windows-ds14

Windows x64 + DirectStorage 1.4.0 fork of **NInfer** targeted at the **NVIDIA RTX 5080 (16 GB, Blackwell / CUDA 13.5)**, supporting the 16 GB `groupwise-int-5080` profiles for both **Qwen3.6-27B** and **Qwen3.8-27B**.

> [!NOTE]
> Benchmarks and performance numbers are intentionally omitted from this README because upstream results are not from this fork. For upstream benchmarks, evaluations, and full model-family documentation, see the original repository: **[Neroued/ninfer](https://github.com/Neroued/ninfer)**.

## What this fork adds

- **Windows x64 + MSVC + CUDA 13.5 (`sm_120a`) port**: CMake presets (`rtx5080-win-release`, `rtx5080-win-dev`), helper scripts (`scripts/win-configure.cmd`, `scripts/win-build.cmd`), Win32 `MappedFile` with shareable handles (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`), and vcpkg dependencies (`ffmpeg`, `curl`, `utf8proc`, `zstd`).
- **DirectStorage 1.4.0 integration** (`third_party/directstorage-1.4.0/`):
  - NVMe-to-GPU weight streaming into CUDA device arenas with automatic WDDM budget handling on Windows.
  - Optional GPU-decompressed Zstd weight caching (`--weight-zstd-cache` / `NINFER_WEIGHT_ZSTD_CACHE`).
  - Persistent L3 NVMe DirectStorage KV + GDN linear-attention state checkpointing across requests and process restarts (`--disk-kv-path`, `--disk-kv-capacity`, `--disk-kv-directstorage`, `--disk-kv-zstd`).
- **RTX 5080 16 GB support for both Qwen 27B generations**:
  - **Qwen3.8-27B** (`model-id: qwen3.8-27b`, `weights-id: groupwise-int-5080`) with mixed Q3/Q4/Q5 groupwise quantization, HostMapped embeddings (`--embedding-host`), Q4 group64 KV cache (`--kv-dtype q4`), Vision, MTP, and DFlash2 support.
  - **Qwen3.6-27B** (`model-id: qwen3.6-27b`, `weights-id: groupwise-int-5080`) using a matching 16 GB mixed Q3/Q4/Q5 groupwise profile in both the C++ runtime and Python converter (`--profile groupwise-int-5080`), alongside the upstream `groupwise-int` profile.

## Prerequisites (Windows x64)

- NVIDIA RTX 5080 (16 GB, Blackwell / `sm_120a`) with an up-to-date NVIDIA Game Ready / Studio driver
- **CUDA Toolkit 13.5**
- **Visual Studio 2022** (or Build Tools 2022) with Desktop development with C++
- **CMake 3.28+**, **Ninja**, and **vcpkg** (with `VCPKG_ROOT` configured or manifest mode enabled)
- DirectStorage 1.4.0 SDK binaries (bundled under `third_party/directstorage-1.4.0/`)

## Building on Windows

Configure and build using the included scripts or CMake presets:

```cmd
scripts\win-configure.cmd
scripts\win-build.cmd --target ninfer ninfer-serve ninfer_ds14_test ninfer_device_test
```

Or directly via CMake presets (`rtx5080-win-release` or `rtx5080-win-dev`):

```cmd
cmake --preset rtx5080-win-dev
cmake --build --preset rtx5080-win-dev --target ninfer ninfer-serve ninfer_ds14_test
```

Built applications (`ninfer.exe`, `ninfer-serve.exe`) and staged runtime DLLs (`dstorage.dll`, `dstoragecore.dll`, etc.) are placed under `build\rtx5080-win-dev\apps\` (or `build\rtx5080-win-release\apps\`), and test binaries under `build\rtx5080-win-dev\tests\`.

Verify DirectStorage 1.4.0 and CUDA device tests:

```cmd
build\rtx5080-win-dev\tests\ninfer_ds14_test.exe
build\rtx5080-win-dev\tests\ninfer_device_test.exe
```

## Supported RTX 5080 27B Artifacts

Both Qwen3.6-27B and Qwen3.8-27B use the `groupwise-int-5080` mixed Q3/Q4/Q5 groupwise weight layout designed for 16 GB GPUs.

### Converting Qwen3.6-27B for RTX 5080

```cmd
python -m tools.convert.qwen3_6_27b.convert ^
  --model C:\path\to\Qwen3.6-27B ^
  --out C:\path\to\qwen3_6_27b_5080.ninfer ^
  --profile groupwise-int-5080
```

(`--profile groupwise-int-5080` is the default; pass `--profile groupwise-int` to build the larger standard groupwise profile.)

### Converting Qwen3.8-27B for RTX 5080

```cmd
python -m tools.convert.qwen3_8_27b.convert ^
  --model C:\path\to\Qwen3.8-27B ^
  --dflash2-model C:\path\to\Qwen3.8-27B-DFlash2 ^
  --out C:\path\to\qwen3_8_27b_5080.ninfer
```

## Running on RTX 5080 (16 GB)

### CLI (`ninfer.exe`)

```cmd
build\rtx5080-win-dev\apps\ninfer.exe C:\path\to\qwen3_8_27b_5080.ninfer ^
  --prompt "Explain DirectStorage 1.4.0 GPU decompression." ^
  --max-context 16384 ^
  --kv-capacity 16384 ^
  --kv-dtype q4 ^
  --embedding-host ^
  --disk-kv-path C:\path\to\kv-cache ^
  --disk-kv-capacity 8192
```

### OpenAI-compatible Server (`ninfer-serve.exe`)

For 16 GB RTX 5080 serving (either `qwen3_6_27b_5080.ninfer` or `qwen3_8_27b_5080.ninfer`):

```cmd
build\rtx5080-win-dev\apps\ninfer-serve.exe C:\path\to\model.ninfer ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --max-context 131072 ^
  --kv-capacity 131072 ^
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

> [!IMPORTANT]
> On Windows, desktop applications (DWM compositor, browsers, etc.) share VRAM on the primary display GPU. Full 128K (`--max-context 131072 --kv-capacity 131072`) on a 16 GB RTX 5080 leaves minimal free VRAM headroom; if your display GPU is also running desktop workloads, reduce `--max-context` / `--kv-capacity`, use `--kv-capacity auto`, or disable `--vision` / `--spec dflash2` as needed.

### DirectStorage 1.4.0 CLI & Server Options

- `--weight-zstd-cache <DIR>`: Enable or read a GPU-decompressed Zstd weight cache built from the `.ninfer` artifact (`NINFER_WEIGHT_ZSTD_CACHE`).
- `--disk-kv-path <DIR>`: Directory for the persistent L3 NVMe KV + GDN linear-state cache (defaults to an adjacent cache directory when omitted).
- `--disk-kv-capacity <MIB>`: Maximum L3 disk KV store size in MiB (default `16384`).
- `--disk-kv-directstorage` / `--no-disk-kv-directstorage`: Enable or disable DirectStorage I/O for L3 disk KV restores.
- `--disk-kv-zstd` / `--no-disk-kv-zstd`: Enable or disable Zstd GPU decompression for L3 disk KV restores.

## Upstream & Attribution

- Upstream NInfer repository (benchmarks, evaluation details, and multi-architecture support): **[https://github.com/Neroued/ninfer](https://github.com/Neroued/ninfer)**
- Preserve upstream copyright, license notices, and Qwen model licenses when redistributing source, binaries, or converted artifacts.
