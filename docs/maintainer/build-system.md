# Build System

Builds select source files by execution target while keeping math interfaces and model semantics independent. Current `NINFER_TARGET` targets are RTX 5090 (covering Linux x86-64 and Windows x64 `sm_120a` Blackwell GPUs) and DGX Spark.
For user installation and runtime entry points, see [README](../../README.md); this document describes compilation ownership and maintenance boundaries.

## Build Targets

`NINFER_TARGET` selects one target per build directory:

| Target | OS / Architecture | CUDA architecture |
|---|---|---|
| `rtx5090` | Linux x86-64 / Windows x64 | 120a |
| `dgx_spark` | Linux AArch64 | 121a |

Platform configuration resolves before CUDA toolchain detection, verifying consistency across the OS, architecture, and build directory.
Changing the build target or compiler requires a separate build directory. Maintenance entry points are [NinferPlatform.cmake](../../cmake/NinferPlatform.cmake) and [CMakePresets.json](../../CMakePresets.json).

The generated internal platform header separates target identity from capabilities.
`NINFER_TARGET_RTX5090` / `NINFER_TARGET_SPARK` express targets symmetrically; shared physical memory and CPU expert capabilities are forwarded through separate capability macros. Small differences may use these macros, while full implementation directories are selected by CMake.
Models do not duplicate Op support checks based on these macros, and hardware roofline references belong to `bench`.

## Source and Dependency Ownership

Small components list source files directly; large components use explicit `sources.cmake` manifests. Each implementation has one compile owner, and new files must be registered explicitly—no recursive directory globbing or automatic shape discovery. Manifests locate files relative to `CMAKE_CURRENT_LIST_DIR`, and adding a manifest does not automatically require adding a new library.

Shareable sources are registered once, while target-private routes are selected by each manifest.
AVX CPU executor/MoE sources only enter x86 targets (`rtx5090`); `dgx_spark` does not compile these objects.
Ops retain their own format/shape dispatch and tuning; CMake does not act as a second runtime registry.

Configuration options and actual targets are governed by the [root CMake](../../CMakeLists.txt), [src](../../src/CMakeLists.txt), and [Dependencies.cmake](../../cmake/Dependencies.cmake).
Model loading, control, and device execution maintain distinct dependency boundaries; the runtime organizes them through contracts/support without making generic Core/Artifact depend on models or Ops.

`NINFER_ENABLE_DISTRIBUTED` controls the execution group and communication backends. When enabled, NCCL is required; Spark also builds the Native RDMA backend and locates `libibverbs` via `pkg-config`. When disabled, these communication dependencies are neither discovered nor linked.
On Windows, `NINFER_DIRECTSTORAGE` (enabled by default) wires in the vendored Microsoft DirectStorage 1.4.0 SDK (`third_party/directstorage-1.4.0/native`) via `ninfer::directstorage` with delay-loaded `dstorage.dll`.
System libraries are installed normally (or via the `vcpkg.json` `x64-windows` manifest on Windows), and vendored sources are pinned in the repository; no dependencies are downloaded at configure time.
Compiler, Python, and local dependency paths belong in the gitignored `CMakeUserPresets.json`.

## Shared Libraries and CUDA

Products, tests, and benchmarks share internal Core/Ops/CPU shared libraries, with outputs placed under `<build-dir>/lib/`.
On Linux, relative RPATH keeps the build tree runnable, and moving artifacts requires preserving the corresponding directory layout. On Windows, runtime executables and staged DLLs (`dstorage.dll`, `dstoragecore.dll`, and vcpkg DLLs) are copied into `<build-dir>/bin/` via `ninfer_stage_runtime_dlls`. Model, artifact, and dedicated test support stay static according to actual dependencies; no installable/exported SDK or versioned ABI is provided.

Each CUDA shared library owns its own device link and registration without exposing device symbols across libraries; call boundaries use Host functions. Non-RDC archives are used for standalone CUDA units with specific instruction or register requirements, wired through Host launchers. Consumers do not re-embed the entire Ops fatbin.

Source reorganization must preserve CUDA architecture, RDC (`CUDA_SEPARABLE_COMPILATION` / `CUDA_RESOLVE_DEVICE_SYMBOLS`), numerical compiler options, and the unique device-link owner.
Splitting manifests does not mean reducing instantiation; never merge all shape translation units or enable unity builds.
Specific compile policies live in [NinferTargets.cmake](../../cmake/NinferTargets.cmake) and each respective family.

## Development Builds

`*-release` builds product binaries (`xinfer`, `xinfer-serve`, `xinfer-swap`, `xinfer-perplexity`), `*-dev` adds tests/benchmarks, and `*-ops` builds only Core, Artifact, and Ops.
For example, on Linux:

```bash
cmake --preset rtx5090-dev
cmake --build build/rtx5090-dev -j
```

Spark uses `dgx-spark-*`; distributed builds additionally enable `NINFER_ENABLE_DISTRIBUTED`. Separate build trees prevent mixing targets, caches, and artifacts.

On Windows, the MSVC + CUDA + Ninja + DirectStorage 1.4.0 build flow uses the `rtx5080-win-release` or `rtx5080-win-dev` presets (`NINFER_TARGET=rtx5090`, `NINFER_DIRECTSTORAGE=ON`, `Ninja` generator, static CUDA runtime, MSVC C++20 flags, and `vcpkg_installed/x64-windows`). Helper scripts set up the Visual Studio 2022 `vcvars64.bat`, CUDA Toolkit 13.5, CMake, and Ninja environment:

```powershell
scripts\win-configure.cmd
scripts\win-build.cmd --target xinfer xinfer-serve xinfer-swap xinfer-perplexity xinfer_swap_test ninfer_ds14_test
```

All Windows executables (`xinfer.exe`, `xinfer-serve.exe`, `xinfer-swap.exe`, `xinfer-perplexity.exe`, and test binaries) plus staged DLLs are emitted to `build\rtx5080-win-dev\bin\`.
The Tauri v2 + React desktop application lives under `desktop/` (built with `npm install` and `npx tauri build --no-bundle` in `desktop/`), which can be staged alongside `build\rtx5080-win-dev\bin\` via `scripts\stage-release.ps1` and packaged into a Windows installer with Inno Setup 6 (`installer\xinfer.iss`).

Check CMake directly for option defaults; see [tests](../../tests/README.md) and [bench](../../bench/README.md) for test and benchmark commands.

Tests may share build support, but compiler options for independent numerical oracles must apply to the library actually containing the oracle.
Fault injection is implemented only inside test executables via existing interpose mechanisms; do not add production fault hooks.
Changes to build organization must verify source ownership, compile/device-link flags, and affected behavior.
