# Windows Build Troubleshooting

## Prerequisites checklist
- Visual Studio 2022 Build Tools (C++20 workload) + Windows 11 SDK
- CUDA Toolkit 12.9+ or 13.5 with sm_120a support
- CMake 3.28+, Ninja
- vcpkg (bootstrapped and on PATH)
- Node.js 20+, Rust (stable), Inno Setup 6 (only for installer)

## Common failures

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `nvcc` not found / wrong architecture | CUDA not in PATH or missing sm_120a | Reinstall CUDA toolkit, confirm `nvcc --version` and `cuobjdump` sees sm_120a |
| vcpkg package errors | Manifest mode not activated | Run from repo root; ensure `VCPKG_ROOT` is set; delete `build/` and reconfigure |
| Desktop `tauri build` fails | Missing WebView2 or Rust target | Install WebView2 runtime; `rustup target add x86_64-pc-windows-msvc` |
| Linker errors on DirectStorage | SDK path wrong | Confirm `third_party/directstorage-1.4.0` is present and CMake finds it |
| Out-of-memory during CUDA compile | Parallel build too high | Reduce `/MP` or use `ninja -j4` |

## Clean rebuild
```cmd
rmdir /s /q build
scripts\win-configure.cmd
scripts\win-build.cmd --target xinfer xinfer-serve xinfer-swap
```

## Separation of concerns
- **Core engine** (`src/`, `include/ninfer/`): C++/CUDA inference, DirectStorage paths, memory budgeting. Changes here affect all consumers.
- **CLI / server / swap** (`src/serve`, `src/swap`, tools): OpenAI/Anthropic endpoints and hot-swap logic.
- **Desktop app** (`desktop/`): Tauri frontend + Rust backend. Can be built and iterated independently after the engine is compiled.
- **Agentic components** (`tools/xinfer_agent/`): Optional Docker sandbox, memory MCP, etc. Not required for basic inference.

Start with the engine targets if you are debugging performance or memory behavior.
