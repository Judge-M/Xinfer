# Contributing to Xinfer

Thank you for helping improve **Xinfer**! Xinfer welcomes clear bug reports, conversion/recipe fixes, DirectStorage 1.4.0 improvements, `xinfer-swap` model-switching enhancements, Desktop GUI improvements, and well-scoped pull requests.

## Project Scope

Xinfer is focused on delivering fast, accessible local LLM & VLM inference on **Windows Gaming PCs (~32 GiB system RAM + 16 GiB NVIDIA Blackwell GPUs such as RTX 5080, RTX 5070 Ti, and RTX 5060 Ti 16GB — plus consumer cards via offload)** powered by **Microsoft DirectStorage 1.4.0**, alongside a zero-terminal experience via `xinfer-swap`, the Tauri Desktop GUI (`desktop/`), and the Windows installer (`installer/xinfer.iss`).

Contributions are evaluated against the product goals in [`README.md`](README.md), [`docs/README.md`](docs/README.md), and compatibility across Xinfer's Windows + upstream CUDA paths.

## Reporting Issues

For bug reports, performance issues, or feature proposals, please open a GitHub Issue on **[Judge-M/Xinfer](https://github.com/Judge-M/Xinfer/issues)** with:

- **Hardware & Environment**: GPU model (e.g., RTX 5080 16GB / RTX 5070), system RAM (e.g., 32 GiB), Windows version, NVIDIA driver version, and CUDA Toolkit version (or release installer version). For performance reports on 16 GB Blackwell cards, also include NVMe model and whether the run used disk KV / expert streaming.
- **Model & Recipe**: Model name, `.ninfer` source or Hugging Face repo, `tools.convert` recipe/components used (or `xinfer-swap` config).
- **Exact Reproduction**: CLI flags, HTTP request payload, or Desktop GUI steps, plus expected vs observed behavior and full text logs/stack traces.
- **Verification Status**: Note which steps or targets you tested and anything you were unable to test locally.

## Submitting Pull Requests

Target pull requests at the **`main`** branch. Keep each PR focused on one coherent change and use the [PR template](.github/pull_request_template.md).

### Local Verification Checklist

Depending on what your change touches, run the relevant checks before opening a PR and paste the exact commands and observed outputs in your PR description (do not claim checks passed if they were skipped or unrun):

| Area | Verification Commands & Notes |
|---|---|
| **Engine, CLI, `xinfer-serve`, `xinfer-swap`** | Configure and build via `scripts\win-configure.cmd` and `scripts\win-build.cmd --target xinfer xinfer-serve xinfer-swap xinfer-perplexity xinfer_swap_test ninfer_ds14_test`, then run `.\build\rtx5080-win-dev\bin\xinfer_swap_test.exe` and `.\build\rtx5080-win-dev\bin\ninfer_ds14_test.exe`. See [`tests/README.md`](tests/README.md). |
| **Desktop GUI (`desktop/`)** | Run `npm install`, `npx tsc --noEmit`, `npm run build`, and `npx tauri build --no-bundle` inside `desktop/`. |
| **Windows Packaging / Installer** | Run `scripts\stage-release.ps1` and compile `installer\xinfer.iss` with Inno Setup 6 (`ISCC.exe`), or verify the [Windows Release CI](.github/workflows/windows-release.yml). |
| **Conversion Recipes & Docs** | Document exact `python -m tools.convert` flags, verify conversion/load/inference stages, and verify relative links in modified Markdown files. |
| **Performance Changes** | Include baseline vs candidate numbers under matched GPU/RAM/KV/context settings (see [`bench/README.md`](bench/README.md)). |

## Contributor Responsibility

You are responsible for every line in your pull request, regardless of whether an AI coding tool assisted. Please review the full diff, verify edge cases locally, keep formatting consistent with [`.clang-format`](.clang-format), preserve existing upstream attributions and `NOTICE`/`LICENSE` headers, and note any checks you could not run.
