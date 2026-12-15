# Windows DirectStorage & Memory Budgeting

This document expands the high-level notes in the README for reviewers and contributors.

## Weight streaming path
1. `.xinfer` files store Zstd-compressed chunks (or fall back to `.ds14zst`).
2. `IDStorageQueue4` (DirectStorage 1.4.0) submits asynchronous NVMe reads.
3. Decompression can occur on the GPU.
4. Multi-drive striping is controlled by `--expert-stripe DIR1,DIR2` (see `tools/stripe_parts.py`).

## Disk KV cache
- Enabled with `--disk-kv-path`.
- Uses double-buffered 2 × 32 MiB staging windows (`DirectStorageDeviceWave`).
- Overlapped submit/finish restores in `DiskKVBridge`.
- Paired with the PureLRU directory from MFlashKV (`src/core/pure_lru.h`) for CUDA Graph-safe eviction.

## VRAM / host RAM budgeting
- Dedicated WDDM VRAM is tracked separately from host commit charge (`ullAvailPageFile`).
- `--vram-past-budget` allows controlled oversubscription.
- `--vram-elastic` uses CUDA VMM.
- `--embedding-host` moves embeddings off-GPU with zero-copy where possible.
- `--spec auto` disables oversized MTP buffers on GPUs < 18 GB.

## Key source locations
- DirectStorage integration: search for `DirectStorage` and `IDStorageQueue4` under `src/`
- Disk KV bridge: `DiskKVBridge`
- Memory accounting: startup budgeting and WDDM tracking paths
- PureLRU: `src/core/pure_lru.h`

Contributors modifying these paths should add or extend the existing unit tests (`ninfer_ds14_test`, `ninfer_pure_lru_test`) and document any new failure modes under WDDM memory pressure.
