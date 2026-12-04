# Qwen4-27B: RTX 5090 Pre-Research Assumptions and Quantization Plan

This document preserves the architectural assumptions, baseline weight scheme, and capacity budget rationale derived from candidate geometry, targeting 262,144-token context, FP8 KV, Vision, and MTP on RTX 5090. It serves as design input for an independent model adaptation; final published model configurations and representations must be confirmed against actual source weights, and mainline product support is tracked in [README](../../README.md).

Shared HC/GDN/QSA math is documented in [Qwen4Exp](../maintainer/qwen4_exp-model.md). Equivalent math reuses the same architecture entry point, while Dense FFN and optional PLE are expressed through model definition, bindings, and execution. Op support ranges and tuning are maintained in code.

## Architectural Assumptions

| Item | Configuration |
|---|---|
| Decoder | 64 layers, hidden 5120, SwiGLU intermediate 14336 |
| Layer distribution | GDN/GDN/GDN/QSA every 4 layers: 48 GDN, 16 QSA total |
| Vocabulary | 248320; untied embedding and Main head |
| HC | 4 streams, residual width 20480, lowrank 640 |
| HC count | One group each for attention/FFN per layer, plus one final mixer |
| PLE | Not configured |
| MTP | One independent HC/QSA/Dense FFN layer |
| RoPE | theta 10000000, rotary dimension 64 |
| MRoPE | interleaved, sections `[11,11,10]` |
| RMSNorm epsilon | `1e-6` |
| Backbone parameter count | 27,322,657,280 |

```text
embedding / Vision → 4-stream residual
  → attention HC → GDN or QSA → HC combine
  → FFN HC → Dense SwiGLU → HC combine
  → final HC mixer → Main head
```

MTP conditioning consumes the 4-stream residual before the final mixer. HC streams lie along the feature axis; MTP `fc_hidden` applies the same `[5120,5120]` weight to each stream, so its compute column count is `4M`.

| Sublayer | Geometry |
|---|---|
| GDN | Q/K heads 16, V heads 48, head dimension 128 |
| GDN convolution | 10240 channels, 4 taps; weights are tap-outer, channel-contiguous |
| GDN recurrent state | `[48,128,128]` FP32 per layer |
| QSA | 24 query heads, 4 KV heads, head dimension 256, GQA ratio 6 |
| Indexer | 4 query heads, 1 KV head, dimension 128 |
| Indexer selection | 1 block per 4 tokens, up to 512 complete blocks selected, plus visible tail |
| Vision | 27 layers, hidden 1152, 16 heads, head dimension 72, intermediate 4304 |
| Vision input and merger | patch `[3,2,16,16]`, 2×2 merge, `4608 → 4608 → 5120` |

## Baseline Weight Scheme

Shapes are written as `[output rows, input features]`. FP8 refers to `fp8_e4m3fn_row_bf16`; NVFP4 refers to `nvfp4`.
The division of responsibilities across formats, activation permissions, and physical layouts is documented in [Weights and Loading](../maintainer/weights-and-loading.md).

| Main Module | Weight Shape / Parameters | Representation & Compute Permission |
|---|---|---|
| Embedding | `[248320,5120]` | FP8 lookup |
| Main head | `[248320,5120]` | FP8 / A16Only |
| FFN gate/up | Merged `[28672,5120]` | NVFP4 / AllowA4 |
| FFN down | `[5120,14336]` | NVFP4 / AllowA4 |
| GDN QKVZ | Merged `[16384,5120]`, outputting QKV/Z segments | NVFP4 / AllowA4 |
| GDN output | `[5120,6144]` | NVFP4 / AllowA4 |
| GDN A/B | Merged `[96,5120]` | BF16 / A16Only, outputting FP32 controls |
| GDN conv / gated norm | `[10240,4]` / `[128]` | BF16 |
| GDN A_log / dt_bias | `[48]` each | FP32 |
| QSA full input | Merged `[14976,5120]` | FP8 / AllowA8 |
| QSA output | `[5120,6144]` | NVFP4 / AllowA4 |
| QSA / Indexer norm | `[256]` / `[128]` | BF16 |
| HC down / up | `[640,20480]` / `[20480,640]` | FP8 / AllowA8 |
| HC injection | `[4,20480]` | BF16 / A16Only, outputting FP32 coefficients |
| HC norm | `[20480]` | BF16 offset words |

The final HC mixer uses the same down/up/norm representation without injection. Small control parameters retain higher precision: Main HC injection totals 20 MiB and GDN A/B totals 45 MiB, so downgrading them to FP8 would only save ~10 MiB and 22.5 MiB respectively while governing the entire residual or recurrent state. The Main head retains A16 activation permission, while HC and Indexer FP8 projections allow A8; actual execution path selection belongs to the op.

NVFP4 uses source encodings accompanied by corresponding activation calibration data. Encoding, merging, and loading preserve source scale semantics, with weight scales and per-`Use` activation scales bound separately.

## Merging and Views

QSA's full FP8 parent is stored in the following row order, shared identically between Main and MTP:

| Role | Row Interval (half-open) |
|---|---|
| K | `[0,1024)` |
| V | `[1024,2048)` |
| index-K | `[2048,2176)` |
| Q | `[2176,8320)` |
| output gate | `[8320,14464)` |
| index-Q | `[14464,14976)` |

Full computation executes a single 6-way `LinearSplit` producing contiguous outputs; MTP history-only uses prefix `[2176,5120]` (rows `[0, 2176)`) to produce K/V/index-K in one pass. Both views share an immutable backing, with scale plane offsets determined by the full parent. Conversion de-interleaves Q/gate and reorders Indexer rows, moving codes together with their respective row scales.

FFN GU row order is `[gate;up]`; GDN QKVZ row order matches the convolution channel order, and Z bypasses convolution.
MTP stem's `fc_embedding` and `fc_hidden` are two `[5120,5120]` projections on separate inputs.

## MTP and Vision

MTP shares the Main embedding and full head; QSA, FFN, and HC use the same representations and permissions as their isomorphic Main counterparts.
The stem's `fc_embedding` and `fc_hidden` use FP8/AllowA8, and norms use BF16.

The optional optimized draft head covers the full vocabulary `[248320,5120]` in `q4_g64_fp16`, `A16Only`, generated from the high-precision source head via `grouped_absmax`. Its payload is 675,430,400 bytes, or 0.629044 GiB.
`--proposal-head full` shares the Main FP8 head; `optimized` uses this Q4 object.

Switching MTP FFN and QSA O to FP8/AllowA8 adds approximately 105 MiB of payload for this geometry; whether to take this trade-off depends jointly on measured acceptance length and step latency.

Vision reuses the common Qwen implementation, with weights allocated as:

| Parameter | Representation |
|---|---|
| Patch embedding | Q6 |
| Attention Q/K/V / output | Q4 / Q5 |
| MLP fc1 / fc2 | Q4 / Q5 |
| Merger fc1/fc2 | Q8 |
| Position embedding, norm, bias | BF16 |

All quantized Vision projections use `A16Only`. Matrix and convolution layouts are prepared at conversion and load time and consumed directly during execution.

## Capacity Rationale

The following shows payload calculations for the candidate geometry and baseline recipe. GiB denotes `2^30 bytes`; file metadata, object alignment, execution resources, and Context pool layout are accounted for separately.

| Main Weight Module | Bytes | GiB |
|---|---:|---:|
| FFN | 7,927,235,072 | 7.382813 |
| GDN large projections | 3,114,271,104 | 2.900391 |
| QSA main projections, excl. Indexer | 1,457,979,456 | 1.357849 |
| HC, incl. injection and norm | 3,413,361,920 | 3.178941 |
| Embedding + Main head | 2,543,790,080 | 2.369089 |
| Indexer projection | 52,449,280 | 0.048847 |
| Other small parameters | 51,173,376 | 0.047659 |
| **Main Total** | **18,560,260,288** | **17.285589** |

Main plus the Q4 head totals 17.914633 GiB. Against the originally planned 18.976244 GiB target for all enabled weights, this leaves 1.061611 GiB for Vision, remaining unique MTP weights, and other deltas; shared parameters are counted once.

Main and MTP FP8 KV use the current E4M3FN/G128/UE8M0 representation; compressed index keys and raw tails use BF16. The complete cache format is maintained in [KV codec](../../include/ninfer/kv_cache_format.h).
Each 256-dim FP8 vector has 256 bytes of codes and 2 bytes of scales, yielding Main per-token history of:

```text
K/V:   16 layers × 4 heads × 2 × (256 + 256/128) = 33024 bytes
Index: 16 layers × 128 × 2 / 4                    =  1024 bytes
```

| 262,144-Token History | GiB |
|---|---:|
| Main K/V | 8.062500 |
| Main compressed index keys | 0.250000 |
| Main History Total | 8.312500 |
| Main Weights + Main History | 25.598089 |
| Single MTP QSA layer K/V + index keys | 0.519531 |

Each full GDN recurrent state is 144 MiB and convolution history is 2.8125 MiB, with other state fields accounted for separately.
KV and State are allocated on demand within a unified Context backing; peak concurrency, checkpoints, spec records, workspace, Graph, and Vision windows are jointly planned by the model, rather than deriving startup capacity from this single-sequence history payload alone.

## Analysis Sources

- [Intel XPU PR #22](https://github.com/analytics-zoo/vllm-xpu-kernels/pull/22)
- [Intel kernel shapes and HC/GDN/QSA geometry](https://github.com/analytics-zoo/vllm-xpu-kernels/blob/downstream/v0.31.0/custom-kernels-inventory.md)
- [Transformers GR/QSA math](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modular_qwen4_exp.py)
- [Weight Conversion](../weight-conversion.md) and [Qwen4Exp](../maintainer/qwen4_exp-model.md)
