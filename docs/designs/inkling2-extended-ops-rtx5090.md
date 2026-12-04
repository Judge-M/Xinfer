# Inkling-2-Mini RTX 5090 Extended Op Requirements and Performance Specification (E1–E9)

> [!NOTE]
> **Scope Statement**: This document specifies the complete requirements for the **9 ops (`E1`–`E9`)** extending existing Xinfer op families on **RTX 5090 (SM120)** for `thinkingmachines/Inkling-2-Mini` (Main Decoder + DSpark `mtp.safetensors` + Vision `model.visual`), including public interfaces, input/output and resource contracts, exact algorithmic definitions, numerical acceptance criteria, theoretical RTX 5090 Roofline analysis, and target peak performance metrics.
> Completed Phase 1 native BF16 `linear` / `linear_*` epilogues (30 ops, branch `feat/inkling2-linear-rtx5090`) and net-new Inkling-2-Mini-specific ops (Block-AttnRes, MessageGate, SConv, Inkling SWA/Full Attention, Logit Softcap, DFlare/Markov, LayerScale) are outside the scope of this document.

---

## 1. Global Hardware Reference and Engineering Invariants

### 1.1 Authoritative RTX 5090 Roofline Reference

All bandwidth lower bounds, compute lower bounds, arithmetic intensity (AI), and effective utilization uniformly use the RTX 5090 (SM120, 170 SMs, 32 GiB GDDR7, 96 MiB L2) reference values maintained in [`bench/common/roofline.h`](../../bench/common/roofline.h):

| Metric | Value | Ridge Point (vs Peak / vs Sustained) | Purpose |
|---|---:|---:|---|
| Theoretical memory bandwidth `memory_gbs` | **1,792.0 GB/s** | — | Official `bandwidth_reference_us = bytes / (1792.0 × 1000)` |
| Measured sustained read bandwidth `sustained_read_gbs` | **1,674.5 GB/s** | — | Physical upper bound for streaming reads (**93.4%** of theoretical peak) |
| BF16 Tensor Core (FP32 accum) `bf16_f32_tflops` | **209.5 TFLOP/s** | 116.9 / 125.1 FLOPs/B | BF16 GEMM/MMA, A16 paths, and BF16 Attention |
| FP8 Tensor Core (FP32 accum) `fp8_f32_tflops` | **419.0 TFLOP/s** | 233.8 / 250.2 FLOPs/B | Reference |
| MXFP8 Block-Scaled MMA (FP32 accum) `mxfp8_f32_tflops` | **838.0 TFLOP/s** | 467.6 / 500.4 FLOPs/B | `E2` MXFP8 `AllowA8` W8A8 path |
| NVFP4 Block-Scaled MMA (FP32 accum) `nvfp4_f32_tflops` | **1,676.0 TFLOP/s** | 935.3 / 1,000.9 FLOPs/B | `E2` NVFP4_MUL `AllowA4` W4A4 path |

### 1.2 Core Optimization and Verification Invariants

1. **Roofline-driven performance & relentless optimization**:
   - Every op must account for **logical minimum necessary traffic (`useful_bytes`)** and **useful floating-point operations (`useful_flops`)** (MoE weights are billed by the deduplicated set of touched experts including codes + scales; Attention is billed by actual visible history KV and queries; in-place ops count read + write).
   - Ideal lower bound $\text{bound}_{\text{roofline}} = \max(\text{bytes}/\text{BW},\; \text{FLOPs}/\text{Compute})$; small workloads (lower bound $< 3\text{ µs}$) additionally account for the **CUDA Graph Body launch/synchronization floor**, approaching hardware limits by reducing launch count through fusion and eliminating intermediate writebacks and redundant synchronizations.
   - All performance conclusions must be based on full end-to-end **CUDA Graph Body (Cold L2 256 MiB eviction + Warm baseline)** curves measured via the public op entry point on RTX 5090, including input quantization, grouped sorting, workspace reads/writes, and all pipeline kernels—never reporting contraction sub-stage timing alone.
2. **No pre-set precision switching thresholds for `AllowA4` / `AllowA8`**:
   - `LinearPolicy::A16Only`, `AllowA8`, and `AllowA4` express only the **public numerical precision permissions** granted by the caller, and do not bind any internal arithmetic mechanism.
   - Under `AllowA4` (NVFP4_MUL) and `AllowA8` (MXFP8) permissions, **pre-setting fixed `T` or fixed per-expert load thresholds in design or code to switch between A16 vs A4/A8 or SIMT/Vector vs MMA/TMA is strictly forbidden**.
   - Actual switching boundaries (including hybrid strategies that dynamically bucket by expert load, e.g., routing low-load experts and high-load experts to different execution paths within the same batch) must be uniquely determined by measured timings across the full RTX 5090 distribution matrix (`uniform / reuse / pool / tail / spread`) × dense `T` sweep, using **lowest measured latency and highest Roofline efficiency** in each regime as the sole criterion.
3. **Public contract & independent mathematical verification** (following [`docs/maintainer/op-development.md`](../maintainer/op-development.md)):
   - All 9 ops are verified using independent FP64 (or exact integer/bitwise) reference implementations against public representation inputs; fused paths must never use a composition of production ops as a reference.
   - Strictly cover: boundary extents, unaligned/tail blocks, inert rows / zero-commit (`valid_columns == 0` / `live_rows == 0` / `ExpertSubsetKind::None`), bitwise preservation of untouched memory, aliasing rejection, non-monotonic workspace high-watermark verification, CUDA Graph fixed-address replay correctness with varying values, zero hidden device allocations, and zero host readbacks.

---

## 2. Overview of the Nine Extended Ops

| ID | Op Entry Point | Subsystem | Public Header | Core Delta (RTX 5090) | Dominant Bottleneck |
|---|---|---|---|---|---|
| **E1** | `topk_sigmoid_route` | Main MoE | [`include/ninfer/ops/moe.h`](../../include/ninfer/ops/moe.h) | Enable and register `H=2304, E=128, K=8` (`scale=8.0, eps=1e-20`) on RTX 5090 | Launch-bound at small `T`; BW → BF16 compute at large `T` |
| **E2** | `routed_swiglu` | Main MoE | [`include/ninfer/ops/moe.h`](../../include/ninfer/ops/moe.h) | Add SoftcappedSwiGLU `(4.0, 25.0)`; register `H=2304, I=1152, E=128, K=8` on RTX 5090 for `NVFP4_MUL` (L0–19) and `MXFP8` (L20–23) | BW-bound at small/mid `T`; compute-bound at high load/skew |
| **E3** | `kv_cache_append_prefix` (Cyclic) | Main SWA / DSpark | [`include/ninfer/ops/kv_cache_append.h`](../../include/ninfer/ops/kv_cache_append.h) | Add `capacity=1024` (`D=128, Hkv=8`, BF16 K + FP16 V) to Cyclic overload | Pure BW / small-batch launch-bound |
| **E4** | `rmsnorm_rope` (Pair) | DSpark | [`include/ninfer/ops/rmsnorm_rope.h`](../../include/ninfer/ops/rmsnorm_rope.h) | Add `(Hq=24, Hkv=8), D=128` (`W=2..16, B>=1`) to paired overload | Pure BW / small-batch launch-bound |
| **E5** | `rmsnorm_pack_tail` | DSpark | [`include/ninfer/ops/rmsnorm_pack_tail.h`](../../include/ninfer/ops/rmsnorm_pack_tail.h) | Add `H=2304` (`W=2..16, 1<=g<W, B>=1`) | Pure BW / small-batch launch-bound |
| **E6** | `sliding_window_attention` | DSpark L0/L2 | [`include/ninfer/ops/sliding_window_attention.h`](../../include/ninfer/ops/sliding_window_attention.h) | Add non-causal `(Hq=24, Hkv=8, G=3), D=128, window=1024` | Pure BW-bound (AI ≤ 48) |
| **E7** | `context_softmax_attention` | DSpark L1 | [`include/ninfer/ops/softmax_attention.h`](../../include/ninfer/ops/softmax_attention.h) | Add non-causal `(Hq=24, Hkv=8, G=3), D=128`, supported up to `M1` (or at least `K256`) | Pure BW-bound (AI ≤ 48) |
| **E8** | `speculative_accept_sparse_drafts` | DSpark Verify | [`include/ninfer/ops/speculative_accept.h`](../../include/ninfer/ops/speculative_accept.h) | Remove `248077/248320` hardcoding; support `token_domain=200058, physical_rows=200064` (and arbitrary valid domains) | Launch-bound for raw-greedy; pure BW-bound for general path |
| **E9** | `rope_2d_interleaved` | Vision ViT | [`include/ninfer/ops/rope.h`](../../include/ninfer/ops/rope.h) | Add `D=64, H=16` **Pairwise Interleaved** + `[W, H]` axis-order 2D RoPE | Pure BW-bound |

---

## 3. Detailed Requirements and Roofline Performance Specifications

---

### E1 · `topk_sigmoid_route` (Main 48-Logical-Layer MoE Routing)

#### 3.1.1 Current Gaps
- [`src/ops/moe/topk_sigmoid_route/entry.cpp`](../../src/ops/moe/topk_sigmoid_route/entry.cpp) is currently enabled only under `#if NINFER_TARGET_SPARK` and hardcodes `H=4096, E=288, K=8`; the RTX 5090 build path directly throws `unsupported profile`.
- The existing DGX Spark implementation uses a two-stage launch ("GEMV/MMA writeback to FP32 `scores[E, T]` + standalone TopK kernel"); under Inkling-2-Mini's `E=128` geometry, the extra kernel launch and global logits R/W overhead at small/medium `T` are non-negligible.

#### 3.1.2 Public Interface and Input/Output Contract
Reuse the existing public signatures in [`include/ninfer/ops/moe.h`](../../include/ninfer/ops/moe.h#L157-L176) **without modifying header signatures**:
```cpp
std::size_t topk_sigmoid_route_workspace_capacity_bytes(const SigmoidRouteProfile& profile,
                                                        std::int32_t min_tokens,
                                                        std::int32_t max_tokens);
void topk_sigmoid_route(const Tensor& x, const SigmoidRouteProfile& profile,
                        const Weight& control, const Tensor& correction_bias,
                        ExpertRoutes& routes, MoeTokenValidity validity,
                        MemoryArena& workspace, CudaExecutionView execution);
```
- **Registered Profile (RTX 5090)**: `profile.route = {hidden=2304, experts=128, top_k=8}`; `scaling_factor > 0` finite (Inkling-2-Mini value: `8.0f`); `normalization_epsilon > 0` finite (Inkling-2-Mini value: `1e-20f`).
- **Inputs**:
  - `x`: contiguous 16B-aligned Device `BF16 [2304, T]`, `T >= 1`.
  - `control`: Device `Weight`, `QType::BF16`, `QuantLayout::Contiguous`, `[128, 2304]`, 16B-aligned (`589,824 B`).
  - `correction_bias`: contiguous 4B-aligned Device `FP32 [128]` (`512 B`).
  - `validity`: optional `MoeTokenValidity` (if empty, all tokens are valid; otherwise `valid_columns` is Device `I32 [P]`, `T = P * tokens_per_row`, valid prefix per row `0 <= valid_columns[p] <= tokens_per_row`).
- **Outputs**:
  - `routes.ids`: contiguous 16B-aligned Device `I32 [8, T]`.
  - `routes.coefficients`: contiguous 16B-aligned Device `FP32 [8, T]`.
- **Ownership & Execution Contract**: Outputs and workspace are strictly disjoint from each other and from all inputs; inputs remain read-only; supports CUDA Graph capture/replay (consuming current Device `x / bias / valid_columns`); `workspace` capacity query must cover the true high watermark across `[min_tokens, max_tokens]` (if small `T` uses single-stage fused zero-scratch while large `T` uses two-stage requiring `FP32 [128, T]`, the capacity query must accurately reflect the maximum over the range).

#### 3.1.3 Exact Algorithmic Definition
For each valid column $t \in [0, T)$, all arithmetic is performed in FP32, with **no BF16 rounding boundary between `control * x` and `sigmoid`**:
1. Logits and unbiased scores:
   $$\ell_{e,t} = \sum_{d=0}^{2303} \text{FP32}(W_{\text{ctrl}}[e, d]) \cdot \text{FP32}(x[d, t]), \qquad s_{e,t} = \frac{1}{1 + e^{-\ell_{e,t}}}, \quad e \in [0, 128)$$
2. Biased selection: compute selection key $c_{e,t} = s_{e,t} + b_e$, select the top $K=8$ expert indices $(e_0, \dots, e_7)$, **strictly sorted in descending order** of $c_{e,t}$, with ties broken in favor of the **smaller global ID**.
3. Unbiased normalization and scaling (`correction_bias` affects selection only, not weights):
   $$w_{j,t} = \text{scaling\_factor} \cdot \frac{s_{e_j, t}}{\sum_{m=0}^{7} s_{e_m, t} + \varepsilon}, \qquad j \in [0, 8)$$
4. Invalid columns (marked by `validity`): skipping computation is not required, but outputs must write exact `routes.ids[:, t] = -1` and `routes.coefficients[:, t] = 0.0f`.

#### 3.1.4 Numerical Acceptance Criteria
- Independent FP64 reference computing `logits → sigmoid → select → renorm` column-by-column.
- Top-8 index sets and ordering match exactly on well-separated test inputs (plus exact boundary tests covering ties broken by lower ID); `coefficients` satisfy FP32 normwise/pointwise accuracy requirements with no NaN/Inf; invalid columns marked by `validity` are bitwise exact `-1 / +0.0f`.

#### 3.1.5 RTX 5090 Roofline Theoretical Analysis
Logical minimum bytes $B(T) = 589{,}824 + 512 + 4{,}608 T + 64 T = 590{,}336 + 4{,}672 T$; useful FLOPs $F(T) = 2 \cdot 2304 \cdot 128 \cdot T = 589{,}824\,T$ FLOPs:

| `T` | Logical Bytes | Useful FLOPs | AI (F/B) | BW Lower Bound Peak / Sust (µs) | BF16-F32 Compute Bound (µs) | Ideal Roofline Bound (µs) | Dominant Regime |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.595 MB | 0.001 GF | 0.99 | 0.33 / 0.36 | 0.003 | **0.33** | Launch-latency bound |
| 4 | 0.609 MB | 0.002 GF | 3.87 | 0.34 / 0.36 | 0.011 | **0.34** | Launch-latency bound |
| 8 | 0.628 MB | 0.005 GF | 7.52 | 0.35 / 0.37 | 0.023 | **0.35** | Launch-latency bound |
| 16 | 0.665 MB | 0.009 GF | 14.19 | 0.37 / 0.40 | 0.045 | **0.37** | Launch-latency bound |
| 64 | 0.889 MB | 0.038 GF | 42.45 | 0.50 / 0.53 | 0.180 | **0.50** | Launch + small-matrix BW |
| 256 | 1.786 MB | 0.151 GF | 84.53 | 1.00 / 1.07 | 0.721 | **1.00** | BW-bound |
| 512 | 2.982 MB | 0.302 GF | 101.26 | 1.66 / 1.78 | 1.441 | **1.66** | BW ≈ compute crossover |
| **1024** | **5.374 MB** | **0.604 GF** | **112.38** | **3.00 / 3.21** | **2.882** | **3.00** | **Near ridge point** |
| 4096 | 19.727 MB | 2.416 GF | 122.47 | 11.01 / 11.78 | 11.533 | **11.53** | BF16-TC compute-bound |

#### 3.1.6 Target Peak Performance and Tuning Requirements
- **Exploiting fusion**: `E=128` is an ideal fit for **single-kernel fusion** at small/medium `T` (e.g., 1 CTA / 4 warps = 128 threads per token, or Split-K reduction followed by on-chip `sigmoid + bias + Top-8 + renorm`, completely eliminating the 2nd kernel launch and `scores` global round-trip—saving ~100–150 µs across 48 layers per step). At large `T`, if measured benchmarks show "BF16 Tensor Core MMA + lightweight warp Top-8" is faster, the switching point is determined by the measured curve.
- **Target Performance (RTX 5090 CUDA Graph Body Cold)**:
  - **Key anchor points `T = 1, 4, 8`**: single fused launch, median latency approaching the GPU single-kernel floor + 0.6 MB cold read time, target **`≤ 3.5–4.5 µs`** (Warm **`≤ 2.5–3.2 µs`**);
  - **`T = 16..128`**: smooth jitter-free ramp without 2-launch overhead degradation;
  - **`T = 1024`**: target **`≤ 6.0 µs`** (effective utilization ≥ 50% Roofline);
  - **`T = 4096`**: target **`≤ 16.0 µs`** (effective compute ≥ 150 TFLOP/s, ≥ 72% of BF16-F32 peak).
- **Benchmark**: extend [`bench/ops/sigmoid_route_bench.cu`](../../bench/ops/sigmoid_route_bench.cu) to support `--profile h2304-e128-k8`, sweeping `1:128:1` + `{256, 512, 1024, 2048, 4096}`.

---

### E2 · `routed_swiglu` (Main MoE 44× NVFP4_MUL + 4× MXFP8, Core Heavyweight)

#### 3.2.1 Current Gaps
1. [`SwiGLUProfile`](../../include/ninfer/ops/moe.h#L19-L27) currently only supports `std::optional<float> clamp_limit` (unclamped or `SiLU(min(g,L))*clamp(u,-L,L)`), and does not support Inkling-2-Mini's **SoftcappedSwiGLU**.
2. [`src/ops/moe/routed_swiglu/cuda/dispatch.cpp`](../../src/ops/moe/routed_swiglu/cuda/dispatch.cpp) does not yet register `H=2304, I=1152, E=128, K=8` on RTX 5090 (`!NINFER_TARGET_SPARK`), nor does it wire `QType::NVFP4_MUL`.
3. Across the entire repository, `routed_swiglu` **completely lacks a `QType::MXFP8` (`QuantLayout::RowGroupScale`) expert-routed execution path**.

#### 3.2.2 Public Interface and Input/Output Contract
Extend the activation policy fields of `SwiGLUProfile` in [`include/ninfer/ops/moe.h`](../../include/ninfer/ops/moe.h) (preserving backward compatibility without legacy fallback branches, cleanly expressing three orthogonal activation semantics):
```cpp
struct SwiGLUSoftcap {
    float gate_cap = 0.0f; // Finite positive; Inkling-2-Mini = 4.0f
    float up_cap   = 0.0f; // Finite positive; Inkling-2-Mini = 25.0f
    friend bool operator==(SwiGLUSoftcap, SwiGLUSoftcap) = default;
};
// In SwiGLUProfile: clamp_limit and softcap are mutually exclusive
// (at most one may be set; setting both throws std::invalid_argument)
std::optional<float> clamp_limit;
std::optional<SwiGLUSoftcap> softcap;
```
The public call site continues to use [`routed_swiglu`](../../include/ninfer/ops/moe.h#L223-L233) (Inkling-2-Mini has `n_shared_experts = 0`, so the shared overload is not called):
```cpp
std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                   ExpertSubsetKind subset,
                                                   DType output_type, MoeEpilogue epilogue,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens);
void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                   const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, MoeEpilogue epilogue, Tensor& destination,
                   MemoryArena& workspace, CudaExecutionView execution);
```
- **Registered Profile (RTX 5090)**:
  - Common geometry: `hidden = 2304`, `intermediate = 1152`, `experts = 128`, `top_k = 8`, `softcap = {4.0f, 25.0f}`, `clamp_limit = nullopt`.
  - **Format 1 (L0–19, 44 logical layers)**: `gate_up_type = down_type = QType::NVFP4_MUL`, `layout = QuantLayout::BlockScaleK16M128x4` (if `Csf32` is extended later, it can be attached isomorphically), `policy ∈ {LinearPolicy::A16Only, LinearPolicy::AllowA4}`.
    - Weight encoding: `E2M1` 4-bit packed (low nibble corresponds to lower feature dim; `[2304, 2304]` `gate_up` laid out de-interleaved as `[gate(1152); up(1152)]`; `[2304, 1152]` `down`), `E4M3` G16 swizzled block scales, per-expert FP32 multiplier `matrix_scales[e] = amax[e] / outer_scale_denominator`.
    - Activation calibration (`ActivationCalibrationView`): no activation calibration required under `A16Only` (may be empty); under `AllowA4`, provides `ActivationScaleOperation::Multiply` with a positive finite FP32 scalar or per-expert array (supporting both single shared scalar and independent per-expert scales, with zero runtime dynamic full-vector amax reduction).
  - **Format 2 (L20–23, 4 logical layers)**: `gate_up_type = down_type = QType::MXFP8`, `layout = QuantLayout::RowGroupScale`, `policy ∈ {LinearPolicy::A16Only, LinearPolicy::AllowA8}`.
    - Weight encoding: `E4M3FN` 8-bit codes + `UE8M0` (`2^(scale - 127)`) G32 row-group scales; no offline tensor-level activation calibration required (MXFP8 activations dynamically generate UE8M0 scales every 32 elements).
- **Input/Output & State Contract**:
  - `x`: contiguous 16B-aligned Device `BF16 [2304, T]`, `T >= 1`.
  - `routes`: `ids` Device `I32 [8, T]` (range `{-1} ∪ [0, 128)`, non-negative IDs within the same token are distinct), `coefficients` Device `FP32 [8, T]` (consumed directly without renormalization; `-1` routes read neither weights nor mask).
  - `subset`: supports all 4 `ExpertSubsetKind` variants (`All`, `None`, `MaskOnes`, `MaskZeros`); `None` writes zeros and accesses neither `routes` nor `experts`.
  - `destination`: contiguous 16B-aligned Device `BF16 [2304, T]` or `FP32 [2304, T]`; supports `MoeEpilogue::Write` (BF16/FP32) and `MoeEpilogue::AddResidual` (BF16, preserving both `BF16 Write` needed by Inkling-2-Mini's main path and general `FP32 Write`).
  - Strictly supports fixed-profile CUDA Graph capture/replay (allowing contents of `x`, `routes`, `mask`, and `expert_indices` to change on replay).

#### 3.2.3 Exact Algorithmic Definition
For each active route $(j, t)$, let $e = \text{ids}[j, t] \in [0, 128)$ (only when $e$ belongs to `subset`):
1. Weight decoding:
   - **`NVFP4_MUL`**: $W_{r,k} = \text{E2M1}(\text{code}_{r,k}) \cdot \text{E4M3}(\text{scale}_{r, \lfloor k/16 \rfloor}) \cdot m_e$ ($m_e$ is `matrix_scales[e]`).
   - **`MXFP8`**: $W_{r,k} = \text{E4M3FN}(\text{code}_{r,k}) \cdot 2^{\text{ue8m0}_{r, \lfloor k/32 \rfloor} - 127}$.
2. Gate/Up projections and **SoftcappedSwiGLU** (no observable BF16 boundary on $g_i, u_i$):
   $$g = W_{\text{gate}, e}\, x[:, t] \in \mathbb{R}^{1152}, \qquad u = W_{\text{up}, e}\, x[:, t] \in \mathbb{R}^{1152}$$
   $$a_i = \left(c_g \tanh\frac{g_i}{c_g}\right) \cdot \frac{1}{1 + e^{-g_i}} \cdot \left(c_u \tanh\frac{u_i}{c_u}\right), \qquad c_g = 4.0,\; c_u = 25.0$$
   > **Key Semantic Point**: $\sigma(g_i)$ must operate on the **raw un-softcapped $g_i$**; since the first factor $\in [-0.2785, 4.0]$ and the third factor $\in [-25.0, 25.0]$, the activation values are strictly bounded in $a_i \in [-100.0, +100.0]$.
3. Down projection and route-weighted accumulation:
   $$y[:, t] = \sum_{\substack{0 \le j < 8 \\ e = \text{ids}[j,t] \in \text{subset}}} \text{coeff}[j, t] \cdot \big(W_{\text{down}, e}\, a^{(e,t)}\big)$$
   `Write` writes directly to memory (single RN_BF16 rounding for BF16, direct store for FP32); `AddResidual` adds the prior `destination` in FP32 followed by a single RN_BF16 rounding.

#### 3.2.4 Numerical Acceptance Criteria
- Independent FP64 reference evaluating the full formula with exact decoded weights (without replicating internal A4/A8 activation quantization or blocked reductions).
- Accuracy acceptance is strictly governed by the **public `LinearPolicy`** (consistent with existing `tests/ops/moe/`, without drifting tolerances just because some `T` takes a higher-precision path):
  - `A16Only`: meets A16 normwise relative error and bounded gross pointwise upper limits;
  - `AllowA8` (MXFP8): meets A8 normwise / pointwise tolerances;
  - `AllowA4` (NVFP4_MUL): meets A4 normwise / pointwise tolerances (specifically verifying calibrated multipliers and non-saturation accuracy under the `[-100, 100]` hard bound).
- Additional mandatory tests: zero contamination from `-1` routes, strict subset isolation across `None / MaskOnes / MaskZeros`, hot-expert concentration (`reuse`) and extreme long-tail (`tail`) loads, non-monotonic workspace range high watermarks, and CUDA Graph dynamic-route replay.

#### 3.2.5 RTX 5090 Roofline Theoretical Analysis

Per-expert encoded weight footprint:
- **`NVFP4_MUL` (`BlockScaleK16M128x4`)**: codes $3 \times 2304 \times 1152 / 2 = 3{,}981{,}312\text{ B}$ + G16 scales $497{,}664\text{ B}$ + 2×FP32 `matrix_scales` $8\text{ B}$ = **`4,478,984 B` (4.271 MiB/expert)**; all 128 experts = **546.75 MiB**.
- **`MXFP8` (`RowGroupScale`)**: codes $7{,}962{,}624\text{ B}$ + G32 UE8M0 scales $248{,}832\text{ B}$ = **`8,211,456 B` (7.831 MiB/expert)**; all 128 experts = **1,002.38 MiB**.
- Useful FLOPs per token-expert assignment: $2 \times 3 \times 2304 \times 1152 = \mathbf{15.925\text{ MFLOPs}}$; per token (8 assignments) = **127.40 MFLOPs**.

##### (a) `NVFP4_MUL` (L0–19) Roofline Reference Table (Uniform routing $U = E(1 - (1-K/E)^T)$ vs Extreme Hotspot Hot-8 $U=8$)

| Distribution | `T` | Unique Experts $U$ | Avg Load $c=8T/U$ | Useful Bytes (MB) | Useful FLOPs (GF) | AI (F/B) | BW Bound Peak/Sust (µs) | A16 Compute Bound (µs) | A4 Compute Bound (µs) | A16 Roofline (µs) | A4 Roofline (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1 | 8 | 1.0 | 35.84 | 0.13 | 3.6 | 20.00 / 21.40 | 0.61 | 0.08 | **20.00** | **20.00** |
| Uniform | 4 | 29 | 1.1 | 129.93 | 0.51 | 3.9 | 72.50 / 77.59 | 2.43 | 0.30 | **72.50** | **72.50** |
| Uniform | 8 | 52 | 1.2 | 232.98 | 1.02 | 4.4 | 130.01 / 139.13 | 4.86 | 0.61 | **130.01** | **130.01** |
| Uniform | 16 | 82 | 1.6 | 367.43 | 2.04 | 5.5 | 205.04 / 219.42 | 9.73 | 1.22 | **205.04** | **205.04** |
| Uniform | 32 | 112 | 2.3 | 501.94 | 4.08 | 8.1 | 280.10 / 299.76 | 19.46 | 2.43 | **280.10** | **280.10** |
| Uniform | 64 | 126 | 4.1 | 564.95 | 8.15 | 14.4 | 315.26 / 337.38 | 38.92 | 4.86 | **315.26** | **315.26** |
| Uniform | 128 | 128 | 8.0 | 574.50 | 16.31 | 28.4 | 320.59 / 343.09 | 77.84 | 9.73 | **320.59** | **320.59** |
| Uniform | 256 | 128 | 16.0 | 575.69 | 32.61 | 56.7 | 321.25 / 343.80 | 155.68 | 19.46 | **321.25** | **321.25** |
| Uniform | 512 | 128 | 32.0 | 578.06 | 65.23 | 112.8 | 322.58 / 345.21 | 311.36 | 38.92 | **322.58** | **322.58** |
| Uniform | **1024** | **128** | **64.0** | **582.81** | **130.46** | **223.8** | **325.23 / 348.05** | **622.72** | **77.84** | **622.72** | **325.23** |
| Uniform | 4096 | 128 | 256.0 | 611.32 | 521.84 | 853.6 | 341.14 / 365.08 | 2490.88 | 311.36 | **2490.88** | **341.14** |
| Hot-8 | 64 | 8 | 64.0 | 36.43 | 8.15 | 223.8 | 20.33 / 21.75 | 38.92 | 4.86 | **38.92** | **20.33** |
| Hot-8 | 512 | 8 | 512.0 | 40.58 | 65.23 | 1607.3 | 22.65 / 24.24 | 311.36 | 38.92 | **311.36** | **38.92** |
| Hot-8 | 1024 | 8 | 1024.0 | 45.33 | 130.46 | 2877.7 | 25.30 / 27.07 | 622.72 | 77.84 | **622.72** | **77.84** |

##### (b) `MXFP8` (L20–23) Roofline Reference Table

| Distribution | `T` | Unique Experts $U$ | Avg Load $c=8T/U$ | Useful Bytes (MB) | Useful FLOPs (GF) | AI (F/B) | BW Bound Peak/Sust (µs) | A16 Compute Bound (µs) | A8 Compute Bound (µs) | A16 Roofline (µs) | A8 Roofline (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1 | 8 | 1.0 | 65.70 | 0.13 | 1.9 | 36.66 / 39.24 | 0.61 | 0.15 | **36.66** | **36.66** |
| Uniform | 4 | 29 | 1.1 | 238.17 | 0.51 | 2.1 | 132.91 / 142.23 | 2.43 | 0.61 | **132.91** | **132.91** |
| Uniform | 8 | 52 | 1.2 | 427.07 | 1.02 | 2.4 | 238.32 / 255.04 | 4.86 | 1.22 | **238.32** | **238.32** |
| Uniform | 16 | 82 | 1.6 | 673.49 | 2.04 | 3.0 | 375.83 / 402.20 | 9.73 | 2.43 | **375.83** | **375.83** |
| Uniform | 64 | 126 | 4.1 | 1035.24 | 8.15 | 7.9 | 577.70 / 618.24 | 38.92 | 9.73 | **577.70** | **577.70** |
| Uniform | 256 | 128 | 16.0 | 1053.44 | 32.61 | 31.0 | 587.86 / 629.11 | 155.68 | 38.92 | **587.86** | **587.86** |
| Uniform | 512 | 128 | 32.0 | 1055.82 | 65.23 | 61.8 | 589.18 / 630.53 | 311.36 | 77.84 | **589.18** | **589.18** |
| Uniform | **1024** | **128** | **64.0** | **1060.57** | **130.46** | **123.0** | **591.84 / 633.36** | **622.72** | **155.68** | **622.72** | **591.84** |
| Uniform | 4096 | 128 | 256.0 | 1089.08 | 521.84 | 479.2 | 607.74 / 650.39 | 2490.88 | 622.72 | **2490.88** | **622.72** |
| Hot-8 | 128 | 8 | 128.0 | 66.88 | 16.31 | 243.8 | 37.32 / 39.94 | 77.84 | 19.46 | **77.84** | **37.32** |
| Hot-8 | 512 | 8 | 512.0 | 70.44 | 65.23 | 926.0 | 39.31 / 42.07 | 311.36 | 77.84 | **311.36** | **77.84** |
| Hot-8 | 1024 | 8 | 1024.0 | 75.19 | 130.46 | 1735.0 | 41.96 / 44.91 | 622.72 | 155.68 | **622.72** | **155.68** |

#### 3.2.6 Target Peak Performance and Empirical Tuning Without Pre-Set Thresholds
- **Empirical convergence across candidate families (no pre-set A16↔A4/A8 thresholds)**:
  - **`NVFP4_MUL` (`AllowA4`)**: build and benchmark at least the following candidate families head-to-head, covering `T = 1..128` pointwise + `{192, 256, 384, 512, 1024, 2048, 4096}` × `{uniform, reuse, pool, tail, spread}`:
    1. **W4A16 Vector / Warp-Specialized Kernel** (zero input quantization overhead, directly decodes E2M1×E4M3×matrix_scale, pushing toward 1674.5 GB/s sustained bandwidth at ultra-low load);
    2. **W4A16 Sliced-K / BF16-MMA Kernel** (determines the true crossover between hardware unpacking and A4 quantization cost at small/mid loads);
    3. **W4A4 Grouped MMA / TMA Kernel** (`mxf4nvf4` hardware block-scaled instructions + `gate_up` epilogue fusing in-place `SoftcappedSwiGLU → NVFP4 quantization writeback` + per-expert load-bucketed `short_expert` / `grouped_tma` / `dense_down` candidates).
  - **`MXFP8` (`AllowA8`)**: similarly build and benchmark head-to-head:
    1. **W8A16 Vector / Sliced-K Kernel** (no input quantization overhead, directly consumes E4M3FN + UE8M0);
    2. **W8A8 MXFP8 Grouped MMA / TMA Kernel** (`mxf8f6f4` hardware instructions + `gate_up` epilogue fusing in-place `SoftcappedSwiGLU → dynamic G32 UE8M0 MXFP8 quantization writeback`).
  - **`A16Only`**: allowed to select only from W4A16 / W8A16 candidates based on measured optima.
- **Target Peak Performance (RTX 5090 Cold Graph Body, including full quantization/grouping/epilogue overhead)**:
  - **Decode ultra-small batch (`T = 1, 4, 8`, BW-bound)**:
    - `NVFP4_MUL`: effective BW **`≥ 1,250–1,450 GB/s`** (`T=1` target **`≤ 28 µs`**, ≥ 72% theoretical / ≥ 77% sustained BW; `T=4, 8` target ≥ 80–85% sustained BW, i.e., `T=8` **`≤ 165 µs`**);
    - `MXFP8`: effective BW **`≥ 1,350–1,500 GB/s`** (`T=1` target **`≤ 48 µs`**; `T=8` target **`≤ 290 µs`**, ≥ 82–88% sustained BW).
  - **Medium batch (`T = 16..512`, BW → mixed-bound)**:
    - Maintain **≥ 75–85% sustained BW Roofline efficiency** across the entire `T` curve and all routing distributions (including `tail`), with no cross-distribution cliff drops.
  - **High-throughput anchors (`T = 1024, 4096`, `AllowA4 / AllowA8` unleashing low-bit MMA)**:
    - `NVFP4_MUL` `T=1024` (Uniform): constrained by reading 583 MB across all experts, `AllowA4` must break through the A16 623 µs compute wall, targeting **`≤ 430–460 µs`** (≥ 72–76% ideal Roofline); `T=4096` (Uniform) targeting **`≤ 520–580 µs`** (effective compute ≥ 900–1,000 TFLOP/s); Hot-8 `T=1024` targeting **≥ 55–65% of NVFP4-F32 compute peak**;
    - `MXFP8` `T=1024` (Uniform): target **`≤ 760–820 µs`** (≥ 72–78% ideal Roofline); `T=4096` (Uniform) targeting **`≤ 880–960 µs`** (effective compute ≥ 540–590 TFLOP/s, ≥ 65–70% of MXFP8-F32 peak).
- **Benchmark**: add or extend an Inkling-2-Mini-dedicated benchmark under `bench/ops/moe/` (supporting both `NVFP4_MUL` and `MXFP8`, `A16Only` and `AllowA4/AllowA8`, 5 routing distributions, and pointwise sweeps), outputting `unique_operand_bytes`, `routed_memory_bound_us`, `allowed_compute_bound_us`, `roofline_efficiency_pct`, and the empirically selected path.

---

### E3 · `kv_cache_append_prefix` (Cyclic `capacity=1024`)

#### 3.3.1 Current Gaps
- [`src/ops/kv_cache/append/kv_cache_append.cpp`](../../src/ops/kv_cache/append/kv_cache_append.cpp#L140) and [`dispatch.cu`](../../src/ops/kv_cache/append/dispatch.cu#L107-L110) only register `capacity ∈ {2048, 4096}` for `CyclicKVCacheLayerView`; all 40 Main logical SWA layers and 2 DSpark SWA layers use `capacity = 1024` (`D=128, Hkv=8`).

#### 3.3.2 Public Interface and Input/Output Contract
Reuse [`include/ninfer/ops/kv_cache_append.h`](../../include/ninfer/ops/kv_cache_append.h#L67-L82), adding `capacity 1024` to header documentation only:
```cpp
void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, CudaExecutionView execution);
```
- **Inputs**: `k, v` contiguous 16B-aligned Device `BF16 [128, 8, T, B]` (`T >= 1, B >= 1`); `positions` Device `I32 [T, B]`; `counts` Device `I32 [B]`; `envelope` satisfies `0 <= min_count <= counts[b] <= max_count <= min(T, 1024)`.
- **Output (Partial State Mutation)**: `cache` is `CyclicKVCacheLayerView` (`head_dim=128, num_kv_heads=8, capacity=1024, padded_capacity>=1024`, per-layer fields, 16B-aligned, `k` is `BF16 [128, padded_capacity, 8]`, `v` is `FP16 [128, padded_capacity, 8]`, addressed via Device `I64 [B]` byte offsets).
- **Zero-Commit & Isolation Contract**: Rows with `counts[b] == 0` do not read `positions`, `byte_offsets`, or `k/v`, and write zero cache bytes; rejected tail `[counts[b], T)` and all unaddressed slots remain bitwise identical; zero workspace, supports CUDA Graph replay.

#### 3.3.3 Exact Algorithmic Definition
For each $b \in [0, B)$ and $i \in [0, \text{counts}[b])$, let $p = \text{positions}[i, b] \ge 0$, cyclic slot $s = p \bmod 1024$ (bitwise `p & 1023`):
- `cache.k[b][d, s, h] = k[d, h, i, b]` (**bitwise exact BF16 copy**);
- `cache.v[b][d, s, h] = FP16_RNE(BF16(v[d, h, i, b]))` (round-to-nearest-even to IEEE FP16 via exact FP32 value).

#### 3.3.4 Numerical Acceptance Criteria
- Independent reference check: K matches bitwise; V matches FP32→FP16 RNE bitwise; full coverage of wraparound across `1023 → 0` boundary, `padded_capacity > 1024` (e.g., `1088 / 1152`), `counts[b] == 0`, `max_count == 0`, Graph replay with varying `counts/positions/offsets`, and bitwise preservation of untouched memory.

#### 3.3.5 RTX 5090 Roofline Theoretical Analysis
Logical bytes $B(B_{\text{batch}}, C) = 8{,}192 \cdot B_{\text{batch}} \cdot C + 4 B_{\text{batch}} C + 12 B_{\text{batch}}$ (read BF16 K + BF16 V, write BF16 K + FP16 V; 8 KiB per token):

| `(B, C)` | Logical Bytes | BW Bound Peak / Sust (µs) | Dominant Regime |
|---|---:|---:|---|
| `(1, 1)` | 0.008 MB | 0.005 / 0.005 | Pure launch latency |
| `(1, 8)` | 0.066 MB | 0.037 / 0.039 | Pure launch latency |
| `(4, 8)` | 0.262 MB | 0.146 / 0.157 | Launch-latency bound |
| `(16, 8)` | 1.049 MB | 0.585 / 0.627 | Launch + L2/DRAM |
| `(1, 128)` | 1.049 MB | 0.585 / 0.627 | Launch + BW |
| `(1, 1024)` / `(8, 128)` | 8.393 MB | **4.683 / 5.012** | BW-bound |

#### 3.3.6 Target Peak Performance and Tuning Requirements
- 128-bit vectorized transfers (8×BF16 / 8×FP16 per instruction); review CTA granularity and `select_cyclic_threads` policy for RTX 5090's 170 SMs (avoid launching excessive idle threads at `B=1, C=1..8`, while saturating memory channels at `C=1024`).
- **Target Performance (RTX 5090 Graph Body)**:
  - `(1, 1)` / `(1, 8)`: Warm/Cold **`≤ 2.5–3.2 µs`** (pure launch floor);
  - `(1, 1024)` / `(8, 128)` (8.39 MB Cold): target **`≤ 6.5–7.2 µs`** (effective BW **≥ 1,160–1,300 GB/s**, reaching **≥ 85% sustained BW ≈ 1,420+ GB/s** at large batches such as `B=8, C=1024`).
- **Benchmark**: extend [`bench/ops/kv_cache_append_bench.cu`](../../bench/ops/kv_cache_append_bench.cu) to support `--cyclic-capacity 1024`.

---

### E4 · `rmsnorm_rope` (DSpark Q+K Paired Overload, `Hq=24, Hkv=8, D=128`)

#### 3.4.1 Current Gaps
- [`src/ops/rope/rmsnorm/rmsnorm_rope.cu`](../../src/ops/rope/rmsnorm/rmsnorm_rope.cu#L118) hardcodes `(Hq, Hkv) ∈ {(32, 8), (16, 4)}` in the paired overload; DSpark uses `(Hq=24, Hkv=8), D=128, theta=1e6, eps=1e-6`. (The single-K overload already natively supports `Hkv=8` and is reused directly.)

#### 3.4.2 Public Interface and Input/Output Contract
Reuse [`include/ninfer/ops/rmsnorm_rope.h`](../../include/ninfer/ops/rmsnorm_rope.h#L29-L30), adding `(24, 8)` to the contract documentation:
```cpp
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight,
                  const Tensor& k_norm_weight, float epsilon, float theta,
                  Tensor& q, Tensor& k, CudaExecutionView execution);
```
- **Inputs/Outputs**: `q` overwritten in-place Device `BF16 [128, 24, W, B]`, `k` overwritten in-place Device `BF16 [128, 8, W, B]` (`W ∈ [2, 16]`, `B >= 1`); `q_norm_weight / k_norm_weight` Device `BF16 [128]` (direct multipliers, may share backing); `positions` Device `I32 [W, B]`; all contiguous and ≥ 4B-aligned (16B-aligned in production); `q` and `k` disjoint from each other and from all read-only inputs; zero workspace, supports CUDA Graph replay.

#### 3.4.3 Exact Algorithmic Definition
For each physical token $(w, b)$ and each head (24 Q heads, 8 K heads), **RMSNorm and RoPE are fused in a single semantic operation with no intermediate BF16 rounding boundary**:
$$\text{inv} = \frac{1}{\sqrt{\frac{1}{128}\sum_{d=0}^{127} x_d^2 + \varepsilon}}, \qquad n_d = x_d \cdot \text{inv} \cdot \gamma_d$$
$$\phi_i = \text{positions}[w, b] \cdot \theta^{-2i/128}, \quad i \in [0, 64)$$
$$\text{out}_i = \text{RN\_BF16}(n_i \cos\phi_i - n_{i+64}\sin\phi_i), \qquad \text{out}_{i+64} = \text{RN\_BF16}(n_{i+64}\cos\phi_i + n_i\sin\phi_i)$$

#### 3.4.4 Numerical Acceptance Criteria
- Independent FP64 full-formula reference (covering `theta=1e6` and large positions such as `1,048,560`, non-16B 4B-only alignment, shared `q/k` norm weights, and Graph replay with dynamic `positions`).

#### 3.4.5 RTX 5090 Roofline Theoretical Analysis
Logical bytes $B(B_{\text{batch}}, W) = 4 \cdot 128 \cdot (24 + 8) \cdot B_{\text{batch}} W + 512 + 4 B_{\text{batch}} W = 16{,}388 \cdot B_{\text{batch}} W + 512$:

| `(B, W)` (`T=B×W`) | Logical Bytes | BW Bound Peak / Sust (µs) | Dominant Regime |
|---|---:|---:|---|
| `(1, 8)` (`T=8`) | 0.132 MB | 0.073 / 0.079 | Pure launch latency |
| `(4, 8)` (`T=32`) | 0.525 MB | 0.293 / 0.313 | Launch-latency bound |
| `(8, 8)` (`T=64`) | 1.049 MB | 0.586 / 0.627 | Launch + BW |
| `(16, 8)` (`T=128`) | 2.098 MB | 1.171 / 1.253 | BW emerging |
| `(32, 8)` (`T=256`) | 4.196 MB | **2.341 / 2.506** | BW-bound |
| `(64, 16)` (`T=1024`) | 16.782 MB | **9.365 / 10.022** | Pure BW-bound |

#### 3.4.6 Target Peak Performance and Tuning Requirements
- **Power-of-2 geometry advantage**: Total head count `24 + 8 = 32` exactly divides `HeadsPerBlock ∈ {4, 8, 16, 32}` (avoiding the `HeadsPerBlock=20` divisibility constraint of the existing `(32, 8)=40` head configuration). Benchmark across `T=8..1024` on RTX 5090 (170 SMs) to select optimal `(HeadsPerBlock, LanesPerHead ∈ {16, 32})`, and share `sin/cos` angle computation within each token (eliminating 32× redundant `sincosf` calls).
- **Target Performance (RTX 5090 Graph Body)**:
  - `(1, 8)`: Warm/Cold **`≤ 2.5–3.2 µs`**;
  - `(32, 8)` (4.20 MB Cold): **`≤ 4.2 µs`** (effective BW ≥ 1,000 GB/s);
  - `(64, 16)` (16.78 MB Cold): **`≤ 12.0 µs`** (effective BW **≥ 1,400 GB/s**, ≥ 84% sustained BW).
- **Benchmark**: extend [`bench/ops/rmsnorm_rope_bench.cu`](../../bench/ops/rmsnorm_rope_bench.cu) to support `--query-heads 24 --key-heads 8` and `theta=1e6`.

---

### E5 · `rmsnorm_pack_tail` (DSpark `H=2304` Tail-Column Packed Normalization)

#### 3.5.1 Current Gaps
- [`src/ops/normalization/rmsnorm/pack_tail.cu`](../../src/ops/normalization/rmsnorm/pack_tail.cu#L116) only supports `H ∈ {4096, 5120}`, and `static_assert((Hidden / 2) % kBlock == 0)` requires `kBlock` to divide `Hidden / 2` (for `H=2304`, `Hidden / 2 = 1152 = 9 × 128`).

#### 3.5.2 Public Interface and Input/Output Contract
Reuse [`include/ninfer/ops/rmsnorm_pack_tail.h`](../../include/ninfer/ops/rmsnorm_pack_tail.h), extending support to `D = 2304`:
```cpp
void rmsnorm_pack_tail(const Tensor& input, const Tensor& weight, float epsilon,
                       Tensor& output, CudaExecutionView execution);
```
- **Inputs**: `input` contiguous 16B-aligned Device `BF16 [2304, W, B]` (`W ∈ [2, 16]`, `B >= 1`); `weight` contiguous 16B-aligned Device `BF16 [2304]` (direct multiplier); `epsilon > 0` finite (`1e-6f`).
- **Output**: `output` contiguous 16B-aligned Device `BF16 [2304, g*B]` (`1 <= g < W`; in DSpark, `W=8, g=7`).
- **Contract**: Must never read anchor column `input[:, 0, b]`; all three tensors are pairwise disjoint; zero workspace, supports CUDA Graph replay.

#### 3.5.3 Exact Algorithmic Definition
For each $b \in [0, B)$ and $i \in [1, g]$:
$$\text{output}[d, g \cdot b + i - 1] = \text{RN\_BF16}\!\left(\text{FP32}(\text{input}[d, i, b]) \cdot \text{FP32}(\text{weight}[d]) \cdot \left(\frac{1}{2304}\sum_{j=0}^{2303} \text{FP32}(\text{input}[j, i, b])^2 + \varepsilon\right)^{-1/2}\right)$$

#### 3.5.4 Numerical Acceptance Criteria
- Independent FP64 reference; fill anchor column `input[:, 0, b]` with NaN/Inf to verify it is never read; cover partial tail truncation `g < W - 1`, `B = 1..64`, and Graph replay.

#### 3.5.5 RTX 5090 Roofline Theoretical Analysis
Logical bytes $B(B_{\text{batch}}, g) = 2304 \cdot (4 \cdot g \cdot B_{\text{batch}} + 2)$ (4,608 B read + write per output column):

| `(B, W=8, g=7)` (`cols`) | Logical Bytes | BW Bound Peak / Sust (µs) | Dominant Regime |
|---|---:|---:|---|
| `(1, 8)` (`7`) | 0.069 MB | 0.039 / 0.041 | Pure launch latency |
| `(4, 8)` (`28`) | 0.263 MB | 0.147 / 0.157 | Pure launch latency |
| `(8, 8)` (`56`) | 0.521 MB | 0.291 / 0.311 | Launch-latency bound |
| `(32, 8)` (`224`) | 2.069 MB | 1.155 / 1.236 | Launch + BW |
| `(64, 8)` (`448`) | 4.133 MB | **2.307 / 2.468** | BW-bound |
| `(256, 8)` (`1792`) | 16.519 MB | **9.218 / 9.865** | Pure BW-bound |

#### 3.5.6 Target Peak Performance and Tuning Requirements
- **128-bit vectorization and exact divisibility**: `2304` BF16 elements equal exactly **`288` 128-bit `uint4` vectors** (`288 = 9 × 32 = 3 × 96 = 2 × 144`) or `1152` `bf162` pairs (`9 × 128`). Benchmark `uint4` 128-bit loads (e.g., `kBlock = 96` 3 warps × 3 `uint4`/thread, `kBlock = 144`, `kBlock = 288` 9 warps × 1 `uint4`/thread) against `bf162` `kBlock = 128`, selecting the lowest-latency, highest-bandwidth implementation on RTX 5090.
- **Target Performance (RTX 5090 Graph Body)**:
  - `(1, 8)` / `(4, 8)`: Warm/Cold **`≤ 2.2–2.8 µs`**;
  - `(64, 8)` (4.13 MB Cold): **`≤ 4.0 µs`**;
  - `(256, 8)` (16.52 MB Cold): **`≤ 11.5 µs`** (effective BW **≥ 1,430 GB/s**, ≥ 85% sustained BW).
- **Benchmark**: extend [`bench/ops/rmsnorm_pack_tail_bench.cu`](../../bench/ops/rmsnorm_pack_tail_bench.cu) to support `--hidden 2304`.

---

### E6 · `sliding_window_attention` (DSpark L0/L2 Non-Causal Sliding Window Attention)

#### 3.6.1 Current Gaps
- [`src/ops/softmax_attention/sliding_window/sliding_window_attention.cpp`](../../src/ops/softmax_attention/sliding_window/sliding_window_attention.cpp#L22-L30) only allows `(32, 8)/W∈{2048, 4096}` and `(16, 4)/W=2048`.
- [`src/ops/softmax_attention/kernels/context_query/kernel.cuh`](../../src/ops/softmax_attention/kernels/context_query/kernel.cuh#L19-L21) hardcodes `kContextQueryGroup = 4`, whereas DSpark geometry is **`(Hq=24, Hkv=8, G=3), D=128, window=1024`**.

#### 3.6.2 Public Interface and Input/Output Contract
Reuse [`include/ninfer/ops/sliding_window_attention.h`](../../include/ninfer/ops/sliding_window_attention.h), adding `(Hq=24, Hkv=8), D=128, window=1024` to the contract:
```cpp
OpGraphProfile sliding_window_attention_graph_profile(AttentionHeadGeometry geometry,
    std::uint32_t window, ContextBucket bucket, std::int32_t batch_size, std::int32_t tokens);
std::size_t sliding_window_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
    std::uint32_t window, ContextBucketRange buckets, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens);
void sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
    const Tensor& positions, const Tensor& valid_columns, AttentionHeadGeometry geometry,
    std::uint32_t window, float scale, const ConstCyclicKVCacheLayerView& context,
    ContextBucket bucket, MemoryArena& workspace, Tensor& out, CudaExecutionView execution);
```
- **Inputs**: `q` `BF16 [128, 24, T, B]`, `query_k / query_v` `BF16 [128, 8, T, B]` (`T ∈ [1, 16], B >= 1`); `positions` `I32 [T, B]`; `valid_columns` `I32 [B]` (`0 <= valid_columns[b] <= T`); `scale = 1/√128`; read-only `ConstCyclicKVCacheLayerView` (`capacity=1024, padded_capacity>=1024`, BF16 K / FP16 V); `bucket ∈ [K2, M1]`.
- **Output**: `out` `BF16 [128, 24, T, B]`; rows with `valid_columns[b] == 0` do not read `positions / offsets / context` and write zeros; tail columns `t >= valid_columns[b]` write zeros.
- **Graph Profile**: Follows the contract that equal `OpGraphProfile` allows slice reuse inside a flat CUDA Graph (and when `window=1024`, all `bucket >= K2` may share the same profile).

#### 3.6.3 Exact Algorithmic Definition
For each active row $b$ (`V = valid_columns[b] > 0`), let base position $p_0 = \text{positions}[0, b]$; the visible history key set is $C_b(q_t) = \{k \in [0, p_0) : k \ge \text{positions}[t, b] - 1023\}$ (reading BF16 K and FP16 V from cyclic slot `k & 1023`), combined with all live query keys in the current block $Q_b = \{0, \dots, V - 1\}$ (**non-causal full visibility**, without masking future intra-block tokens):
$$\text{out}[:, h, t, b] = \text{RN\_BF16}\!\left(\sum_{j \in C_b(q_t) \cup Q_b} \text{softmax}_j\!\left(\frac{q_{t, h} \cdot k_{j, \lfloor h/3 \rfloor}}{\sqrt{128}}\right) v_{j, \lfloor h/3 \rfloor}\right)$$

#### 3.6.4 Numerical Acceptance Criteria
- Independent FP64 reference (verifying symmetric sliding-window cutoff boundary `p - 1023`, wraparound across `1024` boundary, empty history `p0 = 0`, short history `< 1024`, long history `> 1024`, `valid_columns = 0` / partial valid / `T = 1..16`, multi-batch heterogeneous lengths `skewed-1long / staggered / with-inert`, Graph replay, and workspace high watermark).

#### 3.6.5 RTX 5090 Roofline Theoretical Analysis
Logical bytes (visible history $L_{\text{vis}} = \min(L_{\text{ctx}}, 1023)$, reading $2 \times 2 \times 128 \times 8 = 4{,}096\text{ B}$ per history token, plus $16{,}384 \cdot T B$ for Q/qK/qV/O reads/writes); useful FLOPs $F = 4 \cdot 24 \cdot 128 \cdot T (L_{\text{vis}} + T) B$:

| `(B, T, L_ctx)` | Useful Bytes (MB) | Useful FLOPs (GF) | AI (F/B) | BW Bound Peak / Sust (µs) | BF16 Compute Bound (µs) | Ideal Roofline Bound (µs) |
|---|---:|---:|---:|---:|---:|---:|
| `(1, 8, 128)` | 0.66 | 0.013 | 20.4 | 0.37 / 0.39 | 0.06 | **0.37** |
| **`(1, 8, 1024)`** | **4.32** | **0.101** | **23.5** | **2.41 / 2.58** | **0.48** | **2.41** |
| `(4, 8, 1024)` | 17.29 | 0.405 | 23.5 | 9.65 / 10.32 | 1.94 | **9.65** |
| **`(8, 8, 1024)`** | **34.57** | **0.811** | **23.5** | **19.29 / 20.65** | **3.87** | **19.29** |
| `(16, 8, 1024)` | 69.14 | 1.622 | 23.5 | 38.58 / 41.29 | 7.74 | **38.58** |
| `(1, 16, 1024)` | 4.45 | 0.204 | 45.9 | 2.48 / 2.66 | 0.98 | **2.48** |
| `(8, 16, 1024)` | 35.62 | 1.634 | 45.9 | 19.88 / 21.27 | 7.80 | **19.88** |

#### 3.6.6 Target Peak Performance and Tuning Requirements
- **Template-generalize `Group = 3`**: Templatize `kContextQueryGroup` in `context_query/kernel.cuh` to `Group ∈ {3, 4}`, packing $G \cdot T$ rows cleanly into `m16n8k16` MMA (key point `T=8`: $3 \times 8 = 24$ rows → 2 `M=16` tiles; zero out-of-bounds writes on invalid rows).
- **RTX 5090 170-SM Split-KV Tuning**: `W=1024` has only `32` 32-token tiles per KV head (`8 × 32 = 256` tiles total at `B=1`). Empirically determine `splits`, `KeyBlock ∈ {32, 64}`, `reduce_warps ∈ {1, 4}`, and `Direct` vs `SplitKv` crossover on RTX 5090 (avoiding empty splits beyond active tiles at `B=1`, or excessive partial writebacks and reduce traffic at `B>=8`).
- **Target Performance (RTX 5090 Cold Graph Body)**:
  - `(1, 8, 1024)` (4.32 MB, DSpark single-request full-window hot path): target **`≤ 6.5–7.5 µs`** (including split + reduce two-kernel launches);
  - `(4, 8, 1024)` (17.29 MB): target **`≤ 14.0–15.5 µs`** (≥ 67–73% sustained BW);
  - `(8, 8, 1024)` (34.57 MB): target **`≤ 25.0–27.0 µs`** (≥ 76–82% sustained BW);
  - `(16, 8, 1024)` (69.14 MB): target **`≤ 48.0–51.0 µs`** (≥ 81–86% sustained BW).
- **Benchmark**: extend [`bench/ops/sliding_window_attention_bench.cu`](../../bench/ops/sliding_window_attention_bench.cu) to support `--query-heads 24 --kv-heads 8 --window 1024`.

---

### E7 · `context_softmax_attention` (DSpark L1 Non-Causal Global PagedKV Attention)

#### 3.7.1 Current Gaps
- [`src/ops/softmax_attention/dense/context/context_softmax_attention.cpp`](../../src/ops/softmax_attention/dense/context/context_softmax_attention.cpp#L19-L28) hardcodes `kQHeads = 32, kKVHeads = 8`, and [`plan.h`](../../src/ops/softmax_attention/dense/context/plan.h#L7) caps the max context bucket at `kContextAttentionMaxBucket = ContextBucket::K256`. DSpark Layer 1 geometry is **`(Hq=24, Hkv=8, G=3), D=128`**, and the Inkling-2-Mini architecture supports up to `1M` max context (initial RTX 5090 BF16 KV deployment covers up to 256K; loosening the bucket check to `M1` is recommended to remove artificial long-context caps).

#### 3.7.2 Public Interface and Input/Output Contract
Reuse [`include/ninfer/ops/softmax_attention.h`](../../include/ninfer/ops/softmax_attention.h#L156-L181), registering geometry `(Hq=24, Hkv=8), D=128`:
```cpp
OpGraphProfile context_softmax_attention_graph_profile(AttentionHeadGeometry geometry,
    ContextBucket bucket, std::int32_t batch_size, std::int32_t tokens);
std::size_t context_softmax_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
    ContextBucketRange buckets, std::int32_t batch_size,
    std::int32_t min_tokens, std::int32_t max_tokens);
void context_softmax_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
    const Tensor& context_lengths, const Tensor& valid_columns, const Tensor& table_rows,
    AttentionHeadGeometry geometry, float scale, const ConstPagedKVBatchLayerView& context,
    ContextBucket bucket, MemoryArena& workspace, Tensor& out, CudaExecutionView execution);
```
- **Inputs**: `q` `BF16 [128, 24, T, B]`, `query_k / query_v` `BF16 [128, 8, T, B]` (`T ∈ [1, 16], B >= 1`); `context_lengths / valid_columns / table_rows` Device `I32 [B]`; read-only `ConstPagedKVBatchLayerView` (`KvCacheStorage::BFloat16`, `head_dim=128, num_kv_heads=8, page_tokens=64`, BF16 K / FP16 V); `scale = 1/√128`.
- **Output**: `out` `BF16 [128, 24, T, B]`; inactive rows / invalid tail columns write zeros and do not access page tables or history KV.

#### 3.7.3 Exact Algorithmic Definition
For each active row $b$ (`V = valid_columns[b] > 0`), the visible history key set is all committed history mapped via `table_rows[b]`, $C_b = [0, L_b)$ ($L_b = \text{context\_lengths}[b]$), concatenated with all live query keys in the current block $Q_b = [0, V)$ (**non-causal full visibility**):
$$\text{out}[:, h, t, b] = \text{RN\_BF16}\!\left(\sum_{j \in C_b \cup Q_b} \text{softmax}_j\!\left(\frac{q_{t, h} \cdot k_{j, \lfloor h/3 \rfloor}}{\sqrt{128}}\right) v_{j, \lfloor h/3 \rfloor}\right)$$

#### 3.7.4 Numerical Acceptance Criteria
- Independent FP64 reference (covering `L = 0, 1, 63, 64, 65, 2048, 32768, 262144`, non-contiguous shuffled page tables, shared prefixes and cross-mapped `table_rows`, heterogeneous-length mixed batches, `valid_columns = 0`, `OpGraphProfile` equivalence across buckets, and Graph replay).

#### 3.7.5 RTX 5090 Roofline Theoretical Analysis
Logical bytes $B = 4{,}096 \cdot L_{\text{ctx}} \cdot B_{\text{batch}} + 16{,}384 \cdot T \cdot B_{\text{batch}}$; useful FLOPs $F = 4 \cdot 24 \cdot 128 \cdot T (L_{\text{ctx}} + T) B_{\text{batch}}$:

| `(B, T, L_ctx)` | Useful Bytes (MB) | Useful FLOPs (GF) | AI (F/B) | BW Bound Peak / Sust (µs) | BF16 Compute Bound (µs) | Ideal Roofline Bound (µs) |
|---|---:|---:|---:|---:|---:|---:|
| `(1, 8, 2048)` | 8.52 | 0.20 | 23.7 | 4.75 / 5.09 | 0.96 | **4.75** |
| `(1, 8, 8192)` | 33.69 | 0.81 | 23.9 | 18.80 / 20.12 | 3.85 | **18.80** |
| **`(1, 8, 32768)`** | **134.35** | **3.22** | **24.0** | **74.97 / 80.23** | **15.38** | **74.97** |
| **`(1, 8, 131072)`** | **537.00** | **12.89** | **24.0** | **299.67 / 320.69** | **61.51** | **299.67** |
| `(1, 8, 262144)` | 1073.87 | 25.77 | 24.0 | 599.26 / 641.31 | 123.01 | **599.26** |
| `(4, 8, 32768)` | 537.40 | 12.89 | 24.0 | 299.89 / 320.93 | 61.52 | **299.89** |
| `(8, 8, 32768)` | 1074.79 | 25.78 | 24.0 | 599.77 / 641.86 | 123.04 | **599.77** |
| `(1, 16, 131072)` | 537.13 | 25.77 | 48.0 | 299.74 / 320.77 | 123.02 | **299.74** |

#### 3.7.6 Target Peak Performance and Tuning Requirements
- Shares the templatized `Group = 3` `context_query` MMA kernel with `E6`, and retunes `split_capacity` and `KeyBlock ∈ {32, 64}` per `(ContextBucket, B, T)` for **RTX 5090 (170 SMs)** (note that at `B=1, L=32K..262K`, `Hkv=8` requires sufficient `splits` such as `32..64` so `8 × splits ≥ 256` saturates all 170 SMs, whereas at `B>=4`, `splits` should converge downward to suppress partial R/W and reduce overhead).
- **Target Performance (RTX 5090 Cold Graph Body)**:
  - `(1, 8, 8192)` (33.69 MB): target **`≤ 25.0 µs`** (≥ 80% sustained BW);
  - `(1, 8, 32768)` (134.35 MB): target **`≤ 92.0 µs`** (effective BW **≥ 1,460 GB/s**, ≥ 87% sustained BW);
  - `(1, 8, 131072)` / `(1, 8, 262144)`: effective BW **≥ 1,500–1,560 GB/s** (**≥ 90–93% of sustained read BW peak**, `131072` **`≤ 355 µs`**, `262144` **`≤ 705 µs`**);
  - `(4, 8, 32768)` / `(8, 8, 32768)`: also achieve **≥ 90% sustained BW**.
- **Benchmark**: extend [`bench/ops/context_softmax_attention_bench.cu`](../../bench/ops/context_softmax_attention_bench.cu) to support `--query-heads 24 --kv-heads 8` (and multi-bucket up to `M1`).

---

### E8 · `speculative_accept_sparse_drafts` (DSpark Sparse Stochastic Proposal Acceptance)

#### 3.8.1 Current Gaps
- [`src/ops/sampling/acceptance/sparse_drafts/entry.cpp`](../../src/ops/sampling/acceptance/sparse_drafts/entry.cpp#L10-L12) hardcodes `kSparseTokenDomain = 248077` and `kSparsePhysicalRows = 248320`. The underlying [`launch.cu`](../../src/ops/sampling/acceptance/sparse_drafts/launch.cu) and [`plan.h`](../../src/ops/sampling/acceptance/sparse_drafts/plan.h) are already parameterized on `token_domain` and `logits.ne[0]`, but the domain restriction must be lifted to support Inkling-2-Mini's **`token_domain = 200058, physical_rows = 200064`** (generalizing directly to arbitrary valid `1 <= token_domain <= physical_rows`, consistent with `speculative_accept_greedy_drafts`) and tuning `TopKSchedule` / `partial_tile` on RTX 5090 for `V=200058, W=8`.

#### 3.8.2 Public Interface and Input/Output Contract
Reuse [`include/ninfer/ops/speculative_accept.h`](../../include/ninfer/ops/speculative_accept.h#L61-L102), updating contract comments to remove the single-point `248077/248320` restriction:
```cpp
std::size_t speculative_accept_sparse_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, SpeculativeAcceptExecutionEnvelope envelope,
    std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);
void speculative_accept_sparse_drafts(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q,
    const Tensor& current_extents, const Tensor& base_positions,
    Tensor& licensed_tokens, Tensor& licensed_counts, std::int32_t token_domain,
    const SamplingConfig* configs, SpeculativeAcceptExecutionEnvelope envelope,
    const Tensor& live_rows, MemoryArena& workspace, CudaExecutionView execution);
```
- **Inputs**: `logits` `BF16 [physical_rows, W, B]` (Inkling-2-Mini uses `[200064, 8, B]`, post-`softcap_30`; only `[0, 200058)` participates); `target_tokens` `I32 [W, B]`; `drafts` strided `I32 [D, B]` (`D ∈ [1, 15], W ∈ [2, 16]`, DSpark main path `D=7, W=8`); `candidate_ids` `I32 [16, D, B]`, `proposal_q` `FP32 [16, D, B]`; `current_extents / base_positions` `I32 [B]`; `configs` Device `SamplingConfig[B]`; optional `live_rows` `I32 [B]`.
- **Outputs**: `licensed_tokens` `I32 [W, B]` (accepted prefix + 1 correction/bonus token + zero-padded suffix), `licensed_counts` `I32 [B]` (`A + 1`, inactive rows write 0).
- **Envelope Contract**: `all_rows_greedy_without_penalties = true` takes the zero-workspace warp fast path; `false` supports arbitrary mixed greedy/stochastic/penalized/masked batches.

#### 3.8.3 Exact Algorithmic Definition
Identical to [`speculative_accept.h`](../../include/ninfer/ops/speculative_accept.h#L66-L93):
- Consumes only columns $0 \dots P$ ($P = \text{current\_extents}[b] \in [0, \min(D, W-1)]$); column $i$ applies presence/frequency penalties over prefix drafts `drafts[0:i, b]` and masks position $i$;
- Greedy rows (`temperature <= 0`): compares adjusted target argmax (tie-breaking toward smaller ID) against `drafts[i, b]`, outputting a correction token at the first mismatch or the bonus token if all are accepted;
- Stochastic rows (`temperature > 0`): executes `Top-K (<=20) → min_p → top_p` normalization on the target distribution to obtain $p_i$, accepts with probability $\min(1, p_i(d_i)/q_i(d_i))$, samples from $\text{normalize}(\max(p_i - q_i, 0))$ on the first rejection (falling back to $p_i$ if FP32 rounding leaves zero mass), and samples the bonus from $p_P$ if all are accepted; RNG key is `(seed, base_positions[b] + i + 1, purpose)`.

#### 3.8.4 Numerical Acceptance Criteria
- Independent FP64 reference (reusing the `tests/ops/sampling/accept_sparse.cpp` harness to add full `200058 / 200064` test cases covering raw-greedy, greedy with penalties/mask, mixed stochastic, zero-draft `extent=0`, inactive rows, boundary token ID `200057`, out-of-domain padding rows `200058..200063` filled with `+inf/NaN` verified never to participate, and Graph replay).

#### 3.8.5 RTX 5090 Roofline Theoretical Analysis
- Raw-greedy fast path: reads only `target_tokens / drafts / extents` (< 1 KB), purely launch-latency bound.
- General/stochastic path: primarily reads `logits` ($2 \cdot 200{,}058 \cdot W \cdot B$) and optional `token_counts` ($+4 \cdot 200{,}058 \cdot B$):

| `(B, W)` | Logits-Only Bytes / BW Bound Peak/Sust | With `token_counts` Bytes / BW Bound Peak | Dominant Regime |
|---|---:|---:|---|
| `(1, 8)` | 3.20 MB · **1.79 / 1.91 µs** | 4.00 MB · **2.23 µs** | Launch + reduction overhead |
| `(4, 8)` | 12.80 MB · **7.14 / 7.65 µs** | 16.00 MB · **8.93 µs** | BW-bound |
| **`(8, 8)`** | **25.61 MB · 14.29 / 15.29 µs** | **32.01 MB · 17.86 µs** | **BW-bound** |
| `(16, 8)` | 51.21 MB · **28.58 / 30.59 µs** | 64.02 MB · **35.72 µs** | Pure BW-bound |
| `(8, 16)` | 51.21 MB · **28.58 / 30.59 µs** | 57.62 MB · **32.15 µs** | Pure BW-bound |

#### 3.8.6 Target Peak Performance and Tuning Requirements
- Audit two-stage reduction efficiency on RTX 5090 for `partial_tile` (e.g., `2048 / 4096 / 8192`) and `TopKSchedule` at `V = 200058` (`200058 / 4096 = 49` partial blocks, yielding `49 × 8 = 392` CTAs at `B=1, W=8`, saturating RTX 5090's 170 SMs).
- **Target Performance (RTX 5090 Cold Graph Body)**:
  - Raw-greedy path (`B=1..16, W=8`): **`≤ 2.5–3.2 µs`**;
  - General/stochastic path: `(1, 8)` **`≤ 7.5–9.0 µs`**; `(4, 8)` **`≤ 12.5 µs`**; `(8, 8)` **`≤ 20.0–22.0 µs`** (≥ 72–78% sustained BW); `(16, 8)` **`≤ 37.0–40.0 µs`** (≥ 78–83% sustained BW).
- **Benchmark**: extend [`bench/ops/sampling_select_bench.cu`](../../bench/ops/sampling_select_bench.cu) to support `--token-domain 200058 --physical-rows 200064 --drafts 7`.

---

### E9 · `rope_2d_interleaved` (Vision 23-Layer ViT, Pairwise Interleaved `[W, H]` 2D RoPE)

#### 3.9.1 Current Gaps
- The existing Vision 2D mode in [`include/ninfer/ops/rope.h`](../../include/ninfer/ops/rope.h#L9-L24) performs **NeoX split-half** rotation with **`[H, W]`** axis order (first 32 dims use axis 0 = H, last 32 dims use axis 1 = W).
- Inkling-2-Mini Vision (`Inkling2VisionRotaryEmbedding` + `apply_rotary_pos_emb_vision`) uses a completely different rotation definition: **Pairwise Interleaved** (adjacent even-odd pairs `(x[2p], x[2p+1])`) with reversed axis order **`[W, H]`** (first 32 dims use W, last 32 dims use H). To avoid silent semantic confusion, add an explicit independent entry point `rope_2d_interleaved` in [`rope.h`](../../include/ninfer/ops/rope.h).

#### 3.9.2 Public Interface and Input/Output Contract
Add independent public entry points in [`include/ninfer/ops/rope.h`](../../include/ninfer/ops/rope.h):
```cpp
/**
 * Applies full-head pairwise-interleaved 2-D Vision RoPE in place with [W, H] feature order.
 * positions is contiguous Device I32 [N, 2] with axis 0 = height (h) and axis 1 = width (w).
 * q, k are BF16 [D, H, N] (registered D=64, positive H, optional padded token stride >= D*H*2).
 */
void rope_2d_interleaved(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                         CudaExecutionView execution);
void rope_2d_interleaved(const Tensor& positions, float theta, Tensor& x,
                         CudaExecutionView execution);
```
- **Inputs/Outputs**:
  - `positions`: contiguous Device `I32 [N, 2]` (`positions[t]` is row coordinate `h_t`, `positions[N + t]` is column coordinate `w_t`, 100% consistent with the existing `[N, 2]` two-axis contiguous storage convention in `rope.h` / `rmsnorm_rope.h`; CLS token coordinate `(0, 0)` naturally undergoes identity transform).
  - `q, k` (or single tensor `x`): Device `BF16 [64, H, N]` (`H = 16` in Inkling-2-Mini), contiguous in feature and head dimensions with optional outer token stride padding (BF16-aligned; fast path requires 4B/16B alignment), overwritten in-place with untouched padding preserved bitwise; `q`, `k`, and `positions` pairwise disjoint; `theta > 0` finite (Inkling-2-Mini default `10000.0f`); `N == 0` performs no device work; zero workspace, supports CUDA Graph replay.

#### 3.9.3 Exact Algorithmic Definition
Let `D = 64`, `spatial_dim = D / 2 = 32`. For each token $t \in [0, N)$, each head, and each adjacent even-odd pair $p \in [0, 32)$:
- Inverse frequencies and angles (**first 16 pairs use width `w_t = positions[N + t]`, last 16 pairs use height `h_t = positions[t]`**):
  $$\phi_p(t) = \begin{cases} w_t \cdot \theta^{-2p / 32}, & 0 \le p < 16 \\ h_t \cdot \theta^{-2(p - 16) / 32}, & 16 \le p < 32 \end{cases}$$
- Pairwise rotation (FP32 arithmetic, single RN_BF16 writeback):
  $$y[2p] = \text{RN\_BF16}\!\big(x[2p]\cos\phi_p - x[2p+1]\sin\phi_p\big)$$
  $$y[2p+1] = \text{RN\_BF16}\!\big(x[2p+1]\cos\phi_p + x[2p]\sin\phi_p\big)$$

#### 3.9.4 Numerical Acceptance Criteria
- Independent FP64 exact-formula reference, specifically verifying:
  1. `[W, H]` axis order and pairwise adjacent rotation direction under asymmetric coordinates `h ≠ w` (explicitly verifying no confusion with NeoX split-half);
  2. Exact identity on CLS token `(0, 0)`;
  3. Bitwise preservation of padding bytes under padded token stride;
  4. `N = 0, 1, 7, 65, 257, 4096` with paired/single-tensor overloads, non-16B-aligned fallback, and Graph replay.

#### 3.9.5 RTX 5090 Roofline Theoretical Analysis
Paired overload (`Q + K`, `H = 16, D = 64`) logical bytes $B(N) = 4 \cdot 2 \cdot 16 \cdot 64 \cdot N + 8 N = 8{,}200\,N$:

| `N` (patches, incl. CLS) | Logical Bytes | BW Bound Peak / Sust (µs) | Dominant Regime |
|---:|---:|---:|---|
| 64 | 0.52 MB | 0.29 / 0.31 | Launch-latency bound |
| 256 | 2.10 MB | 1.17 / 1.25 | Launch + BW |
| 1024 | 8.40 MB | **4.69 / 5.01** | BW-bound |
| **4096** (single 1280×1280 image) | **33.59 MB** | **18.74 / 20.06** | **Pure BW-bound** |
| 16384 (4-image batch) | 134.35 MB | **74.97 / 80.23** | Pure BW-bound |

#### 3.9.6 Target Peak Performance and Tuning Requirements
- **Natural hardware affinity**: Each rotation pair `(x[2p], x[2p+1])` sits in **one 32-bit `__nv_bfloat162`**, so 4 consecutive pairs form a **128-bit `uint4`**! When `q/k` and their strides are 16B-aligned, **8 threads coalesce-load an entire `D=64` head in 128-bit loads** (1 warp handles 4 heads), computing the 32 `sincosf` values once per CTA in shared memory (256 B) and reusing them across `Q(16) + K(16) = 32` heads—achieving zero striding, minimal register pressure, and full-bandwidth writeback.
- **Target Performance (RTX 5090 Cold Graph Body)**:
  - `N = 256` (2.10 MB): **`≤ 3.5 µs`**;
  - `N = 1024` (8.40 MB): **`≤ 6.5 µs`** (≥ 77% sustained BW);
  - `N = 4096` (33.59 MB): **`≤ 22.0–23.0 µs`** (effective BW **≥ 1,460–1,525 GB/s**, **≥ 87–91% sustained BW**);
  - `N = 16384` (134.35 MB): **`≤ 86.0–89.0 µs`** (effective BW **≥ 1,500–1,560 GB/s**, **≥ 90–93% sustained BW**).
- **Benchmark**: extend [`bench/ops/axial_rope_bench.cu`](../../bench/ops/axial_rope_bench.cu) to support `--op rope-interleaved` (`N ∈ {64, 256, 1024, 4096, 16384}`).

---

## 4. Definition of Done (DoD) and Implementation Conventions

1. **Per-unit independent delivery**: Each op (with `E2` recommended to split into two independent units: `E2a: SoftcappedSwiGLU contract + NVFP4_MUL RTX 5090` and `E2b: MXFP8 RTX 5090`, and the rest as 1 unit each or tightly coupled within the same op family) independently completes: contract → independent FP64 unit tests → full candidate-family empirical tuning → production selector convergence → full regression verification → independent Conventional Commit.
2. **No pre-set threshold audit**: During code review, explicitly verify that selector boundaries for `E2` (`NVFP4_MUL` `AllowA4` and `MXFP8` `AllowA8`) are backed by RTX 5090 Cold/Warm empirical CSV curve evidence; unsubstantiated magic-number thresholds are strictly prohibited.
3. **Verification and Roofline report**: Each unit passes all relevant `ctest` suites (including zero regression on existing geometries), and its acceptance record truthfully reports RTX 5090 Cold/Warm Graph Body median latency, effective GB/s, useful TFLOP/s, and Roofline utilization relative to [`bench/common/roofline.h`](../../bench/common/roofline.h).
