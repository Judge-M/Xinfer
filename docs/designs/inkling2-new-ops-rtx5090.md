# Inkling-2-Mini RTX 5090 Net-New Op Architecture, Interface Contracts, and Roofline Performance Specification (N1–N8)

> [!NOTE]
> **Scope Statement**: This document freezes the public C++ declarations, exact mathematical semantics, memory/aliasing/state/CUDA Graph contracts, independent FP64 verification references, RTX 5090 peak Roofline targets, and anti-bench-overfitting invariants for the **8 net-new op families (`N1`–`N8`)** required on **RTX 5090 (`SM120a`)** for `thinkingmachines/Inkling-2-Mini` (Main Decoder + 3-pass Loop Core + DSpark `mtp.safetensors` + Vision `model.visual`).
>
> **KV Cache Precision Requirements**: Main Attention (`N4a` + `N4b`) supports both **`KvCacheStorage::BFloat16` (BF16 K + FP16 V) and `KvCacheStorage::Fp8E4m3fnGroup128Ue8m0` (1-byte UE8M0 scale + E4M3FN codes per 128 dims, without Hadamard transform)** across both **Full Attention (`PagedKVBatchLayerView`)** and **Sliding Window Attention (`CyclicKVCacheLayerView`)**.

---

## 1. Global Hardware Reference and Engineering Invariants

### 1.1 Authoritative RTX 5090 (`SM120a`) Roofline Reference

Uniformly uses the RTX 5090 (170 SMs, 32 GiB GDDR7, 96 MiB L2) baseline values maintained in [`bench/common/roofline.h`](../../bench/common/roofline.h):

| Metric | Value | Purpose |
|---|---:|---|
| Theoretical peak memory bandwidth `memory_gbs` | **1,792.0 GB/s** | Theoretical lower bound `bytes / 1792.0e3` (µs) |
| Measured sustained read bandwidth `sustained_read_gbs` | **1,674.5 GB/s** | True physical ceiling for bandwidth-bound ops (93.4% of peak) |
| BF16 Tensor Core (FP32 accum) `bf16_f32_tflops` | **209.5 TFLOP/s** | Prefill Relative Attention, Loop Message, Markov GEMM |
| FP8 Tensor Core (FP32 accum) `fp8_f32_tflops` | **419.0 TFLOP/s** | Reference |

### 1.2 Anti-Bench-Overfitting Invariants

> [!IMPORTANT]
> All kernels, dispatch tables, compile-time constants, and template parameters must strictly adhere to the following boundaries, and will be audited line-by-line in every cross-model review (`gpt-6.2-astra xhigh`) and lead Diff audit:

1. **Allowed model-architecture fixed profile dimensions** (bound to the checkpoint architecture and forming the registered public contract profiles):
   - Main/DSpark hidden dim `D = 2304`, Vision hidden dim `D = 1024` (while general kernels must not reject other valid `D`);
   - Attention geometry `(Hq = 24, Hkv = 8, G = 3, Dh = 128)`, `d_rel = 16`, `rel_extent = 1024`, `window = 1024`;
   - ShortConv kernel width `W_conv = 4` (state width `3`);
   - Loop Message rank `r = 64`; Markov Head rank `r = 256`.
2. **Strictly forbidden dynamic/benchmark dimension specialization** (any hardcoded branch, constant folding, or private fast path targeting any of the following values is treated as a **P0 blocking defect**):
   - Token count / batch size / sequence length (no equality branches such as `T == 1024`, `T == 4096`, `B == 8`, `kv_len == 32768`);
   - Vocabulary sizes and parameter values (no hardcoding `V == 200058` / `201024`, `softcap == 30.0f`, `N_stack == 3`, `D_steps == 7`);
   - Specific ragged segment topologies (no special paths for `4x256`, `1x4096`, or other benchmark segmentation patterns).
3. **Smooth dispatch principle**:
   - Where path switching exists based on runtime dimensions (e.g., Decode Vector vs Prefill TC MMA, single Split vs multi-Split-K), switching boundaries must be smooth range thresholds (determined empirically from hardware occupancy / Roofline crossover) with no single-point equality checks.
4. **Mandatory off-grid / odd-dimension verification and benchmark spot checks**:
   - Every op's CTest suite must include non-power-of-two, prime, odd, and boundary sizes: e.g., `T ∈ {1, 3, 7, 17, 63, 129, 509, 1021, 2053}`, `B ∈ {1, 3, 5, 13}`, `kv_len ∈ {1, 63, 64, 65, 1023, 1024, 1025, 4099, 16387}`, `V ∈ {1024, 32003, 200058, 201024}`, `softcap ∈ {15.0f, 30.0f, 50.0f}`, `N_stack ∈ {0, 1, 2, 3, 5, 7}`.
   - Benchmark validation for every op must compare standard grid points against adjacent off-grid points (e.g., `T=1021` vs `T=1024`, `kv_len=16387` vs `16384`) to confirm smooth performance without cliffs.

### 1.3 General Engineering and Code Quality Rules

- **Independent mathematical reference**: Every op test uses an independent FP64 (or contract-specified exact BF16 rounding boundary + FP64 accumulation) reference implementation; never validate a fused op by composing production ops. Test translation units follow `ninfer_op_oracle_options` (`-fno-fast-math -ffp-contract=off`).
- **Tensor layout convention**: Strictly follows Xinfer column-major (innermost `ne[0]` contiguous) layout with 16-byte vectorization alignment; all public entry points validate device ownership, dtype, shape, alignment, non-overlapping aliasing, and scalar parameter validity per `docs/maintainer/op-development.md`.
- **Zero hidden overhead**: All execution paths have zero hidden device allocations, zero host readbacks, zero local memory spills (verified via `cuobjdump --dump-resource-usage` showing `STACK: 0`, `LOCAL: 0`), zero new compiler warnings, and full CUDA Graph Capture/Replay support.

---

## 2. Overview and File Organization of the Eight Net-New Op Families

| ID | Op Family & Public Entry Points | Public Header | Source Directory | Parallel Wave | Core Bottleneck |
|---|---|---|---|---|---|
| **N1** | `block_attn_res` | `include/ninfer/ops/block_attn_res.h` | `src/ops/block_attn_res/` | Wave 1 (`W1-A`) | BW-bound (single-pass multi-query reuse eliminates `Q×` redundant reads) |
| **N2** | `short_conv_residual` + fused `short_conv_block_attn_res` | `include/ninfer/ops/short_conv.h` | `src/ops/short_conv/` | Wave 1 (`W1-A`) | Launch + BW-bound (eliminates 96 launches/token and intermediate writebacks) |
| **N3** | `loop_message_blend_rmsnorm` | `include/ninfer/ops/loop_message.h` | `src/ops/loop_message/` | Wave 1 (`W1-B`) | Small `T` BW + launch; large `T` BF16-TC + fusion eliminating writebacks |
| **N4a** | `relative_attention_prepare` (Full & SWA, BF16 & FP8 KV) | `include/ninfer/ops/relative_attention.h` | `src/ops/softmax_attention/relative/prepare/` | Wave 2 (`W2-A`) | BW + launch-bound (1 launch fuses K/V static/dynamic conv + KV write + Q/R + sink) |
| **N4b** | `relative_softmax_attention` (Full & SWA, BF16 & FP8 KV) | `include/ninfer/ops/relative_attention.h` | `src/ops/softmax_attention/relative/attention/` | Wave 2 (`W2-B`) | Decode BW-bound (halved by FP8); Prefill SM120a TC + on-chip rel bias |
| **N5** | `logit_softcap` (FP32 & BF16) | `include/ninfer/ops/logit_softcap.h` | `src/ops/elementwise/logit_softcap.cu` | Wave 1 (`W1-C`) | Pure BW-bound |
| **N6** | `weighted_sum_rmsnorm` | `include/ninfer/ops/weighted_sum_rmsnorm.h` | `src/ops/normalization/weighted_sum_rmsnorm.cu` | Wave 1 (`W1-C`) | Pure BW-bound |
| **N7** | `markov_rnn_context` / `markov_rnn_step` / `markov_logits_add_softcap` | `include/ninfer/ops/markov_head.h` | `src/ops/sampling/markov_head/` | Wave 1 (`W1-D`) | `step` launch-bound; `logits_add_softcap` pure BW (102 MB weights) |
| **N8** | `scaled_residual_add` / `scaled_residual_add_layer_norm` | `include/ninfer/ops/scaled_residual_add_layer_norm.h` | `src/ops/normalization/scaled_residual_add_layer_norm.cu` | Wave 1 (`W1-C`) | Pure BW-bound |

---

## 3. Detailed Contracts, Mathematical Definitions, and RTX 5090 Roofline Specifications

---

### N1 · `block_attn_res` (Block Attention Residual Mixing + Optional Output RMSNorm)

- **Public header**: `include/ninfer/ops/block_attn_res.h`
- **Source directory**: `src/ops/block_attn_res/` (`sources.cmake`, `entry.cpp`, `launch.cu`)
- **Test / Benchmark**: `tests/ops/block_attn_res/` (`ninfer_block_attn_res_test`), `bench/ops/block_attn_res_bench.cu` (`ninfer_block_attn_res_bench`)
- **Long-term extensibility**: Covers both Inkling-2-Mini (`query_scale = 1/sqrt(D)`, `normalize_values = true`, `Q ∈ {1, 3, 4}`) and Kimi K3 / general Block-AttnRes (`query_scale = 1.0f`, `normalize_values = false`, `Q = 1`).

#### 3.1.1 Public Declaration
```cpp
namespace ninfer::ops {

struct BlockAttnResParameters {
    float query_scale     = 1.0f;  // Finite positive; Inkling-2: 1/sqrt(D), Kimi K3: 1.0f
    float rms_eps         = 1e-6f; // Finite positive; source RMSNorm epsilon
    float norm_eps        = 1e-6f; // Finite positive; output RMSNorm epsilon (when norm_weight non-empty)
    bool normalize_values = true;  // true: mix normalized sources V_n=rms(x_n); false: raw x_n
};

/**
 * Block Attention Residual over N = N_stack + 1 sources per column m in [0, M):
 *   x_n[:, m]     = FP32(stack[:, m, n])                                    for n in [0, N_stack)
 *   x_{N_stack}   = FP32(partial[:, m]) + (addend ? FP32(addend[:, m]) : 0) (no intermediate BF16 cast)
 *   inv_rms[n]    = rsqrt((1 / D) * sum_d x_n[d, m]^2 + params.rms_eps)
 *   logit[q, n]   = params.query_scale * (sum_d queries[d, q] * x_n[d, m]) * inv_rms[n]
 *   prob[q, :]    = softmax(logit[q, :])
 *   weight[q, n]  = params.normalize_values ? prob[q, n] * inv_rms[n] : prob[q, n]
 *   mix[d, m, q]  = sum_{n=0..N_stack} weight[q, n] * x_n[d, m]             (FP32)
 *
 * Output boundary:
 *   - If norm_weight is empty: out is contiguous FP32 [D, M, Q] storing mix directly.
 *   - If norm_weight is non-empty (contiguous BF16 [D, Q]): out is contiguous BF16 [D, M, Q]:
 *       out[d, m, q] = RN_BF16(mix[d, m, q] * rsqrt((1/D)*sum_d mix[:,m,q]^2 + params.norm_eps)
 *                              * FP32(norm_weight[d, q])).
 *
 * Operand contract:
 *   - partial: contiguous BF16 [D, M], D > 0, M > 0.
 *   - stack: empty Tensor (N_stack = 0) or contiguous BF16 [D, M, N_stack], N_stack >= 1.
 *   - addend: empty Tensor or contiguous BF16 [D, M].
 *   - queries: contiguous FP32 [D, Q], Q >= 1.
 *   - norm_weight: empty Tensor or contiguous BF16 [D, Q].
 *   - out: contiguous (BF16 if norm_weight non-empty, else FP32) [D, M, Q], disjoint from all inputs.
 *   - All non-empty operands reside on execution.device(), 16B-aligned for D%8==0 (naturally aligned
 *     otherwise). Zero workspace, CUDA Graph capture/replay safe, no hidden allocations.
 */
void block_attn_res(const Tensor& stack, const Tensor& partial, const Tensor& addend,
                    const Tensor& queries, const Tensor& norm_weight,
                    const BlockAttnResParameters& params, Tensor& out,
                    CudaExecutionView execution);

} // namespace ninfer::ops
```

#### 3.1.2 Numerical Acceptance and RTX 5090 Roofline Targets
- **Independent reference**: FP64 column-wise accumulation for `sum_sq`, `dot`, `exp(logit - max)`, `mix`, and output `RMSNorm`; verify ULP / `rtol + atol` for BF16 outputs (≤1–2 BF16 ULP or normwise `<= 3e-3`) and normwise `<= 1e-5` for FP32 raw outputs.
- **Key architectural optimization**: Each CTA processes one or more token columns and **jointly evaluates all `Q` queries** (`Q ∈ {1, 3, 4}`); `inv_rms[n]` is shared across all `Q` queries, and `stack / partial / addend` are read from HBM **only once** (reducing HBM traffic by 2×–12× compared to per-query scans). For `D = 2304`, 256 threads hold only 9 FP32 registers per thread, enabling single-pass register/SMEM residency.
- **Roofline targets** (`D=2304, N_stack=3, has_addend=true`, logical bytes = `((N_stack + 2) * 2 + Q * out_elem) * D * M + queries/weights`):
  - `M=1, Q=1` (~37 KB): launch-latency bound, Cold **`≤ 4.0 µs`** (Warm `≤ 3.2 µs`);
  - `M=8, Q=3` (~260 KB): Cold **`≤ 5.5 µs`**;
  - `M=1024, Q=1` (28.3 MB, sustained lower bound 16.9 µs): **`≤ 20.0 µs`** (`≥ 85%` sust BW);
  - `M=4096, Q=3` (151.0 MB, sustained lower bound 90.2 µs): **`≤ 105.0 µs`** (`≥ 86%` sust BW);
  - `M=4096, Q=4, FP32 out` (`N_stack=1, no addend`, 113.2 MB, lower bound 67.6 µs): **`≤ 79.0 µs`** (`≥ 85%` sust BW).

---

### N2 · `short_conv` (Residual-Scaled Short Convolution + Fused `short_conv_block_attn_res`)

- **Public header**: `include/ninfer/ops/short_conv.h`
- **Source directory**: `src/ops/short_conv/` (`sources.cmake`, `entry.cpp`, `launch.cu`, `fused_attn_res.cu`)
- **Test / Benchmark**: `tests/ops/short_conv/` (`ninfer_short_conv_test`), `bench/ops/short_conv_bench.cu` (`ninfer_short_conv_bench`)
- **Design purpose**: Covers the Main Decoder's 48 logical layers × 2 sublayers (Attn + MLP) = **96 calls/token** of hidden-stream short convolution, supporting:
  1. Standalone `short_conv_residual` (unfused or tail updates);
  2. Deeply fused `short_conv_block_attn_res` (single kernel performing short conv + state update + optional residual update + `conv_out` store + consuming `conv_out` directly on-chip for the next sublayer's `block_attn_res`, eliminating 96 kernel launches/token and HBM re-reads of `conv_out`);
  3. Full support for **Batched Direct (`StateFieldView`)** (Decode `W=1`), **Batched Snapshot (`Tensor& snapshots`)** (DSpark Speculative Verify `W=2..16`), and **`RaggedSequenceView` Packed Prefill** (`N >= 1, S >= 1`).

#### 3.2.1 Public Declaration
```cpp
namespace ninfer::ops {

/**
 * Residual-scaled causal depthwise width-4 convolution (oldest tap first):
 *   For sequence window u[c, -3..-1] = state_in[c, 0..2], u[c, t] = x[c, t] for t >= 0:
 *     y_conv[c, t] = RN_BF16((sum_{k=0..3} FP32(weight[c, k]) * FP32(u[c, t - 3 + k])
 *                             + FP32(u[c, t])) * (1.0f / sqrtf(5.0f)))
 *   Optional residual update (matching Inkling-2 reference order):
 *     - If addend is empty (residual must also be empty): conv_out = y_conv.
 *     - If addend non-empty and residual empty:           conv_out = RN_BF16(FP32(addend) + FP32(y_conv)).
 *     - If addend and residual both non-empty:
 *         conv_out = RN_BF16((FP32(residual) + FP32(addend)) + FP32(y_conv)).
 *       residual may exactly alias conv_out.
 *
 * Layouts:
 *   - Batched: x/conv_out/residual/addend are contiguous BF16 [C, W, B], weight is BF16 [C, 4],
 *     state_in/state_out select contiguous BF16 [C, 3] fields via Device I64 [B] byte offsets.
 *     valid_columns is empty (all W live) or Device I32 [B] with 0 <= valid_columns[b] <= W.
 *     Inactive columns j >= valid_columns[b] write exact BF16 zero to conv_out; V_b == 0 reads no
 *     state_in/x/residual/addend and writes no state_out/snapshot.
 *     Direct form writes the final width-3 window after V_b columns to state_out (exact per-row
 *     alias state_out == state_in allowed). Snapshot form writes post-column-j window to
 *     snapshots[:, :, snapshot_base_slots[b] + j] for j < V_b (same contract as causal_conv1d_silu_snapshot).
 *   - Ragged: x/conv_out/residual/addend are contiguous BF16 [C, N] for N = ragged.total_tokens(),
 *     state_in/state_out have Device I64 [S] offsets for S = ragged.num_seqs() (exact same-segment
 *     alias allowed). Each segment convolves independently and writes its trailing width-3 window.
 */
void short_conv_residual(const Tensor& x, const Tensor& weight, ConstStateFieldView state_in,
                         StateFieldView state_out, const Tensor& valid_columns,
                         const Tensor& residual, const Tensor& addend, Tensor& conv_out,
                         CudaExecutionView execution);

void short_conv_residual_snapshot(const Tensor& x, const Tensor& weight,
                                  ConstStateFieldView state_in, Tensor& snapshots,
                                  const Tensor& valid_columns, const Tensor& snapshot_base_slots,
                                  const Tensor& residual, const Tensor& addend, Tensor& conv_out,
                                  CudaExecutionView execution);

void short_conv_residual(const Tensor& x, const Tensor& weight, const RaggedSequenceView& ragged,
                         ConstStateFieldView state_in, StateFieldView state_out,
                         const Tensor& residual, const Tensor& addend, Tensor& conv_out,
                         CudaExecutionView execution);

/**
 * Fused short_conv_residual + block_attn_res:
 *   1. Executes short_conv_residual, publishing BF16 conv_out and updating state_out / snapshots.
 *   2. Feeds the exact published BF16 conv_out as `partial` into block_attn_res(stack, conv_out,
 *      attnres_addend, queries, norm_weight, params, mixed_out), without re-reading conv_out from HBM.
 *
 * Shapes:
 *   - Batched: x/conv_out/conv_residual/conv_addend/attnres_addend are BF16 [D, W, B],
 *     stack is empty or BF16 [D, W, B, N_stack] (Wait: Tensor max 4D! Use flattened column view:
 *     stack is empty or BF16 [D, W*B, N_stack] where column m = b*W + j, and mixed_out is
 *     BF16/FP32 [D, W*B, Q] — identical 3D convention to block_attn_res!).
 *   - Ragged: x/conv_out/conv_residual/conv_addend/attnres_addend are BF16 [D, N],
 *     stack is empty or BF16 [D, N, N_stack], mixed_out is BF16/FP32 [D, N, Q].
 *   - Inactive batched columns (j >= valid_columns[b]) write exact zero to both conv_out and
 *     mixed_out, and do not read stack/attnres_addend or mutate conv state.
 *   - conv_residual may exactly alias conv_out; mixed_out is disjoint from all inputs and conv_out.
 *   - Zero caller workspace; CUDA Graph capture/replay safe.
 */
void short_conv_block_attn_res(const Tensor& x, const Tensor& conv_weight,
                               ConstStateFieldView state_in, StateFieldView state_out,
                               const Tensor& valid_columns, const Tensor& conv_residual,
                               const Tensor& conv_addend, const Tensor& stack,
                               const Tensor& attnres_addend, const Tensor& queries,
                               const Tensor& norm_weight, const BlockAttnResParameters& params,
                               Tensor& conv_out, Tensor& mixed_out, CudaExecutionView execution);

void short_conv_block_attn_res_snapshot(const Tensor& x, const Tensor& conv_weight,
                                        ConstStateFieldView state_in, Tensor& snapshots,
                                        const Tensor& valid_columns,
                                        const Tensor& snapshot_base_slots,
                                        const Tensor& conv_residual, const Tensor& conv_addend,
                                        const Tensor& stack, const Tensor& attnres_addend,
                                        const Tensor& queries, const Tensor& norm_weight,
                                        const BlockAttnResParameters& params, Tensor& conv_out,
                                        Tensor& mixed_out, CudaExecutionView execution);

void short_conv_block_attn_res(const Tensor& x, const Tensor& conv_weight,
                               const RaggedSequenceView& ragged, ConstStateFieldView state_in,
                               StateFieldView state_out, const Tensor& conv_residual,
                               const Tensor& conv_addend, const Tensor& stack,
                               const Tensor& attnres_addend, const Tensor& queries,
                               const Tensor& norm_weight, const BlockAttnResParameters& params,
                               Tensor& conv_out, Tensor& mixed_out, CudaExecutionView execution);

} // namespace ninfer::ops
```
> **Important Note**: `Tensor` is a column-major view of at most 4 dimensions, so in batched `short_conv_block_attn_res`, `stack` is fixed as `[D, W*B, N_stack]` and `mixed_out` as `[D, W*B, Q]` (with flattened column `m = b * W + j`), matching `block_attn_res`'s `[D, M, N_stack]` / `[D, M, Q]` exactly so callers never need reshape copies.

#### 3.2.2 Numerical Acceptance and RTX 5090 Roofline Targets
- **Independent reference**: FP64 segment-wise recursive convolution (at exact `RN_BF16(y_conv)` boundary) chained into the independent FP64 `block_attn_res` reference; full coverage of `W=1`, `W=2..16`, `valid_columns` including `0`/partial/full rows, in-place `state_out == state_in`, in-place `conv_residual == conv_out`, ragged mixed-length segments (including `L_s = 1, 2, 3, 4, 5, 17, 1021`), CUDA Graph Replay, and bitwise state isolation.
- **Roofline targets** (`D=2304`):
  - `short_conv_block_attn_res` Decode `B=1, W=1, N_stack=3, Q=1` (~65 KB): single fused kernel launch, Cold **`≤ 4.5 µs`** (saving ~3–4 µs × 96 = **~300–380 µs/step** vs split 2-launch);
  - Verify `B=8, W=8` (`M=64, N_stack=3, Q=3`): Cold **`≤ 9.0 µs`**;
  - Ragged Prefill `N=1024` (`N_stack=3, Q=1`): **`≥ 85%` sustained BW**; `N=4096` (`4x1024` and off-grid `313, 977, 1217, 1589`): **`≥ 85%` sustained BW**, with strictly lower total HBM traffic and latency than the unfused 2-op sequence.

---

### N3 · `loop_message_blend_rmsnorm` (3-Pass Loop Core Message Gated Blending + RMSNorm)

- **Public header**: `include/ninfer/ops/loop_message.h`
- **Source directory**: `src/ops/loop_message/` (`sources.cmake`, `entry.cpp`, `implementation.h`, `rtx5090/{small_m.cu,cluster_m.cu,large_m.cu,kernel.cuh,mma_tile.cuh}`)
- **Test / Benchmark**: `tests/ops/loop_message/` (`ninfer_loop_message_test`), `bench/ops/loop_message_bench.cu` (`ninfer_loop_message_bench`)
- **Design purpose**: Inkling-2-Mini Loop Core (layers 6..17 execute 24 passes × 2 calls = 48 invocations/step across passes 1 & 2, each with `S=3` for Attn Q/K/V or `S=1` for MLP). The reference implementation takes 4 launches + writebacks for `pair [2D, M, S]` and `FP32 gain_forget [2D, M, S]` (at `M=4096, S=3`, `gain_forget` alone incurs **226 MB** of HBM reads/writes!). End-to-end fusion completely eliminates HBM round-trips for `pair` and `gain_forget`.

#### 3.3.1 Public Declaration
```cpp
namespace ninfer::ops {

struct LoopMessageWeights {
    // Contiguous BF16 [2*D, r, S] (stream s has matrix down[s] of shape [r, 2*D] in row-major,
    // i.e. ne[0]=2*D contiguous input features, ne[1]=r rank rows, ne[2]=S streams).
    Tensor down;
    // Contiguous BF16 [r, 2*D, S] (stream s has matrix up[s] = [gain_w; forget_w] of shape [2*D, r]
    // in row-major, i.e. ne[0]=r contiguous rank inputs, ne[1]=2*D output rows [0..D)=gain,
    // [D..2D)=forget, ne[2]=S streams).
    Tensor up;
};

[[nodiscard]] std::size_t loop_message_blend_rmsnorm_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t rank, std::int32_t streams,
    std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * End-to-end fused Loop MessageController + sublayer RMSNorm, batched over S >= 1 streams:
 *   For each stream s in [0, S) and token m in [0, M):
 *     s_d = (S_dest == 1) ? 0 : s
 *     s_n = (S_norm == 1) ? 0 : s
 *     d_vec = dest[:, m, s_d]                              (FP32 [D])
 *     m_vec = message[:, m, s]                             (FP32 [D])
 *     pair[0..D-1]  = RN_BF16(d_vec * rsqrt(mean(d_vec^2) + pair_eps))
 *     pair[D..2D-1] = RN_BF16(m_vec * rsqrt(mean(m_vec^2) + pair_eps))
 *     h[0..r-1]     = RN_BF16(down[s] @ pair)              (BF16 [r] boundary!)
 *     gain_raw[0..D-1]   = (up[s][0..D-1, :]   @ h)        (FP32, NO BF16 boundary)
 *     forget_raw[0..D-1] = (up[s][D..2D-1, :]  @ h)        (FP32, NO BF16 boundary)
 *     blended[d] = (1.0f - tanhf(forget_raw[d])) * d_vec[d] + tanhf(gain_raw[d]) * m_vec[d]
 *     out[d, m, s] = RN_BF16(blended[d] * rsqrt(mean(blended^2) + norm_eps)
 *                            * FP32(norm_weight[d, s_n]))
 *
 * Operand contract:
 *   - Registered RTX 5090 primary profile: D = 2304, r = 64, S >= 1 (general D%8==0, r%16==0 supported).
 *   - dest: contiguous FP32 [D, M, S_dest], S_dest in {1, S}, M >= 1.
 *   - message: contiguous FP32 [D, M, S].
 *   - weights.down: contiguous BF16 [2*D, r, S]; weights.up: contiguous BF16 [r, 2*D, S].
 *   - norm_weight: contiguous BF16 [D, S_norm], S_norm in {1, S}.
 *   - pair_eps, norm_eps: finite positive floats (Inkling-2: 1e-6f).
 *   - out: contiguous BF16 [D, M, S], disjoint from all inputs and workspace.
 *   - All buffers 16B-aligned on execution.device(); CUDA Graph capture/replay safe.
 */
void loop_message_blend_rmsnorm(const Tensor& dest, const Tensor& message,
                                const LoopMessageWeights& weights, const Tensor& norm_weight,
                                float pair_eps, float norm_eps, MemoryArena& workspace,
                                Tensor& out, CudaExecutionView execution);

} // namespace ninfer::ops
```

#### 3.3.2 Numerical Acceptance and RTX 5090 Roofline Targets
- **Independent reference**: Strictly reproduces both contract rounding boundaries `RN_BF16(pair)` and `RN_BF16(h)`, computing all remaining dot products, `tanh`, blending, and RMSNorm in FP64; covers `S=1`, `S=3` (both `S_dest=1, S_norm=1` broadcast and `S_dest=3, S_norm=3` independent), `S=2, 4` generalization, and off-grid `M ∈ {1, 3, 7, 17, 63, 129, 509, 1021}`.
- **Core fusion optimizations**:
  - **Decode/Verify (small `M`)**: `down [4608, 64]` + `up [64, 4608]` total `1.18 MB` per stream; `S=3` totals `3.54 MB` (Roofline lower bound **2.1 µs**). Implement a 2-stage or fully fused warp-cooperative kernel staging only tiny `h [64, M, S]` in workspace (just **3 KB** at `M=8, S=3`!), completely eliminating `pair` and `gain_forget` HBM traffic.
  - **Prefill (large `M`)**: Stage 1 (`pair_rms_norm` fused into `down` SM120a BF16 TC MMA → writes `h [r, M, S]`, only **1.5 MB** at `M=4096, S=3`!) + Stage 2 (`up` SM120a BF16 TC MMA **epilogue executes `tanh + blend + rmsnorm` directly on-chip** and writes BF16 `out`, completely eliminating the **226 MB** `FP32 gain_forget` HBM round-trip!).
- **Roofline targets** (`D=2304, r=64`):
  - `M=1, S=1` (1.21 MB, lower bound 0.72 µs): Cold **`≤ 5.5 µs`**;
  - `M=1, S=3` (3.60 MB, lower bound 2.15 µs): Cold **`≤ 7.0 µs`**;
  - `M=8, S=3` (3.86 MB, lower bound 2.31 µs): Cold **`≤ 8.5 µs`**;
  - `M=1024, S=3` (logical min bytes 75.5 MB, BF16 FLOPs 3.62 GF, lower bound 45.1 µs): **`≤ 58 µs`** (`≥ 78%` Roofline);
  - `M=4096, S=3` (logical min bytes 291.5 MB, BF16 FLOPs 14.50 GF, lower bound 174.1 µs): **`≤ 215 µs`** (`≥ 81%` Roofline, **`> 2×`** speedup over unfused).

---

### N4a & N4b · Main Relative Attention (`relative_attention_prepare` + `relative_softmax_attention`, **Full & SWA both supporting BF16 + FP8 KV**)

- **Public header**: `include/ninfer/ops/relative_attention.h`
- **Shared Core KV extensions** (committed to the main integration branch before Wave 2 starts):
  1. [`src/core/paged_kv_storage.h`](../../src/core/paged_kv_storage.h): allow `storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 && head_dim == 128` (`128 B` E4M3FN codes + `1 B` UE8M0 scale = `129 B` per head-token; `PagedKVBatchLayerView` natively supports D128/Hkv=8 FP8 KV with zero new enums).
  2. [`src/core/cyclic_kv_cache.h`](../../src/core/cyclic_kv_cache.h) & [`src/core/cyclic_kv_cache.cpp`](../../src/core/cyclic_kv_cache.cpp): add backward-compatible default members `k_scales`, `v_scales` (`StateFieldView` / `ConstStateFieldView`, `U8 [head_dim/128, padded_capacity, Hkv]`) and `KvCacheStorage storage = KvCacheStorage::BFloat16` to `CyclicKVCacheLayerView`, `ConstCyclicKVCacheLayerView`, and `CyclicKVCacheLayout`; `plan_cyclic_kv_cache(..., KvCacheStorage storage = KvCacheStorage::BFloat16)` supports `BFloat16` (BF16 K + FP16 V) and `Fp8E4m3fnGroup128Ue8m0` (FP8 K/V + U8 UE8M0 scales); existing BF16-only `kv_cache_append` / `sliding_window_attention` / `context_kv_materialize` explicitly validate `storage == KvCacheStorage::BFloat16`.
- **Source directories**:
  - `N4a`: `src/ops/softmax_attention/relative/prepare/` (`W2-A`)
  - `N4b`: `src/ops/softmax_attention/relative/attention/` (`entry.cpp`, `plan.cpp`, `rtx5090/{decode_launch.cu,ragged_launch.cu,tiled.cuh,device.cuh}`, `W2-B`)
- **Test / Benchmark**:
  - `tests/ops/softmax_attention/relative/{test_prepare.cpp,test_attention.cpp,test_chain.cpp}` (`ninfer_relative_attention_prepare_test`, `ninfer_relative_softmax_attention_test`, `ninfer_relative_attention_chain_test`, registered in CTest with `FORMATS bf16 fp8`)
  - `bench/ops/softmax_attention/relative/{prepare.cu,attention.cu}` (`ninfer_relative_attention_prepare_bench`, `ninfer_relative_softmax_attention_bench`)

#### 3.4.1 D128 Relative Attention KV Storage Encoding Contract (BF16 & FP8)
1. **`KvCacheStorage::BFloat16`** (for Full `PagedKVBatchLayerView` and SWA `CyclicKVCacheLayerView`):
   - K: `RN_BF16(k_clipped)` stored bitwise in the BF16 `k` plane;
   - V: `FP16_RNE(v_normed)` stored in the FP16 `v` plane (consistent with the global Xinfer BF16 KV convention);
   - `k_scales` / `v_scales` are empty.
2. **`KvCacheStorage::Fp8E4m3fnGroup128Ue8m0`** (for Full `PagedKVBatchLayerView` and SWA `CyclicKVCacheLayerView`):
   - **No Hadamard transform** (Inkling-2 K is already L2-clipped and V is weightless RMSNormed, so energy is well-balanced);
   - For each 128-dim FP32 vector `x[0..127]` (`k_clipped` or `v_normed`), strictly follow the FP8 G128/UE8M0 encoding/decoding specified in [`include/ninfer/kv_cache_format.h`](../../include/ninfer/kv_cache_format.h#L35-L37):
     - `a = max_{d=0..127} |x[d]|`;
     - If `a == 0`: `scale_byte = 127` (representing `1.0`), all 128 codes are `0`;
     - Otherwise: `e = max(-127, ceil(log2(a / 448.0)))`, `s = 2^e`, `scale_byte = uint8(e + 127)` (`∈ [0, 254]`), `code[d] = E4M3FN_RNE_SATFINITE(x[d] / s)`;
     - Decoding: `decoded[d] = float(E4M3FN(code[d])) * 2^(int(scale_byte) - 127)` (single-instruction zero-overhead on GPU via `scale = __uint_as_float(uint32_t(scale_byte) << 23)`).
   - Physical bytes per head-token: `128 + 1 = 129 B` (K+V total `258 B`, cutting **VRAM footprint and KV read traffic by 49.6%** compared to BF16's `512 B`!).

#### 3.4.2 N4a Public Declaration (`relative_attention_prepare`)
```cpp
namespace ninfer::ops {

struct RelativeAttentionPrepareParams {
    float qk_clip_threshold        = 22.627416997969522f; // 16 * sqrt(2)
    float rel_clip_threshold       = 8.0f;
    float clip_eps                 = 1e-6f;
    float v_norm_eps               = 1e-6f;
    bool use_log_scaling           = false; // true on Full layers, false on SWA
    std::int32_t log_scaling_floor = 8192;
    float log_scaling_alpha        = 0.1f;
};

struct RelativeAttentionPrepareInputs {
    Tensor q;          // BF16 [128, 24, W, B] (batched) or [128, 24, N] (ragged)
    Tensor r;          // BF16 [16,  24, W, B] or [16,  24, N]
    Tensor k;          // BF16 [128,  8, W, B] or [128,  8, N]
    Tensor v;          // BF16 [128,  8, W, B] or [128,  8, N]
    Tensor q_scale;    // BF16 [128, 24]
    Tensor r_scale;    // BF16 [16,  24]
    // Conv weights: BF16 [1024, 4] (D*Hkv=1024 contiguous).
    // Static mode (k_dyn/v_dyn empty): tap k in 0..3 is oldest-to-newest (lag = 3 - k).
    // Dynamic mode (k_dyn/v_dyn non-empty): tap l in 0..3 is newest-to-oldest (lag = l).
    Tensor k_conv_weight;
    Tensor v_conv_weight;
    Tensor k_dyn;      // Optional BF16 [4, 8, W, B] or [4, 8, N] (lag 0..3); empty => static conv
    Tensor v_dyn;      // Optional BF16 [4, 8, W, B] or [4, 8, N] (must match k_dyn presence)
    Tensor positions;  // Device I32 [W, B] or [N], nonnegative sequential per sequence
    // Optional fused sink projection (for Full layers where x_q split omits 24 sink rows):
    Tensor sink_x;      // Optional BF16 [H, W, B] or [H, N] (empty => disabled)
    Tensor sink_weight; // Optional BF16 [H, 24] (ne[0]=H contiguous, ne[1]=24 heads)
};

struct RelativeAttentionPrepareOutputs {
    Tensor q_out;    // BF16 [128, 24, W, B] or [128, 24, N]
    Tensor r_out;    // BF16 [16,  24, W, B] or [16,  24, N]
    Tensor sink_out; // Optional BF16 [24, W, B] or [24, N] (required iff sink_x non-empty)
};

/**
 * Fused Inkling-2 attention preparation:
 *   1. Q/R per-head scaling, L2 clipping, and optional log-scaling tau(pos):
 *        tau(p)    = use_log_scaling ? (1.0f + alpha * logf(max(1.0f, (p + 1.0f) / floor))) : 1.0f
 *        q_scaled  = FP32(q) * FP32(q_scale)
 *        q_clipped = RN_BF16(q_scaled * min(qk_clip / (||q_scaled||_2 + clip_eps), 1.0f))
 *        q_out     = use_log_scaling ? RN_BF16(FP32(q_clipped) * tau(p)) : q_clipped
 *        (Identical formula for r with r_scale and rel_clip_threshold.)
 *   2. Causal width-4 K/V short convolution (using conv_state [1024, 3] BF16 per K and V):
 *        - Static:  y = RN_BF16((sum_{k=0..3} w[c,k] * u[c, t-3+k] + u[c, t]) / sqrt(5))
 *        - Dynamic: y = RN_BF16((sum_{l=0..3} (w[c,l] + dyn[l, head(c), t]) * u[c, t-l] + u[c, t]) / sqrt(9))
 *      Note the exact RN_BF16(y) boundary before K L2-clip / V RMSNorm.
 *   3. Post-conv K/V normalization & direct KV cache write (BOTH BF16 and FP8 G128/UE8M0):
 *        - K_final = y_k * min(qk_clip / (||y_k||_2 + clip_eps), 1.0f)
 *        - V_final = y_v * rsqrt((1/128) * sum_d y_v[d]^2 + v_norm_eps)
 *      Written directly to CyclicKVCacheLayerView (slot = pos % capacity, capacity = 1024) or
 *      PagedKVBatchLayerView (logical page = pos / 64, slot = pos % 64 via kv_table_rows),
 *      encoded per cache.storage (BFloat16 or Fp8E4m3fnGroup128Ue8m0).
 *   4. Optional fused sink_out[h, t] = RN_BF16(dot(sink_weight[:, h], sink_x[:, t])).
 *
 * State handling:
 *   - Direct batched: writes trailing width-3 K/V windows to k_state_out / v_state_out (exact alias
 *     with k_state_in / v_state_in allowed); inactive columns j >= valid_columns[b] write exact BF16
 *     zero to q_out/r_out/sink_out and do NOT mutate conv state or KV cache.
 *   - Snapshot batched (speculative verify): writes post-column-j windows to k_snapshots / v_snapshots
 *     at snapshot_base_slots[b] + j; writes K/V cache only for live columns j < valid_columns[b].
 *   - Ragged packed prefill: independent per segment s in [0, S), writes trailing width-3 windows to
 *     k_state_out / v_state_out and writes every token's K/V to cache.
 * Zero caller workspace; CUDA Graph capture/replay safe.
 */
// Temporary contiguous current-chunk encoded K/V buffer for SWA multi-token prepare -> attention -> commit:
struct RelativeAttentionChunkKV {
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    Tensor k;
    Tensor v;
    Tensor k_scales;
    Tensor v_scales;
};

// 1) Batched SWA — Direct W==1 (CyclicKVCacheLayerView) & Multi-token / Snapshot (RelativeAttentionChunkKV):
void relative_attention_prepare(const RelativeAttentionPrepareInputs& inputs,
                                const Tensor& valid_columns,
                                ConstStateFieldView k_state_in, StateFieldView k_state_out,
                                ConstStateFieldView v_state_in, StateFieldView v_state_out,
                                CyclicKVCacheLayerView kv_cache,
                                const RelativeAttentionPrepareParams& params,
                                RelativeAttentionPrepareOutputs outputs,
                                CudaExecutionView execution);

void relative_attention_prepare(const RelativeAttentionPrepareInputs& inputs,
                                const Tensor& valid_columns,
                                ConstStateFieldView k_state_in, StateFieldView k_state_out,
                                ConstStateFieldView v_state_in, StateFieldView v_state_out,
                                RelativeAttentionChunkKV chunk_kv,
                                const RelativeAttentionPrepareParams& params,
                                RelativeAttentionPrepareOutputs outputs,
                                CudaExecutionView execution);

void relative_attention_prepare_snapshot(const RelativeAttentionPrepareInputs& inputs,
                                         const Tensor& valid_columns,
                                         const Tensor& snapshot_base_slots,
                                         ConstStateFieldView k_state_in, Tensor& k_snapshots,
                                         ConstStateFieldView v_state_in, Tensor& v_snapshots,
                                         RelativeAttentionChunkKV chunk_kv,
                                         const RelativeAttentionPrepareParams& params,
                                         RelativeAttentionPrepareOutputs outputs,
                                         CudaExecutionView execution);

// 2) Batched Full (PagedKVBatchLayerView, BF16 or FP8) — Direct & Snapshot:
void relative_attention_prepare(const RelativeAttentionPrepareInputs& inputs,
                                const Tensor& valid_columns, const Tensor& kv_table_rows,
                                ConstStateFieldView k_state_in, StateFieldView k_state_out,
                                ConstStateFieldView v_state_in, StateFieldView v_state_out,
                                PagedKVBatchLayerView kv_cache,
                                const RelativeAttentionPrepareParams& params,
                                RelativeAttentionPrepareOutputs outputs,
                                CudaExecutionView execution);

void relative_attention_prepare_snapshot(const RelativeAttentionPrepareInputs& inputs,
                                         const Tensor& valid_columns, const Tensor& kv_table_rows,
                                         const Tensor& snapshot_base_slots,
                                         ConstStateFieldView k_state_in, Tensor& k_snapshots,
                                         ConstStateFieldView v_state_in, Tensor& v_snapshots,
                                         PagedKVBatchLayerView kv_cache,
                                         const RelativeAttentionPrepareParams& params,
                                         RelativeAttentionPrepareOutputs outputs,
                                         CudaExecutionView execution);

// 3) Ragged Packed Prefill — SWA (RelativeAttentionChunkKV) & Full (Paged, BF16 or FP8):
void relative_attention_prepare(const RelativeAttentionPrepareInputs& inputs,
                                const RaggedSequenceView& ragged,
                                ConstStateFieldView k_state_in, StateFieldView k_state_out,
                                ConstStateFieldView v_state_in, StateFieldView v_state_out,
                                RelativeAttentionChunkKV chunk_kv,
                                const RelativeAttentionPrepareParams& params,
                                RelativeAttentionPrepareOutputs outputs,
                                CudaExecutionView execution);

void relative_attention_prepare(const RelativeAttentionPrepareInputs& inputs,
                                const RaggedSequenceView& ragged, const Tensor& kv_table_rows,
                                ConstStateFieldView k_state_in, StateFieldView k_state_out,
                                ConstStateFieldView v_state_in, StateFieldView v_state_out,
                                PagedKVBatchLayerView kv_cache,
                                const RelativeAttentionPrepareParams& params,
                                RelativeAttentionPrepareOutputs outputs,
                                CudaExecutionView execution);

// 4) Commit accepted/surviving SWA chunk K/V into CyclicKVCacheLayerView (slot = pos % 1024):
void relative_attention_commit_cyclic_kv(const RelativeAttentionChunkKV& chunk_kv,
                                         const Tensor& positions, const Tensor& counts,
                                         CyclicKVCacheLayerView kv_cache,
                                         CudaExecutionView execution);

void relative_attention_commit_cyclic_kv(const RelativeAttentionChunkKV& chunk_kv,
                                         const RaggedSequenceView& ragged,
                                         const Tensor& positions, CyclicKVCacheLayerView kv_cache,
                                         CudaExecutionView execution);
```

#### 3.4.3 N4b Public Declaration (`relative_softmax_attention`)
```cpp
/**
 * Causal Grouped-Query Attention with Relative Logit Bias + Fused Gate/Sink Epilogue.
 *
 * Registered RTX 5090 profile:
 *   geometry = {head_dim = 128, query_heads = 24, kv_heads = 8} (G = 3),
 *   scale = 1 / sqrt(128), d_rel = 16, rel_extent = 1024, SWA window = 1024,
 *   storage in {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4m3fnGroup128Ue8m0},
 *   buckets K2 through M1.
 *
 * Public API passes compact `r` [16, 24, ...] and `rel_logits_proj` [16, 1024] (32 KB, L1/SMEM
 * resident) — NEVER a pre-materialized sheared bias tensor.
 *
 * Exact math for each live query (h, i) at absolute position p_i (kvh = h / 3):
 *   - Visible key positions J:
 *       SWA (CyclicKVCacheLayerView, cap=1024): J = [max(0, p_i - 1023), p_i], slot = p_j % 1024
 *       Full (PagedKVBatchLayerView):           J = [0, p_i], page = p_j / 64, slot = p_j % 64
 *   - Decoded K[:, kvh, p_j], V[:, kvh, p_j] follow cache.storage (BF16/FP16 or FP8 G128/UE8M0).
 *   - Distance d = p_i - p_j >= 0:
 *       rel_bias(p_j) = (d < 1024) ? sum_{u=0..15} FP32(r[u, h, i]) * FP32(rel_logits_proj[u, d])
 *                                  : 0.0f
 *   - score(p_j)  = scale * dot(q[:, h, i], K[:, kvh, p_j]) + rel_bias(p_j)
 *   - lse         = log(sum_{j in J} exp(score(p_j)))                      (natural logarithm)
 *   - attn_val    = sum_{j in J} softmax(score)[j] * V[:, kvh, p_j]
 *   - out[:, h, i] = RN_BF16(attn_val * sigmoid(FP32(gate[:, h, i]))
 *                                     * sigmoid(lse - FP32(sink[h, i])))
 *   - Inert columns (i >= valid_columns[b]) write exact BF16 zero and read no cache.
 *   - Cache is read-only (already populated by relative_attention_prepare); out is disjoint from
 *     all inputs, cache, and workspace. CUDA Graph capture/replay safe for batched forms.
 */
struct RelativeAttentionQueryInputs {
    Tensor q;               // BF16 [128, 24, W, B] (batched) or [128, 24, N] (ragged)
    Tensor r;               // BF16 [16,  24, W, B] or [16,  24, N]
    Tensor rel_logits_proj; // BF16 [16, 1024] (d_rel=16 fastest, distance d in [0, 1024) outer)
    Tensor gate;            // BF16 [128, 24, W, B] or [128, 24, N]
    Tensor sink;            // BF16 [24,  W, B] or [24, N]
    Tensor positions;       // Device I32 [W, B] or [N]
};

// 1) Batched Decode/Verify — SWA (Cyclic + optional/required chunk_kv) & Full (Paged, BF16 or FP8):
void relative_softmax_attention(const RelativeAttentionQueryInputs& inputs,
                                const Tensor& valid_columns, AttentionHeadGeometry geometry,
                                std::uint32_t window, float scale,
                                const ConstCyclicKVCacheLayerView& cache,
                                const RelativeAttentionChunkKV& chunk_kv, ContextBucket bucket,
                                MemoryArena& workspace, Tensor& out, CudaExecutionView execution);

void relative_softmax_attention(const RelativeAttentionQueryInputs& inputs,
                                const Tensor& valid_columns, const Tensor& kv_table_rows,
                                AttentionHeadGeometry geometry, float scale,
                                const ConstPagedKVBatchLayerView& cache, ContextBucket bucket,
                                MemoryArena& workspace, Tensor& out, CudaExecutionView execution);

// 2) Ragged Packed Prefill — SWA (Cyclic + chunk_kv) & Full (Paged, BF16 or FP8):
void relative_softmax_attention(const RelativeAttentionQueryInputs& inputs,
                                const RaggedSequenceView& ragged, AttentionHeadGeometry geometry,
                                std::uint32_t window, float scale,
                                const ConstCyclicKVCacheLayerView& cache,
                                const RelativeAttentionChunkKV& chunk_kv, ContextBucket bucket,
                                MemoryArena& workspace, Tensor& out, CudaExecutionView execution);

void relative_softmax_attention(const RelativeAttentionQueryInputs& inputs,
                                const RaggedSequenceView& ragged, const Tensor& kv_table_rows,
                                AttentionHeadGeometry geometry, float scale,
                                const ConstPagedKVBatchLayerView& cache, ContextBucket bucket,
                                MemoryArena& workspace, Tensor& out, CudaExecutionView execution);

// Workspace capacity & CUDA Graph profile queries (covering both BFloat16 & Fp8E4m3fnGroup128Ue8m0):
[[nodiscard]] std::size_t relative_softmax_attention_swa_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage storage, std::uint32_t window,
    ContextBucketRange buckets, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t multiprocessor_count);

[[nodiscard]] std::size_t relative_softmax_attention_full_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage storage, ContextBucketRange buckets,
    std::int32_t batch_size, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t multiprocessor_count);

[[nodiscard]] std::size_t relative_softmax_attention_ragged_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage storage, bool is_swa, ContextBucketRange buckets,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t min_segments,
    std::int32_t max_segments, std::int32_t multiprocessor_count);

[[nodiscard]] OpGraphProfile relative_softmax_attention_swa_graph_profile(
    AttentionHeadGeometry geometry, KvCacheStorage storage, std::uint32_t window,
    ContextBucket bucket, std::int32_t batch_size, std::int32_t tokens,
    std::int32_t multiprocessor_count, bool masked = true);

[[nodiscard]] OpGraphProfile relative_softmax_attention_full_graph_profile(
    AttentionHeadGeometry geometry, KvCacheStorage storage, ContextBucket bucket,
    std::int32_t batch_size, std::int32_t tokens, std::int32_t multiprocessor_count,
    bool masked = true);

} // namespace ninfer::ops
```

#### 3.4.4 N4a & N4b RTX 5090 Roofline Targets
- **`N4a relative_attention_prepare`**:
  - Decode `B=1, W=1` (SWA static / Full dynamic, BF16 & FP8): single fused launch, Cold **`≤ 5.0–6.0 µs`**;
  - Verify `B=8, W=8` (`M=64`): Cold **`≤ 10.0 µs`**;
  - Ragged Prefill `N=1024..4096` (BF16 & FP8): **`≥ 82%` sustained BW** (FP8 writes fewer bytes, achieving latency better than or equal to BF16).
- **`N4b relative_softmax_attention`**:
  - **SWA Decode `B=1, W=1, L=1024`**:
    - BF16 KV (`1024 × 8 × 512 B = 4.19 MB`, lower bound `2.50 µs`): Cold **`≤ 7.5 µs`**;
    - FP8 KV (`1024 × 8 × 258 B = 2.11 MB`, lower bound `1.26 µs`): Cold **`≤ 5.5 µs`**;
  - **SWA Verify `B=8, W=8, L=1024`**:
    - BF16 KV (`33.6 MB`, lower bound `20.0 µs`): Cold **`≤ 28 µs`** (`≥ 71%` sust BW);
    - FP8 KV (`16.9 MB`, lower bound `10.1 µs`): Cold **`≤ 16 µs`** (**`≥ 1.65×`** speedup vs BF16);
  - **Full Decode `B=1, W=1, L=32768`**:
    - BF16 KV (`134.2 MB`, lower bound `80.1 µs`): Cold **`≤ 98 µs`** (`≥ 82%` sust BW);
    - FP8 KV (`67.6 MB`, lower bound `40.4 µs`): Cold **`≤ 52 µs`** (`≥ 78%` sust BW, **`≥ 1.85×`** speedup vs BF16!);
  - **Full Verify `B=8, W=8, L=32768`**:
    - BF16 KV (`1,074 MB`, lower bound `641 µs`): Cold **`≤ 765 µs`** (`≥ 84%` sust BW);
    - FP8 KV (`541 MB`, lower bound `323 µs`): Cold **`≤ 405 µs`** (`≥ 80%` sust BW, **`≥ 1.85×`** speedup vs BF16!);
  - **Ragged Prefill `N=4096` (single-segment and mixed multi-segment, measured against RTX 5090 BF16 FP32-accum TC peak `209.5 TFLOP/s`)**:
    - Full Causal `1x4096` (`~105.9 GFLOPs`, BF16-TC physical lower bound `505.6 µs`): SM120a TC FlashAttention + on-chip `r @ rel_logits_proj` (zero bias overhead for `d >= 1024` tiles), target BF16 KV **`≥ 60–67%` BF16 TC (`≤ 800 µs`)**, FP8 KV close to BF16;
    - SWA Causal `1x4096` (`window=1024`, `~47.9 GFLOPs`, physical lower bound `228.7 µs`): target **`≤ 435 µs`**.

---

### N5 · `logit_softcap` (Generic Elementwise Hyperbolic Tangent Softcap)

- **Public header**: `include/ninfer/ops/logit_softcap.h`
- **Source**: `src/ops/elementwise/logit_softcap.cu`
- **Test / Benchmark**: `tests/ops/elementwise/` (merged into `ninfer_elementwise_test` or standalone test), `bench/ops/logit_softcap_bench.cu`
```cpp
namespace ninfer::ops {
// Elementwise softcap:
//   - FP32: out[i] = softcap * tanh(x[i] / softcap)
//   - BF16: out[i] = RN_BF16(softcap * tanh(FP32(x[i]) / softcap))
// Contiguous FP32 or BF16 matching shapes; softcap > 0 finite; out may exactly alias x.
// Empty tensor performs no device work. Zero workspace, CUDA Graph safe.
void logit_softcap(const Tensor& x, float softcap, Tensor& out, CudaExecutionView execution);
}
```
- **Roofline targets**: `B=1, V=200058` (BF16 800 KB / FP32 1.6 MB) Cold **`≤ 4.0 µs`**; `B=8, V=201024` (BF16 6.4 MB / FP32 12.9 MB) **`≥ 88%` sustained BW** (`≤ 4.5 µs` / `≤ 8.8 µs`); `M=64, V=201024` (BF16 51.5 MB / FP32 103 MB) **`≥ 90%` sustained BW**.

---

### N6 · `weighted_sum_rmsnorm` (DFlare Multi-Layer Feature Weighted Sum + RMSNorm)

- **Public header**: `include/ninfer/ops/weighted_sum_rmsnorm.h`
- **Source**: `src/ops/normalization/weighted_sum_rmsnorm.cu`
- **Test / Benchmark**: `tests/ops/normalization/` (merged into `ninfer_normalization_test`), `bench/ops/weighted_sum_rmsnorm_bench.cu`
```cpp
namespace ninfer::ops {
// For each column m in [0, M):
//   mixed[d, m] = sum_{k=0..K-1} FP32(alphas[k]) * FP32(inputs[d, k, m])
//   out[d, m]   = RN_BF16(mixed[d, m] * rsqrt((1/D)*sum_d mixed[d, m]^2 + eps) * FP32(weight[d]))
// inputs: contiguous BF16 [D, K, M] (D > 0, K >= 1, M >= 0; M=0 no-op).
// alphas: contiguous FP32 or BF16 [K]; weight: contiguous BF16 [D] (direct gain); out: BF16 [D, M].
// out disjoint from all inputs; eps > 0 finite; zero workspace; CUDA Graph safe.
void weighted_sum_rmsnorm(const Tensor& inputs, const Tensor& alphas, const Tensor& weight,
                          float eps, Tensor& out, CudaExecutionView execution);
}
```
- **Roofline targets** (`D=2304, K=4`): `M=1..8` Cold **`≤ 4.0–4.5 µs`**; `M=1024` (23.6 MB, lower bound 14.1 µs) **`≤ 16.5 µs`**; `M=4096` (94.4 MB, lower bound 56.4 µs) **`≤ 65 µs`** (`≥ 88%` sustained BW).

---

### N7 · `sampling/markov_head` (DSpark Recurrent Markov Head Trio)

- **Public header**: `include/ninfer/ops/markov_head.h`
- **Source directory**: `src/ops/sampling/markov_head/` (`sources.cmake`, `entry.cpp`, `context.cu`, `step.cu`, `logits_add_softcap.cu`)
- **Test / Benchmark**: `tests/ops/sampling/markov_head.cpp` (`ninfer_markov_head_test`), `bench/ops/markov_head_bench.cu` (`ninfer_markov_head_bench`)

#### 3.7.1 Public Declaration
```cpp
namespace ninfer::ops {

// 1) Precompute step-invariant f_rnn contribution ONCE per batch row + per-step hidden contribution:
//    base[c, b]           = FP32(bias[c]) + dot(w_frnn[c, :], f_rnn[:, b])
//    context[c, b, step]  = base[c, b] + dot(w_hidden[c, :], hidden[:, step, b])   (FP32)
//    hidden: BF16 [H, D_steps, B], f_rnn: BF16 [H, B], w_hidden/w_frnn: Weight BF16 Contiguous
//    [3*r, H], bias: FP32 [3*r], context: FP32 [3*r, B, D_steps] (step-outer so each step is a
//    contiguous [3*r, B] slice). D_steps >= 1, B >= 1. Registered primary: H=2304, r=256 (general H%8==0, r%16==0).
[[nodiscard]] std::size_t markov_rnn_context_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t rank, std::int32_t max_steps, std::int32_t max_batch);

void markov_rnn_context(const Tensor& hidden, const Tensor& f_rnn,
                        const Weight& w_hidden, const Weight& w_frnn, const Tensor& bias,
                        MemoryArena& workspace, Tensor& context, CudaExecutionView execution);

inline constexpr std::int32_t kMarkovRnnStepMaxInPlaceRank = 65536;

// 2) Single fused recurrent step (embed gather + [3*r, 2*r] addmm + exact BF16-boundary markov_gate):
//    For each live row b in [0, B):
//      prev_emb = w1_embed[:, prev_tokens[b]]                                   (BF16 [r])
//      raw[0..3r-1] = context_step[:, b] + w_recurrent @ [state_in[:, b]; prev_emb]  (FP32)
//      gate = RN_BF16(raw[0..r-1]), cand = RN_BF16(raw[r..2r-1]), out_r = RN_BF16(raw[2r..3r-1])
//      g    = RN_BF16(1.0f / (1.0f + expf(-FP32(gate))))
//      c    = RN_BF16(tanhf(FP32(cand)))
//      state_out[:, b] = RN_BF16(FP32(RN_BF16(FP32(g) * FP32(state_in[:, b])))
//                              + FP32(RN_BF16(FP32(RN_BF16(1.0f - FP32(g))) * FP32(c))))
//      latent[:, b]    = RN_BF16(tanhf(FP32(out_r)))
//    Inactive rows (live_rows non-empty && live_rows[b] == 0): write exact BF16 zero to state_out
//    and latent without reading prev_tokens / w1_embed / state_in / context_step.
//    state_in/state_out/latent: BF16 [r, B] (state_out may exactly alias state_in);
//    prev_tokens: I32 [B]; context_step: FP32 [3*r, B]; w1_embed: BF16 [r, V_pad];
//    w_recurrent: Weight BF16 Contiguous [3*r, 2*r]; live_rows: empty or I32 [B]. Zero workspace.
void markov_rnn_step(const Tensor& state_in, const Tensor& prev_tokens, const Tensor& context_step,
                     const Tensor& w1_embed, const Weight& w_recurrent, const Tensor& live_rows,
                     Tensor& state_out, Tensor& latent, CudaExecutionView execution);

// 3) Fused low-rank folded LM-head delta + base_logits + softcap:
//    For each live row b in [0, B) and v in [0, token_domain):
//      delta = RN_BF16(dot(folded_weight[v, :], latent[:, b]) + FP32(folded_bias[v]))
//      sum   = RN_BF16(FP32(base_logits[v, b]) + FP32(delta))
//      logits_out[v, b] = RN_BF16(softcap * tanhf(FP32(sum) / softcap))
//    For v in [token_domain, V_phys) or inactive rows (live_rows[b] == 0): exact BF16 zero.
//    latent: BF16 [r, B]; folded_weight: Weight BF16 Contiguous [V_phys, r]; folded_bias: BF16 [V_phys];
//    base_logits/logits_out: BF16 [V_phys, B] (logits_out may exactly alias base_logits);
//    1 <= token_domain <= V_phys; softcap > 0 finite; live_rows: empty or I32 [B]. Zero workspace.
void markov_logits_add_softcap(const Tensor& latent, const Weight& folded_weight,
                               const Tensor& folded_bias, const Tensor& base_logits,
                               std::int32_t token_domain, float softcap, const Tensor& live_rows,
                               Tensor& logits_out, CudaExecutionView execution);

} // namespace ninfer::ops
```

#### 3.7.2 N7 RTX 5090 Roofline Targets
- `markov_rnn_context` (`H=2304, r=256, D_steps=7`, weights `7.08 MB`): `B=1` (lower bound `4.2 µs`) Cold **`≤ 8.5 µs`**; `B=8` (lower bound `4.5 µs`) Cold **`≤ 10.5 µs`**;
- `markov_rnn_step` (`r=256`, weights `786 KB`): single fused launch, `B=1..8` Cold **`≤ 4.5–5.5 µs`** (≤ 35 µs total across 7 loop steps);
- `markov_logits_add_softcap` (`V_phys=200064, token_domain=200058, r=256`, weights **`102.43 MB`**):
  - `B=1` (`103.6 MB`, sustained lower bound `61.9 µs`): Cold **`≤ 72.5 µs`** (`≥ 85%` sustained BW);
  - `B=4` (`106.0 MB`, sustained lower bound `63.3 µs`): Cold **`≤ 74.5 µs`** (`≥ 85%` sustained BW);
  - `B=8` (`109.2 MB`, sustained lower bound `65.2 µs`): Cold **`≤ 76.5 µs`** (`≥ 85%` sustained BW);
  - `B=16` (`115.6 MB`, sustained lower bound `69.1 µs`): Cold **`≤ 82.0 µs`** (`≥ 84%` sustained BW).

---

### N8 · `scaled_residual_add` & `scaled_residual_add_layer_norm` (Vision LayerScale + LayerNorm)

- **Public header**: `include/ninfer/ops/scaled_residual_add_layer_norm.h`
- **Source**: `src/ops/normalization/scaled_residual_add_layer_norm.cu`
- **Test / Benchmark**: `tests/ops/normalization/` (merged into `ninfer_normalization_test`), `bench/ops/scaled_residual_add_layer_norm_bench.cu`
```cpp
namespace ninfer::ops {
// LayerScale residual update (exact PyTorch eager BF16 boundaries):
//   r[d, m] = RN_BF16(FP32(residual[d, m]) + FP32(RN_BF16(FP32(update[d, m]) * FP32(gamma[d]))))
// residual/update/residual_out: contiguous BF16 [D, M] (D > 0, M >= 0; M=0 no-op);
// gamma: contiguous BF16 or FP32 [D]. residual_out may exactly alias residual.
// Zero workspace, CUDA Graph safe.
void scaled_residual_add(const Tensor& residual, const Tensor& update, const Tensor& gamma,
                         Tensor& residual_out, CudaExecutionView execution);

// Fused LayerScale residual update + LayerNorm consuming exact published BF16 r:
//   mean = sum_d FP32(r[d, m]) / D; var = sum_d (FP32(r[d, m]) - mean)^2 / D
//   normalized_out[d, m] = RN_BF16((FP32(r[d, m]) - mean) * rsqrt(var + eps)
//                                  * FP32(weight[d]) + FP32(bias[d]))
// weight/bias: contiguous BF16 [D]; normalized_out: BF16 [D, M] disjoint from all inputs and
// residual_out; eps > 0 finite. Zero workspace, CUDA Graph safe.
void scaled_residual_add_layer_norm(const Tensor& residual, const Tensor& update,
                                    const Tensor& gamma, const Tensor& weight, const Tensor& bias,
                                    float eps, Tensor& residual_out, Tensor& normalized_out,
                                    CudaExecutionView execution);
}
```
- **Roofline targets** (`D=1024`, single-pass register-resident): `M=257` (single image, 2.1 MB) Cold **`≤ 4.5 µs`**; `M=1024` (8.4 MB, lower bound `5.0 µs`) Cold **`≤ 6.8 µs`**; `M=4096` (33.6 MB, lower bound `20.0 µs`) **`≤ 23.0 µs`** (`≥ 88%` sustained BW).

---

## 4. Parallel Development and Acceptance Gate Plan

1. **Wave 1 (4 independent worktrees in parallel, branched from the commit HEAD of this spec)**:
   - `W1-A` (`N1 + N2`): `block_attn_res` + `short_conv` + fused `short_conv_block_attn_res`
   - `W1-B` (`N3`): `loop_message_blend_rmsnorm`
   - `W1-C` (`N5 + N6 + N8`): `logit_softcap` + `weighted_sum_rmsnorm` + `scaled_residual_add[_layer_norm]`
   - `W1-D` (`N7`): `sampling/markov_head` (3 entry points)
2. **Pre-Wave-2 shared contract commit** (committed to the main integration branch before branching Wave 2 for conflict-free sharing):
   - `src/core/paged_kv_storage.h` (enabling D128 `Fp8E4m3fnGroup128Ue8m0`)
   - `src/core/cyclic_kv_cache.{h,cpp}` (adding BF16 + FP8 support with `k_scales`/`v_scales`/`storage`) + explicit guards on existing BF16-only cyclic ops + core unit tests
   - `include/ninfer/ops/relative_attention.h` (freezing all public declarations for `N4a` + `N4b`)
3. **Wave 2 (2 independent worktrees in parallel, rolling out as Wave 1 slots free up)**:
   - `W2-A` (`N4a`): `relative_attention_prepare` (Full & SWA, BF16 & FP8 KV, Batched Direct/Snapshot & Ragged)
   - `W2-B` (`N4b`): `relative_softmax_attention` (Full & SWA, BF16 & FP8 KV, Decode/Verify Split-K CUDA Graph & Ragged SM120a TC FlashAttention)
4. **Mandatory per-unit merge gates**:
   - All independent FP64 reference tests pass (including off-grid, boundary, aliasing, zero-length, CUDA Graph Replay, and zero errors under `compute-sanitizer --tool memcheck`)
   - `cuobjdump --dump-resource-usage` verifies `STACK: 0, LOCAL: 0`; zero new compiler warnings
   - RTX 5090 CUDA Graph Body (Cold + Warm) measured latency hits Roofline targets with smooth off-grid behavior
   - Mandatory `gpt-6.2-astra xhigh` cross-model read-only review + lead anti-bench-overfitting manual audit cleared with zero findings
   - After merging into the main integration branch, independently rebuilt and re-verified on RTX 5090 by the lead (with an end-to-end `relative_attention_prepare -> relative_softmax_attention` chained test added after Wave 2 merge covering SWA/Full × BF16/FP8 × Batched/Ragged).
