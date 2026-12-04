# Inkling-2 Full-Model RTX 5090 Integration and Component Implementation Plan

> [!NOTE]
> **Scope Statement**: This document defines the complete full-model integration plan for the Inkling-2 architecture (using `thinkingmachines/Inkling-2-Mini` as the first production-validated instance, covering both non-looped and looped variants) in the common Xinfer Engine. It covers `.ninfer` V3 conversion and weight representation contracts, Frontend / Tokenizer / OutputSession boundaries, independent SWA KV precision control, Main Loop Decoder + CUDA Graph, the 23-layer PE-Lang Vision Encoder, the 3-layer DSpark + Markov RNN speculative backend, and the handoff protocol for completing offline `A16Only → AllowA4` activation calibration on a subsequent dedicated calibration branch.
> Operator interfaces and RTX 5090 Roofline specifications are maintained in the [Extended Op Specification](inkling2-extended-ops-rtx5090.md) and [New Op Specification](inkling2-new-ops-rtx5090.md); this document does not duplicate operator signatures.

---

## 1. Global Architectural Principles and Confirmed Decisions

1. **Unified architecture entry point (single model family supporting non-looped and looped variants)**:
   - Directory and namespace: `src/models/inkling2/` (`ninfer::models::inkling2`), registered as `Architecture::Inkling2`;
   - In the `.ninfer` artifact, the `text` component uniformly records `architectures = ["Inkling2ForCausalLM"]` and `model_type = "inkling2_text"`, with an optional `loop_config` determining whether to execute `prelude → core × num_passes → coda`;
   - The initial delivery target is a **single RTX 5090 GPU** (`LocalExecutor`), while preserving the `ModelDefinition / ModelShard / Session / RankProgram` ownership layering so single-GPU assumptions never leak into config, bindings, or frontend contracts.
2. **Full functionality first (`A16Only` NVFP4_MUL + `AllowA8` MXFP8), followed by offline calibration on a separate branch**:
   - `feat/inkling2` first brings up and validates complete end-to-end functionality on native weights (Text Loop, Thinking/Tools/Grammar, Vision, DSpark, BF16/FP8 KV and SWA KV, CUDA Graph, Prefix Cache, Packed Prefill);
   - Offline calibration (hooking `ActivationCapture` on a dedicated branch to produce `AllowA4` artifacts) and the main feature branch are strictly decoupled via the `.ninfer` V3 `Use` contract: loading and execution layers on the main branch always dispatch transparently by `Use` permissions, requiring zero code changes when swapping in calibrated `AllowA4` artifacts later.
3. **Exact weight and vocabulary contracts**:
   - **Value-preserving import of source weights**: L0–19 MoE retains native `nvfp4_mul` (`multiplier = amax[e] / outer_scale_denominator`), and L20–23 MoE retains native `mxfp8` (runtime dynamic block quantization, no offline activation calibration needed);
   - **`w13` row-order de-interleaving**: Source `w13_weight` uses interleaved rows `(gate_0, up_0, gate_1, up_1, ...)`; the converter synchronously reorders both `w13_weight` and `w13_weight_scale` by even/odd rows into `[gate(0..I-1); up(0..I-1)]`—100% bitwise value-preserving with zero requantization;
   - **Per-visit MoE `Use` and reserved calibration granularity**: The 24 physical layers store only a single copy of weights; Loop Core (L6–17) declares independent `Use` entries per logical visit site (`pass 0/1/2`) (44 NVFP4 visits + 4 MXFP8 visits across 48 logical layer visits). The subsequent calibration branch backfills `activation_input_multiplier` as a **per-visit scalar `[1]` for `w13`** (hitting the 8× lighter broadcast input quantization in `softcap.cu`) and **per-visit × per-expert `[128]` for `w2`** (matching the post-SoftcappedSwiGLU dynamic range of each expert);
   - **Vocabulary trailing padding alignment/trimming**: Production `unpadded_vocab_size = 200058`, `vocab_size = 201024`; the converter trims `embed`, `unembed`, and `markov_w1` to `200064` rows (`ceil(200058 / 64) * 64`, preserving all `200058` valid rows + 6 zero-padded rows), directly hitting tuned `n200064_k2304`, `markov_head`, and `speculative_accept` kernels;
   - **Offline FP64 pre-folding of DSpark `fold_weight / fold_bias`**: The converter computes in FP64 exact arithmetic `fold_weight = unembed[:200064] @ hidden_out.weight` (`[200064, 256]` BF16, rows 200058..200063 zeroed) and `fold_bias = unembed[:200064] @ hidden_out.bias` (`[200064]` BF16) into the `draft` component, with zero startup compute overhead.
4. **Independent SWA KV precision control (matching `linear_state_dtype`)**:
   - The 48 logical layers comprise **40 SWA (window=1024) + 8 Full (page=64)** + `48 × 4` ShortConv width-3 states:
     - The 8 Full PagedKV layers grow linearly with context length (at 32K: 1.0 GiB BF16 / 516 MiB FP8), controlled by existing **`engine.kv_dtype` / `--kv-dtype`** (`bf16|fp8`);
     - The 40 SWA CyclicKV layers are fixed-size state (per sequence: **160.0 MiB** BF16 / **80.6 MiB** FP8, co-located in `StateImageStorage` alongside 1.83 MiB of ShortConv state), completely isomorphic to `linear_state` in storage placement, fixed footprint, checkpoint semantics, and accuracy sensitivity;
   - Add an independent option **`engine.swa_kv_dtype` / `--swa-kv-dtype`** in `EngineOptions` and [schema.cpp](../../src/product/config/schema.cpp), supporting `bf16|fp8` and **defaulting to `bf16`**. Supports `Full=FP8 + SWA=BF16` (recommended long-context high-accuracy combination), `Full=FP8 + SWA=FP8` (maximum concurrency), and `Full=BF16 + SWA=BF16` (full-precision baseline);
   - DSpark's 3 Context KV layers (2×SWA totaling 8 MiB/seq + 1×Full) are fixed to BF16/FP16; `speculative.backend` / `--spec` adds **`dspark`**.

---

## 2. Instance Geometry Verification (`thinkingmachines/Inkling-2-Mini`)

Reference local source checkpoint path: `<models-dir>/inkling/Inkling-2-Mini/base-hf/` (commit `c9d028302cd0`).

| Subsystem | Key Geometry Parameters |
|---|---|
| **Main Text** | `H=2304`, `num_hidden_layers=24`, `loop_config={core_start:6, core_end:18, num_passes:3, gate_rank:64}` → **48 logical layers** (6 prelude + 12×3 core + 6 coda); `unpadded_vocab_size=200058`, `padded_vocab=200064`; `Hq=24, Hkv=8, D=128, d_rel=16, rel_extent=1024, swa_window=1024`; Full physical layers `{5,11,17,23}` → 8 Full logical visits + 40 SWA logical visits; `n_layers_per_attn_res_block=6`, `sconv_kernel_size=4`, `log_scaling=(8192, 0.1)`, `qk_clip=16√2`, `rel_clip=8.0`, `final_logit_softcapping=30.0` |
| **Main MoE** | `E=128, K=8, I=1152, n_shared_experts=0`, `route_scale=8.0`, `SoftcappedSwiGLU(4.0, 25.0)`; L0–19 use `NVFP4_MUL` (44 logical visits), L20–23 use `MXFP8` (4 logical visits) |
| **Vision** | `23`-layer PE-Lang ViT, `H=1024, heads=16, D=64`, `native_patch_size=20, adapter_merge_size=2` (40×40 pixel cell), `posemb_grid_size=32`, `mlp_ratio=4.0`, `ln_eps=1e-5`, projector `4096 → 4096 (GELU) → 2304` (no bias) |
| **DSpark (`mtp.safetensors`)** | `3` layers (`local_layer_ids=[0, 2]` SWA 1024, L1 Full), `H=2304, Hq=24, Hkv=8, D=128, I=9216`, `rope_theta=1e6`, `block_size=8` (1 anchor + 7 mask), `markov_rank=256`, `target_layer_ids=[5, 23, 41, 48]` (corresponding to input partials of logical layers 5/23/41 and final-norm output `48`); shares Main `embed` / `embed_norm` / `unembed` |

---

## 3. Component Contracts and Directory Plan

### 3.1 C1 · Converter & `.ninfer` V3 Schema (`tools/convert/inkling2.py`, `official_recipes.py`)

- **Component partitioning**: `text` (required), `vision` (optional), `draft` (optional, sourced from `mtp.safetensors`).
- **Key parameter mappings and conversion rules**:
  - **Main Attention fused projections**:
    - SWA physical layers: `q_r_gate_k_v` is merged into a contiguous parent `[8576, 2304]` (order: `Q 3072 | R 384 | gate 3072 | K 1024 | V 1024`); pass 0 runs a single `linear_split(8576, 2304)` producing 5 outputs; in Loop Core pass > 0, the first `6528` rows are borrowed as `q_r_gate` (`linear_split(6528, 2304)`), and the trailing `2048` rows are split into logical `K`/`V` roles for `linear_pair(1024, 2304)`;
    - Full physical layers: `q_r_gate` merged as `[6528, 2304]`, `K`/`V` separate `[1024, 2304]`, `k_sconv.weight_proj` / `v_sconv.weight_proj` as `[32, 2304]`;
    - `attn_sink_proj.weight` preserved as `[24, 2304]` (fused inside `relative_attention_prepare`, zero standalone GEMM);
    - `rel_logits_proj.proj`: transposed from checkpoint `[16, 1024]` to `[1024, 16]` (Xinfer `{16, 1024}`, `d_rel=16` fastest);
    - ShortConv weights: SWA `k_sconv.weight`/`v_sconv.weight` `[1024, 1, 4]` transposed to `[4, 1024]` (Xinfer `{1024, 4}`, oldest-to-newest); Full `k_sconv.static_w`/`v_sconv.static_w` `[4, 1024]` kept as-is (newest-to-oldest); `attn_sconv.weight`/`mlp_sconv.weight` `[2304, 1, 4]` transposed to `[4, 2304]` (Xinfer `{2304, 4}`);
  - **Block-AttnRes & Loop Controllers**:
    - `attn_res.attn_queries.{0..22}` bound to physical layers `1..23` (layer 0 has no `attn_query`), stored as raw FP32 weights, passed at runtime with `query_scale = 1/sqrt(H)`;
    - `middle_cycle_cross_pass_queries` (`[24, 2304]`) and `middle_cycle_cross_pass_kv_queries` (`[24, 2304]`) reorganized per core layer into `[4, 2304]` FP32 (order: `attn, k, v, mlp`);
    - Core layer `controllers.{attn,k,v,mlp}` stacked per the `LoopMessageWeights` contract into `attn_kv_down [3, 64, 4608]`, `attn_kv_up [3, 4608, 64]` (`[gain; forget]`), and `mlp_down [1, 64, 4608]`, `mlp_up [1, 4608, 64]`;
  - **Main MoE**:
    - L0–19: new `InklingNvfp4Source` reads `w13/w2_weight` (U8), `*_scale` (F8_E4M3), `*_amax` (F32 `[128]`), and `*_outer_scale_denominator` (F32 `[1]`), computes per-expert `multiplier = amax[e] / denom`, de-interleaves `w13` even/odd rows into `[gate(0..1151); up(0..1151)]`, and writes directly via `import_encoded` to `nvfp4_mul` (`batched_block_scale_k16_m128x4_v1`);
    - L20–23: new `InklingMxfp8Source` reads `w13/w2_weight` (F8_E4M3) and `*_scale` (U8 UE8M0), synchronously de-interleaves `w13` even/odd rows, and writes directly via `import_encoded` to `mxfp8` (`AllowA8`);
    - Per-visit `Use`: `text/layers/{l}/moe/experts/{gate,up,down}` declares distinct input names `mlp_in_p{p}` / `mlp_act_p{p}` per logical pass `p`;
  - **Vision**: `q_proj/k_proj/v_proj` weights and biases merged into `qkv_proj [3072, 1024]` + `qkv_bias [3072]`; all other tensors mapped 1:1;
  - **DSpark (`draft`)**:
    - `q/k/v_proj` merged into `[5120, 2304]`, `k/v_proj_ctx` merged into `[2048, 2304]`, `gate/up_proj` merged into `[18432, 2304]`;
    - `markov_head.rnn_proj.weight` (`[768, 5120]`) split column-wise into `w_recurrent [768, 512]`, `w_hidden [768, 2304]`, and `w_frnn [768, 2304]`; `rnn_proj.bias` converted to FP32 `[768]`;
    - `markov_w1` trimmed to `[200064, 256]`; `fuse_weight` converted to `fuse_alpha = softmax(fuse_weight.float(), dim=-1)` FP32 `[4, 4]`; offline FP64 computation of `fold_weight [200064, 256]` and `fold_bias [200064]`;
    - Shares `text/token_embedding`, `text/embed_norm`, and `text/output_head`.
  - **Recipe**: `inkling2` (defaults to exporting `A16Only` NVFP4_MUL + `AllowA8` MXFP8, while supporting `--calibrate` to emit an `activation_calibration` plan for the follow-up calibration branch).

### 3.2 C2 · Common Text Extensions & Inkling Frontend Boundary

| Layer | Files | Responsibilities & Boundaries |
|---|---|---|
| Common `src/text/` | `src/text/tokenizer.cpp` | Add `BpeSplit::O200k` pre-tokenization rule (matching Inkling `tokenizer.json`'s `o200k_base` regex); all remaining `ByteLevel` / BPE / added special tokens are fully reused |
| Common `src/models/common/frontend/` | `output_session.{h,cpp}` | Without altering existing Qwen/GLM `ReasoningFormat` paths, add a "full-delegated block decoding" mode: when `BodyDecoder` handles structured output, pass it the stream including structural control tokens so it can directly emit `Reasoning / Content / ToolCall` events and provide a forced-close hook for `thinking_budget` |
| Inkling-specific `src/models/inkling2/frontend/` | `resources.{h,cpp}`, `chat_template.{h,cpp}`, `prompt_layout.{h,cpp}`, `processor.{h,cpp}`, `block_decoder.{h,cpp}`, `tool_contract.{h,cpp}`, `tool_grammar.{h,cpp}`, `output.{h,cpp}`, `frontend.{h,cpp}` | ① Parameter normalization (7 `ReasoningEffort` tiers + `[0.0, 0.99]` float + `enable_thinking=false → 0.0` + `developer → system`); ② Reuse `third_party/llama-jinja` to render `chat_template.jinja` (preserving `literal_spans` / `regions`) and append generation prefix (`<|message_model|>` or continuation header); ③ Block-level state machine parsing `<|content_thinking|>` / `<|content_text|>` / `NAME<|content_invoke_tool_json|>` / `<|end_message|>` and `<|content_model_end_sampling|>` stop token; ④ XGrammar constraints (JSON Schema, Tool Choice `auto|required|none`, `parallel_tool_calls`); ⑤ Image preprocessing (alpha checkerboard compositing → 40×40 patches → `-1` padding → expanding `<|unused_200054|>`, rejecting audio/video, supporting images in both `user` and `tool` roles) |

### 3.3 C3 · Configuration, Model Definition, Weight Loading, and New Options

- **Global configuration extensions**:
  - `include/ninfer/types.h`, `src/product/config/{schema,options,configuration}.cpp`, `src/runtime/engine/engine.cpp`, `include/ninfer/observability/snapshot.h`:
    - Add `KvCacheStorage swa_kv_cache = KvCacheStorage::BFloat16` (config key `engine.swa_kv_dtype`, CLI `--swa-kv-dtype bf16|fp8`, default `bf16`);
    - Add `DSpark` to `SpeculativeBackend` (config value `dspark`, `draft_tokens` default `7`, validated in `1..block_size-1`).
- **Model definition and loading** (`src/models/inkling2/{config,definition,weights,load,load/*}`):
  - `Config` parses `text` (with optional `loop_config`), optional `vision`, optional `draft` (`mtp_config`), and derives the logical layer table `logical_layers[48]` (recording `physical_layer`, `pass_index`, `is_swa`, `swa_index` / `full_index`, `block_index`, `starts_new_block`, `capture_aux_slot`);
  - `ModelDefinition` / `ModelShard` reuse `common/bindings.cpp` and `common/weights.cpp`, reading per-visit `WeightUse` at load time (automatically compatible with both `A16Only` and later calibrated `AllowA4` + `activation_input_multiplier`).

### 3.4 C4 + C5 · State/Context/Session, Main Loop Decoder, and CUDA Graph

- **Unified Context storage layout** (`src/models/inkling2/state/`):
  - **Fixed-size `StateImageStorage`**:
    - `40` Main SWA `CyclicKVCacheLayout` layers (`capacity=1024, Hkv=8, D=128`, precision controlled by `engine.swa_kv_dtype`: 160 MiB `BF16` / 80.6 MiB `FP8`);
    - `48` ShortConv layers (4 width-3 BF16 states per layer: `k_conv [1024,3]`, `v_conv [1024,3]`, `attn_sconv [2304,3]`, `mlp_sconv [2304,3]`, totaling 1.83 MiB);
    - (Optional DSpark) `2` DSpark SWA `CyclicKVCacheLayout` layers (`capacity=1024`, BF16/FP16, 8 MiB) + `f_rnn` / anchor aux buffers;
  - **Dynamic `PagedKV` page pool**:
    - `8` Main Full `PagedKV` layers (`page=64, Hkv=8, D=128`, precision controlled by `engine.kv_dtype`: `BF16` or `FP8`);
    - (Optional DSpark) `1` DSpark Full `PagedKV` layer (BF16/FP16).
- **Small op completion (prerequisite for S4, 1 tiny shape)**:
  - Full physical layers' `k_sconv.weight_proj` and `v_sconv.weight_proj` (`[32, 2304]` each) add an `n32_k2304` RTX 5090 BF16 shape to `linear_pair` / `linear_projection` (1 launch outputting two contiguous `[32, T]` tensors, weights only 288 KB, avoiding changes to the existing `linear_pair n1024_k2304` contract).
- **Main Loop Decoder execution flow** (`src/models/inkling2/execution/text.cpp`):
  1. `embedding(tokens)` → `rmsnorm(embed_norm)`; if Vision features are present, write Vision embeddings into `<|unused_200054|>` slots **after `embed_norm`**;
  2. Initialize Block-AttnRes residual stack `stack[max_blocks]` (for `core=[6,18), block=6`: at most 4 completed blocks + 1 running partial);
  3. **Prelude (L0–5)** → save `prelude_partial` and `prelude_blocks` → **Core (L6–17 × 3 passes)**:
     - `pass == 0`: standard layer execution;
     - `pass > 0`: each layer builds 4 `messages[attn,k,v,mlp]` from the previous pass's `bank` (the 2 blocks produced by the prior core pass) via `block_attn_res(queries=message_queries[4])`, then blends Q/K/V inputs via `loop_message_blend_rmsnorm(S=3)` and MLP input via `loop_message_blend_rmsnorm(S=1)`;
  4. **Coda (L18–23)** → final `block_attn_res(output_query, norm_weight=final_norm)` → `linear(unembed, FP32)` → `logit_softcap(30.0)`;
  5. **Intra-layer computation**:
     - Projections: SWA pass 0 runs `linear_split(8576, 2304)`; Full and SWA pass > 0 run `linear_split(6528, 2304)` + `linear_pair(1024, 2304)` (Full additionally runs `linear_pair(32, 2304)` to generate `k_dyn, v_dyn`);
     - `relative_attention_prepare` (fusing Q/R clip+log-scale, K/V static/dynamic conv, K clip / V RMSNorm, BF16/FP8 encoding into PagedKV or SWA `chunk_kv` / W=1 direct write to CyclicKV, and `sink` projection);
     - `relative_softmax_attention` (SWA/Full, Decode/Verify/Ragged, BF16/FP8) → SWA non-W=1 paths commit the accepted prefix after attention and verification via `relative_attention_commit_cyclic_kv`;
     - `linear(wo_ud 2304×3072)` → `short_conv_block_attn_res` (fusing `attn_sconv` + pre-MLP AttnRes);
     - `topk_sigmoid_route` → `routed_swiglu` (L0–19 `NVFP4_MUL` / L20–23 `MXFP8`, `SoftcappedSwiGLU(4.0, 25.0)`) → `short_conv_block_attn_res` (fusing `mlp_sconv` + residual update + next-layer AttnRes);
     - When DSpark is enabled, write input partials at `logical_layer ∈ {5, 23, 41}` and the final `final_norm` output (slot `48`) into `aux_hidden[4, H, T]`.
- **CUDA Graph & Execution Modes**:
  - Prefill (including multi-request text-only Packed Prefill) and Replay use Eager + Ragged operators;
  - Decode and Speculative Verify use flat `DecodeGraphSuite` + `ContextBucketSite` (leveraging the fixed `DecodeGraphKernelPatch` PDL edge support), accurately covering Full KV bucket switching, ShortConv snapshot/commit, and SWA `chunk_kv` commit.

### 3.5 C6 · Vision Encoder (`src/models/inkling2/vision/`)

- Integrates with `common/vision/{resources,window,execution}` bounded media window budgeting;
- Image execution flow (independent attention segment per image):
  1. CPU preprocessing outputs `[N_cell, 40, 40, 3]`, normalized via exact CLIP → PE `[-1, 1]` and reshaped into native `[N_native, 1200]` (20×20×3) patches;
  2. `linear(1024×1200)` → insert per-image CLS row + `embedding_interpolate_add` (32×32 bilinear-interpolated positional embedding; CLS row adds `class_embedding + cls_position_embedding`) → `layer_norm(ln_pre)` → `layer_norm(L0.ln_1)`;
  3. 23-layer ViT: `linear_split(3072×1024+bias)` → `rope_2d_interleaved` (CLS row identity) → `packed_softmax_attention(D=64, H=16)` → `linear_bias(1024×1024)` → `scaled_residual_add_layer_norm(ls_1, ln_2)` → `linear_bias(4096×1024)` → `gelu` → `linear_bias(1024×4096)` → `scaled_residual_add_layer_norm(ls_2, next_ln_1)`;
  4. Strip CLS rows, reorder in 2×2 merge order `[N_cell, 4096]` → `linear(4096×4096)` → `gelu` → `linear(2304×4096)` → write directly into the corresponding `<|unused_200054|>` slots after Main `embed_norm`.

### 3.6 C7 · DSpark 3-Layer Speculative Backend + Markov RNN Head (`src/models/inkling2/{execution/dspark,program/dspark}`)

- **Context materialization** (at end of Prefill and after each Accept round):
  - On committed tokens' `aux_hidden[4, H, T]`, each layer `l ∈ {0, 1, 2}` runs `weighted_sum_rmsnorm(fuse_alpha[l], dflare_norm)` → `linear_split(2048×2304)` → `rmsnorm_rope(k_norm_ctx)` → `kv_cache_append` (L0/L2 write to 1024-slot CyclicKV, L1 writes to PagedKV);
  - On each request's last committed token, compute `f_rnn [H, B]` using `fuse_alpha[3]` + `markov_head.dflare_norm`.
- **Draft block inference and autoregressive Markov sampling**:
  - Construct `[anchor, mask × 7]` (anchor passes through shared `embed → embed_norm`; mask positions are filled with `mask_embed`);
  - 3-layer Draft: `rmsnorm` → `linear_split(5120×2304)` → `rmsnorm_rope(24, 8)` → `sliding_window_attention` (L0/L2) or `context_softmax_attention` (L1) → `linear_add(2304×3072)` → `rmsnorm` → `linear_swiglu(18432×2304)` → `linear_add(2304×9216)` → `rmsnorm_pack_tail(H=2304)` to extract the 7 draft positions;
  - `linear(unembed 200064×2304, BF16)` produces `base_logits`; `markov_rnn_context(hidden, f_rnn)` precomputes the 7-step context once;
  - Serial 7 steps: `markov_rnn_step` → `markov_logits_add_softcap(token_domain=200058, softcap=30.0)` → greedy/stochastic sampling yields `draft_token[i]` as `prev_tokens` for the next step;
- **Target verification and acceptance**:
  - Target verifies `W = 1 + draft_tokens` tokens in parallel (ShortConv snapshot + SWA `chunk_kv`), determines `accepted` length via `speculative_accept_sparse_drafts` (`token_domain=200058, physical_rows=200064`), then commits ShortConv snapshots and SWA `relative_attention_commit_cyclic_kv` and incrementally materializes DSpark Context KV.

---

## 4. Implementation Phases, Parallelism Strategy, and Acceptance Gates

```text
S1: Converter & Recipe + Production Checkpoint Conversion
 │
 ├──▶ S2: Tokenizer(O200k) + OutputSession Block Decoding Extension + Inkling Frontend [Parallel with S3]
 ├──▶ S3: Config / Definition / Loading + engine.swa_kv_dtype & dspark Options [Parallel with S2]
 │
 └──▶ S4: n32_k2304 + State/Context/Session + Main Loop Decoder + CUDA Graph + Engine Registration
       │  ★ Milestone 1: Production Text End-to-End Numerical Parity vs Reference + BF16/FP8 Full & SWA KV PPL Validation
       │
       ├──▶ S5: Vision Encoder (23-Layer PE-Lang ViT) [Parallel with S6]
       └──▶ S6: DSpark 3-Layer Speculative Backend + Markov RNN Head [Parallel with S5]
             │
             ★ Milestone 2: Full-Model Feature Sign-Off (Text + Thinking/Tools/Grammar + Vision + DSpark)
             │
             └──▶ [Subsequent Calibration Branch] ActivationCapture + finalize_calibration → AllowA4 Artifact & PPL/Throughput Sign-Off
```

| Phase | Commit Granularity | Mandatory Acceptance Criteria |
|---|---|---|
| **S1** | `feat(convert): add Inkling2 checkpoint adapter and official recipe` | Python unit tests verify accuracy of `nvfp4_mul`/`mxfp8`/`w13` de-interleaving, vocabulary trimming, and FP64 `fold_weight`; production `Inkling-2-Mini` converts cleanly and passes `Artifact` validation |
| **S2** | `feat(text): add o200k BPE pre-tokenizer split mode` + `feat(inkling2): add Inkling frontend, block output decoder, and image processor` | Tokenizer matches production HF `tokenizer.json` token-for-token; chat rendering matches reference; streaming thinking/content/tool_calls + XGrammar + ImageProcessor CTests all pass |
| **S3** | `feat(config): add swa_kv_dtype and dspark speculative backend options` + `feat(inkling2): add config, model definition, and weight loading` | Production `.ninfer` load validation unit tests pass; zero warnings across build targets |
| **S4** | `feat(linear): add RTX 5090 BF16 32x2304 pair projection` + `feat(inkling2): add state, main loop decoder, CUDA graph, and engine registration` | Production `Inkling-2-Mini` (`A16Only`) first-step and multi-step logits validated against independent PyTorch reference; Eager vs CUDA Graph parity; `Full(bf16/fp8) × SWA(bf16/fp8)` PPL validation; CLI / Serve / Prefix Cache / Packed Prefill pass |
| **S5** | `feat(inkling2): add PE-Lang vision encoder and multimodal execution` | Vision features verified against PyTorch reference; single-image/multi-image/transparent/non-divisible-dimension end-to-end generation and media cache tests pass |
| **S6** | `feat(inkling2): add DSpark speculative backend and Markov RNN head` | DSpark greedy/sampled/constrained decoding matches non-speculative outputs; measured production acceptance rate and RTX 5090 throughput report; multi-turn/Prefix Cache/abort-resume regressions all pass |
