# GLM5Next Architecture

The native architecture for GLM-5.3-Flash is `Glm5NextForCausalLM / glm5next_text`.
It combines KDA, Kpool Sparse MLA, mHC, dense/MoE FFN, an independent Vision tower, and optional MTP or DFlash2.
Config determines instance layer ordering and dimensions; Ops determine the executable scope. Deployment of the full artifact uses dual Spark nodes.

Definition and execution entry points: [config](../../src/models/glm5next/config.cpp),
[load](../../src/models/glm5next/load/), [execution](../../src/models/glm5next/execution/).

## Backbone

```text
embedding / Vision features -> 4-stream residual
  -> attention mHC pre -> KDA or Sparse MLA -> mHC post
  -> FFN mHC pre -> dense or routed + shared MoE -> mHC post
  -> 4-stream mean -> final RMSNorm -> Main head
```

mHC produces pre/post and mixing coefficients through small projections, normalizes mixing via Sinkhorn, and forms branch inputs and residuals.
When fusing adjacent post/pre stages, it still consumes the already-published BF16 residual; it must not write out one BF16 copy while using unrounded values to generate the next set of coefficients. Other intermediates that do not form a public representation do not introduce artificial low-precision rounding. Exact math is maintained by the [mHC Op](../../include/ninfer/ops/mhc.h).

Text norm uses direct gamma. FFN uses clamped SwiGLU, with the clamp applied before SiLU/product.
The router correction bias only alters expert selection; final coefficients come from the un-biased sigmoid scores. Shared experts are added directly, without Qwen's independent shared sigmoid gate. Instance constants and geometry are obtained from configuration and parameter bindings.

## KDA and ReplaySSM

KDA's Q/K/V pass through causal convolution and SiLU; forget/output gates are produced via their respective low-rank projections.
It uses per-key-dimension decay. Recurrent State supports FP32 (default) or BF16 (`engine.linear_state_dtype`), internal recurrence stays in FP32, and convolution history is BF16.
Long Prefill performs full updates; short speculative verify produces opaque private transition records from a read-only initial State, and upon acceptance folds the adopted prefix from that same initial State.

Verify readout, fold state, and Chunked Prefill are all validated against an independent numerical reference on represented inputs rather than requiring bit-exact equivalence across implementations;
convolution history is moved as exact BF16 words. See [Speculative Execution](speculative-decoding.md#replayssm) for the shared design, and
[KDA](../../include/ninfer/ops/kimi_delta_attention.h) and
[fold](../../include/ninfer/ops/kda_replay.h) for interfaces.

## Kpool Sparse MLA

Text MLA in this instance is NoPE. Prepare simultaneously forms the normalized latent, raw index K/gate, and query projections; every four tokens, the index key is compressed using learned per-channel weights.
The Indexer weights non-negative dot products with signed head coefficients to select full pools; all MLA heads share the selection.
The visible tail of any incomplete pool participates in attention separately, and index scores are not added to attention logits.

MLA stores per-token latents rather than expanded full-head K/V. U_K maps queries into latent space;
after attention, U_V maps back to head outputs before O projection. Indexer history and latents share the original token coverage, while raw K/gate tails belong to State. See
[Kpool MLA](../../include/ninfer/ops/kpool_mla.h) and its
[layout](../../include/ninfer/ops/kpool_mla_layout.h) for the implementation contract.

Prepare binds latent, index-K, pool gate, Q_a, and head coefficients by logical role.
The `glm5next` recipe uses a contiguous history prefix; FP4 Local organizes multiple projection groups according to source representations to avoid changing encodings solely for merging. Full computation, selection reuse, and history-only backfill each consume only their required rows, borrowing the original parent backing.
U_K/U_V retain their factored form by splitting the source KV_b during conversion; actual contiguous grouping is expressed by bindings and the recipe.

## Representation Choices

| Role | `glm5next` | `glm5next_fp4_local` |
|---|---|---|
| Main routed experts, dense MLP | NVIDIA NVFP4 divisor representation, A4 allowed | Preserves source `nvfp4_mul`, CSF, and calibration multipliers, A4 allowed |
| Large KDA projections, MLA O, shared GU/down | Q8 A16 | Preserves respective source encodings; MXFP8 uses AllowA8 |
| MTP routed experts | Source BF16 converted to block-FP8, A8 allowed | Preserves source NVFP4 multiplier representation, A16Only |
| Remaining parameters | Preserves BF16 or source FP32 | Preserves source BF16, FP32, MXFP8, or block-FP8 with FP32 scales |

Both recipes use the same architecture and execution entry points. Source encodings and activation auxiliary values are bound by
[converter](../../tools/convert/glm5next.py) and [recipe](../../tools/convert/official_recipes.py);
see [Weights and Loading](weights-and-loading.md) for the common relationships among CSF, multiplicative/divisive scales, and sharded materialization.

DFlash2's own parameters retain the companion's original floating-point representation. Embedding and the full proposal head share the current Main binding, so full does not imply forced BF16. `--proposal` separately generates a full-vocabulary Q4 A16 head selectable by both MTP and DFlash2; this does not alter the target head or DFlash2 decoder weights.

Latent uses the existing `kv_dtype=bf16|fp8`, and KDA recurrent State uses `linear_state_dtype=fp32|bf16`. The Indexer defaults to FP8;
`NINFER_KPOOL_INDEXER_BF16=1` selects BF16 at startup and propagates to all ranks without a separate Engine KV option.
FP8 caches share the E4M3FN/G128/UE8M0 codec; latents keep the original basis, while index keys use a normalized H128 basis.
Raw tail/records stay in BF16. Prepare's FP8 encoding consumes FP32 norm/pooling results without rounding to BF16 first.
Exact computation boundaries are maintained by Op contracts; format compression ratio does not equal end-to-end speedup.

## Parallelism and Placement

| Component | Dual-Spark Partitioning |
|---|---|
| KDA | Heads TP2, conv/recurrent sharded |
| MLA / Indexer | Request ADP2; owner handles full attention and stores that request's latent/index history |
| Dense / shared FFN | Intermediate TP2 |
| Routed experts | TP2/EP1 uses expert TP; TP2/EP2 uses full expert EP |
| mHC / residual, embedding, MTP stem | Replicated |
| Main / draft head | Vocabulary TP2 |
| DFlash2 | Attention heads, FFN intermediate, and feature projection sharded by TP2; remaining small parameters replicated |
| Vision | Weights replicated, partitioned by complete attention segments |

Both sides jointly hold every request's KDA State, and MLA Main/MTP share the attention owner.
State variants use a common field prefix and an owner-only raw tail; checkpoints must cover both KDA shards and histories on the owner. ADP does not split a single request's history in half; it avoids duplicate copies and lets different requests use different pool capacities.
DFlash2 uses its own GQA and sliding-window context; context KV is sharded by heads TP and stored in fixed-size State.
Checkpoints cover both Main and the currently enabled backend's continuation state.

MLA boundaries pack by owner-local rows, and outputs are gathered back into global order before entering the replicated mHC or MTP residual.
Plain-text multi-request Prefill similarly constructs global and local `RaggedSequenceView` grouped by owner: KDA (`kda_input_proj_conv_update` /
`kimi_delta_attention`) and FFN consume the globally packed token stream, while each rank's Kpool MLA (`prepare_update` / `indexer` /
`sparse_mla`) and MTP history backfill execute local owner segments in parallel, ending with `scatter_ragged_last_columns` and `ops::gather` to write back state and gather rows to be sampled. Zero valid rows still follow the communication order. Placement and pressure transitions use the [shared Context policy](context-management.md#attention-dp);
field transitions and slicing are interpreted by [ParallelPlan](../../src/models/glm5next/parallel/plan.cpp) and Session.

## MTP

MTP is a plain-residual MLA + MoE layer without Main mHC/KDA; conditioning is the hidden state after Main final RMSNorm. The stem concatenates normalized embedding and conditioning, with the embedding component at ordinal 0 zeroed out.
Its media inputs use vocabulary embeddings since Main hidden already carries visual content; Main itself still substitutes media embeddings.

When selection reuse is configured, the first draft step produces selections and visible boundaries, and subsequent steps reuse the frozen results.
They still write their own provisional history and must not automatically expand the first step's tail selection range across subsequent positions.
Final adoption reuses the valid first step first, then backfills canonical history using the true Main conditioning; recursive hidden states cannot be treated as true Main hidden solely because a proposal was accepted.

## DFlash2

DFlash2 builds conditioning from features of configured Main layers and materializes each layer's context K/V via feature projection and norm. Draft inputs consist of an anchor and a masked block, passing through GQA, dynamic convolution, and FFN, then using vocabulary candidates and a conditional selector to generate the draft path and actual proposal distribution. Target KDA/MLA and the acceptance process preserve original semantics.

Each layer's K/V/Q use a merged parent, and the context-only path borrows the K/V prefix. Under packed Prefill, each rank gathers and broadcasts feature shards once according to sliding-window truncation indices, and materializes local context KV for all segments in one pass via native ragged `context_kv_materialize`.
Features, candidate distributions, and provisional computations belong to the execution frame; canonical context only adopts committed inputs. Draft window and verification valid lengths are managed separately, and record/state adoption follows [Speculative Execution](speculative-decoding.md).

MTP and DFlash2 are mutually exclusive startup selections, loading only the chosen backend, head, and execution resources.
Composition entry points are in [DFlash2 execution](../../src/models/glm5next/execution/dflash.cpp) and
[Program](../../src/models/glm5next/program/dflash.cpp).

## Graph

The Decode main body is organized by global physical bucket P and each rank's common local Attention bucket L; owner distribution enters through device row mappings rather than enumerating owner vectors. Sampling parameters and actual draft/accepted lengths are input data. Indexer/MLA update local kernel parameter slices within the flat graph by `ContextBucket`, keeping outer communication fixed.
Decision and final commit dependencies are independent; Prefill/Replay use eager execution.
Batch and padding contracts are in [Concurrent Execution](concurrent-execution.md); other shared principles are in
[Speculative Execution](speculative-decoding.md) and [Distributed Execution](distributed-execution.md).

## Vision and Frontend

Vision uses patch projection, a transformer with Q/K RMSNorm and 2D RoPE, 2x2 downsampling, and a merger. It has no Text generation-time KV. The converter reorders weights preserving values according to the processor's patch/merge order, completing downsample input directly as a contiguous view without performing whole-layout conversion at runtime.

Video is partitioned across independent temporal-grid attention segments; complete features are handed to Text in original media order.
The CPU processor, input token expansion, and GPU computation share geometric facts, and execution windows are constrained by the [shared media budget](frontend.md#bounded-media-preparation).

The GLM Frontend handles its own role tags, thinking, and tool syntax, reusing the common tokenizer/Jinja, media resources, grammar, and output transactions. Model-family differences stay in the Frontend; the HTTP layer only consumes common events.
