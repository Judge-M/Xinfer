# Qwen3.5 Architecture

Qwen3.5 Dense and MoE share a hybrid attention architecture, while FFN uses their respective mathematical implementations.
Registered Qwen3.6/3.8 27B and 35B-A3B are instances of them; names and quantization combinations do not create new execution entry points.
Configuration and bindings are maintained by [config](../../src/models/qwen3_5/config.cpp) and
[load](../../src/models/qwen3_5/load/) respectively.

## Computational Structure

```text
embedding / Vision features
  -> multiple pre-norm residual layers: GQA or GDN -> Dense FFN or MoE
  -> final norm -> Main head
```

Config determines layer ordering, heads, widths, and component relationships, while native code determines fixed math. Text uses offset RMSNorm
with gain `1+w`; it must not be pre-rounded into a plain BF16 gain during conversion. Full GQA carries an output gate,
with Q/K using head norm and partial interleaved MRoPE. GDN uses causal convolution, Q/K normalization,
gated delta recurrence, and gated norm, with state independent per layer/head.

Dense uses SwiGLU; MoE uses global top-k softmax routed experts plus a shared expert with an independent sigmoid gate.
Representation choices do not alter routing or the mathematical position of the shared expert. Exact formulas, aliasing, and rounding contracts are in
[Ops](../../include/ninfer/ops/); the model only handles layer composition and actual parameters.

## Representation and Execution

The converter can choose groupwise INT, NVFP4, BF16, etc. for different logical roles.
Activation permission belongs to the use site; the actual Op is responsible for its format and geometry support. Norms, convolutions, and logical row order
are aligned by converter/load without runtime repacking. See [Weights and Loading](weights-and-loading.md) for common relationships.

Local execution uses native Session and RankProgram. 27B Dense and 35B MoE preserve their respective FFN compositions;
MoE can use GPU-resident or RTX 5090 [hybrid execution](expert-weight-cache.md).
Speculative backend, proposal head, and Vision are selected at startup; unselected components consume no execution resources.

## State and History

Full continuation state includes GDN recurrent/conv, continuation hidden, and the fixed-size state of the selected draft backend.
Main GQA, MTP, and DFlash layers requiring full context each maintain their own history.
DFlash local cyclic KV belongs to State; temporary query KV, verify records, and candidate distributions belong to frame.

Checkpoints preserve State, history coverage, and position identity from the same actual execution.
Plain-text multi-request Prefill packs multiple concurrent requests into the same execution step via [RaggedSequenceView](../../include/ninfer/ops/ragged.h),
executing a single pass along the native varlen routes for GDN, causal convolution, and Causal Softmax Attention, ending by writing each segment's
`continuation_hidden` via `scatter_ragged_last_columns` and gathering all rows to be sampled (including zero-token exact cache hit rows) in one shot via `ops::gather`.
Vision Prefill and Replay still advance exclusively per single request; save and scheduling boundaries are decided uniformly by Session.
Storage, references, Host restoration, and preemption reuse [Context Management](context-management.md) rather than building separate per-model caching policies.

## Speculative Backend

MTP is a private attention + FFN block whose conditioning uses Main's final normalized hidden state,
with input formed by concatenating separately normalized embedding and hidden. The stable Main/MTP frontier is
`F / max(F-1, 0)`; tokens, hidden states, and positions are interpreted by true pairing. Under packed Prefill, ragged
`prepare_causal_pairs` and ragged `kv_cache_append` complete cross-segment history alignment and KV writes in a single pass; media placeholders use the corresponding composed embedding.

DFlash/DFlash2 captures conditioning from the residuals of designated Main layers and proposes multiple tokens at once via a masked block.
DFlash2 adds dynamic convolution and a conditional candidate path; under packed Prefill, both DFlash1 (local cyclic + full paged) and DFlash2
(5-layer fused `context_kv_materialize`) materialize context KV for all segments in one pass using each segment's sliding-window truncation index.
Their context append, proposal distributions, and state restoration differ from MTP; see [Speculative Execution](speculative-decoding.md).

Indexed proposal heads are an independent optional representation mapped back to true token IDs via a row map; the target still uses the full
Main head. Different proposals only alter acceptance behavior and cost, not target verification responsibilities.

## Vision and Frontend

Qwen Vision uses patch projection, a transformer tower with positional encoding, and a spatial merger.
Its LayerNorm, Q/K RoPE, and GELU forms are maintained by Vision math rather than borrowing Text's offset norm.
The shared Qwen processor produces patches, media spans, and 3-axis positions; Main substitutes media columns after embedding.

Text positions advance with the media grid, and decode preserves the corresponding position offsets. Media content and positions together form prefix identity;
comparing placeholder tokens alone is insufficient for reuse. Preprocessing and GPU windows use the [shared bounded media mechanism](frontend.md#bounded-media-preparation).

The shared Qwen Frontend handles templates, thinking, tool formatting, and output transactions; product protocols do not parse model tags.
Composition entry points for the model and frontend are located in [qwen3_5](../../src/models/qwen3_5/) and
[common/qwen](../../src/models/common/qwen/).
