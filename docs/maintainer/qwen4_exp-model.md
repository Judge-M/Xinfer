# Qwen4Exp Architecture

Qwen3.8-Flash-Next uses Qwen4Exp: a combination of GDN/QSA, 4-stream Gated Residual, MoE, and PLE.
Instance dimensions come from config and logical weights come from bindings; an alternative layer implementation is never chosen from the checkpoint name.
Main entry points are [config](../../src/models/qwen4_exp/config.cpp),
[load](../../src/models/qwen4_exp/load/), and [execution](../../src/models/qwen4_exp/execution/).

## Backbone and State

```text
embedding / Vision features -> 4-stream residual
  -> attention HC -> GDN or QSA -> HC combine
  -> FFN HC -> routed + shared MoE -> HC combine
  -> final HC mixer -> Main head
```

PLE is added before attention HC on layers specified by config. HC streams are along the feature axis and do not increase the token count for GDN, QSA, or MoE. The sample hidden from the final mixer and the 4-stream residual before the mixer are distinct results;
MTP conditioning uses the latter.

GDN forms QKVZ and controls from the HC input. Q/K/V pass through causal convolution and SiLU, while Z bypasses convolution;
the recurrent output passes through a direct-gamma head norm and `sigmoid(Z)`, then projects back to hidden.
The convolution SiLU and the output gate sigmoid belong to different positions.

QSA stores full main K/V; 4-token compression applies only to the index key. Pooled keys from completed blocks pass through norm/RoPE
for scoring, and all query heads share the TopK block set; Sparse GQA additionally consumes the visible tail of incomplete blocks.
Indexer scores are not added to attention logits. Raw index tails and positions belong to fixed-size State, while full history belongs to KV.

A complete checkpoint also includes GDN, PLE conv, continuation hidden, and state required when MTP is enabled.
The raw token ledger and model frontier belong to Session. Specific restoration, sharing, and allocation follow [Context Management](context-management.md).

## Weight Selection and Merging

The Flash Next recipe adopts the following primary trade-offs; exact parameter mappings are maintained by
[converter](../../tools/convert/qwen4_exp.py).

| Role | Selection |
|---|---|
| Main routed experts | Imported NVIDIA NVFP4, A4 allowed |
| Large GDN projections, Main QSA Q/gate and O | Q8 A16 |
| MTP routed experts | Block-FP8, A8 allowed |
| HC, control projections, shared, main head, Vision, other retained projections | BF16, preserving corresponding math boundaries |
| PLE table | NF4, exact BF16 lookup output |
| Optimized MTP head | Extra full-vocabulary Q4 A16 generated from the Main source head without vocabulary pruning |

Offset norm preserves source offset words; `1+w` and HC scaling are not pre-folded into low-precision weights.
GDN/PLE convolutions are converted to tap-outer, channel-contiguous layout while preserving tap temporal order.
NVFP4 weight divisors and activation divisors belong to weights and Use respectively; see [Weights and Loading](weights-and-loading.md).

Merged projections preserve logical roles. Different representations in Main QSA remain separate; MTP's K, V, and index-K are placed in a contiguous prefix of the same BF16 parent, followed by Q, gate, and index-Q. Full projections and history-only computation share weights to avoid multiple small Linears during history backfill. TP slices by role before merging rather than naively splitting a whole QKV-like parent in half.
LinearSplit writes each segment's contiguous output directly, so the model does not re-arrange those projection results.

## PLE

PLE looks up bigram and trigram hashes of raw tokens in tables, combines the lookup embeddings, and applies projection, gate, and dilated convolution to the residual. Visual features do not replace the token IDs fed to the hash.
Lookup, projection, and convolution each have their own representation and history contracts; table residency location does not alter Main's consumption semantics.

The disk path reads row-by-row from the V3 NF4 table using a bounded row cache and prepare/upload slots; known portions of the input can be prepared incrementally, and computation consumes stable embeddings with readiness dependencies. Upload slots are not reused until the last GPU consumer finishes.

The dual-node Device path places tables by shards; each rank performs lookup, merges exact words, and then executes the replicated PLE computation.
Data production can overlap with preceding computation; Main graph capture is not arbitrarily fragmented by disk or Device source.
PLE cache does not belong to request State; only convolution history and the true token frontier participate in restoration.

Implementation entry points: [PLE](../../src/models/qwen4_exp/ple/),
[Device lookup composition](../../src/models/qwen4_exp/program/device_ple.cpp).

## Parallelism and Placement

| Component | Dual-Spark Partitioning |
|---|---|
| GDN / Sparse GQA | TP across complete heads; O produces partial contributions followed by reduction |
| QSA Indexer | Projections, scoring, and index cache/tail replicated for local GQA use |
| HC / residual | Replicated; consumes fully reduced results |
| Routed experts | Expert intermediate TP under TP2/EP1; full expert EP under TP2/EP2 |
| Router / shared | Router replicated, shared intermediate TP; contributions summed uniformly |
| Embedding / head | Embedding replicated, head vocabulary TP |
| PLE / Vision | PLE tables sharded; Vision weights replicated, partitioned by independent encoding units |

EP preserves global expert IDs and routing coefficients without renormalizing over the local subset. TP splits GU and down along the corresponding intermediate dimension simultaneously, refining block-FP8 with value preservation when necessary. The shared expert contributes only one full mathematical result.

Replicated decisions for Router/Indexer use identical inputs and execution conditions; the model requires identical discrete outcomes and cannot substitute a single Op's approximate accuracy tolerance for agreement requirements. Exact slicing, expert mapping, and communication are maintained by
[ParallelPlan](../../src/models/qwen4_exp/parallel/plan.cpp).

RTX 5090 can also run the CPU/GPU hybrid path for Main experts via the [expert cache](expert-weight-cache.md).
Spark uses GPU computation; Context holds local State/KV on each rank, and ordinary TP histories form a complete joint recovery point.

## MTP, Vision, and Graph

MTP uses private HC/QSA/MoE layers, shares embedding with Main, and shares the Main head by default; optimized mode only changes its draft head binding. Conditioning is Main's 4-stream residual, and the stem preserves this feature relationship.
Stable frontier, first-step adoption, and history repair with true conditioning are covered in [Speculative Execution](speculative-decoding.md).

Vision reuses the Qwen tower and MRoPE input mechanism. Encoded features and prefill windows hand off by true media spans,
and state/prefix identity include both media and positions. Resource mechanisms are in [Frontend](frontend.md).

Resident decode captures the contiguous device body, while QSA updates local kernel parameter slices within the flat graph by `ContextBucket`.
Normal/MTP decisions and final state adoption preserve their respective dependency boundaries. Offload preserves required handoffs for CPU experts,
while Prefill, Replay, and the Vision encoder use eager execution. Plain-text multi-request Prefill executes native ragged packing end-to-end on the eager path across
GDN, causal convolution, Host/Device PLE (`ngram_embedding_lookup` / `ple_conv` / `ple_state_extract`),
QSA (`prepare_update` / `indexer` / `sparse_gqa`), and MTP history backfill (`qsa_prepare_kv_update`),
ending with `scatter_ragged_last_columns` and `ops::gather` for `sample_hidden` writeback and batched sampling gather.
Graph catalogs and node selection belong to [Program](../../src/models/qwen4_exp/program/);
documentation does not maintain executable counts or per-shape dispatch tables.
