# Speculative Execution

Proposal, target verification, output decisions, and state adoption share [Engine transactions](engine-architecture.md#commit-publish-and-retire).
Backends define how to propose, what history is required, and how to recover; the common execution layer does not derive a model's frontier math.

## Acceptance and Canonical Adoption

A round first produces drafts, which are then verified by the target to form licensed outputs. Frontend selects the final prefix based on stop conditions, EOS, budget, and cancellation,
after which Session commits the corresponding input state. Accepted draft count, generated candidate count, and final adopted input count
are interpreted separately and must not be swapped directly in terminal paths.

The anchor needed by the target to process subsequent inputs may already be externally confirmed yet not executed.
After adopting N inputs, State/history and continuation hidden correspond to that prefix; the last new output becomes the next round's
anchor. Rejected suffixes do not enter checkpoints, and associated frames are reused after the last consumer finishes.

Stochastic acceptance uses the actual proposal distribution q and processed target distribution p, with rejection correction using the corresponding residual distribution.
The greedy route accepts by target argmax. Grammar, penalties, and vocabulary truncation take effect at their respective mathematical positions;
q must not be truncated to fabricate an alternative proposal. Exact probability contracts are maintained by
[sampling](../../include/ninfer/ops/sampling.h) and corresponding candidate/acceptance Ops.

## Per-Round Verification Length and Capacity Grant

`draft_tokens` determines the window cap K at startup, with maximum target width `W_max = K + 1`.
If Main frontier is F, Decode admission only reserves the anchor advancing to `F + 1` plus required backend state and COW.
Extra draft growth is requested on demand by Session from `ContextDirectory` for immediately available capacity within context and output budgets.
Optional grants neither evict cached prefixes nor trigger preemption. Per-row verification depth `v_i` is bounded by `granted_limit`.

Fixed and Adaptive `SpeculativeLengthPolicy` share `DecodeRoundPlan`, frame views, and commit paths.
When a speculative backend is enabled, each settled real Decode row step falls into exactly one category:
verification round `v_i > 0`, policy bypass `v_i = 0` with `granted_limit > 0`, or boundary/capacity fallback
`v_i = 0` with `granted_limit = 0`. Physical graph width may exceed the current active column count.

## Confidence Readout, Intra-Round Narrowing, and Unbiasedness

Cross-round control (Tier C) maintains exponentially decayed per-position arrival and acceptance counts per sequence, estimating conditional survival rates with hierarchical shrinkage.
Target full-support top-1 probability `p_top1` from `W = 1` plain Decode provides a wake-up signal for the round after a bypass,
allowing low-entropy transitions to enter estimation directly without periodic forced probing. TP vocabulary shards gather each shard's
FP32 max score and log-sum-exp relative to that maximum via AllGather to obtain full-vocabulary `p_top1` and MTP draft head
top-1 confidence, with precision following the [vocabulary Op](../../include/ninfer/ops/vocabulary.h) contract. MTP's actual proposal is an
argmax one-hot distribution, while DFlash2's `q(d)` is given by the candidate-path conditional distribution.

Qwen3.5 MoE's Adaptive `SplitProposal` path (such as CPU expert offload) can narrow before the same-round target forward
based on pre-sampling confidence (Tier S). DFlash reads head top-1 probability, DFlash2 uses stopping conditional probabilities per position along the sampled prefix,
and MTP reads pre-sampling top-1 probability. Narrowing satisfies `W_exec <= W_init` and
`proposed_tokens >= drafted_tokens`. DFlash2 decides per column whether to enter verification in prefix order, then selects a physical route covering that depth.
Under stochastic proposal with `q != p`, whether to verify a column must not be decided using the already-sampled token's `q(d)`;
verification still uses the actual conditional proposal distribution.

## Physical Cost Model, Startup Calibration, and Narrow-Graph Gating

`SpeculativeCostModel` evaluates candidates by `sum_i L_i(v_i) / cost_ns`, where `L_i` is the expected output token count for that row.
Cost features cover target tokens, context-weighted attention, nonlinear saturation of unique MoE experts,
MTP step/row counts, and DFlash block/head work. At startup, Adaptive measures representative boundary geometries on a temporary Context during
`StartupPhase::SpeculativeCalibration`, preserving the shared prefix with COW branches, and fits non-negative weights.
Online, total latency on `DeviceRetired` updates cost via an EWMA of measured/predicted ratios.

Narrow target graphs (`1 < W < K + 1`) in the adaptive masked-block route are gated by remaining Device Context capacity after deducting Graph resources.
Under auto-capacity, the narrow-graph scheme must retain at least 95% of the full-width baseline capacity; this comparison also applies to
block-quantized KV such as NVFP4 and K8V4. `ProposalGraph` in SplitProposal is reused by proposal geometry within the same physical batch bucket,
allowing multiple target widths to share the same masked-block proposal graph.

## Stable Frontier of MTP

Suppose Main has computed `[0, F)` and the next known input is `x[F]`. The steady state is:

```text
Main frontier = F
MTP history frontier = max(F-1, 0)
saved conditioning = Main's true feature at F-1
```

MTP ordinal p pairs Main feature `H[p]` with token `x[p+1]`; only subsequent steps of recursive drafting use the predictor layer's own
hidden state. The exact representation of Main conditioning is model-defined: Qwen3.5/GLM use the final hidden state, while Qwen4Exp uses
the 4-stream residual before the final HC mixer. Media embedding pairing rules also belong to the model.

Each round executes Draft -> Verify -> Decision -> Commit from canonical state. The first step uses true conditioning,
and its history can be adopted directly when pairing and lifetime conditions are met; subsequent required columns are rebuilt using the current round's Main hidden.
Accepting a token does not imply the recursive hidden state equals the true hidden state, so commit cannot finish merely by truncating the draft cache.

Prefill, Replay, and Control likewise build backward-aligned history: root blocks skip pairing for the first token,
and subsequent blocks link using the conditioning saved by the previous block. Multi-request packed Prefill constructs aligned pairings across variable-length segments
in a single call via ragged `prepare_causal_pairs` (skipping the first column only for segments with `main_frontier == 0`, and linking continuation segments with conditioning saved in the source State),
then writes history in one shot via native ragged KV/prepare entry points. History-only paths execute only the stem, projections, and state updates needed to build K/V or latent/index,
without running unnecessary queries, attention, FFN, or heads.

Temporary draft tails, selections, and records belong to frame; canonical history and fixed-size tails belong to Context.
Rules for first-step candidates, true repair, and zero adoption are maintained in the model Program rather than inventing separate state semantics for single-node vs dual-node.

## ReplaySSM

GDN/KDA verify starts from a read-only initial recurrent state $S_0$, producing BF16 readout and compact private transition
records. Storage formats for $S_0$ and folded result $S_m$ follow `linear_state_dtype` (default FP32, optional BF16 with single
RNE rounding on writeback), while internal recurrence accumulation stays in FP32. Each column saves the represented raw key, solved FP32 correction $\delta_t$, and FP32 decay $\alpha_t$.
GDN uses per-value-head scalar decay, whereas KDA uses per-key-channel decay. Because corrections are solved by verify,
records can only be folded from the exact same $S_0$ observed at that time.

Let $\hat{k}_t$ be the normalized key, and let $D_{a:b}$ be the element-wise product of decays from column $a$ to $b$ (inclusive), with an empty product equal to 1.
When adopting the first $m$ columns, the closed form of the recurrent state is:

$$
S_m = S_0 \operatorname{diag}(D_{0:m-1})
      + \sum_{t=0}^{m-1} \delta_t
        \bigl(\hat{k}_t \odot D_{t+1:m-1}\bigr)^\top.
$$

Fold can compute this expression in a chunked streaming manner. Readout and fold state both approximate the mathematical recurrence on represented inputs, verified against an independent numerical reference
and checked across trajectories of consecutive multi-round adoptions. Projections, causal convolutions, and activations are also validated against their respective mathematical contracts.

Convolution history takes exact BF16 words as `tail_3(source.conv || conv_record[0:m])`. Invalid output columns of Verify
write BF16 `+0`, while invalid suffixes of transition records and the source State remain untouched; convolution records define only the valid prefix.
Zero-length verify does not read State selectors or fields, and zero-adoption fold does not access State or records. Fold reads only the adopted
prefix, leaving records and metadata untouched. Frames continue holding records, and State is retained until the last consumer completes. Exact read/write domains are specified in the
[GDN](../../include/ninfer/ops/gdn_replay.h) and [KDA](../../include/ninfer/ops/kda_replay.h) contracts.

## DFlash and DFlash2

DFlash forms conditioning from full residual features of designated target blocks and builds each draft layer's context
K/V. One round takes an anchor plus masked columns as input and generates proposals in one shot using non-causal masked-block attention;
it does not run MTP step by step. Context prefill only materializes conditioning K/V without running the full draft FFN; multi-request packed Prefill
truncates each segment by its window tail and materializes local cyclic and full paged context for all segments in one pass via native ragged paths.

Local draft layers use cyclic KV, and full layers use paged history.
Query blocks, candidate paths, and proposal probabilities belong to the current round's scratch. DFlash2 adds dynamic convolution and conditional candidate selection;
its actual q comes from candidate paths and must not be replaced by per-column independent argmax or softmax.

DFlash proposals are one-hot; DFlash2 preserves the actual conditional distribution. Their physical proposal width at the request tail may differ from the
effective target width; shortening a non-causal block can change all proposals and does not require identical prefix results.

After Target commits, adopted conditioning can be staged as pending features. Draft context is backfilled before the next proposal or before retaining a complete
checkpoint; pending features themselves are not a complete checkpoint. Recovery requires target State,
draft context, and their respective frontiers to be mutually consistent.

Composition code is in [Qwen3.5 draft](../../src/models/qwen3_5/execution/draft.cpp) and
[GLM5Next DFlash2](../../src/models/glm5next/execution/dflash.cpp),
with mathematical interfaces in the corresponding attention, dynamic convolution, and candidate selection Ops.

## DSpark

Inkling2 uses a 3-layer DSpark draft model (2 cyclic SWA layers + 1 full paged KV layer, `block_size=8` corresponding to `1..7` drafts) and a recurrent Markov RNN head (`rnn_hidden`). Multi-layer hidden states tapped from the backbone at `target_layer_ids` are fused via `weighted_sum_rmsnorm` into draft context K/V; the proposal stage executes non-causal attention over anchor + mask block, then the Markov RNN combined with persistent state `dspark_f_rnn` generates sparse/conditional candidate distributions. Backbone verify validates candidates via short-convolution snapshot records and full/cyclic KV, and the commit stage folds short-convolution history along the final accepted prefix while advancing DSpark context and `dspark_f_rnn` in sync. In adaptive mode, narrow target graphs cover `{2, 4, K+1}` widths subject to the same 95% capacity gating constraint. Implementation is in [Inkling2 DSpark](../../src/models/inkling2/execution/dspark.cpp) and [Inkling2 Architecture](inkling2-model.md#dspark-and-markov-rnn-head).

## Graph and Lifetime

Graphs maintain stable inputs, frames, and state addressing organized by required compute capacity, with actual active columns, accepted lengths, and sampling
parameters passed as device inputs. When Host grammar depends on drafts, candidates are read back first overlapping with the target forward,
while decision waits for the mask; final commit is still driven by the true adopted prefix.

Record/fold, MTP history repair, tail, and hidden updates may enter the commit graph, but graphs do not own logical frontiers.
Cancellation ends adoption intent while device consumers continue retiring by ticket. Full work permits cover the peak of subsequent commit before verify,
and required space must never be requested from the shared pool after acceptance has already occurred.
