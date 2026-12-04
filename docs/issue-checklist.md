# Open issues

This file tracks issues that still need resolution or current evidence; it is neither stable
architecture documentation nor a live reflection of GitHub issue status.
Completed records and legacy implementation patches remain in Git/Issue history. Items whose
original reports lack a current reproduction remain marked as pending verification.

## Correctness and resource behavior pending verification

| Source | Remaining work |
|---|---|
| [#399](https://github.com/Neroued/ninfer/issues/399) grammar violation | Capture a replayable request along with the failing token/matcher state, distinguish model output, constrained decoding, and internal state errors, and then determine the proper error-isolation boundary. The original trigger cause is unconfirmed. |
| [#391](https://github.com/Neroued/ninfer/issues/391) NVFP4/VFIO crash | Requires the first failing kernel and exact workload from the reporting environment; existing asynchronous error locations do not establish root cause. |
| [#394](https://github.com/Neroued/ninfer/issues/394) deep prefix retention | Fix multi-turn workloads and retention preconditions to verify whether deep prefixes still miss under current input identity, retention, and eviction policies. |
| [#371](https://github.com/Neroued/ninfer/issues/371) continuation after cancellation | Check retention semantics of the previous complete recovery point when cancelling, editing, and retrying after taking over an old checkpoint. |
| [#349](https://github.com/Neroued/ninfer/issues/349) proposal CDF | Verify consistency between the actual draw and output q under cumulative rounding. Currently, if no item hits, execution falls back to the last positive-probability item, so the old fixed-tail description no longer applies. |
| [#381](https://github.com/Neroued/ninfer/issues/381) Direct I/O | Verify against the real short-read contract between `read_direct` and callers rather than treating a single `pread` itself as a full-read guarantee; buffered storage support is to be decided separately. |

## Performance work

- [#356](https://github.com/Neroued/ninfer/issues/356): Evaluate KV partitioning and merging for
  NVFP4 long-context tiled attention, optimizing along the current QK numerical contract.
- [#364](https://github.com/Neroued/ninfer/issues/364): Investigate the remaining roofline gap at
  small T for RTX 5090 NVFP4 down projection; locate based on current production dispatch and full
  entry-point cost.
- [#370](https://github.com/Neroued/ninfer/issues/370): Evaluate the benefit, temporary-tensor peak,
  and CPU thread contention of weight job parallelism; existing I/O prefetching does not equate to
  parallelizing multiple full quantization jobs.

### MLA performance

BF16/FP8 Kpool MLA is integrated into the model, while roofline sign-off across the full target
regime remains incomplete:

- Scattered Kpool4 reads, actual cross-query reuse, and factor-mapping cost during long-context prefill.
- Key rescan, candidate access, and Top512 cost in the long-context multi-batch Indexer.
- Analyze fresh prefill separately from small chunks with an existing long prefix; schemes that
  materialize expanded K/V include extra generation, storage, and consumption costs.
- Preserve real curves across different latent/index formats, ragged batches, and selection reuse;
  only reuse under explicitly identical selection, and do not interpret storage compression ratios
  or single-stage event times as full-branch speedup.

Measurement entry point: [Kpool benches](../bench/ops/softmax_attention/kpool_mla/);
methodology: [Op development](maintainer/op-development.md#tuning-and-measurement).

## Pending decisions

- [Qwen4-27B architecture and quantization](designs/qwen4-27b-rtx5090.md): confirmation of candidate geometry, official source weights, and final recipe.
- [#395](https://github.com/Neroued/ninfer/issues/395): whether to extend long tool names, along with constraints, history, and protocol boundaries.
- [#348](https://github.com/Neroued/ninfer/issues/348): separate evaluation of new Responses fields and external tool execution responsibilities.
