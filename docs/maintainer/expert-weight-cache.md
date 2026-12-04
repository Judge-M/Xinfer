# Expert Cache and Hybrid Execution

MoE offload on RTX 5090 (discrete GPU targets) splits work between complete Host expert sources and limited GPU replicas.
Spark uses GPU model compute. Common MoE mechanisms reside in [models/common/moe](../../src/models/common/moe/), while each model retains layer wiring, Main/MTP placement, and logical expert identities.

## Weight and Compute Boundaries

`ModelShard` holds immutable weight sources and registration lifetimes; `RankProgram` holds the GPU cache, prefetching, CPU bridge, and actual scheduling. The cache is not part of request State and does not roll back on prefix restore, suspend, or speculative rejection.
Static portions such as shared experts, routers, and MTP remain on GPU, while Main routed experts are placed according to the resource plan.

CPU and GPU consume the same global routing and raw weights/coefficients; subset splitting never renormalizes. Logical expert IDs are independent of physical slots, and unselected addresses are never read. Full-GPU routes continue using optimized fused Ops; hybrid routes compute partial terms separately and merge according to the shared output contract without double-adding shared experts or residuals.

Banks and codecs are maintained by [Weight views](../../src/core/weight_bank.h) and [MoE Op](../../include/ninfer/ops/moe.h). The cache publishes only encoded copies and performs no math or conversion.
CPU reads directly from the Host bank; registered views serve asynchronous CUDA transfers without altering CPU usability of Host addresses.

## Pinned Region and Streaming Windows

After deducting required weights, Context, workspace, bridge, and indices, remaining expert capacity is jointly planned into a pinned region and streaming windows.
The pinned set is selected by per-layer priority and balanced byte budgets, with counts and addresses remaining stable over the cache lifetime.

For large T, a single window only needs to hold missing experts outside the layer's pinned replicas; window capacity and pinned budgets are solved jointly rather than permanently reserving two full-layer banks upfront. Typically two windows alternate loading and prefetching, falling back to one when capacity is tight.
For small T, window space is merged into additional cache to further extend each layer's priority prefix.

| Actual Token Scale | Execution Mode |
|---|---|
| Small T steady state | GPU computes the ready subset and CPU computes the complement; reuses resident snapshots |
| Large T | Current window fills out the full layer for all-GPU compute; alternate window prefetches the next layer |
| Large T returning to small T | Rebuilds only the window's extra set; already-ready experts remain immediately usable, remainder runs on CPU |

Dispatch is based on actual token count and compute profile; Prefill, Decode, Verify, and Control share the same mechanism.
Graph padding does not count toward policy thresholds; bridge, workspace, and Graph capacities are prepared for the physical shape and its possible valid ranges.
Switching modes does not relocate the pinned region. Different per-layer encoded sizes and whole-expert rounding leave bounded tail slack accounted for by the real layout.

Static priorities determine only the replica set and never alter routing. Default calibration belongs to the model and may be overridden by explicit ordering; the current mechanism does not learn or dynamically swap expert sets per request.

## Upload, Borrowing, and Reuse

```text
Encoded payload upload -> Index publication -> Consumer awaits readiness -> GPU read -> Consumer completes -> Window reuse
```

Uploads merge by true contiguity or submit in batches using bounded descriptors and in-flight slots; an expert may span batches but must be published only after its complete payload has been submitted in order. Pinned descriptors and index snapshots remain live until their corresponding transfers finish.

Window reuse waits for prior consumers. Host release indicates only that the last consumer's completion dependency has been submitted, not that the GPU has stopped reading. New prefetches must neither introduce spurious waits on older ready data nor block unpublished data for the current layer.

Cache acquire/release and layout changes are managed outside capture; Graphs consume stable indices and corresponding generations.
Already-submitted DMA cannot be cancelled by revoking a Host request; failure handling and destruction finish real consumers before freeing sources.

## CPU/GPU Handoff

Hybrid execution submits routing, transfers back required hidden states and routing results, and then overlaps the CPU collective with GPU routed/shared compute.
CPU outputs FP32 partial terms, which are copied back and combined with GPU results under the final rounding contract. Bridges and uploaded weights use buffers and dependencies with their own lifetimes—never overwrite Host partial terms from a previous layer while they are still being read.

The CPU team is a general execution substrate and makes no CUDA calls; `RankProgram` decides when inputs are ready, when to run, and when to merge.
Arithmetic and partial-term copyback are skipped when there are zero CPU assignments. Busy-polling is sustained only during traversals that require it; idle requests do not keep the team active.

Steady residency may merge contiguous GPU segments; streaming and recovery retain upload handoffs, and CPU work uses ready events from segmented Graphs.
Eager and Graph execution share identical split snapshots and weight lifetimes.

## Budgeting and Observability

Host sources include replicas already cached on GPU, so eviction requires no writeback. GPU `ready` and `target` are states within cache capacity, and registered ranges are subsets of Host backing—none of these may be summed as extra allocations.
Resource planning covers capacity, transfer slots, CPU scratch, and teardown paths jointly, following [Startup Budget](engine-architecture.md#startup-and-resource-preparation).

Physical implementations and policy entry points reside in [Expert cache](../../src/core/expert_cache.h), [MoE schedule](../../src/models/common/moe/schedule.h), and [offload](../../src/models/common/moe/offload/).
