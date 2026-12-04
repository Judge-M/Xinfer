# Weight Representation and Loading

`.ninfer` stores model configuration, encoded objects, logical bindings, usage permissions, and resources. Native models define layer connectivity and state math;
artifacts do not store an executable model graph. This document records the division of labor across conversion, storage, and loading; exact field and codec contracts are maintained in code.

## From Source Weights to Execution Parameters

```text
source checkpoint -> model adapter / recipe -> encoded objects & bindings / uses
                  -> artifact reader / binder -> parallel selection & materialization -> ModelShard -> Op parameter views
```

| Component | Responsibility |
|---|---|
| Adapter / recipe | Source role mapping, stripped config, quantization method, merged matrices, value-preserving row order, and resource selection |
| Artifact reader | File framing, object ranges, and resource reading |
| Model binder | Logical parameters, shapes, Use relationships, and resource semantics of selected components |
| ParallelPlan | This rank's logical slicing, replication, merging, and expert placement |
| Materializer | Reading encodings per selection, building stable backing, transfers, and location ownership |
| ModelShard / Parameters | Holding immutable local weights / borrowing actual representations and compute parameters |
| Op | Consuming math views and validating representation, geometry, and execution requirements of this implementation |

Source checkpoint names, source files, and quantization metadata do not determine model execution registration.
Different representations of the same architecture plug in via bindings and Uses; the same physical object may be shared by multiple logical roles.

## Objects, Bindings, and Uses

A V3 entry file and optional continuation volumes form an ordered logical payload. Object offsets belong to this address space, and physical file boundaries
do not change an object's codec or identity. Readers locate files via the catalog; callers do not guess parameter locations from continuation volume names.

A Binding describes the relationship between a logical parameter and an object region, while a Use describes its activation permission
and auxiliary values at a given input site. The same weight can have different uses; weight scale belongs to weight representation, while activation scale belongs to the use site.
Resources are bytes with explicit consumers, carrying tokenizer/template data or PLE hash controls.

Optional components bind and materialize only the actually selected dependencies. The Main head and an optimized draft head may have different representations;
full proposal retains token ID row order while indexed proposal additionally holds a row map, neither altering the target vocabulary.

Files and catalogs are maintained by [schema](../../src/artifact/schema.h), [framing](../../src/artifact/framing.h),
and the [Python writer](../../tools/artifact/); model roles are maintained by each architecture's load and converter.

## Numerical Representations and Physical Layouts

Formats define codes, scales, and reconstructed values; layouts define packing, planes, and padding of these words;
conversion methods define how encodings are produced from source values. These three are managed separately from Op-private compute precision.

| Representation | Numerical Relationship to Preserve |
|---|---|
| Groupwise INT | Signed code multiplied by stored FP16 group scale; group axis and legal code domain are fixed by format |
| `nvfp4` | E2M1 code x E4M3 block scale / FP32 matrix divisor |
| `nvfp4_mul` | E2M1 code x E4M3 block scale x FP32 matrix multiplier |
| MXFP8 | E4M3FN code x UE8M0 multiplier per K32 group |
| Row / block FP8 | E4M3 code x corresponding row or block scale; row uses BF16, block preserves BF16 or FP32 per format |
| NF4 | Fixed codebook, E4M3 group scale, and divisor; PLE BF16 lookup has exact rounding requirements |

NVFP4's matrix scale domain is preserved per matrix. Importing a source multiplier as a divisor introduces FP32 reciprocal
rounding; `nvfp4_mul` preserves the multiplier directly. Activation divisors/multipliers belong to Use and may be bound per expert;
multiplicative and divisive semantics must not be mixed.

FP4 Local's CSF is a compressed layout for block scales. Conversion, encoded slicing, and device backing preserve compressed planes,
and Ops decode required scales directly during computation without materializing an expanded full copy. CSF addressing, exceptions, and shard reassembly are maintained by
[Weight views](../../src/core/weight_view.h) and [encoded slice](../../src/artifact/encoded_slice.h).
Encoder scale rounding, zero values, and tail rules are maintained by the corresponding implementations and independent numerical tests.

`A16Only`, `AllowA8`, and `AllowA4` express allowed sets of activation representations. Fused shared quantization takes the intersection of relevant Uses;
permissions do not promise that a given MMA actually executes. Verification criteria are selected by public permission; see [Op Development](op-development.md#numerical-verification).

Weight formats are separate from runtime KV / linear attention state representations. Exact KV encodings are maintained by
[kv_cache_format.h](../../include/ninfer/kv_cache_format.h), and linear attention recurrent
State storage representations are maintained by [linear_state_format.h](../../include/ninfer/linear_state_format.h);
they do not alter source weights.
Format registries and layout addressing are in [formats](../../src/artifact/formats.cpp),
[layouts](../../src/artifact/layouts.cpp), and [Weight views](../../src/core/weight_view.h).

## Merging and Sharded Materialization

Merged projections are organized by common input, compatible representation, and metadata, while logical roles retain independent Bindings.
Rows required for history-only computation are preferentially placed as a contiguous prefix so full projections and history backfill borrow the same parent directly.
LinearSplit handles output mapping; it does not determine model parameter merging or parallel splitting.

Sharded loading generates rectangular encoded selections from logical parameters and constructs local weights directly without placing the full model on GPU and slicing it afterward.
[Encoded slice](../../src/artifact/encoded_slice.h) can reorder scale tiles, concatenate partial GU,
preserve divisor domains, and refine block-FP8 scales when necessary: finer blocks repeat original scale words while
codes and represented values remain unchanged. This is value-preserving materialization at load time, not requantization.

Plain zero-copy views continue preserving the original parent's addressing relationships; non-contiguous planes must not be disguised as a contiguous payload.
Slices that cannot be expressed with value preservation are handled or rejected by the owning format. Models declare logical selections rather than reimplementing codecs inside the model;
execution only consumes prepared stable views without hiding packing or device allocations.

Shared sharding implementation is in [parallel_weights](../../src/models/common/parallel_weights.cpp).
Specific quantization trade-offs and special contiguous prefixes are in [Qwen4Exp](qwen4_exp-model.md), [GLM5Next](glm5next-model.md), and [Inkling2](inkling2-model.md).

## Backing and Transfers

Location is a runtime fact and is not written into the persistent format. ModelShard holds Device, plain Host, registered Host,
or file backing; borrowed views do not take over its lifetime. Registration only provides a CUDA-accessible transfer view; CPU math continues using
Host addresses. Finish consumers and registrations before releasing the source.

Reads are planned by true file alignment and selection ranges using bounded staging; multiple destinations from the same source can share reads.
Objects spanning files do not change numerical layout. Metadata validation, semantic bindings, and Op support are each reported by the owning module;
the loading path does not scan the entire model for every numerical invariant already established by a trusted producer.

Conversion commands are in the [User Guide](../weight-conversion.md); code entry points are
[converter](../../tools/convert/), [materializer](../../src/artifact/materializer.h), and
[backing](../../src/artifact/backing.h).
