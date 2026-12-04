# Context Management

Context manages both KV that grows with history and fixed-size State at an execution position. Both share underlying capacity while preserving distinct content, sharing, and write semantics. Request scheduling and transaction publication belong to the [Engine](engine-architecture.md).

## Layering and Capacity

| Module | Responsible Facts |
|---|---|
| Model Session | State fields, mathematical frontiers of each history, placement, recovery eligibility, and full work requirements |
| ResourceManager | Source selection, semantic prefix index, retention value, and eviction authority |
| ContextDirectory | Object identity, content version, coverage, references, reservations, migration, and publication |
| ContextPool | Record placement, true allocatability, physical binding, eviction, and compaction |
| RankProgram | Pinned backing, execution tables, copies, and mapping updates |

Each rank's Device backing is used on demand by State and Main/MTP/Draft histories without separate fixed quotas.
On RTX 5090 (discrete GPU targets), Host backing forms a separate capacity domain; Spark does not maintain a duplicate Host Context cache.
Free bytes cannot be directly offset across ranks or between Host and Device.

Pools accept only a finite set of record sizes and alignments. Like records occupy large chunks; empty chunks may be repurposed for other classes, and partially occupied chunks may be compacted when needed.
Therefore, sufficient total free bytes do not imply a complete requirement is allocatable. Admission, eviction, and startup capacity all use the owning allocator's placement calculation.
Models do not alter mathematical states or KV page spans to fit chunk geometry, nor are Ops aware of allocation classes.

Weights, expert cache, PLE tables, workspace, transition records, Vision windows, and sampling frames do not belong to this pool.
Startup guarantees the required working set is executable, while remaining capacity is shared between execution and optional caching; see [Startup Budget](engine-architecture.md#startup-and-resource-preparation).

## Identity, Content, and Addressing

`StateId` represents the complete continuation state at a position and may contain multiple rank-local images. Each image is contiguous; the model determines recurrent state, conv history, raw index tail, conditioning, and other fields along with owner variants.
State is position-dependent full content—simply truncating KV cannot restore an earlier State.

`History` is a logical page sequence; `PageId` represents a group of KV planes sharing the same frontier and lifecycle.
Main, MTP, and Draft maintain separate histories; pool IDs express mathematical purpose without partitioning exclusive capacity.
Shared prefix references protect exact ranges of history; only write conflicts branch and copy necessary tail pages.

Logical references guarantee content existence, while execution borrows ensure address stability during consumer lifetimes. Long-lived checkpoints do not permanently pin physical addresses.
Record moves preserve logical content and allocation identity while updating bindings; records still held by consumers when their last reference disappears must wait for retirement before returning space.

Mathematical writes to State produce new content versions, while copies and freezes preserve versions. Legal KV appends expand valid coverage without invalidating existing shorter Host prefixes; suffix rewrites revoke coverage across the conflicting range. Bytes from unadopted speculative suffixes do not become valid history. For QSA/MLA, the complete pool and raw tail at their respective frontiers jointly form a recovery point.

Independently recomputed State and KV cannot be stitched into a single checkpoint solely because tokens match. Input-index digests only narrow candidates; recovery must also verify actual tokens, positions, media, and model execution identity. Valid boundaries for index identity lookup and legal checkpoint capture boundaries are explained separately.

## Execution Addressing

KV page groups pack related layers and planes internally; Device and Host use the same record representation. State fields preserve a fixed relative layout.
Active histories lease execution table rows whose entries are `I64` byte offsets relative to backing; State is likewise accessed through image offsets. Batch rows, lanes, table rows, token ordinals, and physical offsets each carry independent meaning.

Graphs pin backing and execution-table addresses while current record positions enter via device data. After pool compaction, bindings and mappings are updated so subsequent runs read new offsets without recapturing Graphs per record position. Ops consume fields or paged views without querying directories, managing references, or selecting victims.

Layouts and read/write contracts are maintained by [StateImage](../../src/core/state_image.h), [Paged KV](../../src/core/paged_kv_storage.h), and concrete Ops.

## Reservation and Forward Progress

Session specifies the requirements for one completable unit of work, including read sources/write destinations, required growth, shared tail-page COW, and commit objects.
Directory evaluates all ranks/domains jointly and obtains physical locations and required metadata; Executor separately reserves frames and completion credits. Failures never leave half-granted permits behind. For optional Decode draft growth, see [Per-Round Capacity Grants](speculative-decoding.md#per-round-verification-length-and-capacity-grants).

Reservations may include reuse of existing records, unmaterialized growth, and takeover after explicit consumer retirement.
A single location transitions among these states without being freed back to the public pool to compete or being double-charged.
Changes in requirements or sharing relationships trigger re-evaluation; steady normal execution handles only real increments.

Normal execution reserves per unit. Suspend/resume protects the complete requirement to "rebuild to the old frontier and complete the first real new unit," held across Replay chunks while skipping optional captures during that period. Rebuilding only to the old position does not count as forward progress.

Required execution takes precedence over optional caching. Under space pressure, optional content contributing to the shortage domain is evicted first; if contention persists, the Engine preserves forward-progress priority for the stalled request across eviction, suspend, and resume. Space freed for it is handed to it first; while its recovery target remains unbound, other resident requests receive no new execution permits. Once it acquires its permit, other resident requests may continue executing with remaining headroom.

During pressure, admitted requests advance in alternating service turns rather than permanently protecting the oldest request. Service budgets accrue only from retired executions that committed new progress; recovery transfers and Replay bound the length of a service slice and do not count as new progress. New requests remain pending and continue to observe admission deadlines; optional checkpoint capture is skipped. Turn rotation hands off unused permits at safe execution boundaries, while Native full recovery reservations persist until first new progress. Specific service policies are maintained by [Scheduler](../../src/runtime/engine/scheduler.h).

Snapshot preserves full context, while Replay preserves the committed ledger and recovery target; both follow the same request output, grammar, and RNG semantics. Execution must not wait indefinitely when no real releaser exists, and must report the cause if a valid single-request working set cannot be satisfied.

## Saving, Sources, and Eviction

Caching serves generation-endpoint continuation, input-edit recovery, explicit anchors, and public shared prefixes. Frontend supplies actual serialization boundaries, and the model verifies whether that position is recoverable. Sparse intermediate checkpoints are attempted at suitable execution boundaries without interrupting normal work for exact intervals.
Private and public uses at the same position may share physical content.

Capture is an optional write that can be skipped under space pressure and never preempts required execution. Source references, wait protections, and actual reader leases are managed separately. Source queries do not allocate a new State/KV; full permits and consumer protection are acquired only upon actual binding.

Source ranking compares recovery transfer against remaining recompute cost. The cost model governs preference only, while exact matching, coverage, and real placement determine usability. Once bound successfully, no alternative source is re-selected. Public session keys are hints, and an earlier request finishing later must not overwrite a newer continuation relationship.

Retention value derives from genuine cross-request adoption and committed recompute savings; queries, saves, moves, and self-Replay do not increase hotness.
Eviction computes freed bytes across the actual holder set—deleting one alias may free zero bytes. Loss is determined by the recovery points that truly survive after the action, preventing aliases deleted in the same batch from serving as fallbacks for one another.

Ordinary content is compared against reusable content before selecting an action sufficient to satisfy the full requirement in the shortage domain. Device-to-Host demotion must also inspect the Host destination and what it displaces rather than looking solely at Device release. Optional capture carries only its own replacement authority and cannot borrow required-execution authority to expand the cache.

Source ranking, recovery loss, and cache eviction are maintained in [context_cache](../../src/runtime/engine/context_cache/); physical references and release proofs are maintained by [ContextDirectory](../../src/models/common/context/directory.h).

## Attention DP

ADP selects an attention owner within a single execution instance; full DP has independent scheduling, directories, and execution resources.
`PlacementId` is interpreted by the model, and the Runtime does not derive ranks or State fields from its integer value.

Selection checks full resource feasibility first, then prefers locally recoverable prefixes among candidates with close token load. Upon successful binding, known prompt/execution-frontier load is accounted for and settled at completion or suspend; ordinary decode rounds do not rebalance owners.
[Placement policy](../../src/runtime/engine/context_cache/placement_policy.cpp) maintains specific comparisons and tie-breaking rules.

The same prefix may hold complete checkpoints across multiple placements. Remote recovery requires comparing conversion against recomputation; referencing the same input digest does not mean the target side already holds a usable copy. GLM Main and MTP share an attention owner while KDA shards are held jointly by both sides; changing owner must not be miscounted as freeing all State.

Conversion declares fields and history relationships through the model, while Directory acquires full destination and source protection at once; the data channel executes bounded batches and publishes the placement after all required participants complete. The peak with both source and destination coexisting must be feasible.
Under pressure, requests may convert, evict, or suspend/Replay without letting two requests hold half-reservations and deadlock waiting on each other.

## Migration and Completion

```text
Acquire full destination & source borrows -> Submit copies & mappings -> Consumers retire -> Publish coverage/bindings -> Settle sources & balances
```

During pool compaction, new address borrows are paused, old consumers are awaited, and then records are copied, execution tables updated, and new locations published.
Normal cancellation cannot prematurely release already-submitted sources, destinations, or staging; execution errors also must not interpret draining as a successful copy.
Batching of Context actions bounds only execution resources, while content protection for the entire transaction persists until final completion.

Statistics distinguish backing, live records, reservations, and pending-retirement occupancy per capacity domain, reporting logical State/history counts separately from physical capacity; see [Observability](observability.md).
