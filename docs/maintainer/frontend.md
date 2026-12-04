# Frontend Architecture

Frontend converts product inputs into model inputs and interprets committed model outputs. Common mechanisms serve Qwen, GLM, and Inkling2, while templates, media algorithms, and output languages remain owned by each model. It connects to GPU model execution through owned inputs and transaction boundaries.

## Inputs and Model Policies

The product layer handles protocol fields, file/URL acquisition, and connection lifecycles, passing a unified `PromptInput`.
Frontend uses the artifact's tokenizer, template, generation, and processor resources to produce a `PreparedPrompt`.
`PreparedPrompt` holds tokens, positions, media payloads, and input identity, remaining valid across asynchronous execution.

Tokenizer normalization, pre-tokenization, and BPE behavior derive from resource descriptors. Template rendering, special tokens, sampling presets, thinking options, and tool-parameter encoding are interpreted by model policies. The common layer provides Jinja, text resources, tool declarations, and media caching without treating Qwen's markers or positional rules as defaults for all models.

Model embedding/head row counts, the tokenizer's addressable ID domain, and optional proposal row domains are defined separately.
Padding weight rows do not automatically become generable tokens; indexed proposals map back to real token IDs through their own mapping.

Implementation ownership lives in [text](../../src/text/), [Shared Frontend](../../src/models/common/frontend/), [Qwen Frontend](../../src/models/common/qwen/frontend/), [GLM Frontend](../../src/models/glm5next/frontend/), and [Inkling2 Frontend](../../src/models/inkling2/frontend/).

## Input Identity and Cache Boundaries

Cache reuse requires genuine serialized prefix consistency. Frontend preserves source localization and handles template closure, historical thinking stripping, tool-history normalization, and BPE tail variations to provide comparable input identities and candidate recovery positions.
Shared markers and private edit-recovery points serve distinct purposes; actual capture, retention, and recovery are performed by [Context Management](context-management.md).

Media identity includes actual content and preprocessing plans that affect results. Identical placeholder tokens do not prove two images are identical.
Internal comparison positions of a compressed index may fall inside media where State cannot be captured; therefore, identity lookup and legal checkpoint boundaries cannot share a single check.

A request's output constraints do not alter the mathematical identity of a prepared prompt. Identical inputs may reuse a model prefix while building distinct matchers, sampling parameters, and tool policies per request.

## Output Transactions and Tools

Each request exclusively owns an `OutputSession` holding detokenization, thinking/content state, tool decoder, stop policy, and optional grammar matcher. Common output events serve Chat, Responses, Anthropic, and CLI; the product layer does not re-parse model-native tool tags.

An execution first previews candidate tokens, and commits output only after the model accepts the actual prefix. Discards leave no side effects on grammar or parser state. Cross-token UTF-8, markers, and argument fragments are handled continuously by the same decoder, sharing semantics across streaming and aggregated modes. Incomplete tool calls on length stop and normal complete calls are represented distinctly.

Qwen, GLM, and Inkling2 maintain their own tool-value encodings, thinking framing, stop rules, and forced-closure rules.
Template generation, grammar, and decoder must share the same model contract—never allow one set of rules to permit arguments that another interprets as a different type. Concrete implementations and tests maintain marker bytes and protocol fields; this document does not duplicate those tables.

## Constrained Decoding

The XGrammar CPU core handles language compilation and matchers. Frontend composes body constraints, tool grammars, and model output wrappers; compiled grammars and vocabulary resources may be shared, while matchers and mutable output state belong to the request.
Compilation and caching belong to the preparation boundary and never run under the Engine execution lock. Suspension preserves the matcher, and Replay does not re-consume old outputs.

During execution, the Host constructs legal token masks from real candidate prefixes. Masks are handed off to `RankProgram` via the original ticket's decision; sampling and acceptance consume numeric inputs only and do not interpret JSON, tool names, or templates.
Lookahead that depends on drafts may overlap with target forward; only the final decision waits for required masks.

Speculative constraints alter the target distribution without redefining proposal probabilities. Rejection correction uses the actual proposal `q`—never mask `q` by the target mask and renormalize first. Exact probability mechanics are documented in sampling Ops and [Speculative Execution](speculative-decoding.md).

Grammar preparation errors, generation reaching an empty legal set, and internal matcher/execution contract errors are handled separately. Existing output advances only on successful commit; termination, content completeness, and output cap are distinct facts. Unconstrained tool-formatting errors and constrained contract violations are likewise kept separate.

## Bounded Media Preparation

Media decoding, CPU processors, and the GPU Vision encoder are separate stages.
Model processors choose sampling, resizing, patch order, and expanded tokens; the common decoder reads according to explicit selections and never decides frame counts or layouts on behalf of a model.

Shared media resources use bounded task execution, singleflight, and a live payload budget. The same payload retained by the cache and held by a request is billed by true lifetime; the cache quota is not extra unbounded space for live memory. Cancellation and waiting propagate along preparation control, keeping in-flight results and asynchronous upload sources alive until consumers finish.

The GPU encoder uses model-provided capacity queries to select execution windows within an independent Vision budget.
Scratch may borrow Program's compute workspace, and features are retained until the last consumer of the corresponding Text spans finishes.
Having many media items in a single input does not imply materializing all encoder intermediates simultaneously, nor can the full math of an attention segment be arbitrarily truncated to fit a budget.

Qwen, GLM, and Inkling2 share these resource mechanisms while owning their own processor, encoder, and segment math (Inkling2 supports images only).
Once a media request enters decode, it uses ordinary model context and stops occupying unconsumed Vision temporary activations.

Entry points: [Media Cache](../../src/models/common/frontend/media_cache.h), [Vision Resources](../../src/models/common/vision/resources.h), and [Vision Window](../../src/models/common/vision/window.h).
