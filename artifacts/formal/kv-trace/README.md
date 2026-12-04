# KV-cache runtime-to-specification correspondence (#282)

`metria formal check-kv-trace <trace>` replays an ordered trace of cache
events (`metria.kv_cache_trace.v1`) against the transition relation of the
single-worker cache model ([#281](../kv-cache/README.md)). Each check here was
produced by:

```bash
metria formal check-kv-trace traces/<name>.json --output checks/<name>
```

The machine-generated traces come from Metria's instrumented CPU reference
allocator:

```bash
metria formal record-kv-trace --seed 0 --steps 200 [--fault F] [--drop-every N] --output traces/<name>.json
```

A test regenerates every trace and check byte for byte.

## What a check establishes

| Status | Formal result | Meaning |
|---|---|---|
| `conforms` | BOUNDED_PASS, `scope: operation` | This one observed trace is a behaviour of the model |
| `counterexample` | COUNTEREXAMPLE | The first event the model does not allow, with the preceding context |
| `incomplete` | UNKNOWN | Capture not marked complete, dropped events or sequence gaps; never satisfies a requirement, even when replay finds no fault |
| `unsupported` | UNSUPPORTED | The runtime profile's adapter is not qualified, so its traces are not evidence yet |

A conforming trace is **evidence about one run**, not a proof that the
implementation refines the model. Its result has `scope: operation`, so it
cannot meet an `implementation`-scope requirement. Likewise, the #281
model-scope proof cannot meet an `operation` or `implementation`
requirement. Promotion policies therefore cannot substitute one kind of
evidence for the other.

Replay checks, for every event in sequence order (file order does not
matter):

- the event is an enabled transition of the correct model from the state
  that the earlier events produced;
- any recorded `refcount` equals the model's count;
- each allocation records a fresh `generation`, and later reads see the
  current one.

The model's invariants are checked at the end of the trace. Identifiers are
normalized to `r0, r1, …` and `b0, b1, …` in order of first appearance.

## Retained cases

| Trace | Result | Detected as |
|---|---|---|
| `reference` | BOUNDED_PASS (249 events) | none |
| `handwritten-ok`, `file-order-shuffled` | BOUNDED_PASS | none; sequence numbers restore the causal order |
| `fault-skip_ref_increment` | COUNTEREXAMPLE | `refcount_mismatch` at the prefix hit |
| `fault-evict_referenced` | COUNTEREXAMPLE | `reclaimed_while_live` at eviction |
| `fault-release_during_read` | COUNTEREXAMPLE | `release_during_read` |
| `fault-ignore_namespace` | COUNTEREXAMPLE | `incompatible_reuse` across namespaces |
| `fault-reuse_generation` | COUNTEREXAMPLE | `generation_not_bumped` |
| `incompatible-reuse` | COUNTEREXAMPLE | `incompatible_reuse` |
| `stale-reference` | COUNTEREXAMPLE | `stale_read` after the request released its blocks |
| `out-of-order` | COUNTEREXAMPLE | `reclaimed_while_live`: eviction ordered before a release |
| `missing-event` | UNKNOWN | one sequence number missing |
| `dropped-events` | UNKNOWN | 6 events dropped (every 40th) |
| `unqualified-vllm-profile` | UNSUPPORTED | profile `vllm-v1-block-pool` is staged |

Each injected fault is also detected for other seeds (the tests sweep them).
On the development machine, recording cost about 340 ns per event (about
1.14× the unrecorded allocator); run `record-kv-trace --overhead` to
measure on yours. Overhead is not retained because it is not deterministic.

## Model–implementation correspondence

| Trace event | Model action | Reference allocator | vLLM v1 (staged mapping) |
|---|---|---|---|
| `start` | `start` | `ReferenceCache.start` | request admitted by `KVCacheManager` |
| `allocate` | `allocate` | `grow`, free-list pop | `BlockPool.get_new_blocks` |
| `append` | `append` (seal and key) | `grow`, after allocation | `BlockPool.cache_full_blocks` (block hash set) |
| `hit` | `hit` (reference + 1) | `grow`, prefix-index hit | `KVCacheManager.get_computed_blocks` then `BlockPool.touch` |
| `begin_read` / `end_read` | in-flight read pin | `begin_read` / `end_read` | a model step that reads the block table (scheduler step boundary) |
| `complete` / `cancel` / `preempt` | release | `release` | `KVCacheManager.free` via `BlockPool.free_blocks` |
| `evict` | `evict` | `evict_one` (LRU) | `BlockPool._maybe_evict_cached_block` |

**Linearization points:**

- In the reference allocator, the event is recorded after the state change
  inside the same call.
- In vLLM, they would be the `ref_cnt` and `block_hash` updates inside
  `BlockPool`.

**Abstraction and exclusions:**

- Prefix keys are compared as recorded, so engine hash collisions are not
  detected.
- `complete` and `cancel` are not distinguished.
- Multi-worker, tensor-parallel and asynchronous-scheduling behaviour is out
  of scope (one worker).
- Liveness is not checked.

**Qualification.** The `vllm-v1-block-pool` profile is *staged*. Its traces
return UNSUPPORTED until an adapter is shown, on retained engine evidence, to
capture every required field. GPU paths stay staged until native evidence is
captured.

**Binding.** Trace checks are formal results like any other, so they can be
bound to the instrumentation build, runtime version and trace digest with
#278 receipts:

- the obligation's subject names the engine, version, profile,
  instrumentation and the trace's SHA-256;
- the result's `evidence_sha256` covers the full check report.

**Refinement.** A refinement proof for an isolated operation, relating engine
source semantics to the model, is future work. Passing differential traces
never implies refinement.
