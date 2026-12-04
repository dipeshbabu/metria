# Replayable formal counterexamples (#283)

Each witness in `witnesses/` is a `metria.formal_counterexample.v1` document.
It records:

- the obligation and subject it violates, and where it came from (the #281
  model check or a #282 runtime trace);
- the bounds and the empty initial state;
- the concrete operations and the violated invariant;
- a stable `regression_id`.

Its SHA-256 covers every field, so any edit is rejected as tampering. KV
witnesses carry no symbolic values.

Replay is declarative: a harness interprets the operations, and nothing in a
witness is ever executed as a command.

```bash
metria formal witness --from-model stale_reuse --minimize --reviewed --output w.json
metria formal replay w.json                                    # model harness
metria formal replay w.json --harness reference --expect not_reproduced   # CI regression test
metria formal replay w.json --harness reference --fault release_during_read
```

## Outcomes

| Outcome | Meaning |
|---|---|
| `reproduced_in_model` | The model (or the trace checker, for trace witnesses) reaches the same violation |
| `reproduced_in_runtime` | The reference runtime's own recorded trace violates the model |
| `not_reproduced` | Every operation ran without a violation, or the runtime refused the unsafe operation |
| `inconclusive` | The runtime could not follow the witness (for example, it chose a prefix hit where the witness allocates), so nothing is claimed |
| `unsupported` | No qualified runtime mapping exists, for example the staged vLLM profile |

The only runtime with a qualified mapping is Metria's CPU reference allocator
(`metria-reference-v1`). Its `--fault` option selects a build that has one of
the lifecycle bugs. Replays need no model downloads or GPUs, so the retained
fixtures run in CI.

## Retained witnesses and replays (`replays/<witness>/`)

| Witness | Ops | Model | Correct reference build | Faulty reference build |
|---|---|---|---|---|
| `model-broken_refcount` | 5 | reproduced | not reproduced | reproduced (`skip_ref_increment`) |
| `model-premature_eviction` | 4 | reproduced | not reproduced: eviction refused | reproduced (`evict_referenced`) |
| `model-stale_reuse` | 6 | reproduced | not reproduced: release waits for the read | reproduced (`release_during_read`) |
| `model-incompatible_prefix` | 3 | reproduced | not reproduced | **not reproduced** (`ignore_namespace`): one namespace cannot show the wrong key |
| `model-incompatible_prefix-cross-namespace` | 5 | reproduced | inconclusive: the correct build allocates instead of hitting | reproduced (`ignore_namespace`) |
| `trace-evict_referenced` | 19 (from 91) | reproduced | not reproduced: eviction refused | reproduced (`evict_referenced`) |
| `trace-stale_reference` | 2 (from 11) | reproduced | inconclusive | none |

A test regenerates every witness and replay byte for byte.

## Minimization

`--minimize` runs deterministic delta debugging, and every kept candidate
must still reach the same violated invariant. On its own, minimization
preserves only the model property: the cross-namespace witness shrinks back
to 3 operations that no runtime can show. With `--preserve-runtime FAULT`,
every candidate must also reproduce on that reference build. So
`trace-evict_referenced` keeps 19 of 91 events, against 10 with model-only
minimization. `--budget` caps the number of checks; an exhausted budget is
reported, and the best witness so far is kept.

## Privacy and review

Trace witnesses are redacted when created. Namespaces and prefix keys (which
may encode prompt text) become equality-preserving pseudonyms (`ns0`, `p0`),
and identifiers are normalized (`r0`, `b0`). Observed reference counts and
generations are kept. Writing a witness still requires `--reviewed`, because
the operation structure itself can be sensitive.

## Diagnosis

`metria diagnose BUNDLE --formal-replay replay.json` adds each replay as a
finding:

- Only `reproduced_in_runtime` is *observed*.
- Model-only, non-reproduced, inconclusive and unsupported replays are
  *unresolved*, and list their competing explanations.

Each finding states what was observed and what is only inferred.
