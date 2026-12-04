# Formal verification contracts (staged)

!!! warning "Staged: no qualified formal support"
    These are the contracts formal results must meet. Metria does not yet run a
    solver or model checker, and no formal property is qualified. Empirical
    verdicts such as `VERIFIED` and `PASS` keep their meaning and are never
    satisfied by a formal result, or the reverse.

A formal result covers one explicitly specified property, under stated
assumptions, over a stated domain, at a stated scope. It never says that a
model or engine is correct in general.

## Three documents

| Document | Schema | Says |
|---|---|---|
| Obligation | `metria.formal_obligation.v1` | What must hold: property ID and version, subject and **scope** (`model`, `implementation`, `operation`, `deployment`), specification SHA-256, named assumptions, and the domain (`enumerated`, `finite_state`, `bounded` with a bound, or `unbounded`) |
| Result | `metria.formal_result.v1` | What a backend reported for one obligation, bound to the obligation's canonical SHA-256: status, strength, scope, backend, trust, evidence digest and an assumption witness |
| Requirement | `metria.formal_requirement.v1` | What a **trusted** release policy demands: minimum strength (`bounded` with a minimum bound, `exhaustive` or `theorem`), scope and minimum trust |

Documents are parsed strictly. Unknown or missing fields, duplicate keys,
NaN/Infinity and unsupported versions are rejected, and canonical serialization
makes digests deterministic.

## Result states

| Status | Strength | Can satisfy a requirement |
|---|---|---|
| `PROVED` | `exhaustive` (finite-state coverage) or `theorem` | Yes, if strong enough |
| `BOUNDED_PASS` | `bounded`, with its bound | Only a bounded requirement whose minimum bound it meets |
| `COUNTEREXAMPLE` | `none`, plus the replayable trace's SHA-256 | No |
| `UNKNOWN`, `UNSUPPORTED`, `ERROR` | `none` | No |

`NOT_REQUIRED` is never a backend result. Whether a property applies is decided
by the trusted policy, so a result claiming `NOT_REQUIRED` is rejected.

## When a result satisfies a requirement

`metria formal check` (and `metria.formal.satisfies`) returns whether a result
satisfies a requirement, with every reason it does not. A result fails when:

- it is bound to a different obligation (any edit changes the digest), or the
  obligation is for another property or version;
- its status is not `PROVED` or `BOUNDED_PASS`;
- it is weaker than required: a bounded result never meets an exhaustive or
  theorem requirement, a deeper bound, or an `unbounded` domain;
- its scope differs: a model-level result never meets an implementation-level
  requirement, and the obligation's subject scope must match too;
- its trust is too low: `unchecked` never counts. `trusted_solver` (a solver's
  verdict taken on trust) and `checked_certificate` (independently checked)
  are distinct, and a log is never called a certificate;
- its assumptions are not shown non-vacuous by a `satisfiable` witness (with
  its digest) or an explicit justification. `unsatisfiable` or `unknown`
  assumptions could make any claim vacuously true.

## Example

[`examples/formal/`](../../examples/formal/README.md) has an illustrative
obligation, result and requirement. No backend produced the result: its
backend is named `illustrative-placeholder`.

```bash
metria formal validate examples/formal/obligation.json
metria formal check --requirement examples/formal/requirement.json \
  --obligation examples/formal/obligation.json --result examples/formal/result.json
```

`check` exits 0 when satisfied, 1 when not, and 2 for an invalid document.

## Running an SMT solver (staged)

`metria formal verify` discharges one obligation with a pinned external SMT
solver (`z3` or `cvc5`). Solvers are optional and are never installed by Metria:

```bash
metria formal inspect                      # which solvers are present, and their versions
metria formal verify --obligation obligation.json --query negated.smt2 \
  --assumptions assumptions.smt2 --profile z3 --solver /usr/bin/z3 \
  --solver-version 4.13.0 --timeout 60 --memory-mb 2048 --output evidence
```

- **Polarity.** The query asserts the **negation** of the property. UNSAT means
  no counterexample exists in the encoded domain. SAT is a `COUNTEREXAMPLE`,
  and its model is kept as the countermodel. UNSAT maps to `BOUNDED_PASS` for a
  bounded domain, `PROVED`/`exhaustive` for a finite one, and `PROVED`/`theorem`
  for an unbounded one.
- **Assumptions.** `--assumptions` is a separate, assumptions-only query. SAT
  gives a `satisfiable` witness. UNSAT means the obligation would hold
  vacuously, so the result cannot satisfy any requirement. Without an
  assumptions query, give `--assumption-justification`; otherwise the witness
  is `unknown`.
- **Allowed SMT-LIB2.** Queries may use only `set-logic`, `set-info`,
  `set-option` (`:produce-models`, `:random-seed`), `declare-*`, `define-*`,
  `assert`, a single `check-sat`, `get-model` and `exit`. `include`, output
  channels and every other command are rejected before anything runs.
- **Pinned and bounded.**
  - The solver's reported version must equal `--solver-version`.
  - The solver runs without a shell, with stdin closed, a minimal
    environment, a deadline with process-tree cleanup, and capped output.
  - Memory is limited through `z3 -memory`. Other solvers record that memory
    is not enforced. Network access is not isolated, and the record says so.
- **Every outcome is labelled.** The query record's `reason` says why:
  - `missing` and `version_mismatch` give `UNSUPPORTED`;
  - `timeout` and `solver_unknown` give `UNKNOWN`;
  - `solver_error`, a nonzero exit, `invalid_output` and `output_exceeded`
    give `ERROR`.
- **Retained evidence.** The output directory holds:
  - the exact query bytes, the solver output and any countermodel;
  - `execution.json` (`metria.formal_execution.v1`: solver version, command
    fingerprint, query digests, exit code, elapsed time, limits);
  - `result.json`, whose `evidence_sha256` hashes the execution record.

Solver verdicts are `trusted_solver` evidence. No independent proof checker is
integrated, so they are never reported as checked certificates.

## Binding results to artifacts: receipts (staged)

A valid result is irrelevant if it was produced for a different kernel, build,
model or specification. A **receipt** (`metria.formal_receipt.v1`) is a signed
statement binding the exact:

- obligation;
- result;
- trusted requirement;
- subject identity: any of `source_revision`, `binary_sha256`, `image_digest`,
  `model_files_sha256`, `adapter`, `compile_flags_sha256` and
  `numerics_environment_sha256`.

It has an issue time and an expiry.

A receipt is reusable proof identity, but it never speaks for a running system
by itself. Each run must establish **correspondence**: its observed subject must
match the receipt for every field the requirement lists in `subject_fields`, and
each of those fields must be **observed**. A field is observed when Metria
recorded it itself, or when it comes from a verified, stable host collector
(see [host evidence collectors](endpoint-collector.md)). Claimed values, such as
operator declarations or a server's self-report, never count. So a legacy
endpoint with only claimed identity can't satisfy a requirement for an observed
binary or model. A requirement with no `subject_fields` can never be satisfied
by a receipt, because correspondence would be unproven.

A receipt is rejected, with every reason listed, when:

- the envelope is malformed;
- the key is unknown or **revoked**, or its algorithm doesn't match the key;
- the signature is invalid;
- the receipt itself is **revoked** (by its digest);
- it was issued in the future (beyond 60 s of skew) or has expired;
- it was issued for a different obligation (changed specification or
  assumptions), a different result (tampered proof) or a different policy;
- the scope doesn't meet the requirement;
- a required field is unbound, unobserved, only claimed, or differs (a
  substituted artifact).

### Trusted computing base and threat model

| Trusted | Not trusted |
|---|---|
| The key ring and revocation lists the release policy supplies | The candidate, its recipe, and any receipt or result it ships |
| Metria's hashing of local artifacts and records | A server's or operator's self-reported identity |
| Verified, stable host collector evidence (#238) | Hash equality reported by the system under verification |
| The solver binary pinned by version, for `trusted_solver` results | Unpinned or unknown solver output |

Signing uses the evidence-envelope primitives. Receipts are issued with HMAC
keys here; Ed25519 signatures verify when the optional `cryptography` package is
installed. Rotate a key by adding a new key ID and revoking the old one.
Receipts and hashes are not hardware attestation. A compromised trusted key, or
a compromised host collector, can mint false receipts or evidence, so keep
signing keys out of the candidate's reach.

## Mandatory formal requirements in the release gate (staged)

A **trusted** formal policy (`metria.formal_policy.v1`) lists the mandatory
obligations and the requirement each must meet. Optionally it also demands
signed receipts, giving `keys_env` (the variable that holds the key ring) and
revocation lists. CI or the release owner supplies it. It never comes from the
candidate.

```bash
metria gate verification --formal-policy release-formal-policy.json \
  --formal-evidence formal-evidence/ --require-formal-policy
```

Each mandatory obligation resolves to exactly one outcome:

| Outcome | Meaning |
|---|---|
| `satisfied` | Exactly one valid result satisfies the requirement (and, if receipts are required, a valid receipt corresponds to this run) |
| `missing` | No result for the obligation |
| `duplicate` | More than one result claims the obligation |
| `invalid` | The result document is malformed |
| `not_satisfied` | Unknown, unsupported, error, counterexample, too weak, wrong scope, untrusted or vacuous |
| `receipt_missing`, `receipt_invalid` | A required receipt is absent, or fails verification or correspondence |

The decision is computed by one small rule over these facts:

- the empirical decision;
- whether a policy is required, and whether one is present;
- the mode;
- each obligation's outcome.

The rule is the same in `promotion` and `verification` mode, so verification
mode cannot bypass formal requirements. A formal result never rescues an
empirical block. A supplied policy with no obligations blocks, and
`--require-formal-policy` blocks when no policy is given. Without a formal
policy, the gate behaves exactly as before.

`metria formal check-gate` model-checks that rule exhaustively against an
independently written specification: 3208 states for up to three obligations.
The retained artifact is in
[`artifacts/formal/gate-fail-closed`](../../artifacts/formal/gate-fail-closed/README.md).
Mutation tests confirm that removing any single guard makes the gate report
ELIGIBLE in some state the specification forbids. The parsers, fact
extraction, `satisfies()`, receipt verification, the enumerator and CI
enforcement remain trusted; the artifact's README lists them.
## Choosing obligations for a change (staged)

A solver alone can't decide which proofs matter for a given change.
`metria formal plan` classifies the declared change and maps it to obligations
through a **trusted release profile** (`metria.formal_release_profile.v1`). The
candidate never supplies that profile, and nothing in the candidate's recipe or
metadata can waive an obligation.

```bash
metria formal plan --recipe study.json --profile release-profile.json \
  [--bundle verification] [--hint path/to/changed/file.cu] [--json]
```

- **Declared change.** The planner reads the recipe's `comparison.vary` paths
  (normalized, so `observed.configured.kv_cache.dtype` becomes
  `kv_cache.dtype`), the difference between the reference and candidate
  treatments, and the difference between their runtime settings (operator
  declarations included, endpoint plumbing excluded).
- **Classes.**
  - `cache_allocation`: prefix caching, block size, cache memory.
  - `quantization`: KV-cache or weight dtype and GGUF types. Model-file
    identity changes count here only alongside a quantization change.
  - `kernel_build`: engine version, binaries, builds, images.
  - `scheduler`: sequence limits, batching, concurrency.
  - `speculative_decoding`.
  - `parallelism`: tensor, pipeline, threads.
  - `unknown`: anything else.
- **Profile rules.** A rule maps a class to obligations. Each is `mandatory` or
  advisory, may name other obligations it `requires`, and its rule says whether
  the property is `supported`. Obligations shared by several classes are listed
  once; mandatory wins, and the list is in dependency order.
- **Fails closed.** The plan's status is `ready`, `inconclusive` or `blocked`.
  It is blocked by:
  - an undeclared observed difference (from `--bundle`);
  - an unknown change (or put to review when `unknown_change` is `review`);
  - a class with no trusted rule;
  - a mandatory obligation whose rule is unsupported;
  - a dependency cycle or missing dependency.

  Exit 0 means ready; anything else exits 1.
- **Deterministic and auditable.** The same inputs in any order give the same
  plan. The plan carries the profile version and SHA-256, so a weakened
  profile is visible.
- **Advisory hints.** `--hint` paths, such as files from a source diff, are
  classified and reported, but never add or remove obligations.

Classification uses declared and observed configuration differences. It is
**not** an analysis of how source code changes propagate: an engine upgrade is
classified `kernel_build` whatever it changed internally.
[`examples/formal/release-profile.json`](../../examples/formal/release-profile.json)
is an illustrative profile.
## Model-checking the KV cache (staged)

`metria formal check-kv-cache` exhaustively explores a finite model of a
single-worker paged KV cache: allocation, append, prefix hits, in-flight reads,
completion, cancellation, preemption and eviction. In every reachable state it
checks that addresses are valid, reference counts are exact, no block is freed
while held or read, reads never see a reused allocation, shared blocks are
immutable, and prefixes are only reused under a fully compatible key.

```bash
metria formal check-kv-cache                       # PROVED (25220 states)
metria formal check-kv-cache --variant stale_reuse --output evidence/
```

Faulty variants (`broken_refcount`, `premature_eviction`, `stale_reuse`,
`incompatible_prefix`) each produce a minimal counterexample trace. Exit codes
are 0 for PROVED, 1 for COUNTEREXAMPLE and 3 when the state limit is reached
(UNKNOWN, never a proof). Results are model-scope only. They say nothing about
an engine's implementation until a correspondence check relates the two. The
specification, bounds, assumptions and retained results are in
[`artifacts/formal/kv-cache`](../../artifacts/formal/kv-cache/README.md).

## Checking runtime traces against the KV-cache model (staged)

A model proof says nothing about a real engine. `metria formal check-kv-trace`
connects the two for **one observed run**. It replays an ordered
`metria.kv_cache_trace.v1` trace of cache events (start, allocate, append,
prefix hit, read begin and end, complete, cancel, preempt, evict) against the
model's transition relation. Recorded reference counts and generations must
match the model.

```bash
metria formal record-kv-trace --seed 0 --output trace.json   # CPU reference allocator
metria formal check-kv-trace trace.json --output evidence/
```

| Status | Result | Exit |
|---|---|---|
| `conforms` | BOUNDED_PASS, `scope: operation` | 0 |
| `counterexample` | COUNTEREXAMPLE at the first event the model forbids | 1 |
| `incomplete` | UNKNOWN: capture not complete, dropped events or sequence gaps | 3 |
| `unsupported` | UNSUPPORTED: the runtime profile's adapter is not qualified | 3 |

Conformance is evidence about one run. It is not implementation refinement,
so it cannot meet an `implementation`-scope requirement, and the model-scope
proof cannot meet an `operation` requirement. Only the CPU reference profile
is qualified. The vLLM v1 `BlockPool` mapping is documented but stays staged
until an adapter is qualified on retained engine traces.

The correspondence table, exclusions, injected-fault and event-loss results,
and recording overhead are in
[`artifacts/formal/kv-trace`](../../artifacts/formal/kv-trace/README.md).

## Replayable counterexamples (staged)

`metria formal witness` turns a model counterexample or a failing runtime
trace into a versioned, tamper-evident `metria.formal_counterexample.v1`
witness with a stable regression ID. Trace witnesses are redacted first, and
writing any witness requires `--reviewed`. `metria formal replay` interprets
the witness in one of two harnesses and never runs commands from it:

- the model;
- Metria's CPU reference allocator.

Outcomes keep model and runtime evidence apart: `reproduced_in_model`,
`reproduced_in_runtime`, `not_reproduced`, `inconclusive` and `unsupported`.
Use `--expect not_reproduced` to make a witness a CI regression test against
the correct build. Minimization preserves the violated invariant and, with
`--preserve-runtime`, reproduction on a chosen build. `metria diagnose
--formal-replay` adds replays as findings. Only a runtime reproduction is
reported as observed. The retained witnesses and the results for each build
are in
[`artifacts/formal/counterexamples`](../../artifacts/formal/counterexamples/README.md).

## Certified numerical error bounds (staged)

`metria formal check-numeric` certifies one primitive: per-tensor-scaled FP8
E4M3 (`e4m3fn`) quantize/dequantize, with round-to-nearest-even and
saturation. The reference semantics are exact rational. For `|x| <= 448 s`,
the error is at most `max(|x|/17, s/1024)`, and both terms are attained.

The result is PROVED with `checked_certificate` trust:

- every interval between adjacent representable values is listed with its
  exact worst case;
- an independent checker re-derives the format from raw bits and verifies
  each interval.

NaN and infinities map to NaN and are checked explicitly. Mutants each
produce an exact witness: truncation, the FNUZ maximum of 240, flushed
subnormals, and saturated infinities. An exhaustive float16 sweep and an
optional PyTorch comparison are supporting evidence, not the proof.

The result is model-scoped: native kernels need matching semantics before
the bound applies to them. Details are in
[`artifacts/formal/numeric`](../../artifacts/formal/numeric/README.md).

## Greedy token stability certificates (staged)

`metria formal check-greedy CONTEXT.json` decides whether greedy decoding
must pick the same next token. It needs a pinned context, the reference
logits and a **sound** bound on the candidate's logits that covers the whole
vocabulary. Two kinds of bound are supported:

- a uniform `ε`, certified when the margin exceeds `2ε`;
- per-logit intervals, certified when they are strictly separated.

Lowest-index tie-breaking decides the equality cases. Masks, temperature,
vocabulary identity, EOS and `max_new_tokens` are part of the contract.

| Outcome | Meaning | Exit code |
|---|---|---|
| `stable` | Proven: same token | 0 |
| `certified_change` | Proven: different token (intervals only) | 1 |
| `uncertified` | Bound too loose; never reported as a token change | 3 |
| `unavailable` | Top-k-only or empirical bounds, missing logits, sampled decoding or an unsupported processor | 3 |

A trajectory is certified only by induction: every step through termination
must be stable. Otherwise it is `partial`, and its local certificates are not
a sequence guarantee. Coverage reports always give their denominator and
their missing contexts.

`metria formal greedy-example` writes a CPU worked example whose sound bound
comes from the #284 FP8 theorem. Exact counterexamples show why top-k and
sampled margins are not certificates. Details are in
[`artifacts/formal/greedy`](../../artifacts/formal/greedy/README.md).

## Kernel equivalence evidence (staged)

Metria consumes narrowly scoped kernel proofs rather than producing them. A
`metria.kernel_contract.v1` contract fixes:

- the claim: exact equivalence, refinement, bounded numerical, memory safety
  or synchronization;
- the level: model, source, LLVM IR, PTX, SASS or binary;
- the domain: shapes, dtypes, strides, alignment and masks;
- the semantics and the device or ISA;
- the pinned artifacts: the reference and candidate digests, the compiler
  with its flags, and the binary.

`metria formal check-kernel` runs a backend, then `qualify` decides whether
the proof covers a deployment. It rejects a different claim, a lower level,
uncovered shapes, other dtypes, another compiler or ISA, and a changed
binary. Model- and IR-level proofs never qualify hardware execution.

There are two backends:

- **The built-in `metria-reduction` checker.** It is sound and complete for
  tiled integer dot products with narrow partial accumulators, and it
  produces executed counterexamples.
- **An optional Alive2 adapter** for LLVM IR refinement. A missing tool,
  timeout, unsupported construct, incomplete proof or unrecognized output
  each yields an explicit non-success status.

Controls and the qualification matrix are in
[`artifacts/formal/kernels`](../../artifacts/formal/kernels/README.md).

## Speculative decoding distribution preservation (staged)

`metria formal check-speculative` checks one-step speculative (rejection)
sampling with exact rationals. It enumerates the algorithm's branches for
every `(p, q)` pair on a finite grid and compares the output with the target
`p`. A processor fixture requires the output to equal the *processed* target.

The ideal algorithm is PROVED at model scope. Mutants each yield a concrete
witness:

- an inverted acceptance ratio;
- a residual taken from the target;
- an absolute-difference residual;
- an unprocessed residual;
- a missing `p == q` guard.

Supporting checks:

- A two-token induction check passes, and a stale-draft mutant fails.
- A float64 implementation's exact deviation (about 1e-17 total variation) is
  reported separately.
- Empirical agreement from samples is reported as approximate, never as
  equality.

Implementation claims stay blocked without verified engine correspondence.
Details are in
[`artifacts/formal/speculative`](../../artifacts/formal/speculative/README.md).

## Scheduling and request lifecycle (staged)

`metria formal check-scheduler` explores every reachable state of a bounded,
single-worker scheduler model. It covers admission, queueing, batched
prefill and decode with KV block growth, preemption, client cancellation
with acknowledgement, completion and errors.

The following safety invariants are checked in each state:

- at most one terminal event per request;
- no tokens after an acknowledged cancel;
- block conservation and unique ownership;
- no use of freed blocks;
- no token delivered to the wrong request;
- batch and length bounds hold;
- deadlock freedom.

The correct model holds (44,676 states at the default bounds). Duplicate
completion, cancellation race, token misassociation, leak and use-after-free
variants each produce a minimal witness that replays with
`metria formal replay` (#283).

Liveness needs fairness assumptions and is not claimed. Native scheduler
traces are staged. Details are in
[`artifacts/formal/scheduler`](../../artifacts/formal/scheduler/README.md).

## Distributed KV-transfer ownership (staged)

`metria formal check-distributed` model-checks one narrow distributed
protocol: handing a request's KV state from a prefill worker to a decode
worker. The model includes:

- epochs, acknowledgements and idempotent resends;
- a network that drops, duplicates and reorders messages;
- coordinator aborts and detected decode crashes.

It checks four safety properties: no premature free, no duplicate commit, no
stale commit and no cross-request mix. It also checks **conditional
liveness**: from every reachable state, every request can still finish once
failures stop.

The correct protocol holds over 173,056 states. Six faulty variants yield
replayable witnesses. One of them, `no_resend`, is a no-progress
counterexample: a single dropped transfer stops everything.

Results are model-scoped, and other topologies are unsupported. A native
qualification recipe is documented in
[`artifacts/formal/distributed`](../../artifacts/formal/distributed/README.md).

## Formal-versus-empirical qualification (staged)

`metria formal qualification` runs a versioned, CPU-only catalog of 32
scoped cases through three methods:

- the formal check;
- a seeded empirical check with a fixed budget;
- a fail-closed hybrid of the two.

The cases are synthetic mutants, valid changes, an A/A control, a
resource-limit case and an unsupported claim. Results are scored by bug
class, with false blocks and inconclusive counts. Inconclusive is never
counted as detected.

In the retained run, the formal and hybrid methods detect 24 of 24 synthetic
bugs, while the empirical method detects 20 of 24. Its four misses show
where sampling falls short: liveness, rare gate inputs, infinities and
processors. There are no false blocks.

Every bug is a synthetic mutant, and the historical-defect slot is
documented as unavailable. See
[`artifacts/formal/qualification`](../../artifacts/formal/qualification/README.md)
for the limitations.

## Reading formal evidence

| You see | It means | It does not mean |
|---|---|---|
| `PROVED`, `exhaustive`, `scope: model` | Every state or input of the stated finite model or domain was checked | Anything about an engine, kernel or deployment |
| `PROVED`, `theorem`, `checked_certificate` | A certificate was re-verified by an independent checker (for example, the #284 FP8 bound) | That the native kernel has the same semantics |
| `trusted_solver` | Metria's own checker, or a pinned solver, is trusted for the result | An independently checked proof |
| `BOUNDED_PASS` | Correct up to the stated bound only (for example, one observed trace) | Correct beyond the bound |
| Trace `conforms` (`scope: operation`) | This one recorded run is a behaviour of the model | That the implementation refines the model |
| `UNKNOWN`, `UNSUPPORTED`, `ERROR` | Nothing was established | A pass. These always block a requirement |

`metria support` lists every formal property as **staged**: model-qualified
only, with no implementation qualification until engine correspondence is
verified. No result here is a universal safety guarantee.

## Formal release checklist

Before tagging a release that changes formal behaviour:

1. **Schemas.** Did any `metria.formal_*`, `metria.kv_*`,
   `metria.kernel_contract` or `metria.*_model_check` schema change?
   - Bump its version.
   - Document the migration in the changelog.
   - Keep validators rejecting unknown versions.
2. **Toolchain.** Pin and record solver and backend versions (`metria formal
   inspect`). Requalify any retained result that depends on them.
3. **Negative controls.**
   - Every retained mutant still yields its counterexample.
   - `metria formal qualification` still reports no false blocks.
   - Each retained artifact regenerates byte for byte, which its test checks.
4. **Redaction.**
   - Witnesses and summaries carry no prompts, keys or raw prefixes.
   - Trace witnesses stay pseudonymized.
   - Exporting a witness still requires `--reviewed`.
5. **Trust roots.**
   - Policies live outside candidate checkouts.
   - Receipt key rings and revocation lists are current.
6. **Support matrix.**
   - Update `metria support` entries and regenerate
     `docs/reference/support-matrix.md`.
   - Nothing is promoted from staged to qualified without retained native
     evidence.
7. **Offline reproduction.** Every retained artifact's README states the exact
   command that regenerates it, without network access or GPUs.
