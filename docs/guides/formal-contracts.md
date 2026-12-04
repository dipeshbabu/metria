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
