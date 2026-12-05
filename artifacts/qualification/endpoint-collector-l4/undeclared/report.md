# Metria Verification

**Verdict: NOT_COMPARABLE**

Recipe: `647644a019ab8670b1948f3079652aca08e00d8814e781333ff34585c72d39b9`
Scope: STAGED remote endpoint comparison; deployment facts were observed by signed host collectors, which prove origin and integrity, not truth on a compromised host

## Change:
  Declared endpoint configuration: {'kv_cache_dtype': 'auto'} -> {'kv_cache_dtype': 'auto'}

## Evidence:
  reference: completed (reference.run.json)
    Claimed runtime: 0.30.0; context: 512; identity: partial (collector_observed)
  candidate: completed (candidate.run.json)
    Claimed runtime: 0.30.0; context: 1024; identity: partial (collector_observed)
  Lifecycle: completed
  measurements: matched
  model: matched
  scenario: matched
  trial_policy: matched

## Comparison:
  NOT_COMPARABLE
  observed.collector.facts.engine.max_model_len: undeclared comparison-relevant difference
  observed.identity.model.max_model_len: controlled dimension differs
  observed.identity_snapshots.after.model.max_model_len: undeclared comparison-relevant difference
  observed.identity_snapshots.before.model.max_model_len: undeclared comparison-relevant difference

## Impact:
  kv_fidelity.trajectory_match: skipped
  metria.verification_impact: skipped
    Decision evidence unavailable: methodology is missing or incompatible.
  metria.trajectory_kld: skipped
  Performance impact unavailable: reference/candidate comparison gate did not pass
  TTFT, decode throughput, inter-token latency, and device/KV memory: unavailable.
  No candidate benefit is inferred from an invalid or incomplete comparison.

## Verdict:
  NOT_COMPARABLE
  Policy: NOT_EVALUATED

Policy checks:
  quality.candidate_pass_rate@1 >= 1.0: NOT_EVALUATED (observed unavailable fraction)
    verification gate: NOT_COMPARABLE
  behavior.trajectory_kld_mean@0.1.0 [staged] <= 0.5: NOT_EVALUATED (observed unavailable nats)
    verification gate: NOT_COMPARABLE
  PASS means the user-defined criteria were met; it is not a universal deployment-safety judgment.
