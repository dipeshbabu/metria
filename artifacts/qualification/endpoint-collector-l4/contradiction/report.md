# Metria Verification

**Verdict: INSUFFICIENT_EVIDENCE**

Recipe: `f181d45d728e0f1306239f0e0d26afa072ddc7e725990dcaff297c743bc542ca`
Scope: STAGED remote endpoint comparison; deployment facts were observed by signed host collectors, which prove origin and integrity, not truth on a compromised host

## Change:
  Declared endpoint configuration: {'kv_cache_dtype': 'auto'} -> {'kv_cache_dtype': 'fp8'}

## Evidence:
  reference: completed (reference.run.json)
    Claimed runtime: 0.30.0; context: 512; identity: partial (collector_observed)
  candidate: completed (candidate.run.json)
    Claimed runtime: 0.30.0; context: 512; identity: partial (collector_observed)
    collector-observed engine.kv_cache_dtype contradicts runtime.declared.kv_cache_dtype
  Lifecycle: completed
  measurements: matched
  model: matched
  scenario: matched
  trial_policy: matched

## Comparison:
  NOT_EVALUATED

## Impact:
  kv_fidelity.trajectory_match: failed
  metria.verification_impact: failed
    Decision evidence unavailable: methodology is missing or incompatible.
  metria.trajectory_kld: failed
  Performance impact unavailable: reference/candidate comparison gate did not pass
  TTFT, decode throughput, inter-token latency, and device/KV memory: unavailable.
  No candidate benefit is inferred from an invalid or incomplete comparison.

## Verdict:
  INSUFFICIENT_EVIDENCE
  Policy: NOT_EVALUATED

Policy checks:
  quality.candidate_pass_rate@1 >= 1.0: NOT_EVALUATED (observed unavailable fraction)
    verification gate: INSUFFICIENT_EVIDENCE
  behavior.trajectory_kld_mean@0.1.0 [staged] <= 0.5: NOT_EVALUATED (observed unavailable nats)
    verification gate: INSUFFICIENT_EVIDENCE
  PASS means the user-defined criteria were met; it is not a universal deployment-safety judgment.
