# Metria Verification

**Verdict: PASS**

Recipe: `98d474ea5f7fef2ec19b7a02c932853403e98542d22ac49762991efe2df24d67`
Scope: STAGED remote endpoint comparison; server identity was reported by the server, not verified by Metria

## Change:
  Declared endpoint configuration: {'kv_cache_dtype': 'auto', 'max_num_seqs': 16} -> {'kv_cache_dtype': 'auto', 'max_num_seqs': 16}

## Evidence:
  reference: completed (reference.run.json)
    Claimed runtime: 0.30.0; context: 2048; identity: partial (claimed)
  candidate: completed (candidate.run.json)
    Claimed runtime: 0.30.0; context: 2048; identity: partial (claimed)
  Lifecycle: completed
  measurements: matched
  model: matched
  scenario: matched
  trial_policy: matched

## Comparison:
  VALID

## Impact:
  kv_fidelity.trajectory_match: completed
    Token prefix agreement: 100/100
    Exact token-sequence matches: 100%
    Divergent prompts: 0/24
    Trajectory evidence: complete; unavailable prompts: 0
    Length mismatches: 0
      Category "classification": 0/8 diverged
      Category "extraction": 0/8 diverged
      Category "structured-output": 0/8 diverged
  metria.verification_impact: completed
    Task checks: reference 14/24, candidate 14/24 passed.
    Checked workload: 12/12 unique prompts; results describe declared checks only.
    Paired change: +0 pass rate over 24 paired outcomes in 12 independent prompts (0 regressed, 0 improved); 95% prompt-cluster bootstrap interval [+0, +0].
      Failed "sentiment" on "0:positive" (exact_text); answer content retained by digest.
      Failed "sentiment" on "0:negative" (exact_text); answer content retained by digest.
      Failed "order" on "0:order-id" (exact_text); answer content retained by digest.
      Failed "invoice" on "0:long-invoice" (exact_text); answer content retained by digest.
      Failed "shape" on "0:ticket-json" (json_object); answer content retained by digest.
      Failed "sentiment" on "1:positive" (exact_text); answer content retained by digest.
      Failed "sentiment" on "1:negative" (exact_text); answer content retained by digest.
      Failed "order" on "1:order-id" (exact_text); answer content retained by digest.
      Failed "invoice" on "1:long-invoice" (exact_text); answer content retained by digest.
      Failed "shape" on "1:ticket-json" (json_object); answer content retained by digest.
    Reference repeatability: 0/12 repeat pairs differed across 12 prompts.
    Observed sample repeatability; not a statistical guarantee or a quality score.
    Token differences are behavioral drift; task checks determine the declared quality outcomes.
  metria.trajectory_kld: completed
    Divergent prompts: 24
      0:positive: first divergence at token None
      0:negative: first divergence at token None
      0:followup-positive: first divergence at token None
      0:followup-negative: first divergence at token None
      0:order-id: first divergence at token None
      0:day: first divergence at token None
      0:followup-city: first divergence at token None
      0:long-invoice: first divergence at token None
      0:status-json: first divergence at token None
      0:ticket-json: first divergence at token None
  metria.batch_invariance: completed
  metria.streaming_latency: completed
  metria.arrival_schedule: completed
  metria.endpoint_reliability: completed
  Client-side request latency (includes network): +0.00221781s (regressed)
    Relative change: +1.5383%
    Client-side wall time per sequential request, including the network, load balancer and any concurrent traffic on the server. Descriptive only; not a policy target.
  TTFT, decode throughput, inter-token latency, and device/KV memory: unavailable.

## Verdict:
  PASS
  Policy: PASS

Policy checks:
  quality.min_category_prompts@1 >= 4.0: PASS (observed 4.0 count)
  quality.worst_category_delta@1 >= -0.25: PASS (observed 0.0 fraction_delta)
  streaming.candidate_error_rate@1 [staged] <= 0.0: PASS (observed 0.0 fraction)
  arrival.candidate_error_rate@1 [staged] <= 0.0: PASS (observed 0.0 fraction)
  reliability.candidate_failed_attempt_rate@1 [staged] <= 0.0: PASS (observed 0.0 fraction)
  streaming.ttft_p95_ratio@1 [staged] <= 1.5: PASS (observed 0.9642403489226193 ratio)
  arrival.e2e_p95_ratio@1 [staged] <= 1.5: PASS (observed 1.0125849609587894 ratio)
  behavior.trajectory_kld_mean@0.1.0 [staged] <= 0.05: PASS (observed 0.0 nats)
  PASS means the user-defined criteria were met; it is not a universal deployment-safety judgment.
