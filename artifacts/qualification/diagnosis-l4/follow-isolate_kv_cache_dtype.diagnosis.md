# Diagnosis (PASS, remote_endpoint_change.v1)

- [unresolved] 2 of 24 prompts diverged; earliest at token 0, median 0.0; by category: classification 2/8
    - or: the declared change alters numerics (precision, kernels, batching)
    - or: run-to-run nondeterminism on the same deployment (measure with an A/A run)
    - or: an undeclared difference between deployments
- [unresolved] paired pass-rate change +0 over 12 prompts [+0, +0]; inconclusive: the 95% interval includes zero
    - or: insufficient prompts for precision
- [unresolved] mean top-k KL divergence 0.00858 nats (staged approximation)
    - or: top-k truncation of the distributions
    - or: run-to-run nondeterminism on the same deployment (measure with an A/A run)

## Follow-up plans (not run)

- measure run-to-run noise so drift can be separated from the change: none: verify the reference deployment against itself (~48 requests)

Findings describe this bundle only. Competing explanations are not ruled out until a follow-up experiment separates them; no root cause is asserted and nothing is run.
