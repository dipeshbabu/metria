# Diagnose a verification result

!!! note "Unreleased"
    `metria diagnose` is on `main` and ships in the next release after 0.1.7.

A verdict says *whether* a change passed. `metria diagnose` summarizes *what*
changed in a saved bundle and plans experiments that could explain it. It works
offline and never runs anything:

```bash
metria diagnose verification          # Markdown summary
metria diagnose verification --json   # metria.diagnosis.v1
```

The bundle is re-validated first; an edited or incomplete bundle is an error.

## Findings

Each finding names the evidence fields it reads and lists the explanations it
cannot rule out on its own.

| Finding | From |
|---|---|
| `trajectory_divergence` | Diverged prompts, earliest and median first divergence, by category |
| `task_check_change` | Reference and candidate pass counts, candidate failures by check kind |
| `paired_quality` | Paired pass-rate change and its 95% interval: regressed, improved or inconclusive |
| `distribution_drift` | Staged top-k KL divergence |
| `batching_nondeterminism` | The reference itself changed output under concurrent load |
| `streaming_errors` | Candidate streaming errors by type |
| `numerics_environment` | Numerics-relevant environment variables that differ between runs |
| `not_comparable`, `evidence_gaps` | Comparison issues and missing evidence |

Each finding has a status:

- **`observed`:** measured directly. For example, an interval wholly below zero
  is an observed regression.
- **`unresolved`:** consistent with more than one explanation, such as the
  declared change, run-to-run noise or an undeclared difference.
- **`supported_by_ablation`:** reserved for a finding that a follow-up
  experiment confirms. A single bundle never has this status.

## Follow-up plans

Plans are one-factor experiments for you to review and run:

- an **A/A baseline** (the reference verified against itself) when drift could
  be noise;
- **isolating each declared difference** when the change declared more than one;
- **aligning the environment** when numerics variables differ;
- **removing concurrency** when the reference was not batch invariant.

Each plan states which findings it addresses and an estimated request count.
Diagnosis never asserts a root cause, edits a recipe, runs an experiment or
changes a deployment.
