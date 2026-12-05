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

## Follow-up recipes (endpoint changes)

To turn the plans into recipes you can review and run, pass the recipe that
produced the bundle:

```bash
metria diagnose metria-verification --recipe .metria/change.json --emit-follow-ups follow-ups
```

This writes a new directory containing one recipe per plan that a recipe
can express, plus a `follow-ups.json` lineage file:

| Plan | Recipe |
|---|---|
| `a_a_baseline` | The candidate declares the reference's configuration. Point the candidate URL at a second reference replica, or at the same server. |
| `isolate_<key>` | The candidate differs from the reference only in `<key>`. Deploy that candidate before running. |
| `sequential_only` | The same comparison without the concurrency pass. |

Plans that a recipe cannot express, such as aligning the server's numerics
environment, are listed as `manual` with the reason.

**Safeguards.**

- The bundle is re-validated first. Invalid or tampered evidence produces no
  recipes.
- The recipe's digest must match the bundle's `recipe_digest`, so recipes are
  never built from stale or unknown evidence.
- Each generated recipe is re-validated, with `comparison.vary`, the analyses
  and the trial policy derived again. The lineage lists the exact recipe
  paths that changed, its digest, and the estimated request budget.

The original bundle and its verdict are never changed, and Metria never runs,
deploys or schedules follow-ups.

The [retained L4 case study](../../artifacts/qualification/diagnosis-l4/README.md)
runs these recipes for a two-factor change: an A/A baseline, the FP8 KV cache
alone and `max_num_seqs` alone. Together they attribute the token drift to
the cache dtype and the latency regression to the scheduler limit, while the
quality effect stays unresolved.
