# Native case study: diagnosis and one-factor follow-ups (staged)

On 2026-12-05 a two-factor endpoint change was verified, diagnosed and
localized with the recipes `metria diagnose --emit-follow-ups` generated (#249).
It ran on one NVIDIA L4 (compute capability 8.9, driver 550.144.03 with the CUDA
12.9 forward-compatibility libraries) against `vllm serve` processes from the
pinned vLLM `0.30.0+cu129` wheel. The model is the pinned SmolLM2-360M-Instruct
(revision `a10cc1512eabd3dde888204e902eca88bddb4951`). The workload and the
latency criteria are the ones from the
[load qualification](../endpoint-load-l4/README.md): 12 multi-turn chat prompts
in three categories with concurrency, streaming, a Poisson arrival schedule and
request reliability. This run adds a staged trajectory KL criterion
(`behavior.trajectory_kld_mean` ≤ 0.05 nats).
[`qualify_diagnosis_gpu.sh`](../../../tools/qualification/staged/qualify_diagnosis_gpu.sh)
reproduces it.

## 1. The combined change fails, and diagnosis cannot attribute it

The candidate declares two changes at once: KV cache `auto` → `fp8` and
`max_num_seqs` 16 → 1. Verdict **FAIL**:

- Arrival-schedule end-to-end P95 latency is 1.63× (policy ≤ 1.5).
- Every quality criterion passes.
- Trajectory KL divergence is 0.00858 nats (policy ≤ 0.05).

[`combined.diagnosis.md`](combined.diagnosis.md) reports three **unresolved**
findings, each with its competing explanations:
- 2 of 24 outcomes diverged (the classification prompt `positive`, in both
  measured trials, at token 0);
- the mean top-k KL divergence is 0.00858 nats;
- the paired pass-rate change is +0, with a 95% interval of [+0, +0] over 12
  prompts.

The diagnosis lists three one-factor plans and asserts no root cause.

## 2. Follow-up recipes vary one factor each

`metria diagnose combined --recipe combined.study.json --emit-follow-ups
follow-ups` re-validated the bundle and checked the recipe digest. It wrote
three recipes and a lineage file, [`follow-ups.json`](follow-ups/follow-ups.json),
which records each recipe's changed paths, digest and request estimate. Each
candidate server was then redeployed from its recipe's declaration:

| Follow-up | Candidate | Verdict | Token divergence | KL (nats) | Arrival P95 ratio |
| --- | --- | --- | --- | --- | --- |
| `a_a_baseline` | auto KV, 16 seqs (= reference) | **PASS** | none | 0.0 | 1.013 |
| `isolate_kv_cache_dtype` | fp8 KV, 16 seqs | **PASS** | 2/24 (classification) | 0.00858 | 0.893 |
| `isolate_max_num_seqs` | auto KV, 1 seq | **FAIL** | none | 0.0 | 2.130 |

## 3. What the ablations establish

- **Confirmed by ablation: the token drift comes from the FP8 KV cache.** The
  A/A run shows no run-to-run drift (KL 0.0, no divergence). The FP8-only
  candidate reproduces the combined run's divergence exactly: the same prompt
  in both trials and the same 0.008579 nats. The `max_num_seqs`-only candidate shows
  none.
- **Confirmed by ablation: the latency regression comes from `max_num_seqs`.**
  Only the scheduler-only candidate exceeds the latency policy (2.13×). The
  FP8-only candidate stays within the A/A band.
- **Unresolved: the quality effect.** Every run's paired pass-rate interval is
  [+0, +0] over 12 prompts, which is inconclusive. No follow-up can separate a
  small quality effect from none without more prompts, so the finding stays
  unresolved.

These conclusions are drawn by reading the four bundles side by side. Metria
reports each bundle's findings separately and never marks a finding
`supported_by_ablation` or rewrites a verdict on its own; the original
`combined` bundle and its FAIL are unchanged.

## Limits

- Diagnosis findings cover token, task-check, distribution, batching,
  streaming-error and environment evidence. The arrival-latency regression is
  visible in the policy result, not as a diagnosis finding.
- Latencies are client wall-clock times on one host, with both servers sharing
  one GPU. Identity is `claimed` (no host collectors).
- A tiny model and 12 prompts; this demonstrates the workflow, not model
  quality.

## Files

- `combined/`, `follow-<plan>/`: the unmodified `metria verify` bundles.
- `<run>.diagnosis.md` / `.json`: `metria diagnose` output for each bundle.
- `follow-ups/`: the generated recipes and `follow-ups.json` lineage, unmodified.
- `combined.study.json`, `policy.json`, `workload.jsonl`: the prepared inputs.
- `*.log`, `serve-*.log`: logs with local paths replaced by `${WORK}`,
  `${RUNTIME_INSTALL}`, `${HF_CACHE}` and `${OUT}`.
- `gpu.txt` and `files-sha256.json`.
