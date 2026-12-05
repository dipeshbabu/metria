# Native fixed-context top-k KL divergence on vLLM (staged experiment)

On 2026-12-05 the fixed-context (teacher-forced) divergence method proposed in
#248 ran against real `vllm serve` processes. The GPU was one NVIDIA L4
(compute capability 8.9, driver 550.144.03 with the CUDA 12.9
forward-compatibility libraries), and the runtime the pinned vLLM `0.30.0+cu129`
wheel. The reference is SmolLM2-360M-Instruct (revision
`a10cc1512eabd3dde888204e902eca88bddb4951`) in float16 with an `auto` KV cache.
Four candidates were served beside it, one at a time.
[`qualify_fixed_context_gpu.sh`](../../../tools/qualification/staged/qualify_fixed_context_gpu.sh)
reproduces the run with
[`fixed_context_kld.py`](../../../tools/qualification/staged/fixed_context_kld.py).
This is an experiment script, not a Metria analysis or policy target yet.

## Method

For each of the 12 conversations in the
[load-qualification workload](../endpoint-load-l4/README.md):

1. Render the pinned chat template to text, then tokenize it without adding
   special tokens again.
2. Generate the reference server's greedy continuation (up to 32 tokens, as
   token IDs). The candidate's own greedy continuation is generated too, to
   find where sampled decoding would first diverge.
3. Send the identical prompt + reference continuation token IDs to both
   servers with `prompt_logprobs=20`. Score every continuation position on
   that frozen context, including positions after the two servers' greedy
   outputs diverged.
4. Compute `KL(reference || candidate)` with Metria's `approximate_topk_kl`:
   the union of visible tokens, a −30 log floor for one-sided tokens and one
   omitted-mass bucket. It is computed at k = 1, 5, 10 and 20 to show
   approximation sensitivity.

vLLM's `prompt_logprobs` are raw model log probabilities, not processed
sampling distributions. The script refuses to score a position that has no
distribution on either side, or whose conditioning token is missing.

## Results

80 continuation positions were scored in every case (the instruct model ends
most answers early, about 6.7 tokens per prompt). Values are mean KL in nats.

| Candidate | k=1 | k=5 | k=10 | k=20 | Max (k=20) | Top-1 agreement | Sampled-prefix positions | Prompts with sampled divergence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `aa`: identical | 0 | 0 | 0 | 0 | 0 | 1.000 | 80/80 | 0/12 |
| `bf16`: bfloat16 | 0.00070 | 0.00229 | 0.01728 | 0.00142 | 0.048 | 1.000 | 80/80 | 0/12 |
| `fp8_kv`: FP8 KV cache | 0.19082 | 0.02881 | 0.03913 | 0.00996 | 0.265 | 0.975 | 76/80 | 2/12 |
| `other_model`: SmolLM2-135M base | 9.023 | 7.238 | 7.277 | 7.335 | 29.97 | 0.600 | 6/80 | 12/12 |

## What it shows

- **A/A is exactly zero.** Identical deployments return identical raw top-20
  distributions at every position.
- **Fixed context recovers what sampled prefixes lose.** Against a different
  model, greedy decoding diverges on every prompt. The sampled-prefix
  trajectory method could score only 6 of 80 positions (7.5% coverage).
  Fixed context scores all 80; the 62 positions after divergence have a mean
  KL of 5.25 nats at k=20. For FP8 KV it also scores the 2 positions past the
  divergence point.
- **Changes that never alter a greedy token still register.** bfloat16 keeps
  every greedy token and every top-1 token, yet its distributions differ
  measurably (mean 0.0014 nats, max 0.048 at k=20).
- **Rankings are stable across k; magnitudes are not.** At every k the
  ordering is A/A < bf16 < FP8 KV < different model. The FP8 value varies by
  19× between k=1 and k=20, and bf16 is not monotonic in k. A truncated
  estimate is a diagnostic, not a calibrated distance; no universal threshold
  follows from it.
- **Consistent with the trajectory method.** The FP8 KV result (0.0100 nats at
  k=20) is the same order as the staged trajectory KL for the same change on
  this host (0.0086 nats in the
  [diagnosis case study](../diagnosis-l4/README.md)).

## Limits

- One model family, one GPU, one engine version, 80 positions. This is
  evidence for the method's behavior, not a qualified policy target; the
  trajectory KL target stays staged.
- Top-20 is the widest distribution requested; no full-vocabulary oracle was
  run here.
- Product integration (a versioned analysis, capture negotiation and
  rejection tests for mismatched contexts, tokenizers and method versions)
  remains for #248.
- A first attempt was discarded: a leftover candidate server still held the
  candidate port, so every case was scored against it. The script now
  refuses to start a server on a port that is already serving.

## Files

- `<case>.json`: the script's full output per case (per-position KL at each
  k, sampled divergence and server identity; local model paths replaced by
  `<local path>`).
- `<case>.log`, `serve-*.log`: script and server logs, with local paths
  replaced by `${WORK}`, `${RUNTIME_INSTALL}`, `${HF_CACHE}` and `${OUT}`.
- `workload.jsonl` and `gpu.txt`.
- `files-sha256.json`: SHA-256 of every file above.
