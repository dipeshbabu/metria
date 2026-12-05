# Native GPU qualification of endpoint load, streaming and task evidence (staged)

On 2026-12-05 `remote_endpoint_change.v1` ran end to end on one NVIDIA L4
(compute capability 8.9, 23 GB, driver 550.144.03 with the CUDA 12.9
forward-compatibility libraries) against two real `vllm serve` processes from
the pinned vLLM `0.30.0+cu129` wheel. Each server used 40% of GPU memory,
float16, eager execution and `max_model_len` 2048. The model is the pinned
SmolLM2-360M-Instruct (revision `a10cc1512eabd3dde888204e902eca88bddb4951`,
[manifest](../../../examples/pilot/model-manifest.json)), served as
`smollm2-instruct`.
[`qualify_endpoint_load_gpu.sh`](../../../tools/qualification/staged/qualify_endpoint_load_gpu.sh)
reproduces every case after
[`setup_vllm_cuda.sh`](../../../tools/qualification/staged/setup_vllm_cuda.sh).

**Workload** ([`workload.jsonl`](workload.jsonl)). Twelve conversations in
three categories (classification, extraction, structured output), four each.
Every row has a system instruction; four replay an earlier user/assistant
exchange before the final user turn. One extraction prompt is about 1,000
characters, and per-request `max_tokens` ranges from 8 to 32. Checks are
`exact_text`, `json_object` and `json_schema`. Metria renders the pinned chat
template locally (`--chat-template`) and sends token IDs, so both deployments
receive identical requests.

**Measurement plan.** Each case uses one warmup trial and two measured trials,
then the following passes on both deployments:
- **Concurrency:** every prompt sent twice with four requests in flight.
- **Streaming:** five rounds (60 requests), with SLOs of 2 s to first token
  and 10 s end to end.
- **Arrivals:** a Poisson schedule of 80 arrivals at 4 per second (seed 7),
  at most 128 in flight, with 0.5 s dispatch tolerance.
- **Reliability:** request reliability compared once each run has at least
  50 requests.

| Case | Servers (reference → candidate) | Declared | Verdict |
| --- | --- | --- | --- |
| `aa` | `max_num_seqs` 16 → 16 | 16 → 16 | **PASS** |
| `p99_closed` | 16 → 16, policy on streaming P99 | 16 → 16 | **INSUFFICIENT_EVIDENCE** |
| `load_change` | 16 → 1 | 16 → 1 | **FAIL** |

## What each case shows

| Measure | `aa` | `load_change` |
| --- | --- | --- |
| Task checks passed (reference / candidate) | 14/24 / 14/24 | 14/24 / 14/24 |
| Paired regressions, worst category delta | 0, 0.0 | 0, 0.0 |
| Batch invariance (reference / candidate) | 1.0 / 1.0 | 1.0 / 1.0 |
| Concurrent client latency ratio | 0.995 | 3.008 |
| Streaming TTFT P50 / P95 ratio | 0.927 / 0.900 | 1.008 / 1.020 |
| Streaming time per output token P50 ratio | 0.946 | 1.000 |
| Streaming agreement, goodput, errors | 1.0, 1.0, 0 | 1.0, 1.0, 0 |
| Arrival end-to-end P50 / P95 ratio | 0.952 / 0.993 | 2.792 / 2.126 |
| Retry and failed-attempt rates | 0, 0 | 0, 0 |

- **A/A sets the noise band.** Identical deployments stay within about 10% on
  every latency ratio, with identical tokens and task outcomes.
- **Quality and performance are judged separately.** Limiting the candidate
  to one concurrent sequence changes no output and no task outcome. Under the
  Poisson schedule, end-to-end P95 latency rises 2.1×, so the policy
  (`arrival.e2e_p95_ratio` ≤ 1.5) fails while every quality criterion passes.
  Sequential streaming requests are unaffected (TTFT ratio 1.02), because one
  request at a time never exceeds the sequence limit.
- **Small samples fail closed.** Sixty streamed requests cannot support a P99
  (which needs 100), so `streaming.e2e_p99_ratio` is unavailable and the
  verdict is `INSUFFICIENT_EVIDENCE` rather than PASS.
- **No schedule deviations or errors.** Every arrival was dispatched within
  tolerance on both deployments, and there were no retries, failed attempts
  or stream errors.

The tiny model fails 10 of 24 checks on both deployments. The workload
demonstrates matched multi-turn requests and per-category comparison; it does
not measure model quality.

## Serving benchmark comparison

[`bench/`](bench/) holds three `vllm bench serve` runs. Each run sends 200
random prompts (128 input, 32 output tokens, `--ignore-eos`, seed 11) at 8
requests per second with at most 16 concurrent requests:
- `reference` and `reference-repeat` run against the `max_num_seqs` 16 server;
- `candidate` runs against the `max_num_seqs` 1 server.

`metria benchmark` compared them
([`benchmark-comparison.json`](bench/benchmark-comparison.json)):

| Measure | Reference range | Candidate | Status |
| --- | --- | --- | --- |
| Requests per second | 7.813–7.814 | 1.784 | below reference range |
| Output tokens per second | 250.03–250.04 | 57.09 | below reference range |
| P95 TTFT (ms) | 59.6–60.0 | 8,667 | above reference range |
| P95 end-to-end (ms) | 627–636 | 9,205 | above reference range |
| Error rate | 0 | 0 | within reference range |

The workload digest is a declared specification of the seeded random
dataset, and the controls digest is of [`controls.txt`](bench/controls.txt).
Each deployment digest is a declared `max_num_seqs` value. These digests are
operator declarations, as the benchmark guide states.

## Limits

- All timings are client wall-clock times over loopback on one host, with
  both servers sharing one GPU. They include contention between the two
  servers, so they are staged measurements, not native worker timing.
- No cost model is applied. A tiny model on one L4 supports no production
  throughput or savings claim.
- Neither deployment had a host collector, so identity is `claimed`. The
  declared `max_num_seqs` is an operator statement here; with collectors it
  is checked against the server's `--max-num-seqs`
  ([collector evidence](../endpoint-collector-l4/README.md)).

## Files

- `<case>/`: the unmodified `metria verify` bundles. Local paths are left as
  recorded so record and evidence digests stay valid.
- `<case>.study.json`, `policy.json`, `policy-p99.json`, `workload.jsonl`:
  the prepared inputs.
- `<case>.log`, `serve-*.log`, `bench/*.log`: preparation, verification,
  server and benchmark logs, with local paths replaced by `${WORK}`,
  `${RUNTIME_INSTALL}`, `${HF_CACHE}` and `${OUT}`.
- `bench/*.json`: the unmodified benchmark reports and comparison.
- `gpu.txt`: `nvidia-smi` GPU, compute capability, driver and memory.
- `files-sha256.json`: SHA-256 of every file above.
