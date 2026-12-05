# Native GPU qualification of signed host evidence collectors (staged)

On 2026-12-05 `remote_endpoint_change.v1` with host evidence collectors (#238)
ran end to end on one NVIDIA L4 (compute capability 8.9, 23 GB, driver
550.144.03 with the CUDA 12.9 forward-compatibility libraries) against two real
`vllm serve` processes from the pinned vLLM `0.30.0+cu129` wheel. Each server
used 40% of GPU memory, float16, eager execution and one sequence. The model is
the pinned SmolLM2-135M (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`),
served as `smollm2`. Beside each server ran `metria collector serve`, pointed at
that server's process and signing with a fresh HMAC test key (key ID
`qual-l4`). The keys were generated for this run, passed only through
environment variables and discarded; no key is retained here.

The workload is four prompts with a `nonempty` task check, 16 greedy tokens,
two measured trials and staged top-20 logprobs. The policy requires a candidate
pass rate of 1.0 and a trajectory KL divergence of at most 0.5 nats. Collector
cases add `--required-fact engine.kv_cache_dtype`.
[`qualify_endpoint_collector_gpu.sh`](../../../tools/qualification/staged/qualify_endpoint_collector_gpu.sh)
reproduces every case after
[`setup_vllm_cuda.sh`](../../../tools/qualification/staged/setup_vllm_cuda.sh).

| Case | Servers (reference → candidate) | Declared | Collectors | Verdict | Why |
| --- | --- | --- | --- | --- | --- |
| `observed` | KV `auto` → `fp8` | `kv_cache_dtype` auto → fp8 | yes | **PASS** | Identity `collector_observed`; KLD 0.105 nats, prefix agreement 48.4% |
| `contradiction` | KV `auto` → `auto` | candidate `kv_cache_dtype=fp8` | yes | **INSUFFICIENT_EVIDENCE** | Collector-observed `engine.kv_cache_dtype` contradicts the declaration |
| `forged_keys` | KV `auto` → `fp8` | auto → fp8 | yes, verifier trusts a different key | **INSUFFICIENT_EVIDENCE** | Envelope signature is invalid; the required fact is missing |
| `undeclared` | `max_model_len` 512 → 1024 | nothing differs | yes | **NOT_COMPARABLE** | Collector and server both report an undeclared `max_model_len` difference |
| `claim_only` | KV `auto` → `fp8` | auto → fp8 | no | **PASS** | Identity stays `claimed`, with the same measurements as `observed` |

None of the negative cases can produce a policy PASS, and claim-only mode keeps
its documented authority. The `observed` and `claim_only` measurements are
identical (greedy decoding on the same servers), so adding collectors changed
the evidence authority, not the result.

**Limits.** A valid signature proves the envelope came from a holder of a
trusted key, not that the facts are true on the host; `collector_observed` is
not hardware attestation. Both servers and both collectors ran on one host and
one GPU. Missing collectors, stale nonces, replay and multi-replica mismatches
are covered by unit tests, not by this run. The profile stays staged.

## Files

- `<case>/`: the unmodified `metria verify` bundles (`verification.json`,
  `report.md`, both run records). Local paths are left as recorded so record
  and evidence digests stay valid.
- `<case>.study.json`, `policy.json`, `workload.jsonl`: the prepared inputs.
- `<case>.log`, `serve-*.log`, `collector-*.log`: preparation, verification,
  server and collector logs, with local paths replaced by `${WORK}`,
  `${RUNTIME_INSTALL}`, `${HF_CACHE}` and `${OUT}`.
- `gpu.txt`: `nvidia-smi` GPU, compute capability, driver and memory.
- `files-sha256.json`: SHA-256 of every file above.
