# Verify a change between two running servers (staged)

`remote_endpoint_change.v1` compares a **reference** and a **candidate**
inference server through their OpenAI-compatible completions APIs. Use it for
changes you deploy as a server: a new engine version, a different KV-cache
dtype, a quantized checkpoint, or new server flags.

!!! warning "Staged"
    Native CPU and GPU runs are retained (see
    [Retained evidence](#retained-evidence)), but the profile stays staged
    because server identity is **claimed**: Metria records what each server reports about
    itself and checks it stays consistent, but cannot verify which weights or
    binary a remote server runs.

With [host evidence collectors](endpoint-collector.md) on each serving host,
engine configuration, model file digests and GPUs become signed,
`collector_observed` evidence instead of server claims.

## Requirements

- Two running servers with a flavor that returns token IDs (`vllm`), reachable
  over `https`, or `http` on loopback.
- A local copy of the tokenizer the servers use. Its files are hashed into the
  recipe and used to tokenize every prompt.
- A JSONL workload whose prompts declare task checks, and a policy JSON file.
  A valid comparison evaluates the policy as `PASS` or `FAIL`. Invalid
  comparisons and insufficient evidence have separate outcomes. To use real traffic, build the
  workload with [`import-traffic`](traffic-import.md).

## Prepare and verify

```bash
metria recipe prepare-endpoint \
  --model-id served-model-name \
  --tokenizer /path/to/tokenizer-dir \
  --workload tasks.jsonl \
  --policy policy.json \
  --reference-url-env METRIA_REFERENCE_URL \
  --candidate-url-env METRIA_CANDIDATE_URL \
  --reference-key-env METRIA_REFERENCE_KEY \
  --candidate-key-env METRIA_CANDIDATE_KEY \
  --reference-declared kv_cache_dtype=auto \
  --candidate-declared kv_cache_dtype=fp8 \
  --output endpoint-study.json

export METRIA_REFERENCE_URL=https://reference.example.internal
export METRIA_CANDIDATE_URL=https://candidate.example.internal
metria verify endpoint-study.json --output endpoint-verification
```

The recipe stores only environment-variable names. URLs and keys never enter
the recipe, run records, reports or error messages.

## Declaring the change

`--reference-declared` and `--candidate-declared` (repeatable `KEY=VALUE`)
state what each deployment is. Allowed keys: `engine`, `engine_version`,
`model_root`, `model_revision`, `max_model_len`, `dtype`, `kv_cache_dtype`,
`tensor_parallel_size`, `pipeline_parallel_size`, `max_num_seqs`, `hardware`.
`max_num_seqs` declares a scheduler capacity change (concurrent sequences
per engine); collectors check it against `engine.max_num_seqs`.

- Keys whose values differ are the intended change. Preparation derives
  `comparison.vary` from them; the verifier rejects any other `vary`.
- `engine_version`, `max_model_len` and `model_root` are also checked against
  what the server reports: a contradiction fails the run before any prompt.
  When one of these is the declared change, the matching server-reported
  identity is allowed to differ.
- Any **other** difference the servers report, such as an engine version you
  did not declare, makes the runs `NOT_COMPARABLE`.

## What the verifier checks

| Check | Outcome when it fails |
| --- | --- |
| Same tokenizer pins, workload, scenario (temperature 0 and a seed) and runtime settings, apart from endpoint variables and declarations | Rejected before execution |
| Server identity unchanged between launch and the last request | `INSUFFICIENT_EVIDENCE` |
| Server `/tokenize` agrees with the pinned tokenizer | `INSUFFICIENT_EVIDENCE` |
| Echoed prompt token IDs match the request | The run fails |
| Every request returned complete token IDs (and top-20 logprobs with `--staged-kld`) | The run fails |
| Task checks retained for every measured trial | `INSUFFICIENT_EVIDENCE` |

Trials run sequentially. Server state, including any prefix cache, is not
reset between trials, and the workload evidence says so.

## Sampling, stop sequences and chat templates

Endpoint runs accept production decode settings in addition to greedy decoding:

| Option (`prepare-endpoint`) | Effect |
| --- | --- |
| `--temperature T` (0–2) with `--seeds 1,2,3` (1–32 distinct) | Each prompt runs once per seed with that per-request seed, so reference and candidate draw the same seeded samples. Greedy runs keep a single `--seed`. |
| `--top-p P` (0–1] | Nucleus sampling on both servers |
| `--stop TEXT` (repeatable, up to 4) | Stop sequences on both servers |
| `--chat-template` | Metria renders the chat template from the pinned `tokenizer_config.json` (each workload turn, generation prompt added) in a sandboxed Jinja environment, tokenizes it without adding special tokens again, and sends token IDs. The server's own template is never used. Requires `jinja2`. |

The rendered template is the one identity component that is `verified`: Metria
rendered it from hashed bytes. Its SHA-256 is retained under
`observed.identity.chat_template`.

With sampling, exact token agreement is a strict criterion. Judge sampled
changes by task pass rates with **95% confidence intervals**:

| Policy target | Meaning |
| --- | --- |
| `quality.candidate_pass_rate_lower_bound` | Lower Wilson bound of the candidate pass rate |
| `quality.pass_rate_delta_lower_bound` / `quality.pass_rate_delta_upper_bound` | Newcombe hybrid score interval of candidate minus reference |

Intervals treat each check outcome as an independent trial. Checks sharing a
prompt or seed are correlated, so the intervals are approximate; more prompts
narrow them more honestly than more seeds. They are available in every profile
with task checks, not only endpoints.

The [retained native run](../../artifacts/qualification/endpoint-sampling-cpu/README.md)
used temperature 0.8 with three seeds, `top_p` 0.95, a stop string and a
locally rendered ChatML template against two `vllm serve` processes: the server
tokenizer agreed with every rendered prompt, identical servers drew identical
seeded samples, and 24 of 24 checks passing gave a lower bound of 0.862.

### Multi-turn requests and per-request settings

A workload row can replay a whole conversation instead of a single prompt:

```json
{"id": "support-7", "category": "json", "messages": [
  {"role": "system", "content": "Answer in JSON."},
  {"role": "user", "content": "Name a colour."},
  {"role": "assistant", "content": "{\"colour\": \"red\"}"},
  {"role": "user", "content": "Another?"}
], "generation": {"max_tokens": 64}, "checks": [{"id": "shape", "kind": "json_object"}]}
```

- **Rendering:** Metria renders every turn through the pinned chat template
  (`--chat-template` is required) and sends token IDs, so both deployments
  receive identical requests. Prompt digests, pairing and task checks cover the
  whole conversation.
- **Turn rules:** a system turn may only come first, and the conversation must
  end with a user turn. A conversation can have at most 64 turns and 131,072
  characters.
- **Per-request `generation`:** may set `max_tokens`, `temperature`, `top_p`,
  `stop` and `seed`. Any other setting is rejected at preparation rather than
  silently dropped.

Requests Metria cannot reproduce exactly fail at preparation, naming the
capability, so they can be excluded rather than silently changed. That covers
tool definitions, tool calls and tool results, named participants, multimodal
content parts and response formats. Tools are never executed. Replay through the
server's native chat-completions API, and recorded arrival schedules, are not
part of this step.

## Concurrency and batch invariance

Production servers batch concurrent requests, and batching can change the
numerics of a forward pass. Add `--concurrency N` (2–64) and optionally
`--concurrency-rounds R` (1–10, default 2) to `prepare-endpoint`. After the
sequential trials, each run sends every prompt `R` times with up to `N`
requests in flight, and compares each output with the same prompt's first
sequential output. The schedule is part of both runs' trial policy.

| Policy target | Meaning |
| --- | --- |
| `behavior.reference_batch_invariance`, `behavior.candidate_batch_invariance` | Fraction of concurrent requests whose token IDs equal the sequential output |
| `client.requests_per_second_ratio` | Candidate/reference throughput of the concurrent pass, higher is better |
| `client.request_latency_ratio` | Candidate/reference mean request time in the concurrent pass, lower is better |

All four use analysis `metria.batch_invariance` version `1`. The `client.*`
targets are measured on the client clock and **include the network and
anything else sharing the server**, so use them only between deployments
measured from the same place under comparable load. A server started with a
single sequence slot (vLLM `--max-num-seqs 1`) queues requests instead of
batching them, which makes invariance trivially 1.

On real CPU servers with `--max-num-seqs 4`, the
[retained run](../../artifacts/qualification/endpoint-concurrency-cpu/README.md)
measured batch invariance 1.0 for both deployments (12 of 12 concurrent
requests), while client throughput differed 2× between two identically
configured servers because of host contention.

## Streaming latency and reliability (staged)

Add `--streaming-rounds R` (1–200) to `prepare-endpoint` to measure streamed
latency. After the sequential trials, and before any concurrent pass, each run
streams every prompt once per round, one request at a time. Prompts are
interleaved round by round, and both runs use the same schedule. Add
`--slo-ttft SECONDS` and/or `--slo-e2e SECONDS` to measure SLO goodput.

Each request is timed on the client's monotonic clock from submission:

| Measure | Definition |
|---|---|
| TTFT | Time to the first event carrying output |
| End-to-end | Time to `[DONE]` |
| Time per output token | `(end - TTFT) / (tokens - 1)`, only when the server returns native `token_ids` |
| Errors | HTTP status, transport, deadline, malformed event, oversized line or body, partial stream (no `[DONE]`) |
| Stream agreement | Streamed tokens equal the prompt's first sequential output |
| Goodput | Fraction of all requests that succeeded within the declared SLOs |

Servers often coalesce several tokens into one SSE event, so event gaps are
never reported as token timing. Without native token IDs, time per output token
is unavailable rather than estimated. The client parses events strictly and
enforces the request deadline, a 16 MiB body bound and a 1 MiB line bound.
It retries only before the response headers arrive. After that the server has
accepted the request, so a reset, early end or other failure is final and never
retried. Evidence keeps timings, error types and counts, never text.

Percentiles use linear interpolation and need at least 10 samples (P50), 20
(P95) or 100 (P99). Below that, the ratio is unavailable, and a policy on it
returns `INSUFFICIENT_EVIDENCE` instead of passing. For example, P99 needs
`prompts × rounds ≥ 100`.

| Policy target (`metria.streaming_latency` v1, staged) | Meaning |
|---|---|
| `streaming.{ttft,e2e,tpot}_p{50,95,99}_ratio` | Candidate/reference percentile, lower is better |
| `streaming.candidate_error_rate`, `streaming.error_rate_delta` | Failed fraction of streamed requests, and its change |
| `streaming.candidate_goodput`, `streaming.goodput_delta` | Requests within the SLOs (requires an SLO) |
| `streaming.candidate_stream_agreement` | Streamed output equals sequential output |

These are client-side measures, and they include the network and any other
traffic on the server. Compare deployments only when they are measured from the
same client under comparable conditions, and calibrate noise with an A/A run
(the same deployment as both reference and candidate) before choosing
thresholds. Open-loop arrival rates, native worker timing and native-engine
qualification are not part of this step.

## Arrival schedules (staged)

An arrival schedule sends **the same planned request timing** to both
deployments. It runs after the sequential trials, so the two deployments can
be compared under a declared load pattern. Three profiles are available:

| Profile | Schedule |
|---|---|
| `uniform` | `requests` arrivals at a fixed `rate_per_second` |
| `poisson` | `requests` arrivals with exponential gaps at `rate_per_second`, drawn from a fixed `seed` |
| `recorded` | Relative arrival offsets from an approved log (`offsets_seconds`, non-decreasing) |

```bash
metria recipe prepare-endpoint ... --arrival-profile poisson --arrival-rate 5   --arrival-requests 200 --arrival-seed 7 --arrival-max-in-flight 8 --arrival-tolerance 0.05
```

**How requests are sent.**

- Prompts are reused in workload order when the schedule is longer than the
  workload.
- At most `max_in_flight` requests are outstanding. An arrival that finds no
  free slot waits, and the wait is recorded.
- Requests carry token-ID prompts. Tools are never executed.

**Deviations are exposed, not hidden.** Each request records its planned and
actual dispatch offsets. If any request on either deployment was dispatched
later than `tolerance_seconds` after its planned offset, the run has an
evidence gap: *the declared arrival schedule was not preserved*. The
verification is then `INSUFFICIENT_EVIDENCE`, never a comparison under
unequal load.

The `arrival.*` policy targets compare end-to-end latency percentiles (P50
needs 10 samples and P95 needs 20) and the candidate's error rate. Like
streaming, these are client wall-clock times that include the network, so
they are **staged** measurements, not native worker timing.

The [retained L4 run](../../artifacts/qualification/endpoint-load-l4/README.md)
shows these measurements on real `vllm serve` processes. An A/A comparison
stays within about 10% on every ratio. A candidate limited to one concurrent
sequence keeps every output and task outcome but has 2.1× the P95 latency
under a Poisson schedule. A P99 policy on 60 streamed requests gives
`INSUFFICIENT_EVIDENCE`.

## Fixed-context divergence (staged)

`--staged-kld` scores decode steps only while the two runs' sampled tokens
agree. After an early divergence the rest of a continuation goes unscored.
Fixed contexts freeze the conditioning tokens instead, so both deployments
are scored on identical contexts at every position:

```bash
metria verify change.json --output first            # any verdict
metria recipe add-fixed-context change.json --from first   --output change-fixed.json --top-k 20 --k-values 1,5,10,20
metria verify change-fixed.json --output fixed
```

`add-fixed-context` re-validates the bundle and requires its recipe digest to
match `change.json`, so the contexts come from the same workload, tokenizer,
chat template and deployments. It takes the reference run's first measured
output for each prompt (prompts with no output are skipped and listed) and
writes a new recipe. Nothing is contacted.

Each run then sends every `prompt + continuation` as token IDs with vLLM's
`prompt_logprobs` and keeps the top-k distribution at each continuation
position. The `metria.fixed_context_kld` analysis compares them:

| Target (`0.1.0`, staged) | Meaning |
|---|---|
| `fixed_context.mean_kl` | Mean top-k KL(reference ‖ candidate) in nats, at `top_k` |
| `fixed_context.max_kl` | Largest per-position value |
| `fixed_context.top1_agreement` | Positions where both servers rank the same token first |

The comparison evidence reports every requested k, the scored positions and a
per-context mean. Coverage is always all positions: a missing position, a
missing conditioning token, a context conditioned on different tokens, a
different top-k or method version makes the analysis fail, and a policy on it
returns `INSUFFICIENT_EVIDENCE`.

**Limits.** The estimate uses the union of both servers' top-k tokens plus
one omitted-mass bucket, so it depends on k. It ranks changes but is not a
calibrated distance, and no universal threshold follows from it. vLLM returns
raw model log probabilities by default. A server started with
`--logprobs-mode processed_logprobs` would report processed ones, which
Metria cannot detect from the response. Only the `vllm` flavor is supported.
The [retained L4 experiment](../../artifacts/qualification/fixed-context-kld-l4/README.md)
shows exactly zero for identical servers, and full coverage where sampled
prefixes cover 6 of 80 positions.

## Request reliability (staged)

Every endpoint request keeps its HTTP attempts. Preparing with
`--reliability-min-requests N` adds the `metria.endpoint_reliability`
analysis, which compares the two runs on:

- **retried requests:** requests that needed more than one attempt;
- **failed attempts:** grouped as transport or timeout (status 0), rate
  limited (429), server error (5xx) and other client errors (4xx).

The counts cover sequential, concurrent, scheduled, streamed and fixed-context
requests.

Rates are withheld when either run has fewer than `N` requests, so policies
on them fail closed. The targets are:

| Target | Meaning |
|---|---|
| `reliability.candidate_retry_rate` | Share of the candidate's requests that were retried |
| `reliability.candidate_failed_attempt_rate` | Share of the candidate's attempts that failed |
| `reliability.retry_rate_delta` | The candidate's retry rate minus the reference's |

A request that never succeeds already fails the run (`EXECUTION_FAILED`).
These targets measure the retries that eventually succeeded. Out-of-memory
and scheduler failures are visible only as the HTTP status the server
returned.

## Decision

Trajectory agreement, task-check pass rates and reference repeatability (with
two or more measured trials) feed the [policy](verification-policies.md).
`--staged-kld` adds the staged `behavior.trajectory_kld_*` targets. Latency is
reported as **client-side** request time, including the network, load balancer
and any other traffic on the server; it is descriptive and does not feed
`performance.*` targets.

## Retained evidence

[`artifacts/qualification/endpoint-cpu/`](../../artifacts/qualification/endpoint-cpu/README.md)
runs this profile against real `vllm serve` processes (pinned `0.30.0+cpu`,
SmolLM2-135M):

- identical servers PASS with agreement 1.0 and trajectory KLD 0;
- float32 → bfloat16 PASS a declared policy with agreement 0.953 and KLD
  0.0559 nats, exactly matching the in-process vLLM result;
- a declared engine version the server contradicts ends `EXECUTION_FAILED`;
- an undeclared `max_model_len` difference ends `NOT_COMPARABLE`.

Endpoint token IDs match the in-process engine for every prompt.

On GPUs, [`endpoint-fp8-l4`](../../artifacts/qualification/endpoint-fp8-l4/README.md)
compares two `vllm serve` processes on separate L4s, automatic versus FP8 KV
cache, with a trajectory-KLD policy: PASS with mean KLD 0.105 nats and
agreement 48.4, the candidate's own log confirming the FP8 cache.

See the [endpoint adapter](endpoint-runtime.md) for request, retry and privacy
details.
