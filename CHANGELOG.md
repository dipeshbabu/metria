# Metria changelog

This changelog covers the root `metria` distribution, including KV Fidelity's
canonical implementation. TurboQuant Reference retains its source-only history.

## Unreleased

- Endpoint verification can score fixed contexts (#248, staged).
  `metria recipe add-fixed-context RECIPE --from BUNDLE` freezes the reference
  run's outputs from a verified bundle into a new recipe. Both deployments are
  then scored with vLLM `prompt_logprobs` on identical token contexts,
  including positions after their sampled outputs diverge. The new
  `fixed_context.mean_kl`, `max_kl` and `top1_agreement` targets fail closed
  on missing positions, different conditioning tokens or method versions.
- Retain a native fixed-context top-k KL experiment (#248, staged). Scoring
  both vLLM servers on the same prompt + reference continuation with raw
  `prompt_logprobs` gives exactly zero for identical deployments. It scores
  all 80 positions where sampled-prefix scoring covers 6 against a different
  model. It detects bfloat16 changes that never alter a greedy token, and it
  ranks the changes the same way at k = 1, 5, 10 and 20.
- Retain a native diagnosis case study (#249). A two-factor endpoint change
  (FP8 KV cache and `max_num_seqs` 16 → 1) fails on latency with unresolved
  token drift. Running the one-factor recipes from `metria diagnose
  --emit-follow-ups` attributes the drift to the FP8 KV cache and the latency
  regression to the scheduler limit. The quality effect stays unresolved.
- Retain native GPU evidence for endpoint load, streaming and representative
  tasks (#243, #244, #246, #247). On one L4 with vLLM 0.30.0 and a multi-turn,
  three-category chat workload, an A/A run stays within about 10% on every
  latency ratio. Limiting the candidate to one concurrent sequence leaves
  every output and task outcome unchanged but raises arrival-schedule P95
  latency 2.1×, so the latency policy fails while quality passes. A P99 policy
  on 60 streamed requests gives `INSUFFICIENT_EVIDENCE`. Three
  `vllm bench serve` runs and their `metria benchmark` comparison are kept.
- Endpoint verification can declare a scheduler capacity change (#244):
  `--candidate-declared max_num_seqs=N` makes concurrent sequences per engine
  the intended change. Host collectors check it against the server's
  `--max-num-seqs`, so a contradicted declaration gives
  `INSUFFICIENT_EVIDENCE`.
- Require filelock 4.3.0 or newer for native backend extras; it fixes
  lock-path and sentinel advisories published on 2026-12-05 against 4.2.x.
- Retain native GPU evidence for signed host evidence collectors (#238):
  two `vllm serve` processes on one L4 with a collector beside each. A
  declared FP8 KV-cache change passes as `collector_observed`; a contradicted
  declaration and an untrusted key give `INSUFFICIENT_EVIDENCE`; an undeclared
  `max_model_len` difference gives `NOT_COMPARABLE`; claim-only mode is
  unchanged. The CUDA setup script pins the recorded vLLM 0.30.0 environment
  and supports drivers older than CUDA 12.9 through forward compatibility.
- Check a recipe's support status before launch (#250 step 2).
  `metria doctor --recipe RECIPE` resolves the verification profile that
  would accept the recipe and reports its support-matrix status:
  - qualified is ok, with a warning once its review date has passed;
  - staged is a warning;
  - candidate engines (SGLang, TensorRT-LLM, MLX) and recipes no profile
    accepts fail.

  Nothing is launched, and `--json` makes the result readable by CI.
- Redact structured fields in traffic import (#245 step 2).
  `metria recipe import-traffic --redact-key NAME` (repeatable) replaces the
  value of a sensitive key wherever it appears in a prompt, keeping the key:
  JSON members (strings with escapes, numbers, booleans, null) and
  `key=value` or `key: value` text.
  - Keys match case-insensitively, as whole names only, and values are
    redacted at any length.
  - Residual checks cover the keys, so anything left stops the import.
  - The manifest records `redacted_keys` and per-key counts.
  - Imports without the option are unchanged.
- Add endpoint request reliability policies (#244 step 2, staged).
  `--reliability-min-requests N` adds `metria.endpoint_reliability`, which
  compares retried requests and failed attempts by class (transport or
  timeout, 429, 5xx, other 4xx) from the HTTP attempts every request already
  retains.
  - New targets: `reliability.candidate_retry_rate`,
    `reliability.candidate_failed_attempt_rate` and
    `reliability.retry_rate_delta`.
  - The rates are withheld below the minimum request count, so policies on
    them fail closed.
  - Recipes without the option are unchanged.
- Accept trusted external evaluator scores (#247 step 3).
  `metria external-scores BUNDLE --scores --trusted` binds precomputed
  evaluator results (`metria.external_scores.v1`) to the exact outputs
  retained in a bundle, by role, prompt and output digest. The evaluator
  must be on a release-owner allowlist (`metria.trusted_evaluators.v1`).
  - Untrusted evaluators, mismatched, missing, duplicate or unknown scores,
    and invalid bundles are rejected.
  - Valid results report pass rates and paired regressions, with optional
    thresholds.
  - Metria never executes evaluator code.
- Generate reviewable one-factor follow-up recipes (#249 step 2).
  `metria diagnose BUNDLE --recipe RECIPE --emit-follow-ups DIR` turns
  diagnosis plans for endpoint changes into recipes: an A/A baseline,
  isolating each declared setting, and sequential only. Each is
  re-validated, with lineage listing the exact changed paths, digests and
  request budgets.
  - Plans outside the recipe are marked manual.
  - It refuses tampered bundles and recipes whose digest does not match the
    bundle.
  - Output is published atomically and nothing is ever run.
- Ship scoped formal verification in CI (#291, staged).
  - **Action inputs.** The reusable action takes optional `formal-policy`,
    `formal-evidence` and `require-formal-policy` inputs, passed to
    `metria gate`. A formal policy inside the candidate checkout is refused,
    so candidates cannot edit their own requirements. Empirical-only
    workflows are unchanged.
  - **`metria formal requirements`.** It checks formal evidence against a
    trusted policy, fail-closed, and writes a redacted Markdown summary. It
    is never a promotion path.
  - **Copyable CPU workflow.** It demonstrates eligible,
    counterexample-blocked, unsupported-blocked and missing-blocked cases
    with a pinned kernel contract.
  - **Support matrix.** It lists every formal property as staged
    (model-qualified only).
  - **Documentation.** New sections explain how to read proof strength,
    trust and scope, and give a formal release checklist.
- Qualify hybrid verification against controlled mutations (#290,
  staged). `metria formal qualification` runs 32 CPU-only cases (synthetic
  mutants, valid changes, an A/A control, a resource limit and an
  unsupported claim) through the formal check, a seeded empirical check
  with a fixed budget, and a fail-closed hybrid.
  - Results report detection by bug class, false blocks, inconclusive
    counts and deterministic work. Inconclusive never counts as detected.
  - In the retained run, formal and hybrid detect 24/24 and empirical 20/24,
    with no false blocks.
  - Every bug is labelled synthetic. The historical-defect slot is
    documented as unavailable rather than filled.
- Model-check a distributed KV-transfer ownership protocol (#289,
  staged). `metria formal check-distributed` checks the prefill-to-decode
  hand-off: epochs, acknowledgements, idempotent resend, and a dropping,
  duplicating and reordering network, plus coordinator aborts and detected
  decode crashes.
  - Safety: no premature free, duplicate commit, stale commit or
    cross-request mix.
  - Conditional liveness: progress remains possible once failures stop.
  - The correct protocol holds over 173,056 states.
  - Seven faulty variants, including a no-resend no-progress case, yield
    `dist-` witnesses that replay with #283, now generalized to registered
    models.
  - Other topologies are unsupported, and a native qualification recipe is
    documented.
- Add category-level quality policies and check coverage (#247 step 2).
  The new method `metria.category_quality` v1 adds four targets:
  `quality.worst_category_pass_rate`, `quality.worst_category_delta`,
  `quality.min_category_prompts` and `quality.check_coverage`.
  - They fail closed: with no declared categories, or any uncategorized
    prompt with checks, the category metrics are withheld.
  - Prompts without checks never count as successes.
  - Existing check contracts, report IDs and the paired method are
    unchanged.
- Model-check single-worker scheduling and the request lifecycle (#288,
  staged). `metria formal check-scheduler` explores a bounded model of
  admission, batching, prefill and decode with KV block growth, preemption,
  acknowledged cancellation, completion and errors. It checks unique
  termination, no execution after an acknowledged cancel, block conservation
  and ownership, no use after free, correct token delivery, batch and length
  bounds, and deadlock freedom.
  - The correct model holds over 44,676 states.
  - Five faulty variants yield minimal witnesses, which replay with #283
    (`sched-` regression IDs).
  - Liveness is a stated assumption, and native traces are staged.
- Replay declared arrival schedules on endpoints (#246 step 2, staged).
  - An `arrival` block, set with `--arrival-*` options in
    `metria recipe prepare-endpoint`, sends both deployments the same planned
    schedule: `uniform`, seeded `poisson` or `recorded` relative offsets. It
    has a concurrency cap and a request budget.
  - Each request records planned and actual dispatch offsets and any wait
    for capacity.
  - Lateness beyond the declared tolerance is an evidence gap, so an
    unpreserved schedule yields `INSUFFICIENT_EVIDENCE` rather than a
    comparison under unequal load.
  - `arrival.e2e_p50_ratio`, `arrival.e2e_p95_ratio` and
    `arrival.candidate_error_rate` targets compare latency and errors.
- Add an exact paired regression bound and trial design (#242 step 2).
  When each prompt contributes one reference/candidate pair, paired evidence
  adds an exact McNemar p-value and an exact one-sided 95% Clopper-Pearson
  upper bound on the regression rate (method
  `metria.exact_paired_regression` v1). The bound is valid and conservative
  at any sample size.
  - A new policy target, `quality.paired_regression_rate_upper_bound`, can
    require that at most a given share of prompts regress.
  - Clustered designs report `not_applicable`, and the existing paired
    method and its policies are unchanged.
  - `metria trial-design` estimates the independent prompts needed for a
    non-inferiority margin.
  - A seeded simulation of coverage, type-I error and power is retained.
- Check speculative decoding distribution preservation (#287, staged).
  `metria formal check-speculative` enumerates the branches of one-step
  rejection sampling with exact rationals. Its output equals the target for
  all 784 distribution pairs on a 3-outcome grid, including zero-support,
  `p == q` and boundary cases. The processed (top-k / top-p) target is the
  one preserved.
  - Inverted-ratio, target-residual, absolute-residual, unprocessed-residual
    and missing-zero-guard mutants each yield a witness.
  - A two-token induction check passes, and a stale-draft mutant fails.
  - The exact deviation of a float64 implementation is reported separately
    from the ideal proof.
  - Empirical sample agreement is approximate and never equality.
  - Implementation claims stay blocked without verified engine
    correspondence.
- Integrate kernel equivalence evidence (#286, staged).
  - A backend-neutral `metria.kernel_contract.v1` records:
    - the claim (exact equivalence, refinement, bounded numerical, memory
      safety or synchronization);
    - the proof level (model up to binary);
    - the shape and dtype domain, semantics and device;
    - pinned artifact digests.
  - `qualify` rejects proofs for other claims, lower levels, uncovered shapes,
    dtypes, compilers, ISAs or binaries. Model- and IR-level proofs never
    qualify hardware execution.
  - `metria formal check-kernel` runs two backends:
    - a built-in, sound and complete checker for tiled integer dot products,
      which produces executed counterexamples;
    - an optional, bounded Alive2 adapter with explicit missing, timeout,
      unsupported, incomplete and error statuses.
  - `metria formal kernel-example` retains one positive control, three
    negative controls and the qualification matrix. Alive2 fixtures are
    retained but marked not run, because the tool is unavailable on the
    qualification host.
- Certify fixed-context greedy token stability (#285, staged).
  `metria formal check-greedy` certifies the next greedy token from the
  reference logits and a sound bound that covers the whole vocabulary. Two
  bounds are supported: a uniform `ε` (margin `> 2ε`) and per-logit
  intervals (strict separation, which can also prove a change).
  Lowest-index tie-breaking settles the equality cases. Masks, temperature,
  EOS and `max_new_tokens` are part of the contract.
  - Top-k-only or empirical bounds, missing logits, sampled decoding and
    unsupported processors are `unavailable`.
  - Loose bounds are `uncertified`, never reported as a token change.
  - Trajectories are certified only by induction through termination.
  - Coverage reports give their denominator and missing contexts.
  - `metria formal greedy-example` retains a CPU worked example (FP8
    weights bounded by #284) and exact counterexamples to top-k and
    sampled-margin rules.
- Certify a bounded numerical error for FP8 quantization (#284, staged).
  `metria formal check-numeric` proves that per-tensor-scaled E4M3
  (`e4m3fn`, round-to-nearest-even, saturating) quantize/dequantize has
  `|error| <= max(|x|/17, s/1024)` for `|x| <= 448 s`, under exact rational
  semantics. The bound is tight.
  - Evidence is an interval certificate, re-checked by an independent
    bit-level decoder, so the result is PROVED with `checked_certificate`
    trust and model scope.
  - Exceptional inputs (NaN, infinities, saturation) are specified and
    checked.
  - Truncation, FNUZ-maximum, subnormal-flush and saturated-infinity
    mutants each yield exact witnesses.
  - An exhaustive float16 sweep and an optional PyTorch comparison are
    retained as supporting evidence.
- Turn formal counterexamples into replayable regression tests (#283,
  staged).
  - `metria formal witness` writes a versioned, tamper-evident
    `metria.formal_counterexample.v1` witness with a stable regression ID,
    from a #281 model counterexample, explicit model operations, or a
    failing #282 trace. Trace witnesses are redacted (namespaces and prefixes
    become pseudonyms), and export requires `--reviewed`.
  - `metria formal replay` interprets witnesses in the model harness or on
    the CPU reference allocator. It never runs commands from the witness.
    Outcomes are reproduced_in_model, reproduced_in_runtime, not_reproduced,
    inconclusive and unsupported, and `--expect` turns a replay into a CI
    regression test.
  - Deterministic delta debugging preserves the violated invariant and,
    optionally, runtime reproduction.
  - Tampered, malformed, oversized and mismatched-subject witnesses are
    rejected.
  - `metria diagnose --formal-replay` adds findings; only a runtime
    reproduction counts as observed.
  - Seven witnesses and their replays are retained.
- Check KV-cache runtime traces against the cache model (#282, staged).
  `metria formal check-kv-trace` replays an ordered
  `metria.kv_cache_trace.v1` event trace against the #281 transition
  relation and invariants. Recorded reference counts and generations must
  match, file order is normalized by sequence number, and identifiers are
  normalized. Results are operation-scoped (BOUNDED_PASS for one run, never a
  refinement claim). Incomplete captures are UNKNOWN, and unqualified runtime
  profiles (including the staged vLLM v1 mapping) are UNSUPPORTED.
  `metria formal record-kv-trace` records from an instrumented CPU reference
  allocator. Five injected lifecycle faults are detected across seeds, and
  event loss makes traces incomplete. Fourteen traces and checks are retained
  under `artifacts/formal/kv-trace`.
- Add a single-worker KV-cache model check (#281, staged).
  `metria formal check-kv-cache` explores a finite model of allocation,
  append, prefix hits, in-flight reads, completion, cancellation, preemption
  and eviction by breadth-first search, checking address validity, exact
  reference counts, no reclamation while live, no stale reads, immutable
  shared blocks and key-compatible prefix reuse. The correct model holds
  over 25220 states; four faulty variants each yield a minimal
  counterexample. Results are model-scope, emitted as formal obligation and
  result documents, and retained under `artifacts/formal/kv-cache`.
- Add a conservative change-to-obligation planner (#280, staged).
  `metria formal plan --recipe --profile [--bundle] [--hint]` classifies
  the declared change (comparison paths, treatment and runtime differences)
  into cache allocation, quantization, kernel build, scheduler, speculative
  decoding, parallelism or unknown, and maps classes to mandatory and
  advisory obligations in dependency order through a trusted
  `metria.formal_release_profile.v1`. Undeclared observed differences,
  unknown changes, classes without a rule, unsupported mandatory properties
  and dependency problems block; candidate metadata cannot waive anything;
  plans are order-independent and carry the profile digest.
- Enforce mandatory formal requirements in the release gate (#279,
  staged). `metria gate --formal-policy --formal-evidence
  [--require-formal-policy]` takes a trusted `metria.formal_policy.v1` and
  resolves each obligation to satisfied, missing, duplicate, invalid,
  not_satisfied, receipt_missing or receipt_invalid. Eligibility comes only
  from a small rule that applies in every mode; `metria formal check-gate`
  model-checks it exhaustively (3208 states) against an independent
  specification, mutation tests show every guard is necessary, and the
  artifact is retained. Without a formal policy the gate is unchanged.
- Bind formal results to exact artifacts with signed receipts (#278,
  staged). A `metria.formal_receipt.v1` envelope binds the obligation,
  result, trusted requirement and subject identity (source revision,
  binary, image, model files, adapter, compile flags, numerics environment)
  with expiry. Each run must independently show correspondence: fields the
  requirement names in the new `subject_fields` must be observed (Metria or
  a verified collector), never claimed, and must match. Unknown or revoked
  keys, revoked receipts, invalid signatures, expiry, future issue, changed
  obligations, tampered results, a different policy, scope mismatch and
  substituted artifacts are rejected with reasons. The guide documents the
  trusted computing base and threat model.
- Add a staged SMT-LIB2 formal backend (#277): `metria formal inspect` and
  `metria formal verify` run a pinned external `z3` or `cvc5` binary (never
  installed or imported by Metria) on an allowlisted SMT-LIB2 subset, under
  Metria's bounded subprocess runner. UNSAT of the negated property maps to
  BOUNDED_PASS or PROVED by domain, SAT to a COUNTEREXAMPLE with its model
  retained, and assumptions are checked separately for vacuity. Missing
  solvers, version mismatches, timeouts, unknown, solver errors, nonzero
  exits, invalid and oversized output are labelled. Exact query and output
  bytes and an execution record are retained; verdicts are trusted-solver
  evidence, never certificates.
- Add staged formal verification contracts (#276): strict, versioned
  obligation, result and requirement documents (`metria.formal_*.v1`) with
  canonical digests, and `metria formal validate|check`. Results are
  PROVED, BOUNDED_PASS, COUNTEREXAMPLE, UNKNOWN, UNSUPPORTED or ERROR;
  NOT_REQUIRED is rejected as a result. A requirement is satisfied only by a
  result bound to the exact obligation, strong and deep enough, at the same
  scope, with sufficient trust and non-vacuous assumptions. No formal
  property is qualified and empirical verdicts are unchanged.
- Add `metria cost` (#244 step 1): cost estimates from a bundle and an
  explicit `metria.pricing.v1` file (currency, source, date, estimate or
  observed bill; per GPU-hour or per million tokens per role). Costs use
  only measured requests and native token counts; zero denominators and
  missing counts are withheld, GPU-hour figures are labelled single-stream
  upper bounds, cold starts are excluded from the comparison, mixed pricing
  bases give no ratio, and `--max-ratio` fails closed.
- Remove the `components/` workspace: `turboquant-reference` (the source-only
  NumPy TurboQuant research implementation) and `kv-fidelity` (a
  compatibility bridge that only forwarded `kv_fidelity` imports to
  `metria.fidelity`), plus the TurboQuant validators in `tools/validation`.
  Use `metria.fidelity` and `metria fidelity`; saved `kv_fidelity.report.*`
  schemas, method versions, the `kv-fidelity` cache path and the TurboQuant
  capability check and hardware diagnostics in `metria` are unchanged. The
  fidelity and diagnostic tests run under `tests/fidelity` and
  `tests/metria` with their coverage gates. CI builds and checks the
  `metria` distribution.
- Remove the pre-Metria TurboQuant research record from the working tree:
  `research/` (papers, investigations, archived plans) and its raw
  artifacts (legacy benchmark logs and their provenance manifests,
  ablations, NIAH and MLX reports, hardware profiles). Metria's
  qualification evidence, headline manifests and bundled fidelity-example
  provenance are unchanged, and Git history retains everything removed.
- Add collector requirements to `metria gate`, `metria report`, and the reusable
  action. Decisions report each endpoint's authority from the retained run
  records and can require named host facts. The action blocks skipped runs and
  refuses existing output directories.
- Add descriptive A/A and A/B comparisons for saved vLLM 0.30.0 benchmark
  reports. Retain source digests, check declared controls, and withhold P95 for
  incomplete, failed, or small samples. Add a staging upgrade walkthrough and
  correct the published CPU example's source archive commands.

- Add `metria diagnose` (#249 step 1): an offline summary of a validated
  bundle's trajectory divergence, task-check and paired-quality changes,
  distribution drift, batching nondeterminism, streaming errors, numerics
  environment differences and comparison issues. Each finding cites its
  evidence, lists competing explanations and is `observed` or
  `unresolved`; one-factor follow-up plans (A/A baseline, isolate each
  declared difference, align environment, sequential only) carry request
  estimates and are never run.
- Add a machine-readable support matrix (#250 step 1): `metria support`
  (`--json`, `--markdown`) lists every verification profile, staged feature
  and candidate engine with status (qualified, staged, candidate), engine
  versions taken from the enforced qualification constants, devices,
  captures, retained evidence, review-by date (180 days) and requalification
  triggers. Tests keep it in step with the code: every scope is listed, every
  evidence path exists, and the generated reference page matches.
- Replay multi-turn request contracts on endpoints (#246 step 1). Workload
  rows may carry ordered `messages` (system first, ending with a user turn),
  rendered through the pinned local chat template so both deployments get
  identical token requests; prompt digests, pairing and checks cover every
  turn. Tools, tool calls and results, named participants, multimodal
  content and response formats fail preparation instead of being dropped.
  Per-request `generation` settings outside `max_tokens`, `temperature`,
  `top_p`, `stop` and `seed` are now rejected rather than silently ignored.
- Make `import-traffic` streaming, stratified and privacy-aware (#245 step
  1, manifest `metria.traffic_import.v2`). Logs are streamed with bounded
  memory (records over 1 MiB, invalid UTF-8 and deep JSON are skipped and
  counted), read twice and rejected if they change. `--category-field`,
  `--length-buckets` and `--allocation proportional|equal` draw seeded
  per-stratum reservoirs; the manifest records strata populations, quotas,
  weights and purpose. Only safe category labels are published
  (`--category-allow`), strata are bounded, custom regexes with nested
  quantifiers are rejected, `--dry-run` prints the manifest without
  writing, and the workload and manifest are published atomically without
  overwriting. The same seed now selects different rows than v1.
- Fix the streaming client (#243): a failure after response headers arrive is
  now always final, so a connection reset that discards unread bytes can no
  longer cause an already-accepted request to be retried and served twice;
  and the request deadline is enforced on every read by resetting the socket
  timeout to the time remaining, so a slow or trickling server cannot stretch
  a request past its deadline.
- Add staged streaming latency to endpoint verification (#243 step 1).
  `prepare-endpoint --streaming-rounds R [--slo-ttft S] [--slo-e2e S]` streams
  every prompt once per round after the sequential trials through a strict
  SSE client (deadline, body and line bounds, typed errors, retries only
  before response headers arrive, never inferring token timing from coalesced events).
  Evidence records TTFT, end-to-end and native time per output token, error
  types, retries, SLO goodput and stream/sequential agreement. Percentile
  ratios need 10/20/100 samples for P50/P95/P99, otherwise policies return
  `INSUFFICIENT_EVIDENCE`. New staged `streaming.*` policy targets.
- Add typed deterministic task checks (#247 step 1): `normalized_text`,
  `one_of`, `numeric` (absolute/relative tolerance, inclusive and
  rounding-safe, optional JSON pointer), `json_field` (RFC 6901 pointer with
  `equals` or `type`) and a bounded `json_schema` subset without `$ref` or
  `pattern`. Output JSON is parsed once per output, strictly and within size
  and depth bounds; arbitrary-size integers never overflow. Failed checks
  record redacted reasons that reports show without output values. Existing
  check kinds, definitions and digests are unchanged.
- Add paired, prompt-clustered task-check comparisons (#242 step 1, method
  `metria.paired_task_check` v1). Reference and candidate outcomes are
  joined by prompt, check, definition, prompt digest and trial order;
  unmatched or duplicated observations make the comparison unavailable.
  Trials, seed variants and checks on one prompt form one independent
  cluster, and a deterministic prompt-cluster bootstrap gives a 95%
  interval, withheld below 10 prompts. New policy targets
  `quality.paired_delta_lower_bound`, `quality.paired_delta_upper_bound`,
  `quality.independent_prompts` and `quality.check_regressions` support
  explicit non-inferiority margins; reports show the paired change,
  discordant outcomes and interval, and evidence includes per-category
  changes. Wilson/Newcombe targets are unchanged. Simulated type-I error,
  coverage and power are retained with a reproducible script.
- Add `metria gate`, `metria report` and a reusable composite GitHub Action
  (#241 step 1). The gate re-validates a bundle from its files and is
  eligible in `promotion` mode only on an explicit, evaluated policy `PASS`;
  `VERIFIED` without a policy, other verdicts, interrupted runs, missing,
  partial, forged or synthetic bundles and verifier exit mismatches block.
  `report` renders a concise Markdown summary of verdict, change, controls,
  policy targets, metrics and coverage, without prompts or generated text.
  The action installs an exact PyPI release, validates the recipe, verifies
  under a SIGINT time limit, always gates, uploads only the summary by
  default and never deploys. `examples/verification/release-gate.yml` shows
  use from an independent repository.
- `metria verify --baseline DIR` reuses an eligible stored reference instead
  of running it (#240 step 2); the candidate always runs fresh. Reuse needs
  behavior and quality eligibility. Without timing eligibility the
  performance comparison is withheld and timing, serving or memory policy
  criteria refuse the baseline. Ineligible baselines are errors unless
  `--fresh-if-ineligible` runs a fresh paired verification; tampered ones
  always fail. The manifest, report and reused record's
  `provenance.baseline` identify the baseline. Isolated native vLLM profiles
  do not support reuse yet. `baseline check` now also flags a changed study
  name.
- Add `metria baseline capture|validate|inspect|check` (#240 step 1).
  Capture copies a completed verification bundle and its exact recipe into a
  local store under a content-addressed ID, with a receipt binding file
  hashes, reference identity, controls, verifier implementation, hardware and
  expiry. Directories are published by atomic rename and never overwritten;
  tampered, partial, renamed or duplicate baselines fail closed. `check`
  reports per-family eligibility (behavior, quality, timing, memory) with
  reasons and falls back to a fresh paired run; stale baselines and changed
  workload, checks, model, runtime, methodology or hardware are never reused,
  and timing/memory reuse requires an explicit window chosen at capture.
- Add `metria doctor` and `metria init` (#239). `doctor` reports Python,
  optional packages, the profiles an installed vLLM is qualified for, GPU FP8
  and multi-GPU capability, model directory, policy validity and endpoint
  variable presence (values are never shown or contacted), as ok/warn/fail
  with fixes, exiting 1 on blocking problems; `--json` emits
  `metria.doctor.v1`. `init` writes an example workload with task checks, a
  policy template, a proposed pinned model descriptor and next steps into a
  new directory, never overwriting and never trusting pins without
  `--approve-pins`.
- Endpoint verification can require signed host collector evidence (#238):
  each run names a collector, challenged at launch and after the last request
  with fresh nonces bound to its session, role and deployment. Verified,
  stable facts upgrade identity to `collector_observed`; unverifiable,
  unstable, required-but-unavailable or contradicting evidence is an evidence
  gap, and undeclared observed differences are not comparable.
  `prepare-endpoint` gains `--*-collector-url-env`, `--collector-keys-env`,
  `--*-deployment`, `--required-fact` and `--collector-max-age`. New guide
  documents setup, enforcement and the threat model.
- Add `metria collector serve` / `metria collector keygen` (#238 step 2): an
  optional collector that runs beside an inference server and answers
  verifier challenges with signed envelopes of facts the server cannot be
  trusted to self-report: vLLM engine flags from the server process's command
  line, SHA-256 of model and tokenizer files, GPUs and driver from
  `nvidia-smi`, the process's numerics environment (secrets excluded) and an
  optional image digest. Unreadable facts are listed as unavailable; paths
  appear only as hashes.
- Add `metria.evidence_envelope` (foundation for #238): versioned
  `metria.endpoint_evidence.v1` envelopes signed over canonical JSON
  (HMAC-SHA256 in the standard library; Ed25519 when `cryptography` is
  installed), bound to a verifier challenge (nonce, run ID, role, deployment)
  and a freshness window, with a key ring for rotation, an opt-in trust policy
  (required collector, required facts, allowed keys), replay detection and
  redaction checks. Authority levels distinguish operator-declared,
  server-claimed, collector-observed and (reserved) hardware-attested evidence.
- Test local chat-template rendering for real: `jinja2` is now a dev
  dependency, and new tests cover loop controls, `strftime_now`,
  non-escaping `tojson`, `raise_exception`, named templates, tampered configs
  and the sandbox (`endpoint_chat.py` coverage 20% → 93%).
- Document the endpoint transport's redirect, proxy and TLS-context behavior.
## 0.1.7

- vLLM runs record `observed.numerics_environment`: allow-listed `NCCL_*`,
  `VLLM_*`, CUDA and thread-count variables (credential-like names excluded,
  paths hashed), so settings such as `NCCL_P2P_DISABLE` are part of the
  evidence and an undeclared difference is not comparable.
- Endpoint requests reuse one verifying TLS context per connection instead of
  loading the system CA store on every request (about 140 ms per request on
  Windows); plain loopback HTTP builds none.
- Split model-source, KV-treatment and applied-config helpers out of
  `runtimes/vllm.py` (now well under its size ceiling); the full test suite
  runs about twice as fast.
- Fix: the isolated vLLM verification worker now accepts the
  `local_vllm_parallelism.v1` scope; every isolated route is covered by a test.
- Retain native 2×L4 evidence: tensor parallel 2 vs one GPU on
  Qwen2.5-0.5B-Instruct FAILs a 0.9 agreement bound (agreement 0.891, KLD
  0.0077 nats) while pipeline parallel 2 is identical; remote endpoint
  verification of automatic vs FP8 KV cache across two `vllm serve` processes
  PASSes a KLD policy (0.105 nats). Adds a pinned Qwen2.5-0.5B-Instruct
  descriptor, `pin_hf_model.py`, and GPU qualification scripts. Documents
  `NCCL_P2P_DISABLE=1` for PCIe-only hosts.
- STAGED: `local_vllm_parallelism.v1` compares a single-device vLLM reference
  with a tensor and/or pipeline parallel candidate on the pinned CUDA wheel
  (`prepare-vllm --candidate-tensor-parallel-size N` /
  `--candidate-pipeline-parallel-size N`), requiring engine readback of the
  requested sizes, enough visible CUDA devices, task checks and a policy. The
  vLLM adapter accepts `pipeline_parallel_size`, reads back both parallel
  sizes, and records every visible CUDA device. Natively checked on the CPU
  backend at tensor parallel 1 and 3; a two-GPU run is still pending.
- Add `metria recipe import-traffic`: deterministic, seeded sampling of a
  production request log into a workload JSONL, with built-in redaction of
  credentials and personal data, custom patterns and literal secret files, a
  refusal to write if any rule still matches after redaction, and a provenance
  manifest that records counts and hashes but never original text.
- Task-check pass rates now carry approximate 95% confidence intervals (Wilson
  for each rate, Newcombe for the difference) with policy targets
  `quality.candidate_pass_rate_lower_bound`,
  `quality.pass_rate_delta_lower_bound` and
  `quality.pass_rate_delta_upper_bound`, in every profile with task checks.
- Endpoint verification supports production decoding: seeded sampling
  (`--temperature` with `--seeds`, one row per prompt and seed), `--top-p`,
  `--stop`, and `--chat-template`, which renders the pinned
  `tokenizer_config.json` template locally (sandboxed Jinja) and records it as
  verified identity.
- Endpoint verification can declare a concurrent schedule
  (`prepare-endpoint --concurrency N --concurrency-rounds R`). After the
  sequential trials each run sends every prompt under load and measures batch
  invariance against its sequential output; new policy targets
  `behavior.reference_batch_invariance`, `behavior.candidate_batch_invariance`,
  and client-side `client.requests_per_second_ratio` and
  `client.request_latency_ratio` (network-inclusive).
- Retain native CPU evidence for `remote_endpoint_change.v1` against
  `vllm serve` 0.30.0: identical servers PASS, a declared float32 → bfloat16
  change PASS a policy with results identical to the in-process engine, a
  contradicted declaration fails execution, and an undeclared server difference
  is not comparable. Adds `tools/qualification/staged/qualify_endpoint_cpu.sh`
  and `endpoint_crosscheck.py`.
- STAGED: `remote_endpoint_change.v1` verifies a declared change between two
  running OpenAI-compatible servers. `metria recipe prepare-endpoint` pins the
  tokenizer, names URL/key environment variables, and derives
  `comparison.vary` from `--reference-declared`/`--candidate-declared`; any
  undeclared server difference is `NOT_COMPARABLE`, identity drift or tokenizer
  disagreement is `INSUFFICIENT_EVIDENCE`, and a policy is always required.
  Reports state that server identity was reported, not verified.
- Record endpoint server identity as claimed (`partial`, `server_reported`):
  launch and post-run snapshots of `/v1/models` and vLLM `/version` must match,
  claims contradicting `runtime.declared` fail the run before any prompt, and
  server `/tokenize` must agree with the pinned local tokenizer. Filesystem
  model roots are retained only as hashes.
- Add `EndpointAdapter` (`openai_endpoint`) for already-running
  OpenAI-compatible servers: prompts tokenized locally with a hash-pinned
  tokenizer and sent as token IDs, `token_ids` and staged top-20 logprob
  captures, client-side timing, bounded retries, and URLs and API keys read
  only from named environment variables and never retained. Checked natively
  against `vllm serve` 0.30.0 on CPU.
- STAGED: FP8 KV-cache verification can gate on trajectory KL divergence.
  `metria recipe prepare-vllm --kv-cache-dtype ... --staged-kld` captures raw
  top-20 logprobs alongside the trajectory evidence and declares the
  `metria.trajectory_kld` analysis; policies may bound the new
  `behavior.trajectory_kld_mean` and `behavior.trajectory_kld_max` targets
  (nats). Their report rows are labeled staged. Other vLLM profiles reject the
  option.
- Capture staged raw top-20 logprobs from vLLM (`token_top_logprobs`,
  experimental) so trajectory KL divergence runs on the vLLM adapter. The
  adapter requires `logprobs_mode=raw_logprobs`, keeps exactly ranks 1–20, and
  fails when any generated token lacks a distribution. Native CPU evidence:
  repeat KL 0, float32 → bfloat16 at 0.056 nats.
- Render category, prompt and task-check identifiers in `report.md` with plain
  quotes instead of `&quot;` entities, while still escaping `<`, `>` and `&` so
  hostile identifiers cannot inject HTML. Retained reports are unchanged.
- Add a **Pilot feedback** issue form with a required permission checkbox and
  `tools/maintenance/pilot_notes_from_issue.py`, which converts a submitted form
  into validated `participant_feedback` notes for `metria pilot record` without
  editing the participant's words.
- Retry the published-package smoke test for up to ten minutes while the PyPI
  index propagates, instead of failing release verification immediately.
- Test that FP8 KV-cache policies can gate performance (`performance.latency_ratio`)
  together with quality.

## 0.1.6

- Add the `local_vllm_kv_cache_precision.v1` verify profile: automatic
  reference vs FP8 candidate KV cache on the pinned CUDA wheel, with engine
  cache-dtype readback, and required task checks plus an acceptance policy so a
  completed run always ends PASS or FAIL. `metria recipe prepare-vllm
  --kv-cache-dtype fp8|fp8_e4m3|fp8_e5m2` prepares it. A complete L4 run is
  retained; the staged FP8 template is retired.
- Admit experimental (staged) captures in the study lifecycle only with the new
  `metria.staged_captures` capability override; all other runs stay fail-closed.
- Retain native trajectory-KLD evidence on Qwen2.5-0.5B with a
  `llama-perplexity` corpus-KLD cross-check, and vLLM CPU staged-treatment runs
  including an engine-rejected invalid value.
- Retain native NVIDIA L4 (SM89) evidence with the pinned vLLM `0.30.0+cu129`
  wheel: FP8 KV cache requested, resolved and reported applied by the engine,
  with trajectory agreement 48.4/100 against an `auto` cache on SmolLM2-135M; the
  staged scheduler and cache-layout treatments read back as applied; and the
  standard adapter qualification completed.
- Add `tools/qualification/staged/setup_vllm_cuda.sh` and `observe_vllm_gpu.py`
  to reproduce those GPU observations.

## 0.1.5

- Report recipes, run records, policies and other JSON inputs nested too
  deeply to parse or validate as invalid input (exit `2`) instead of crashing
  with `RecursionError` in `recipe`, `inspect`, `compare`, `verify` and `pilot`.
- Name the invoked command in `metria fidelity` help and hints, so installed
  users are no longer told to run the source-only `kv-fidelity` command or
  install `kv-fidelity[sglang]`.
- Reject integer values too large for a float as invalid instead of raising
  `OverflowError`: vLLM and runtime-upgrade `verification_timeout_s`, staged
  top-k log probabilities, run timing, serving and task-check metrics. An
  oversized recipe timeout now exits as an invalid configuration (`2`).

## 0.1.4

- Stage trajectory KL divergence: an opt-in llama.cpp top-k capture patch,
  a `token_top_logprobs` capture, and `metria.trajectory_kld` scored only over
  shared-context decode steps. Results are labeled staged; no policy target uses them.
- Stage `vllm.scheduler` and `vllm.cache_layout` treatments with engine readback
  that fails on contradiction. Preflight blocks them unless the run overrides
  the `vllm.staged_treatments` capability check.
- Report an isolated vLLM worker that leaves an unreadable or foreign partial run
  record as `EXECUTION_FAILED` with a complete bundle, retaining the untrusted file
  as `*.run.json.invalid`, instead of exiting as an invalid configuration.
- Preserve competing artifact-cache entries during downloads; verify and reuse
  matching content, reject invalid content, and retain links without replacing them.
- Compute top-k KL divergence in log space so extreme finite probabilities remain
  scoreable; limit token chunk allocations to the requested number of chunks.
- Expand conversion receipt home paths consistently and reject dangling receipt
  links before native conversion. Reject invalid or overflowing download and
  conversion deadlines with input errors.
- Reject JSON task outputs whose numeric exponents decode to infinity, including
  nested values, so malformed output cannot pass a strict JSON-object check.

## 0.1.3

- Publish completed evidence without overwriting an existing file, dangling
  symlink, or competing writer's output; retain records on publication failure.
- Reject overflowing metric integers and invalid process deadlines with bounded
  input errors instead of uncaught exceptions.
- Patch filelock and setuptools vulnerabilities; audit both dependency graphs in
  required CI while retaining separately locked Python 3.10 core compatibility.
- Run the complete test suite together and expand supported-version release
  testing, clean installs, coverage, and security checks.
- Add automatic issue/PR type and area labels using trusted workflow code.
- Refresh the README and current installation guides; keep ignored local caches
  out of repository Markdown-link validation.

## 0.1.2

- Added `metria pilot record` to bind workload decisions, setup friction and
  separately identified participant feedback to checked verification evidence.
  Model inventories recognize Hugging Face's exact revision-tree cache receipt
  path while still rejecting unexpected weights/configuration files.

- Added bounded local vLLM serving comparisons with observed streaming timing,
  concurrency, token/request throughput, native CUDA allocator/KV allocation
  evidence, and separate policy targets.

- Added separate-interpreter CPU runtime-upgrade verification with pinned
  environment contents, native worker placement, bounded process cleanup and
  checked run-record bindings through the shared study lifecycle.

- Fail early for the confirmed vLLM 0.30 CUDA FP8-cache incompatibility on
  observed SM75 hardware. Positive FP8 qualification remains pending a suitable GPU.

- Added controlled GGUF Q8_0 preparation and verification with pinned native
  conversion, observed tensor storage, unchanged tokenizer/model controls,
  retained failure evidence, task checks and explicit policy decisions.

- Added installed preparation and strict verification for independently pinned
  llama.cpp CPU builds, preserving model/workload controls, provider capture
  qualification records, task policies and method-aware latency reporting.

- Separate declared task checks, observed reference repeatability and compatible
  latency from token drift in verification impact and policies. Add exact-text,
  nonempty and strict JSON-object checks with redacted summaries; missing quality
  evidence cannot become policy PASS. Preserve existing trajectory target versions.
- Add installed-package recipe preparation and a bounded, explicitly synthetic
  demo for PASS/FAIL/invalid comparisons. Bundle example workload/model pins and
  document the real workflow, privacy boundaries and an external pilot protocol.

- Add qualified local vLLM prefix-cache verification through the shared verifier,
  with pinned model/tokenizer/runtime content, native cache evidence, bounded
  process isolation, retained failures, warmup/repeated trials and loaded-engine
  latency. Retain installed-wheel CPU/CUDA qualification and a preparation guide.

- Unify KV Fidelity's implementation, prompt assets and report tools under
  `metria.fidelity` and `metria fidelity`. Retire separate KV package publication;
  keep source-only compatibility imports and preserved report/method identities.
- Release the unified implementation as 0.1.2, update installation
  and migration guidance, and pin README/release-note links so they work on PyPI
  and GitHub Releases. Retained native evidence states its exact source/wheel
  identity; FP8 hardware qualification and actual participant feedback remain open.

## 0.1.1

Published with verified artifacts and signed provenance on 2026-09-28.

- Replaced unsafe legacy benchmark shell orchestration with thin wrappers around
  reusable qualified verification trials, explicit warmup/isolation, retained
  evidence, and exact baseline identity. Positional model/PDF calls require migration.

- Record inference change verification as the single product direction, connect
  architecture and governance to its evidence requirements, and require proposals
  to identify verification value or a focused research purpose.

- Reworked onboarding and package language around one reference/candidate
  inference change, evidence gates, behavioral/system impact, explicit policy,
  and recurring CI use, with qualified and staged scopes kept visible.

- Extracted canonical reporting, KV result/math contracts, and diagnostic
  policy/parsing/execution behind reusable library APIs with compatibility aliases.
  Added staged size/complexity targets and no-growth ratchets for legacy code.

- Added copyable verification workflows with synthetic PASS/FAIL/invalid-comparison
  fixtures, qualified local configuration instructions, and explicitly staged
  runtime/KV/quantization/build templates with readiness checks.

- Added independent runtime/evaluator/core coverage floors, generated-input
  properties and guard fault tests, required evidence-fixture checks, and CI
  coverage/skip artifacts. Expanded optional KV Fidelity vLLM contract coverage.

- Closed the local verifier's intended-change scope before execution: broad,
  incomplete, or unknown variation paths and comparison waivers are rejected.
  The preparation tool shares the exact qualified thread-change contract.

- Added a pinned real vLLM qualification tool and controlled manual workflow.
  Official backend wheel build labels are retained separately from loaded module
  public versions; contradictory public versions or build labels still fail.

- Hardened KV Fidelity release prerequisites: all tracked blockers and a compatible
  stable public Metria dependency must exist before publishing. Its protected
  environment now prevents administrator bypass.

- Defined TurboQuant Reference as independently versioned source-only research
  software, retaining build/test checks and immutable Git installation while
  retiring its unused package-index publication workflow.

- Added verifier-native cold-process request-latency impact with explicit source,
  workload, warmup/trial and aggregation identity. Deltas require valid comparison
  and compatible methods; unsupported streaming/memory metrics remain unavailable.

- Removed contributor-local home paths from archived logs and paper references,
  retained original/redacted hashes in shared manifests, and added a portable-path
  gate plus an evidence/source mapping without changing historical results.

- Assigned distinct verification exits for policy failure, invalid inputs,
  non-comparable runs, insufficient evidence, and execution/preflight failure.
  Added redacted machine-readable input errors and a GitHub Actions summary and
  artifact example. CI integrations that matched only exit 1 must accept every
  nonzero exit as failure.

- Added versioned serialization for the shared `ArtifactManifest` and enforced
  license-file and provenance checks for explicitly designated headline artifacts.
  Third-party and generated-material rights remain explicit, including unknowns.

- Added canonical `verification.json` output and deterministic Markdown reports
  with separate lifecycle, comparison, and policy states. The original manifest
  filename remains a compatibility alias; incomplete evidence cannot appear as
  a valid comparison in the summary.

- Added versioned trajectory divergence diagnostics with sample counts, category
  rates, first-divergence distributions, deterministic prompt ranking, and length
  mismatches. Policies can bound `behavior.divergence_rate`; missing captures do
  not produce a zero-divergence claim.

- Added optional, versioned verification policies with typed numeric bounds and
  exact boolean/status checks. Policies are included in recipe identity and
  produce PASS/FAIL only after verifier correctness gates succeed. Missing or
  method-incompatible evidence remains insufficient; no default thresholds are
  supplied. Reports retain each criterion, value, identity, and outcome.

- Moved TurboQuant KV support policy into an explicit integration, with generic
  capability-check registration shared by inspection, execution, and verification.
  Built-in preflight protections and experimental override evidence are preserved.

- Added a shared subprocess runner with wall-clock deadlines, process-tree
  cleanup, bounded partial output, and command fingerprints. Hardware diagnostic
  runs now time out even when a child is silent or never emits a newline.

- Added shared, bounded SHA-256 artifact resolution and allowlisted ZIP
  extraction with reusable provenance manifests. KV Fidelity now consumes this
  API for its pinned WikiText-2 cache. The shared artifact API is included in Metria `0.1.1`.

- Runtime identity mapping reads reuse deeply immutable evidence instead of
  rebuilding it for every field lookup, iteration, or length query.

## 0.1.0

First Alpha release, published on 2026-09-10.

### Local llama.cpp verification

- `metria verify` compares two CPU thread counts using the same pinned GGUF,
  qualified llama.cpp binary, greedy completion workload, and batch settings.
- Native readback checks what actually ran before token trajectories are
  compared. Missing or inconsistent evidence cannot produce a verified result.
- Each execution retains a manifest, readable report, and both run records.
  Failures, timeouts, interruption, and partial evidence remain inspectable.
- Source archives include the pinned CPU runtime build helper, capture patch
  and its upstream MIT license, and model/recipe preparation tools.

### Evidence APIs and supporting commands

- Immutable study, run, model, runtime, workload, and hardware identities.
- Failure-aware Python execution APIs with llama.cpp and vLLM adapters.
- Versioned JSON recipes and run records with deterministic SHA-256 digests.
- Recipe validation, normalization and digesting; capability inspection;
  saved-record comparison; and token-trajectory agreement analysis.
- A dependency-free Python wheel and source distribution for Python 3.10–3.14.
  Inference runtimes and models are installed separately.

### Scope and qualification

The end-to-end CLI is qualified on Linux/Ubuntu WSL with local CPU inference.
Core tests also run on Windows and macOS. GPU settings, quantization treatments,
runtime upgrades, chat templates, and repeated-trial policies are outside the
first verifier's supported scope. The vLLM Python adapter is available but is
not an end-to-end release-qualified CLI workflow.

`VERIFIED` means the requested comparison had sufficient evidence and its
analysis completed. It does not mean task quality, speedup, or deployment
acceptance. Process timing includes startup and model loading. The retained
tiny-model example is an integration check, not a performance or quality study.

Prompt and generated text are omitted from summary reports. Run records retain
requested configuration, which can include prompts and local paths; review them
before sharing. Public APIs remain provisional during the 0.1 series.

See the [verification guide](docs/guides/metria-verify.md) for installation,
exit codes, evidence interpretation, and setup requirements.
