# Compare serving benchmarks with a reference repeat

!!! note "Unreleased"
    The `metria benchmark` command is on `main`. It reads saved files and does
    not send requests or set policy thresholds.

Start with three independent runs against staging. Run the reference twice,
then run the candidate under the same conditions. This is a descriptive A/A
check for repeatability alongside the A/B comparison. A single repeat shows
the observed reference range and does not establish a confidence interval.

## Save three reports

Use the JSON output from
[vLLM 0.30.0 `bench serve`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/benchmarks/serve.py).
Use a fixed finite offered request rate, the same request dataset and seed,
and the same concurrency, warmup and cache state. Match the network path,
tokenizer, output settings and hardware. Record those choices in a local
controls file, then use its SHA-256 as `CONTROLS_SHA256`. Use the actual dataset
file's SHA-256 as `WORKLOAD_SHA256`. Use a digest of each deployment's pinned
configuration as `DEPLOYMENT_SHA256` and keep both reference values identical.

Add these flags to each benchmark command, alongside the appropriate server,
model, tokenizer, dataset, seed, request count and offered request rate:

```bash
--percentile-metrics ttft,e2el --metric-percentiles 95 \
--save-result --result-filename reference.json \
--metadata metria_benchmark=vllm.bench.serve/0.30.0 \
  "metria_workload_sha256=$WORKLOAD_SHA256" \
  "metria_controls_sha256=$CONTROLS_SHA256" \
  "metria_deployment_sha256=$DEPLOYMENT_SHA256"
```

Use `reference-repeat.json` and `candidate.json` for the other two filenames.
Choose a new staging run for each file. Avoid `--append-result` and
`--save-detailed`; the former writes multiple reports into one file and the
latter can retain generated text or request-level errors.

## Compare offline

```bash
metria benchmark --reference reference.json \
  --reference-repeat reference-repeat.json --candidate candidate.json \
  --output benchmark-comparison.json
```

The command refuses mismatched benchmark settings, repeated input bytes, a
changed reference deployment, missing metadata, and report counts that do
not account for all scheduled requests. Model and tokenizer labels are used
as comparison controls and omitted from the report. The JSON retains source
hashes, deployment and control digests, counts, an error rate, and throughput
calculated from successful requests and output tokens per measured second.

The output shows whether the candidate is above, below, or within the two
reference results for each measure. P95 timing is available only when all three
runs supplied the metric, each run completed at least 100 requests, and no
requests failed. The 100-request floor excludes small samples and does not
establish statistical significance. A run that fails requests still
contributes its error rate and observed throughput.

Treat workload and control digests as operator declarations. The JSON does
not independently establish what ran on either server or what the original
workload contained. Keep the original reports and your controls file in a
trusted store for review. Use the [verification gate](verification-ci.md) for
explicit policy decisions and keep this descriptive benchmark comparison
alongside the gate evidence.
