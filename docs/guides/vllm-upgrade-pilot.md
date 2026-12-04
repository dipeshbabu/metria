# Check a vLLM upgrade before promotion

Run one engine upgrade on two staging endpoints you operate. Start with an
advisory report that lets a reviewer distinguish an output regression, a
pre-existing task failure, and a comparison with missing evidence.

!!! note "Release status"
    The endpoint verifier is staged in 0.1.7. Host collectors, the release
    gate, and the benchmark comparison below are on `main`. Use a build or
    release from the same revision as these instructions for those commands.

## Prepare one workload and one change

Provision two direct vLLM staging endpoints with the same served model name,
model and tokenizer files, device class, model flags, and decode settings. Use
the versions you need to compare, within the [support boundaries](../reference/support-matrix.md).
Keep a prior copy of the working recipe and choose a fresh output directory for
each run. Do not send production traffic to the staging endpoints for this check.

Make a small JSONL file from public or approved task examples. Pick cases whose
failure would change your release decision, including structured or exact output
contracts that actually matter to your application. Start from the
[representative tasks](../../examples/pilot/representative-tasks.jsonl) and
[policy](../../examples/pilot/policy.json) if useful. Verify your expectations
against the reference and write down acceptance criteria before running the
candidate. The examples are templates, not thresholds for other workloads.

Set `METRIA_REFERENCE_URL` and `METRIA_CANDIDATE_URL` in your environment or
CI staging secrets. Set `TOKENIZER_DIR` to the local tokenizer directory and
`REFERENCE_VERSION` and `CANDIDATE_VERSION` to the exact engine versions that
the servers report. Use the exact model ID in `SERVED_MODEL`. Install the
tokenizer dependencies in the verifier's environment as described by the
[endpoint guide](endpoint-verification.md#requirements).

```bash
metria recipe prepare-endpoint \
  --model-id "$SERVED_MODEL" --tokenizer "$TOKENIZER_DIR" \
  --workload tasks.jsonl --policy policy.json \
  --reference-url-env METRIA_REFERENCE_URL \
  --candidate-url-env METRIA_CANDIDATE_URL \
  --reference-declared "engine_version=$REFERENCE_VERSION" \
  --candidate-declared "engine_version=$CANDIDATE_VERSION" \
  --output upgrade-study.json
metria recipe validate upgrade-study.json
metria verify upgrade-study.json --output upgrade-result --json
```

For the reference-versus-reference run, use both slots for the reference
version with a separate recipe and output. Keep the same workload and settings.
Reuse the same staging preparation, warmup, and cache conditions. Use the
result to identify pre-existing task failures and measure observed variation
before interpreting the upgrade as a regression. A comparison on one workload
can establish only the criteria you checked on that workload.

## Require selected host facts before enabling promotion

Configure a [host collector](endpoint-collector.md) for each direct replica.
Add the two collector URL variables, the key ring variable, and the deployment
names when preparing the recipe. Use `--required-fact model.files` at
preparation when both collectors can inventory the model. The endpoint's
reported engine version and the collector's host facts have separate sources.
Use the deployment system to pin the image to the reviewed digest.

Run the gate from the verifier's trusted job on the new bundle:

```bash
metria gate upgrade-result --mode promotion --require-collector \
  --require-fact model.files --decision-output upgrade-decision.json
```

With this policy, `PASS` with only server claims cannot authorize promotion.
The decision explains if a required collector or fact was missing. Keep the
summary and decision. Review raw bundles for private request content before
sharing them. Once the workflow is reliable for your staging deployments,
configure the [reusable CI gate](verification-ci.md#reusable-release-gate)
and apply the same collector requirements to a separate promotion step.

## Compare timing separately

Use fresh benchmark runs with matched load, model, hardware, warmup, and
cache state. The [benchmark comparison guide](benchmark-comparison.md)
explains how to compare the reference twice and the candidate once. A single
reference repeat describes measured variation. It cannot establish uncertainty
for a production latency objective.

## Record whether the result helped

Ask the reviewer to record setup time, the first blocker, the decision they
made, and whether they use the workflow on the next eligible change. Share
feedback with consent using the [pilot protocol](verifier-pilot.md). A report
from the same team on a second real upgrade is stronger adoption evidence than
a download or a synthetic demo.
