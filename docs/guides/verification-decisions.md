# Separate drift, task checks and systems impact

Token disagreement detects a behavioral change. It does not establish that an
answer became worse. The Metria 0.1.2 vLLM workload can retain deterministic task checks,
reference-repeatability evidence and compatible latency alongside trajectories.
`metria.verification_impact` version `1` keeps these results separate.

## Declare checks in the workload

Each JSONL prompt can include a `checks` array:

```json
{"id":"shelves","prompt":"The archive has twelve shelves. Reply with the number of shelves only.","checks":[{"id":"correct-count","kind":"exact_text","expected":"12","normalization":"strip"}]}
```

| Check | Meaning |
|---|---|
| `exact_text` | Equality with declared expected text; normalization is `strip` (default) or `none`. |
| `nonempty` | The output contains a non-whitespace character. This is a basic response check, not a semantic-quality assessment. |
| `json_object` | The output is a JSON object containing every declared `required_keys` entry. Duplicate keys and nonfinite constants fail. |
| `normalized_text` | Equality with `expected` after `normalization`: `casefold_whitespace` (default: trim, collapse whitespace, case-fold) or `strip`. |
| `one_of` | The normalized output equals one of 1–100 `allowed` strings, for classification labels. |
| `numeric` | The whole output (or the JSON value at `path`) is a finite number within `abs_tol`, or within `rel_tol` times the size of `expected`. Boundaries are inclusive. |
| `json_field` | The JSON value at `path` (an RFC 6901 pointer such as `/answer/0/name`) `equals` a JSON value, or has a JSON `type`. `1` equals `1.0`, but `true` never equals `1`. |
| `json_schema` | The JSON output satisfies a bounded `schema` (see below). |

JSON outputs are parsed strictly. Duplicate keys, `NaN` or `Infinity`, output
over 1,000,000 characters or nesting that is too deep fail the check instead of
raising an error. Each output is parsed at most once, however many checks read
it.

For the newer check kinds, a failed check records a short reason that names the
rule, such as `field is missing` or `/items/0/qty: minimum violated`. The reason
never includes output values. The report shows it next to the failed check.

`json_schema` supports these keywords:

- `type`
- `properties`
- `required`
- `additionalProperties` (boolean)
- `items`
- `enum`
- `const`
- `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`
- `minLength`, `maxLength`, `minItems`, `maxItems`
- `title` and `description` (annotations only)

Other keywords are rejected when the recipe is validated, not ignored. That
includes `$ref` (which could fetch remote schemas) and `pattern` (which risks
regular-expression blowups). Schemas can nest at most 16 levels and serialize to
at most 64 KiB.

```json
{"id":"order-7","category":"extraction","prompt":"Extract the order as JSON.","checks":[
  {"id":"shape","kind":"json_schema","schema":{"type":"object","required":["id","total"],"properties":{"id":{"type":"string"},"total":{"type":"number","minimum":0}}}},
  {"id":"total","kind":"numeric","path":"/total","expected":19.5,"abs_tol":0.01},
  {"id":"currency","kind":"json_field","path":"/currency","equals":"EUR"}
]}
```

Checks are deterministic and never execute code or call tools. Checking tool
calls needs structured call capture, which no runtime provides yet. Existing
`exact_text`, `nonempty` and `json_object` definitions, digests and evidence are
unchanged.

Checks run after each measured inference call, outside the latency clock. Warmup
results do not count. A pass rate describes only the checks and prompts that the
user declared; the report shows the checked fraction of the workload. No checks
means unavailable quality evidence, not a zero score or an automatic pass.

The recipe contains expected answers and should be treated as sensitive input.
Summary evidence retains check definitions and output identities by digest, plus
IDs, kinds and outcomes. It does not add raw answers to summaries. Run records
still contain token IDs and requested configuration; those can reveal response
content when decoded and must be reviewed before sharing.

### Trusted external evaluator scores

Some judgements, such as a human review or a separately qualified domain
grader, are not deterministic checks. Metria never runs those evaluators.
You run yours yourself, then hand Metria its precomputed results:

```bash
metria external-scores metria-verification --scores scores.json   --trusted trusted-evaluators.json --min-candidate-pass-rate 0.95 --max-regressions 0
```

`scores.json` (`metria.external_scores.v1`) names the evaluator, its version
and its provenance. Each score is bound to one output by `role`, `prompt_id`
and the `output_sha256` that Metria retained in the bundle's task-check
evidence.

The result is **invalid** (exit 3) in any of these cases:

- the evaluator is missing from `trusted-evaluators.json`
  (`metria.trusted_evaluators.v1`), an allowlist that the release owner
  supplies and the candidate never does;
- a score refers to a different or edited output;
- an output is unscored, scored twice, or unknown;
- the bundle fails validation.

A valid result reports reference and candidate pass rates and paired
regressions per prompt. Thresholds you set return exit 1 when they are
missed. Nothing in a scores file is executed. The result is only as
trustworthy as the allowlisted evaluator, and it is not a universal quality
score.

## Choose an explicit policy

Recipes prepared by the current vLLM preparation API request both trajectory and
verification-impact analyses. A policy may combine their independently versioned
targets:

```json
{
  "schema": "metria.verification_policy.v1",
  "criteria": [
    {"target":"quality.candidate_pass_rate","version":"1","min":1.0},
    {"target":"quality.pass_rate_delta","version":"1","min":0.0},
    {"target":"performance.latency_ratio","version":"1","max":1.1},
    {"target":"behavior.reference_repeatability","version":"1","min":1.0}
  ]
}
```

These are illustrative user choices, not shipped acceptance defaults. A latency
ratio of 1.1 allows a candidate mean up to 10% above the reference under the same
complete measurement methodology. Zero or near-resolution baselines cannot yield
a ratio and remain unavailable.

| Impact target, version `1` | Unit/domain |
|---|---|
| `quality.candidate_pass_rate`, `quality.reference_pass_rate` | Fraction, 0–1 |
| `quality.pass_rate_delta` | Candidate minus reference fraction, −1–1 |
| `behavior.reference_repeatability` | Fraction of equal token sequences across observed reference repeat pairs, 0–1 |
| `performance.candidate_latency_seconds` | Nonnegative seconds |
| `performance.latency_ratio` | Nonnegative candidate/reference ratio |

Existing trajectory targets retain their `0.3.4` versions and meanings. Declared
policy targets require their matching analysis; missing/incompatible metrics or
incomplete coverage produce `INSUFFICIENT_EVIDENCE`, even for a permissive threshold.
Execution, evidence and comparison failures prevent policy evaluation entirely.

## Interpret repeated evidence

Reference repeatability compares complete repeated token sequences for each prompt.
The report states how many observed repeat pairs differed and how many prompts and
trials were available. One trial cannot establish repeatability. This sample result
is not a confidence interval, a guarantee of determinism or a quality score.

The report places task-check counts, failed check IDs, reference variation and
latency limitations beside behavioral divergence. `PASS` means the specified policy
was met on this workload and evidence. It is not a universal deployment judgment.
Legacy expert composite bands remain diagnostic conventions and do not replace
these explicit acceptance criteria.
