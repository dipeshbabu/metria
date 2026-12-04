# Gate inference changes in CI

Run the verifier directly and preserve its exit status:

```bash
metria verify .metria/change.json --output metria-verification --json
```

Prepare the pinned model, qualified runtime and recipe before this step. Use a
controlled runner for real engine evidence. The current CLI supports the local
llama.cpp CPU thread workflow described in [the verification guide](metria-verify.md).

## Stable exit codes

Metria distinguishes these outcomes:

| Exit | Outcome |
|---|---|
| 0 | `VERIFIED`, or explicit user policy `PASS` |
| 1 | User policy `FAIL` |
| 2 | Invalid recipe/configuration, including an unreadable recipe |
| 3 | `NOT_COMPARABLE` |
| 4 | `INSUFFICIENT_EVIDENCE` |
| 5 | `EXECUTION_FAILED`, including preflight or output persistence failure |
| 130 | Interrupted verification |

These replace the development command's previous catch-all unsuccessful exit 1.
Shell gates that treat every nonzero code as failure continue to work. Integrations
that matched only exit 1 must handle all nonzero codes. Published 0.1.0 retains
its original exits and does not contain the newer CI/reporting features.

Completed bundles expose `verdict`, `exit_code`, `lifecycle`, `comparison_status`,
and `policy_status` in `verification.json`. Invalid inputs or persistence failures
emit `metria.verification_error.v1` on JSON stdout with an error type and message
hash, without copying exception values or secrets. A missing canonical file means
there is no complete bundle; inspect retained records and the command status.

## GitHub Actions

[Copyable workflow](../../examples/verification/github-actions.yml) installs the
checked-out Metria revision, runs verification, appends a report to the job summary,
and uploads the evidence directory even when the verifier fails. It intentionally
uses neither `continue-on-error` nor shell constructs that replace a failed exit
status. Add your controlled runtime/model provisioning before verification and
enable a pull-request trigger only for an appropriate runner and workload.

For an external repository, pin `metria==0.1.7` or an immutable Metria source
revision and copy the small summary adapter with the workflow. Use the matching
recipe profile and explicit runtime/model pins on the controlled runner.

`tools/ci/write_verification_summary.py` is a thin provider adapter around canonical
JSON. Core verification does not inspect GitHub environment variables. Other CI
providers can retain the same result and Markdown files and use the same exits.
Reports omit prompts and generated text; inspect raw run-record configuration
before uploading it. Use non-sensitive prompt identifiers and category names.

The required core test matrix exercises the full command with a deterministic
fake llama.cpp subprocess, including PASS, policy failure, invalid comparison,
insufficient capture, runtime failure, and interruption. Summary integration tests
use that same fixture and require no model download or accelerator.

## Reusable release gate

!!! note "Unreleased"
    `metria gate`, `metria report` and the reusable action are on `main` and ship
    in the next release after 0.1.7. Pin that release once it is published.

```mermaid
flowchart TD
    PR[Inference change] --> ST[Candidate deployed to staging]
    ST --> PRE[Install pinned Metria, validate recipe]
    PRE --> RUN[metria verify]
    RUN --> G{metria gate: validated bundle, explicit policy PASS?}
    G -->|ELIGIBLE| OK[Check passes: eligible for a separate promotion step]
    G -->|BLOCKED| NO[Check fails with reasons]
    OK --> SUM[Job summary and summary artifact]
    NO --> SUM
```

### Gate a bundle anywhere

```bash
metria verify study.json --output verification --json; status=$?
metria gate verification --mode promotion --expect-exit "$status" --summary summary.md
```

`metria gate` re-validates the bundle from its files: the record digests, the run
records and the exact report rendering. It exits 0 only when the bundle is
eligible, and 1 otherwise:

| Mode | Eligible | Blocked |
|---|---|---|
| `promotion` (default) | Explicit policy `PASS` with the policy evaluated | `VERIFIED` without a policy, `FAIL`, `NOT_COMPARABLE`, `INSUFFICIENT_EVIDENCE`, `EXECUTION_FAILED`, interrupted runs |
| `verification` | `PASS` or `VERIFIED` | Everything else |

In both modes, a gate also blocks when:

- the bundle is missing, partial or forged;
- it is synthetic demo evidence;
- `--expect-exit` differs from the bundle's recorded exit code;
- any policy target did not pass.

`VERIFIED` without a policy means the comparison was valid, not that the change
is acceptable, so it never approves promotion. A summary file cannot bypass the
gate, because the decision is always recomputed from the validated bundle.

`metria report verification` renders the same concise Markdown offline (or
`--format json` for the decision). The summary shows the verdict, the change,
identity authority, controls, policy targets with thresholds, observed values
and coverage, analysis metrics, evidence gaps and any reused baseline. It never
includes prompts, generated text or configuration values.

### GitHub Actions

The repository root is a composite action. It installs an exact Metria release
from PyPI, validates your recipe, runs `metria verify` with a SIGINT time limit
(so a timeout is retained as an interrupted run), then runs `metria gate`. It
appends the summary to the job summary and uploads `summary.md` and
`decision.json`. The gate step always runs and fails the job when the bundle is
not eligible. The action reports `decision`, `verdict` and `exit-code` as
outputs.

[Copyable workflow](../../examples/verification/release-gate.yml):

```yaml
- uses: dipeshbabu/metria@<metria-commit-sha> # metria-v<version>
  env:
    METRIA_REFERENCE_URL: ${{ secrets.METRIA_REFERENCE_URL }}
    METRIA_CANDIDATE_URL: ${{ secrets.METRIA_CANDIDATE_URL }}
  with:
    metria-version: <version>
    recipe: .metria/endpoint-change.json
```

| Input | Default | Meaning |
|---|---|---|
| `recipe` | required | Existing `metria.study_recipe.v1` file |
| `metria-version` | required | Exact release, such as `0.1.8` |
| `mode` | `promotion` | Gate mode |
| `output` | `metria-verification` | New bundle directory |
| `baseline` | empty | Stored baseline to reuse when eligible ([baselines](baselines.md)) |
| `timeout-seconds` | `3600` | Verification time limit |
| `install` | `true` | Set `false` when the runner already provides a pinned runtime |
| `upload-evidence` | `false` | Also upload the raw bundle from this attempt |
| `require-collector` | `false` | Require verified and stable host collector evidence for both endpoints |
| `required-collector-facts` | empty | Newline-separated collector facts required on both endpoints |

Raw bundles stay on the runner unless you set `upload-evidence: "true"`. Run
records contain configuration and prompt identifiers, so review them first.

Set `require-collector: "true"` when endpoint promotion depends on evidence from
the serving hosts. `metria gate` and `metria report` also accept
`--require-collector` and repeatable `--require-fact` flags. A required fact
implies the collector requirement for both roles. The decision JSON records the
requirements, each endpoint's authority, and missing required fact names.
Fact values stay in the evidence bundle. The gate uses the validated run
records to make this decision and relies on the collector verification performed
when Metria ran. Keep the verifier, gate, and bundle in the same trusted job.
An existing output directory or a skipped verification attempt blocks the job.

For an example that starts with a reference compared against itself, follow
the [vLLM upgrade walkthrough](vllm-upgrade-pilot.md).

Security practices:

- Pin the action by full commit SHA.
- Give the job `contents: read` only.
- Keep endpoint URLs and keys in environment secrets and pass them through
  `env`, which the recipe names.
- Never run this job with `pull_request_target`, or otherwise give untrusted
  fork code deployment secrets.

The action never deploys or promotes.

### Branch protection and promotion

Make the gate job a required status check on the branch that triggers
deployment. Promote from a separate, protected job or environment that runs only
after the check passes, for example with a required reviewer on the production
environment. Read the gate's `decision` output there instead of re-deciding.

### Other CI systems

The gate is provider-independent: run the two commands above. `metria verify`
exits with the [stable codes](#stable-exit-codes), and `metria gate` exits 0 for
eligible and 1 for blocked. Keep `summary.md`, and `decision.json` from
`--decision-output`, as job artifacts.

## Formal requirements in CI (staged)

Formal checks join the same release gate. They are not a second promotion
path. The reusable action takes three optional inputs:

| Input | Meaning |
|---|---|
| `formal-policy` | A trusted `metria.formal_policy.v1` file. The action **refuses** a policy inside the candidate checkout; fetch it from the base branch into `RUNNER_TEMP`. |
| `formal-evidence` | A directory of formal results and receipts. |
| `require-formal-policy` | Block when no formal policy is supplied. The default is `false`, so existing empirical-only workflows keep working. |

```yaml
      - name: Fetch the trusted formal policy
        env:
          BASE: ${{ github.base_ref }}
        run: git show "origin/${BASE}:.metria/formal-policy.json" > "$RUNNER_TEMP/formal-policy.json"
      - uses: dipeshbabu/metria@<metria-commit-sha>
        with:
          metria-version: <version>
          recipe: .metria/change.json
          formal-policy: ${{ runner.temp }}/formal-policy.json
          formal-evidence: formal-evidence
          require-formal-policy: "true"
```

The gate blocks every mandatory obligation whose result is any of these:

- missing, duplicated or invalid;
- a counterexample;
- unknown, which includes timeouts and incomplete exploration;
- unsupported;
- too weak, or in the wrong scope;
- backed by a missing or invalid receipt.

A skipped check produces no result, so it can never release. Verification
mode cannot bypass formal requirements, and the exit status must agree with
the canonical decision.

[A copyable CPU workflow](../../examples/formal/github-actions-formal.yml)
demonstrates four outcomes with `metria formal requirements`:

- an eligible candidate;
- a candidate blocked by a counterexample;
- an unsupported backend;
- missing evidence.

That command checks formal evidence against the trusted policy only, and
never authorizes promotion by itself. Evidence is uploaded even on failure,
and the job summary carries only obligation IDs, outcomes and reasons, with
no prompts or configuration.
