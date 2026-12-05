# Import production traffic as a workload

A policy is most meaningful on the prompts a deployment actually serves.
`metria recipe import-traffic` turns a production request log into a workload
JSONL for [endpoint verification](endpoint-verification.md) or any other
profile. It samples prompts deterministically and redacts secrets and personal
data before anything is written.

```bash
metria recipe import-traffic \
  --source requests.jsonl \
  --sample 200 --seed 17 \
  --secret-file internal-terms.txt \
  --redact-pattern customer_id='CUST-[0-9]{6}' \
  --nonempty-check \
  --output traffic-workload.jsonl \
  --manifest traffic-manifest.json
```

Review first with `--dry-run`, which prints the manifest (counts, strata,
quotas, redaction counts, no prompt text) and writes nothing.

## Input

One JSON object per line. Each row's prompt is taken from `--field` (a dotted
path such as `request.body.prompt`) or, by default, from `prompt`, `input`, or
the last `user` message in `messages`.

The log is streamed with bounded memory, so its size is not limited. Skipped
rows are counted by reason, and errors never quote source content:

- a record larger than 1 MiB is drained without buffering (`too_large`);
- invalid UTF-8 (`invalid_utf8`);
- not valid JSON, including pathologically deep nesting (`invalid_json`);
- no prompt (`no_prompt`);
- a prompt over 32,768 characters (`too_long`).

The source is read twice, once to count and once to sample. If its bytes change
between the passes, the import stops and writes nothing.

## Stratified sampling

Uniform sampling can miss rare but important traffic. Group rows into strata
with:

- `--category-field` (a dotted path to a label, such as `meta.route`);
- and/or `--length-buckets` (prompt-length edges in characters, such as
  `256,1024,4096`).

Rows without a string label are `uncategorized`.

| `--allocation` | Use | Quotas |
|---|---|---|
| `proportional` (default) | Representative estimates | At least one row per stratum when the sample allows, the rest in proportion to population (largest remainder) |
| `equal` | Stress tests of every stratum | As even as each stratum's population allows; not representative |

Each stratum is sampled with a seeded reservoir, so the same source, options and
seed always give the same workload. The manifest records each stratum's
population, quota and weight (population ÷ selected), and the `purpose`:
`representative_estimate` or `stress_test_subset`.

```bash
metria recipe import-traffic --source requests.jsonl --sample 200 --seed 17 \
  --category-field meta.route --category-allow chat,billing,search \
  --length-buckets 512,4096 --dry-run
```

Category labels are written to the workload, so only safe labels are kept.
Labels must be short identifiers (letters, digits, `_`, `.`, `-`, at most 64
characters) that match no redaction rule. Otherwise they become `other`, and the
manifest counts how many. With `--category-allow`, only the listed labels are
kept. At most 64 strata are tracked; later new strata are merged into `other`.

## What is written

- **Workload** (`--output`): `{"id": "traffic-00001", "category": "<label or
  traffic>", "prompt": "<redacted text>"}` per sampled row, grouped by stratum in
  source order.
  `--nonempty-check` attaches a `nonempty` task check so the workload can be
  verified directly; add real checks for meaningful pass rates.
- **Manifest** (`--manifest`): `metria.traffic_import.v2`. It records:
  - the source file's SHA-256 and byte count;
  - row counts and skip reasons;
  - the seed and sampling method;
  - the stratification and per-stratum coverage;
  - the rules applied and how many replacements each rule made;
  - the SHA-256 of every redacted prompt and of the workload file.

Both files are published together or not at all, and neither ever replaces an
existing file, even one created concurrently.

Original prompt text is never written, and the manifest never records what was
replaced. The hash in the manifest is of the redacted prompt, so it cannot be
used to confirm a guess about an original prompt.

## Redaction

Built-in rules replace matches with `[REDACTED:<RULE>]`:

| Rule | Matches |
| --- | --- |
| `private_key`, `jwt`, `bearer_token` | PEM private keys, JSON Web Tokens, bearer credentials |
| `anthropic_key`, `openai_key`, `aws_access_key`, `github_token`, `slack_token` | Common provider credential formats |
| `url_credentials` | URLs with a username and password |
| `email`, `phone`, `ipv4` | Contact details and addresses |
| `card_number` | 13–19 digit numbers that pass the Luhn check |
| `long_secret` | 40+ character mixed letter-and-digit tokens |

Add your own rules with `--redact-pattern NAME=REGEX` (repeatable) and literal
terms (customer names, project code names) with `--secret-file`, one per line.
Custom regexes are limited to 512 characters. Nested quantifiers such as
`(a+)+`, which can backtrack catastrophically, are rejected.

Structured fields need a different kind of rule: the sensitive part is a
**value** next to a known key. Use `--redact-key NAME` (repeatable), for
example `--redact-key password --redact-key api_key`.

It replaces the value of that key wherever it appears in the prompt, and
keeps the key so the structure stays readable:

- as a JSON member (`"password": "..."`, numbers, `true`, `false`, `null`);
- as `key=value` or `key: value` text.

Keys match case-insensitively, as whole names only, so `password` does not
match `mypassword`. Values are redacted at any length. The manifest lists the
keys in `redacted_keys` and counts replacements as `key_<name>`.

After redacting each prompt, the import runs every rule, key and literal
again. If anything still matches, it stops and **writes nothing**.

## Your responsibilities

- Redaction is pattern-based and **best effort**. Names, addresses, free-text
  identifiers and secrets in unusual formats are not detected unless you add
  rules or literals for them. Review the workload before sharing it or
  committing it.
- Only import logs you are permitted to use for evaluation, and keep the
  workload under the same access controls as other test data derived from
  production.
- Verification bundles retain prompts and outputs, so they inherit the
  workload's sensitivity.

## Migrating from `metria.traffic_import.v1`

The command and its existing options are unchanged.

- **Different rows for the same seed:** sampling now uses a streaming per-stratum
  reservoir instead of buffering the whole file, so the same seed selects
  different rows than before. Re-import if you need a v2 manifest.
- **New skip reasons:** `skipped` gains `invalid_utf8` and `too_large`.
- **No size limit:** the 512 MiB source limit is gone.
- **New manifest fields:** `source_bytes`, `sampling`, `stratification` and
  `workload_sha256`.

Existing v1 workloads remain valid workloads.

Strata weights describe one sample of one period of traffic. Production traffic
shifts over time, so re-import when the distribution changes, and do not treat
a stress-test subset as representative.
