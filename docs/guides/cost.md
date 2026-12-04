# Estimate cost from a verification

!!! note "Unreleased"
    `metria cost` is on `main` and ships in the next release after 0.1.7.

`metria cost` turns a saved verification into a cost comparison using prices
you state explicitly. Metria never looks prices up or guesses them.

```bash
metria cost verification --pricing pricing.json            # Markdown
metria cost verification --pricing pricing.json --json     # metria.cost.v1
metria cost verification --pricing pricing.json --max-ratio 1.10   # gate
```

## Pricing file

```json
{
  "schema": "metria.pricing.v1",
  "currency": "USD",
  "source": "on-demand list price, region X",
  "as_of": "2026-12-01",
  "kind": "estimate",
  "reference": {"unit": "gpu_hour", "price": 0.80, "gpus": 1},
  "candidate": {"unit": "gpu_hour", "price": 0.80, "gpus": 1}
}
```

The file applies one currency (an ISO 4217 code) to both roles. `kind` is
`estimate` or `observed_bill`. Each role is priced in one of two units:

| Unit | Cost of the measured requests |
|---|---|
| `gpu_hour` (`price`, `gpus`) | `price x gpus x request seconds / 3600` |
| `per_million_tokens` (`input`, `output`) | `(prompt tokens x input + output tokens x output) / 1,000,000` |

Unknown fields, negative or non-finite prices, and unsupported units are
rejected.

## What is computed

Costs use only the measured requests, never warmups, with the bundle's own
timing and native token counts. For each role the report shows:

- the total cost;
- cost per million output tokens;
- cost per passed task check.

A zero denominator, or a missing token count that the price needs, makes the
figure unavailable rather than estimated.

- **GPU-hour costs are a single-stream upper bound.** Verification sends one
  request at a time, so a batching server spreads the same GPU time over more
  tokens.
- **Cold starts are separated.** Without warmup trials the first request
  includes model and cache warm-up. Totals keep it, but the comparison uses
  steady-state cost (the first request excluded), so identical deployments
  compare as identical.
- **Bases must match.** If one role is priced per GPU-hour and the other per
  token, there is no ratio.

`--max-ratio R` exits 1 unless the candidate's cost per million output tokens is
at most `R` times the reference's. It fails closed: if the ratio is unavailable,
the check fails. The bundle is re-validated first, so an edited bundle is an
error.
