# Retained evidence

See the [third-party material and provenance policy](../docs/maintainers/third-party-material.md)
for generated-material rights, shared manifests, and headline validation.

This directory contains the native evidence behind Metria's support claims.

## Layout

- `qualification/` — native qualification runs for each verification profile:
  recipes, run records, verification bundles and reports, each with a README
  stating its scope, hardware and date.
- `headline-manifests.json` — the qualification results that back current
  support claims, validated in CI.
- `provenance/` — shared manifests for bundled report examples.

Artifacts are evidence, not recommendations. See the
[support matrix](../docs/reference/support-matrix.md) for what each profile is
qualified for, and [`docs/`](../docs/index.md) for maintained guidance.

New artifacts should identify the model, engine version, configuration,
hardware, command and date. Do not commit downloaded models, corpora, caches or
temporary build output.
