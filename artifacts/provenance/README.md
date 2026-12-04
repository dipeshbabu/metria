# Retained evidence and source mapping

Current support claims use the [headline manifest index](../headline-manifests.json)
and the shared `metria.artifact_manifest.v1` representation. Historical records
with missing source/input evidence remain archival and are not promoted into that
index. The same representation records their known identity and explicit gaps.

| Retained result family | Best available source/input/environment evidence | Reproducibility limits |
|---|---|---|
| Local llama.cpp CPU thread qualification | [Shared manifest](../qualification/llamacpp-cpu-threads/headline-manifest.json), [pinned capture patch](../../tools/qualification/llamacpp-capture.patch), model hash, recipe, run records, hardware/software and binary hashes | Tiny-model CPU integration only; original report retains its scope and date. |
| Bundled KV Fidelity report examples | [Examples](../../src/metria/fidelity/examples/README.md), per-file shared manifests in `kv-fidelity-examples/` | Illustrations of report interpretation; incomplete historical model/runtime identity does not establish current qualified support. |

The llama.cpp capture patch retains its upstream MIT license; other immutable
public references are linked without copying code whose redistribution was not
reviewed.

## Path-only redaction

Four bundled KV Fidelity JSON examples and their HTML renderings previously
contained a contributor's home-directory prefix; their current copies use a
portable placeholder, with separate original/redacted manifests. Corpus content
hashes and measured values are unchanged. New tracked documents and evidence are
checked for common macOS/Linux/Windows home paths.

Pre-Metria TurboQuant research records (legacy benchmark logs, ablations, NIAH
and MLX reports, and papers) were removed from the working tree; Git history
retains them.
