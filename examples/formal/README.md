# Formal contract example (illustrative)

These files show the shape of Metria's formal documents. **No backend produced
`result.json`**: its backend is named `illustrative-placeholder`, and its
evidence digest hashes a placeholder string. It demonstrates validation and
requirement checking only. It is not a proof of anything.

```bash
metria formal validate examples/formal/obligation.json
metria formal check --requirement examples/formal/requirement.json \
  --obligation examples/formal/obligation.json --result examples/formal/result.json
```

`prefix-isolation.spec.md` is the specification whose SHA-256 the obligation
pins. Edit any byte of the obligation and the result no longer binds to it.
