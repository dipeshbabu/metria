# Kernel equivalence evidence and qualification (#286)

Metria does not verify GPU kernels itself. It consumes **narrowly scoped**
proofs from backends, and it checks exactly how far each proof reaches.

## The contract (`metria.kernel_contract.v1`)

| Part | What it fixes |
|---|---|
| Claim | Exactly one of `exact_equivalence`, `refinement`, `bounded_numerical`, `memory_safety` or `synchronization`. These are distinct claims, and one never implies another. |
| Level | What the proof is about, lowest first: `model`, `source`, `llvm_ir`, `ptx`, `sass`, `binary`. |
| Domain | Shape range `n`, dtypes, strides, alignment and masks. |
| Semantics and device | Rounding, memory effects, concurrency, and the target ISA. |
| Artifacts | Digests of the reference and candidate, the compiler (name, version and flags digest), and the binary. |
| Checker | The checker's name and version. |

`qualify(contract, status, requirement)` decides whether a proof covers a
deployment. It rejects:

- a non-PROVED status;
- a different kernel or claim;
- a lower level than the deployment needs;
- shapes outside the proved range;
- other dtypes;
- another ISA;
- a different compiler, candidate or binary.

**A model- or IR-level proof never qualifies hardware execution.**

## Built-in backend: tiled integer dot product (`example.json`)

The reference accumulates `sum(a_i * b_i)` sequentially in int32. The
candidate sums tiles in narrower partial accumulators, then adds the tiles in
int32.

The check is **sound and complete**. Every product can reach its extremes at
once, so the reachable tile sums are exactly `[k·min_product, k·max_product]`.
The kernels are equivalent iff every tile sum fits its partial accumulator.
Every counterexample is concrete and is executed under both semantics.

**Controls** (domain `n` in 1–4096, contiguous and unmasked):

| Case | Result |
|---|---|
| int8 × int4, tile 16, int16 partial sums | **PROVED**: tile sums lie in [−16256, 16384] |
| int8 × int4, tile 32, int16, wrapping | COUNTEREXAMPLE: the reference gives 32768, the candidate −32768 (off by one bit) |
| same, saturating | COUNTEREXAMPLE: the reference gives 32768, the candidate 32767 |
| int8 × int8, tile 16, int16 | COUNTEREXAMPLE: the reference gives 262144, the candidate 0 |

**Qualification of the positive proof:**

| Requirement | Verdict |
|---|---|
| Model-level use with n in 128–4096 | qualified |
| Hardware execution (`binary` level) | rejected: a model-level proof cannot qualify binary execution |
| n up to 8192 | rejected |
| int8 weights | rejected |
| A different compiled binary | rejected |
| A different compiler | rejected |

Reproduce with:

```bash
metria formal kernel-example --output <dir>
metria formal check-kernel --contract c.json --backend metria-reduction --spec s.json
```

The checker runs in milliseconds.

## External backend: Alive2 (`alive2/`)

```bash
metria formal check-kernel --contract c.json --backend alive2 \
  --source alive2/positive-src.ll --target alive2/positive-tgt.ll [--alive-tv PATH]
```

The adapter runs `alive-tv` through Metria's bounded process runner, and
records the input and output digests and the output tail. It parses
conservatively:

| Output | Status |
|---|---|
| Correct | PROVED |
| Doesn't verify | COUNTEREXAMPLE |
| Timeout, or an incomplete proof | UNKNOWN |
| Unsupported construct, or `alive-tv` not found | UNSUPPORTED |
| Mixed or unrecognized output | ERROR |

The IR fixtures are a positive control (`x * 2.0` versus `x + x`, exact in
IEEE arithmetic) and a negative control (float addition reassociated, which
is not equivalent).

**Qualification status: not run.** `alive-tv` is not available on the
qualification host, so these fixtures have no retained solver output, and
the adapter reports UNSUPPORTED (backend missing). The adapter's parsing and
failure handling are tested against a fake executable.

Alive2 checks LLVM IR **refinement**. That says nothing about PTX, SASS or
the binary, and the qualification rules enforce this.

## Trust gaps and limits

- **Lowering.** Source → IR → PTX → SASS lowering, the driver's JIT and the
  hardware itself are trusted unless a proof is at that level. A source or IR
  proof does not establish PTX equivalence.
- **Scope.** There is no claim of universal fused-attention or CUDA
  correctness. Proofs cover the stated domain only.
- **Empirical checks.** Native differential and performance checks remain
  separate, complementary evidence, run through the existing Metria profiles.
