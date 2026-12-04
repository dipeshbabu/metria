"""Kernel equivalence contracts, qualification and backends (#286)."""

from __future__ import annotations

import copy
import io
import itertools
import json
import random
import sys
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import kernels as kn

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/kernels"
FAKE = [sys.executable, str(Path(__file__).with_name("formal_fake_alive.py"))]
POSITIVE = "positive-int8xint4-tile16-int16"


def _contract(dtypes=("int8", "int4"), n=(1, 4096), **changes):
    contract = kn._contract("k", list(dtypes), list(n))
    contract.update(changes)
    return contract


def _spec(tile=16, bits=16, mode="wrap"):
    return {"tile": tile, "partial_bits": bits, "partial_mode": mode}


# --- the built-in backend --------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtypes", "spec", "status"),
    [
        (("int8", "int4"), _spec(16), "PROVED"),
        (("int8", "int4"), _spec(32), "COUNTEREXAMPLE"),  # 32 * 1024 = 32768 > 32767
        (("int8", "int4"), _spec(31), "PROVED"),
        (("int8", "int4"), _spec(32, mode="saturate"), "COUNTEREXAMPLE"),
        (("int8", "int8"), _spec(16), "COUNTEREXAMPLE"),
        (("int8", "int8"), _spec(1), "PROVED"),
        (("int8", "int8"), _spec(2), "COUNTEREXAMPLE"),
        (("int8", "int8"), _spec(64, bits=32), "PROVED"),
        (("int4", "int4"), _spec(511), "PROVED"),
        (("int4", "int4"), _spec(512), "COUNTEREXAMPLE"),
    ],
)
def test_reduction_checker(dtypes, spec, status):
    record = kn.check_reduction(_contract(dtypes), spec)
    assert record["status"] == status, record
    if status == "COUNTEREXAMPLE":
        witness = record["witness"]
        assert witness["reference"] == kn.reference_dot(witness["a"], witness["b"])
        assert witness["candidate"] == kn.candidate_dot(
            witness["a"], witness["b"], spec
        )
        assert witness["reference"] != witness["candidate"]


def test_small_shapes_limit_the_largest_tile():
    assert (
        kn.check_reduction(_contract(("int8", "int8"), n=(1, 1)), _spec(16))["status"]
        == "PROVED"
    )


def test_proofs_agree_with_brute_force_on_small_domains():
    rng = random.Random(3)
    for dtypes, tile, bits, mode in itertools.product(
        (("int4", "int4"), ("int8", "int4")),
        (1, 2, 3),
        (8, 10, 12),
        ("wrap", "saturate"),
    ):
        spec = _spec(tile, bits, mode)
        status = kn.check_reduction(_contract(dtypes, n=(1, 3)), spec)["status"]
        values = [range(kn._RANGES[d][0], kn._RANGES[d][1] + 1) for d in dtypes]
        differs = False
        for _ in range(4000):
            n = rng.randint(1, 3)
            a = [rng.choice(values[0]) for _ in range(n)]
            b = [rng.choice(values[1]) for _ in range(n)]
            differs |= kn.reference_dot(a, b) != kn.candidate_dot(a, b, spec)
        if status == "PROVED":
            assert not differs, (dtypes, spec)


def test_unsupported_claims_and_domains_are_explicit():
    cases = [
        (_contract(claim="memory_safety"), "does not check memory_safety"),
        (_contract(dtypes=("int8", "fp8")), "not supported"),
        (_contract(dtypes=("int8",)), "not supported"),
        (
            _contract(domain={**_contract()["domain"], "strides": "strided"}),
            "contiguous",
        ),
        (_contract(domain={**_contract()["domain"], "masks": "causal"}), "contiguous"),
    ]
    for contract, reason in cases:
        record = kn.check_reduction(contract, _spec())
        assert record["status"] == "UNSUPPORTED" and reason in record["reason"]
    for spec in (
        _spec(0),
        _spec(bits=1),
        _spec(bits=33),
        {"tile": 4, "partial_bits": 16},
        {**_spec(), "partial_mode": "round"},
    ):
        with pytest.raises(kn.KernelError, match="spec"):
            kn.check_reduction(_contract(), spec)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c.update(schema="x"), "schema"),
        (lambda c: c.update(claim="fast"), "claim"),
        (lambda c: c.update(level="vibes"), "level"),
        (lambda c: c.pop("checker"), "missing"),
        (lambda c: c.update(extra=1), "unknown"),
        (lambda c: c["domain"].update(n=[0, 4]), "domain.n"),
        (lambda c: c["domain"].update(n=[5, 4]), "domain.n"),
        (lambda c: c["domain"].update(n="all"), "domain.n"),
        (lambda c: c["artifacts"].update(reference_sha256="abc"), "reference_sha256"),
        (lambda c: c["artifacts"].update(binary_sha256="xyz"), "binary_sha256"),
        (lambda c: c["artifacts"].update(compiler={"name": "nvcc"}), "compiler"),
        (lambda c: c.update(device="sm_90"), "device"),
    ],
)
def test_contract_validation(mutate, match):
    contract = copy.deepcopy(_contract())
    mutate(contract)
    with pytest.raises(kn.KernelError, match=match):
        kn.validate_contract(contract)


# --- qualification ----------------------------------------------------------------------


def test_qualification_rejects_every_mismatch():
    example = kn.example()
    verdicts = {
        label: row["qualified"] for label, row in example["qualification"].items()
    }
    assert verdicts == {
        "model-level use within the domain": True,
        "hardware execution (binary level)": False,
        "larger shapes": False,
        "int8 weights instead of int4": False,
        "a different compiled binary": False,
        "a different compiler": False,
    }
    reasons = example["qualification"]["hardware execution (binary level)"]["reasons"]
    assert reasons == ["a model-level proof cannot qualify binary execution"]


def test_qualification_of_pinned_hardware_proofs():
    binary = kn.sha256("kernel.cubin")
    contract = _contract(level="binary", device={"isa": "sm_90"})
    contract["artifacts"]["binary_sha256"] = binary
    need = {
        "kernel_id": "k",
        "claim": "exact_equivalence",
        "min_level": "binary",
        "n": [1, 64],
        "dtypes": ["int8", "int4"],
        "isa": "sm_90",
        "binary_sha256": binary,
    }
    assert kn.qualify(contract, "PROVED", need) == (True, [])
    assert not kn.qualify(contract, "UNKNOWN", need)[0]
    assert "ISA" in kn.qualify(contract, "PROVED", {**need, "isa": "sm_80"})[1][0]
    assert (
        "different kernel"
        in kn.qualify(contract, "PROVED", {**need, "claim": "memory_safety"})[1][0]
    )
    changed = kn.qualify(
        contract, "PROVED", {**need, "candidate_sha256": kn.sha256("edited")}
    )
    assert changed[1] == ["candidate differs from the proved artifact"]
    with pytest.raises(kn.KernelError, match="requirement"):
        kn.qualify(contract, "PROVED", {"kernel_id": "k"})


# --- the Alive2 adapter -----------------------------------------------------------------


def _ir(tmp_path, marker=""):
    source, target = tmp_path / "src.ll", tmp_path / "tgt.ll"
    source.write_text(
        f"define i32 @f(i32 %x) {{\n  ret i32 %x\n}}\n{marker}\n", encoding="utf-8"
    )
    target.write_text("define i32 @f(i32 %x) {\n  ret i32 %x\n}\n", encoding="utf-8")
    return source, target


@pytest.mark.parametrize(
    ("marker", "status", "reason"),
    [
        ("", "PROVED", "refinement verified"),
        ("; fake:wrong", "COUNTEREXAMPLE", "refinement fails"),
        ("; fake:timeout", "UNKNOWN", "timeout"),
        ("; fake:unsupported", "UNSUPPORTED", "unsupported construct"),
        ("; fake:incomplete", "UNKNOWN", "incomplete proof"),
        ("; fake:mixed", "ERROR", "unrecognized output"),
        ("; fake:garbage", "ERROR", "unrecognized output (exit 1)"),
        ("; fake:huge", "ERROR", "output exceeded"),
    ],
)
def test_alive2_outcomes_are_explicit(tmp_path, marker, status, reason):
    source, target = _ir(tmp_path, marker)
    record = kn.run_alive2(source, target, command=FAKE)
    assert (record["status"], record["reason"][: len(reason)]) == (status, reason)
    assert record["inputs"]["source_sha256"] == kn.sha256(source.read_bytes())


def test_alive2_hang_and_missing_backend(tmp_path, monkeypatch):
    source, target = _ir(tmp_path, "; fake:hang")
    record = kn.run_alive2(source, target, command=FAKE, timeout_s=1)
    assert (record["status"], record["reason"]) == ("UNKNOWN", "timeout")
    monkeypatch.setattr(kn.shutil, "which", lambda name: None)
    missing = kn.run_alive2(source, target)
    assert missing["status"] == "UNSUPPORTED" and "backend missing" in missing["reason"]


def test_ir_level_results_are_implementation_scoped_but_not_hardware():
    contract = _contract(level="llvm_ir")
    record = {
        "schema": kn.RECORD_SCHEMA,
        "backend": {"name": "alive2", "version": None},
        "status": "PROVED",
        "reason": "x",
    }
    obligation, result = kn.documents(contract, record)
    assert (
        obligation["subject"]["scope"] == "implementation"
        and result["backend"]["version"] == "unpinned"
    )
    need = {
        "kernel_id": "k",
        "claim": "exact_equivalence",
        "min_level": "sass",
        "n": [1, 2],
        "dtypes": ["int8", "int4"],
        "isa": "sm_90",
    }
    assert kn.qualify(contract, "PROVED", need)[1] == [
        "a llvm_ir-level proof cannot qualify sass execution"
    ]


# --- documents, artifacts and CLI --------------------------------------------------------


def test_documents():
    example = kn.example()["cases"]
    obligation, result = kn.documents(
        example[POSITIVE]["contract"], example[POSITIVE]["record"]
    )
    assert (result["status"], result["strength"], result["scope"]) == (
        "PROVED",
        "exhaustive",
        "model",
    )
    need = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "kernel.exact_equivalence",
        "property_version": "1",
        "min_strength": "exhaustive",
        "scope": "model",
        "min_trust": "trusted_solver",
    }
    assert fc.satisfies(need, obligation, result) == (True, [])
    assert not fc.satisfies({**need, "scope": "implementation"}, obligation, result)[0]
    negative = example["negative-int8xint8-tile16-int16"]
    _, counter = kn.documents(negative["contract"], negative["record"])
    assert counter["status"] == "COUNTEREXAMPLE" and "counterexample_sha256" in counter


def test_retained_example_regenerates_byte_for_byte():
    expected = (fc.canonical_json(kn.example()) + "\n").encode()
    assert (ARTIFACTS / "example.json").read_bytes() == expected
    for name in (
        "positive-src.ll",
        "positive-tgt.ll",
        "negative-src.ll",
        "negative-tgt.ll",
    ):
        assert (
            (ARTIFACTS / "alive2" / name)
            .read_text(encoding="utf-8")
            .startswith("define float @")
        )


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    contract, spec = tmp_path / "contract.json", tmp_path / "spec.json"
    contract.write_text(json.dumps(_contract()), encoding="utf-8")
    spec.write_text(json.dumps(_spec()), encoding="utf-8")
    base = ("formal", "check-kernel", "--contract", contract)
    code, output = _cli(*base, "--backend", "metria-reduction", "--spec", spec)
    assert code == 0 and output.startswith("PROVED")
    spec.write_text(json.dumps(_spec(32)), encoding="utf-8")
    code, output = _cli(*base, "--backend", "metria-reduction", "--spec", spec)
    assert code == 1 and "witness:" in output
    out = tmp_path / "evidence"
    code, output = _cli(
        *base,
        "--backend",
        "metria-reduction",
        "--spec",
        spec,
        "--json",
        "--output",
        out,
    )
    assert code == 1 and json.loads(output)["result"]["status"] == "COUNTEREXAMPLE"
    assert sorted(p.name for p in out.iterdir()) == [
        "obligation.json",
        "record.json",
        "result.json",
    ]
    assert _cli(*base, "--backend", "metria-reduction")[0] == 2
    assert _cli(*base, "--backend", "alive2")[0] == 2
    code, output = _cli("formal", "kernel-example", "--output", tmp_path / "example")
    assert code == 0 and "hardware execution (binary level): rejected" in output


def test_cli_alive2_path(tmp_path, monkeypatch):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(_contract(level="llvm_ir")), encoding="utf-8")
    source, target = _ir(tmp_path, "; fake:wrong")
    real = kn.run_alive2
    monkeypatch.setattr(
        kn,
        "run_alive2",
        lambda s, t, command, timeout_s: real(s, t, command=FAKE, timeout_s=timeout_s),
    )
    code, output = _cli(
        "formal",
        "check-kernel",
        "--contract",
        contract,
        "--backend",
        "alive2",
        "--source",
        source,
        "--target",
        target,
        "--alive-tv",
        "alive-tv",
    )
    assert code == 1 and output.startswith("COUNTEREXAMPLE: refinement fails")
