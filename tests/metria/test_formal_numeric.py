"""Certified FP8 E4M3 quantization error bound (#284)."""

from __future__ import annotations

import builtins
import copy
import io
import json
import math
import random
from fractions import Fraction as F
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import numeric as nm

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/numeric"


def test_decoding_every_code():
    assert nm.decode(0x7F) is None and nm.decode(0xFF) is None
    assert nm.decode(0x7E) == 448 and nm.decode(0xFE) == -448
    assert nm.decode(0x08) == F(1, 64) and nm.decode(0x01) == F(1, 512)
    assert nm.decode(0x00) == 0 and nm.decode(0x80) == 0
    assert nm.decode(0x38) == 1 and nm.decode(0x77) == 240
    finite = [nm.decode(c) for c in range(256) if nm.decode(c) is not None]
    assert len(finite) == 254 and len(set(finite)) == 253  # +0 and -0 coincide
    with pytest.raises(nm.NumericError, match="byte"):
        nm.decode(256)


@pytest.mark.parametrize(
    ("x", "value"),
    [
        (F(17, 16), 1),  # tie between 1 and 9/8: even mantissa wins
        (F(19, 16), F(5, 4)),  # tie between 9/8 and 5/4: 5/4 is even
        (F(31, 16), 2),  # tie at the top of a binade carries into the next exponent
        (F(1, 1024), 0),  # subnormal tie goes to zero
        (F(3, 1024), F(2, 512)),
        (F(15, 1024), F(1, 64)),  # rounds up into the smallest normal
        (F(1, 2048), 0),
        (448, 448),
        (460, 448),
        (F(-17, 16), -1),
        (0, 0),
        (2.5, F(5, 2)),
    ],
)
def test_round_to_nearest_even(x, value):
    assert nm.dequantize(nm.quantize(x)) == value


def test_exceptional_inputs_and_saturation():
    for x in (math.nan, math.inf, -math.inf):
        assert nm.quantize(x) & 0x7F == nm.NAN_CODE
        assert nm.error(x) is None
    assert nm.quantize(1e30) == nm.MAX_CODE and nm.quantize(-1e30) == 0x80 | nm.MAX_CODE
    assert nm.quantize(F(-1, 10**9)) == 0x80  # negative zero
    for scale in (0, -1, math.nan, math.inf, "1", True):
        with pytest.raises(nm.NumericError, match="scale"):
            nm.quantize(1, scale)
    for x in ("1", None, True):
        with pytest.raises(nm.NumericError, match="number"):
            nm.quantize(x)
    with pytest.raises(nm.NumericError, match="variant"):
        nm.quantize(1, 1, "stochastic")


def test_the_bound_is_tight_and_scale_invariant():
    assert (
        nm.error(F(17, 16)) == nm.bound(F(17, 16)) == F(1, 16)
    )  # relative term attained
    assert (
        nm.error(F(1, 1024)) == nm.bound(F(1, 1024)) == F(1, 1024)
    )  # absolute term attained
    rng = random.Random(0)
    for _ in range(500):
        s = F(rng.randint(1, 10**6), rng.randint(1, 10**6))
        x = F(rng.randint(-448 * 10**6, 448 * 10**6), 10**6) * s
        assert nm.error(x, s) == s * nm.error(x / s)
        assert nm.error(x, s) <= nm.bound(x, s)


def test_certificate_is_checked_independently():
    cert = nm.certificate()
    assert len(cert["intervals"]) == 126 and nm.check_certificate(cert) == []

    def broken(mutate):
        value = copy.deepcopy(cert)
        mutate(value)
        return nm.check_certificate(value)

    assert broken(lambda c: c.update(schema="x")) == ["unknown certificate schema"]
    assert "tile" in broken(lambda c: c["intervals"].pop(40))[0]
    assert "misstated" in broken(lambda c: c["intervals"][3].update(max_error="0"))[0]
    assert (
        "even"
        in broken(
            lambda c: c["intervals"][60].update(tie_to=c["intervals"][60]["high"])
        )[0]
    )
    assert "even" in broken(lambda c: c["intervals"][60].update(tie_to="3"))[0]
    tighter = broken(lambda c: c["bound"].update(relative="1/18"))
    assert tighter and all("exceeds the bound" in p for p in tighter)
    assert broken(lambda c: c["bound"].update(absolute="1/2048"))
    assert nm._even(F(3, 7)) is False


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("correct", None),
        ("truncate", {"x": "2047/1048576", "error": "2047/1048576", "bound": "1/1024"}),
        ("fnuz_max", {"x": "256", "dequantized": "240", "error": "16"}),
        ("flush_subnormals", {"x": "1/512", "error": "1/512", "bound": "1/1024"}),
        ("inf_saturates", {"x": "inf", "problem": "not NaN", "code": "0x7e"}),
    ],
)
def test_mutants_yield_exact_witnesses(variant, expected):
    found = nm.witness(variant)
    if expected is None:
        assert found is None
    else:
        assert expected.items() <= found.items()


def test_saturation_mutant_is_caught_by_the_exceptional_check(monkeypatch):
    monkeypatch.setattr(nm, "_candidates", lambda: iter(()))
    assert nm.witness("fnuz_max")["problem"] == "not saturated"
    assert nm.witness("correct") is None


def test_exhaustive_float16_evidence():
    report = nm.exhaustive()
    assert (report["in_domain"], report["saturated"], report["exceptional"]) == (
        227046,
        90394,
        10240,
    )
    assert report["max_error_over_bound"] == "1" and report["violations"] == []
    report["violations"].append("mutating a copy")
    assert nm.exhaustive()["violations"] == []


def test_exhaustive_check_flags_exceptional_and_saturation_mistakes(monkeypatch):
    monkeypatch.setattr(
        nm, "_float16_values", lambda: iter([math.inf, 1.0, 65504.0, 0.001953125])
    )
    sweep = nm._exhaustive.__wrapped__  # uncached: the cache holds real sweeps
    assert sweep("inf_saturates")["violations"][0]["problem"] == "not NaN"
    assert sweep("fnuz_max")["violations"][0]["problem"] == "not saturated"
    flushed = sweep("flush_subnormals")["violations"][0]
    assert flushed == {"x": "0.001953125", "s": "1", "problem": "error/bound 2"}


def test_documents():
    cert = nm.certificate()
    obligation, result = nm.documents(cert)
    assert (result["status"], result["strength"], result["trust"]) == (
        "PROVED",
        "theorem",
        "checked_certificate",
    )
    need = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "numeric.quantization_error_bound",
        "property_version": "1",
        "min_strength": "theorem",
        "scope": "model",
        "min_trust": "checked_certificate",
    }
    assert fc.satisfies(need, obligation, result) == (True, [])
    # A CPU reference proof never qualifies a native kernel by itself.
    assert not fc.satisfies({**need, "scope": "implementation"}, obligation, result)[0]
    bad_obligation, bad = nm.documents(cert, "flush_subnormals")
    assert bad["status"] == "COUNTEREXAMPLE" and "counterexample_sha256" in bad
    assert not fc.satisfies(need, bad_obligation, bad)[0]
    forged = copy.deepcopy(cert)
    forged["bound"]["relative"] = "1/20"
    _, unknown = nm.documents(forged)
    assert (unknown["status"], unknown["trust"]) == ("UNKNOWN", "unchecked")


def test_native_comparison_is_never_a_silent_pass(monkeypatch):
    real_import = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    assert nm.native_comparison()["status"] == "unavailable"


def test_native_comparison_with_pytorch():
    pytest.importorskip("torch")
    report = nm.native_comparison()
    assert report["status"] == "agrees", report["mismatches"]


def _bytes(value):
    return (fc.canonical_json(value) + "\n").encode()


@pytest.mark.parametrize("variant", nm.VARIANTS)
def test_retained_artifacts_regenerate_byte_for_byte(variant):
    cert = nm.certificate()
    obligation, result = nm.documents(cert, variant)
    expected = {
        "certificate.json": cert,
        "obligation.json": obligation,
        "result.json": result,
    }
    found = nm.witness(variant)
    if found is not None:
        expected["witness.json"] = found
    folder = ARTIFACTS / variant
    names = sorted(p.name for p in folder.iterdir())
    if variant == "correct":
        names.remove("exhaustive.json")
        assert (folder / "exhaustive.json").read_bytes() == _bytes(nm.exhaustive())
    assert names == sorted(expected)
    for name, value in expected.items():
        assert (folder / name).read_bytes() == _bytes(value), (variant, name)


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    code, output = _cli("formal", "check-numeric")
    assert code == 0 and "PROVED (theorem, checked_certificate)" in output
    code, output = _cli("formal", "check-numeric", "--variant", "truncate")
    assert code == 1 and "witness:" in output
    code, output = _cli(
        "formal", "check-numeric", "--variant", "fnuz_max", "--native", "--json"
    )
    assert code == 1
    data = json.loads(output)
    assert data["result"]["status"] == "COUNTEREXAMPLE" and data["native"]["status"]
    out = tmp_path / "evidence"
    assert (
        _cli(
            "formal",
            "check-numeric",
            "--variant",
            "inf_saturates",
            "--native",
            "--output",
            out,
        )[0]
        == 1
    )
    assert (out / "witness.json").exists() and (out / "native.json").exists()
    assert _cli("formal", "check-numeric", "--output", out)[0] == 2
    assert _cli("formal", "check-numeric", "--variant", "magic")[0] == 2
    _, forged = nm.documents(nm.certificate())
    assert forged["status"] == "PROVED"


def test_cli_exhaustive_summary(monkeypatch):
    monkeypatch.setattr(
        nm,
        "exhaustive",
        lambda variant: {"in_domain": 1, "max_error_over_bound": "1", "violations": []},
    )
    code, output = _cli("formal", "check-numeric", "--exhaustive", "--native")
    assert code == 0 and "float16: 1 in domain" in output and "native:" in output
    monkeypatch.setattr(nm, "check_certificate", lambda cert: ["forged"])
    assert _cli("formal", "check-numeric")[0] == 3
