"""Speculative decoding distribution-preservation contracts (#287)."""

from __future__ import annotations

import io
import json
from fractions import Fraction as F
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import speculative as sp

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/speculative"


def _d(*values):
    return sp.distribution([str(v) for v in values])


def test_distribution_validation():
    assert _d("1/2", "1/2") == [F(1, 2), F(1, 2)]
    for values, match in (
        (["1/2", "1/3"], "sums to"),
        (["-1/2", "3/2"], "negative"),
        (["1"], "two outcomes"),
        ([0.5, 0.5], "exact number"),
        ([True, 0], "exact number"),
        (["x", "1"], "not a number"),
    ):
        with pytest.raises(sp.SpeculativeError, match=match):
            sp.distribution(values)


@pytest.mark.parametrize(
    ("p", "q"),
    [
        (("1/2", "1/3", "1/6"), ("1/6", "1/2", "1/3")),
        (("1", "0", "0"), ("0", "1/2", "1/2")),  # disjoint support: always reject
        (("0", "1/2", "1/2"), ("1", "0", "0")),
        (("1/3", "1/3", "1/3"), ("1/3", "1/3", "1/3")),  # p == q: never reject
        (("1/2", "1/2", "0"), ("1/2", "0", "1/2")),  # accept/reject boundary
    ],
)
def test_one_step_output_is_exactly_the_target(p, q):
    assert sp.output_distribution(_d(*p), _d(*q)) == _d(*p)


def test_exhaustive_grid_and_mutant_witnesses():
    report = sp.check()
    assert (report["status"], report["pairs_checked"], report["processor_check"]) == (
        "holds",
        784,
        "holds",
    )
    assert sp.exhaustive(size=4, denominator=4)["pairs_checked"] == 35 * 35
    expected = {
        "ratio_inverted": "output differs from target",
        "residual_from_target": "output differs from target",
        "residual_absolute": "output differs from target",
        "residual_unprocessed": "output differs from the processed target",
        "no_zero_mass_guard": "residual normalization divides by zero (p == q)",
    }
    for variant, problem in expected.items():
        found = sp.check(variant)
        assert (
            found["status"] == "violated" and found["witness"]["problem"] == problem
        ), variant
    witness = sp.check("residual_from_target")["witness"]
    p, q = sp.distribution(witness["target"]), sp.distribution(witness["draft"])
    assert sp.output_distribution(p, q, "residual_from_target") != p
    with pytest.raises(sp.SpeculativeError, match="grid"):
        sp.exhaustive(size=9)
    with pytest.raises(sp.SpeculativeError, match="variant"):
        sp.output_distribution(p, q, "optimistic")
    with pytest.raises(sp.SpeculativeError, match="vocabulary"):
        sp.output_distribution(p, _d(1, 0))


def test_processors_define_the_target():
    raw = _d("1/2", "1/4", "1/4")
    assert sp.process(raw, [{"kind": "top_k", "k": 1}]) == _d(1, 0, 0)
    assert sp.process(raw, [{"kind": "top_k", "k": 2}]) == _d(
        "2/3", "1/3", 0
    )  # ties keep lower IDs
    assert sp.process(raw, [{"kind": "top_p", "p": "0.6"}]) == _d("2/3", "1/3", 0)
    assert sp.process(raw, [{"kind": "top_p", "p": "1/2"}]) == _d(1, 0, 0)
    for processor, match in (
        ({"kind": "top_k", "k": 0}, "top_k"),
        ({"kind": "top_p", "p": "0"}, "top_p"),
        ({"kind": "temperature", "value": 2}, "no exact model"),
    ):
        with pytest.raises(sp.SpeculativeError, match=match):
            sp.process(raw, [processor])
    assert sp.processed_witness("correct") is None
    assert sp.processed_witness("residual_unprocessed")["processed_target"] == [
        "2/3",
        "1/3",
        "0",
    ]


def test_finite_precision_is_reported_separately_from_the_proof():
    report = sp.finite_precision_report()
    for row in report.values():
        assert 0 < row["total_variation_float"] < 1e-15 and not row["exact"]
    exact = _d("1/2", "1/4", "1/4")
    assert (
        sp.total_variation(
            sp.float64_distribution(exact, _d("1/4", "1/4", "1/2")), exact
        )
        == 0
    )
    same = _d("1/3", "2/3")
    assert sp.float64_distribution(same, same) == same


def test_two_token_induction_and_stale_draft():
    correct = sp.two_token_check()
    assert correct["equal"] and correct["output"] == correct["target"]
    assert not sp.two_token_check(stale_draft=True)["equal"]


def test_empirical_agreement_is_never_equality():
    p, q = _d("1/2", "1/3", "1/6"), _d("1/6", "1/2", "1/3")
    for seed in (
        1,
        2,
    ):  # different seeds, both approximately agree; no seed match needed
        report = sp.empirical_agreement(sp.sample(p, q, 4000, seed), p)
        assert report["upper_bound"] < 0.1 and "not a proof" in report["claim"]
    assert sp.sample(p, q, 50, 1) != sp.sample(p, q, 50, 2)
    bad = sp.empirical_agreement([0, 0, 4000], p)
    assert bad["estimated_total_variation"] > 0.8
    for counts in ([], [0, 0, 0], [1, 2], [-1, 2, 3]):
        with pytest.raises(sp.SpeculativeError, match="counts"):
            sp.empirical_agreement(counts, p)


def test_greedy_equivalence_differs_from_distribution_equality():
    # Same argmax (greedy equivalence) but different distributions.
    p, other = _d("1/2", "1/3", "1/6"), _d("2/3", "1/6", "1/6")
    argmax = max(range(3), key=lambda i: p[i])
    assert argmax == max(range(3), key=lambda i: other[i]) and p != other
    assert (
        sp.output_distribution(p, other) == p
    )  # the target, not the draft, is preserved


def _contract(**changes):
    return {
        "schema": sp.CONTRACT_SCHEMA,
        "algorithm": "rejection_sampling_v1",
        "draft_tokens": 1,
        "processors": [{"kind": "top_k", "k": 8}],
        "arithmetic": "exact",
        "implementation": {"engine": "x", "version": "1", "correspondence": "verified"},
        **changes,
    }


def test_implementation_claims_need_correspondence_and_supported_features():
    assert sp.implementation_claim(_contract()) == (True, [])
    cases = {
        "correspondence": {
            "implementation": {"engine": "vllm", "correspondence": "unverified"}
        },
        "arithmetic": {"arithmetic": "float32"},
        "exact model": {"processors": [{"kind": "repetition_penalty"}]},
        "draft": {"draft_tokens": 5},
        "algorithm": {"algorithm": "typical_acceptance"},
    }
    for word, change in cases.items():
        ok, reasons = sp.implementation_claim(_contract(**change))
        assert not ok and word in reasons[0], (word, reasons)
    with pytest.raises(sp.SpeculativeError, match="schema"):
        sp.implementation_claim({})


def test_documents_are_model_scope():
    obligation, result = sp.documents(sp.check())
    assert (result["status"], result["strength"], result["scope"]) == (
        "PROVED",
        "exhaustive",
        "model",
    )
    need = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "speculative.target_preservation",
        "property_version": "1",
        "min_strength": "exhaustive",
        "scope": "model",
        "min_trust": "trusted_solver",
    }
    assert fc.satisfies(need, obligation, result) == (True, [])
    assert not fc.satisfies({**need, "scope": "implementation"}, obligation, result)[0]
    _, bad = sp.documents(sp.check("residual_absolute"))
    assert bad["status"] == "COUNTEREXAMPLE" and "counterexample_sha256" in bad


def _bytes(value):
    return (fc.canonical_json(value) + "\n").encode()


@pytest.mark.parametrize("variant", sp.VARIANTS)
def test_retained_artifacts_regenerate_byte_for_byte(variant):
    report = sp.check(variant)
    obligation, result = sp.documents(report)
    expected = {
        "report.json": report,
        "obligation.json": obligation,
        "result.json": result,
    }
    if variant == "correct":
        expected["finite_precision.json"] = sp.finite_precision_report()
        expected["two_token.json"] = {
            "correct": sp.two_token_check(),
            "stale_draft": sp.two_token_check(stale_draft=True),
        }
    folder = ARTIFACTS / variant
    assert sorted(p.name for p in folder.iterdir()) == sorted(expected)
    for name, value in expected.items():
        assert (folder / name).read_bytes() == _bytes(value), (variant, name)


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    code, output = _cli("formal", "check-speculative")
    assert code == 0 and "PROVED over 784 distribution pairs" in output
    code, output = _cli(
        "formal", "check-speculative", "--variant", "no_zero_mass_guard"
    )
    assert code == 1 and "divides by zero" in output
    code, output = _cli(
        "formal", "check-speculative", "--variant", "ratio_inverted", "--json"
    )
    assert code == 1 and json.loads(output)["result"]["status"] == "COUNTEREXAMPLE"
    out = tmp_path / "evidence"
    assert _cli("formal", "check-speculative", "--output", out)[0] == 0
    assert _cli("formal", "check-speculative", "--output", out)[0] == 2
    assert _cli("formal", "check-speculative", "--variant", "magic")[0] == 2
