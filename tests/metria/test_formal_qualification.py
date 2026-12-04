"""Formal-versus-empirical qualification suite (#290)."""

from __future__ import annotations

import functools
import io
import json
from pathlib import Path

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import qualification as qu

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/qualification"


@functools.lru_cache(maxsize=1)
def _results():
    return qu.run()


def _row(case):
    return next(row for row in _results()["cases"] if row["case"] == case)


def test_catalog_shape_and_provenance():
    cases = qu.catalog()
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)) == 32
    kinds = {c["kind"] for c in cases}
    assert kinds == {
        "valid_change",
        "aa_control",
        "synthetic_mutant",
        "resource_limit",
        "unsupported",
    }
    for case in cases:
        if case["kind"] == "synthetic_mutant":
            assert case["ground_truth"] == "bug" and "synthetic" in case["provenance"]
            assert "upstream" not in case["provenance"]
    historical = qu.export_catalog()["historical"]
    assert (
        historical[0]["status"] == "unavailable"
        and "never relabelled" in historical[0]["reason"]
    )


def test_every_family_has_valid_and_faulty_cases():
    families = {}
    for case in qu.catalog():
        families.setdefault(case["family"], set()).add(case["ground_truth"])
    for family in (
        "gate",
        "cache",
        "scheduler",
        "distributed",
        "numerical",
        "speculative",
    ):
        assert families[family] == {"bug", "no_bug"}, family


def test_scoring_rules():
    assert qu._score("bug", "block") == "detected"
    assert qu._score("bug", "pass") == "missed"
    assert qu._score("no_bug", "block") == "false_block"
    assert qu._score("no_bug", "pass") == "correct_pass"
    for truth in ("bug", "no_bug", "unknown"):
        assert qu._score(truth, "inconclusive") == "inconclusive"  # never detected
    assert qu._score("unknown", "block") == "unscored"
    assert qu._hybrid("pass", "block") == qu._hybrid("block", "inconclusive") == "block"
    assert qu._hybrid("inconclusive", "pass") == "inconclusive"
    assert qu._hybrid("pass", "pass") == "pass"


def test_results_separate_what_each_method_catches():
    summary = _results()["summary"]
    assert summary["formal"]["detected_of_bugs"] == "24/24"
    assert summary["empirical"]["detected_of_bugs"] == "20/24"
    assert summary["hybrid"]["counts"] == {
        "correct_pass": 6,
        "detected": 24,
        "inconclusive": 2,
    }
    for method in ("formal", "empirical", "hybrid"):
        assert "false_block" not in summary[method]["counts"]
    missed = sorted(
        row["case"]
        for row in _results()["cases"]
        if row["scores"]["empirical"] == "missed"
    )
    assert (
        missed
        == [
            "distributed-no_resend",  # liveness is not visible to sampled safety checks
            "gate-empty-policy",  # rare in typical traffic
            "numeric-inf_saturates",  # random finite inputs never draw infinity
            "speculative-residual_unprocessed",  # needs a processor the sampler never applies
        ]
    )


def test_inconclusive_cases_are_never_detections():
    limit = _row("cache-state-limit")
    assert (
        limit["decisions"]["formal"] == "inconclusive"
        and limit["scores"]["formal"] == "inconclusive"
    )
    assert limit["decisions"]["hybrid"] == "inconclusive"
    unsupported = _row("kernel-unsupported-claim")
    assert set(unsupported["scores"].values()) == {"inconclusive"}


def test_work_is_recorded_without_wall_clock():
    results = _results()
    assert "elapsed" not in json.dumps(results)
    assert _row("distributed-correct")["work"]["formal"] == 173056
    assert _row("speculative-aa")["work"]["empirical"] == 100_000
    assert results["limitations"][0].startswith("All bugs are synthetic")


def test_retained_results_regenerate_byte_for_byte():
    for name, value in (
        ("catalog.json", qu.export_catalog()),
        ("results.json", _results()),
    ):
        assert (ARTIFACTS / name).read_bytes() == (
            fc.canonical_json(value) + "\n"
        ).encode()


def test_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(qu, "run", _results)
    out = io.StringIO()
    assert main(["formal", "qualification"], stdout=out, stderr=io.StringIO()) == 0
    text = out.getvalue()
    assert "empirical: detected 20/24" in text and "not retained" in text
    out = io.StringIO()
    assert (
        main(["formal", "qualification", "--json"], stdout=out, stderr=io.StringIO())
        == 0
    )
    assert json.loads(out.getvalue())["schema"] == qu.RESULTS_SCHEMA
    target = tmp_path / "suite"
    assert (
        main(
            ["formal", "qualification", "--output", str(target)],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    assert sorted(p.name for p in target.iterdir()) == ["catalog.json", "results.json"]
