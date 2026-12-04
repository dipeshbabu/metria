"""Trusted external evaluator scores bound to a bundle (#247 step 3)."""

from __future__ import annotations

import io
import json

import pytest

from metria import external_scores as es
from metria.cli import main

from .test_baseline import _bundle as _fixture_bundle
from .test_endpoint_verify import _recipe, _verify, servers  # noqa: F401

TRUST = {
    "schema": es.TRUST_SCHEMA,
    "evaluators": [{"name": "domain-review", "version": "2"}],
}


@pytest.fixture
def bundle(servers, tmp_path):  # noqa: F811
    return _verify(_recipe(tmp_path), tmp_path / "bundle").output_dir


def _scores(bundle, *, fail=(), evaluator=("domain-review", "2")):
    _, outputs = es._outputs(bundle)
    rows = [
        {
            "role": role,
            "prompt_id": prompt,
            "output_sha256": digest,
            "passed": (role, prompt) not in fail,
            "score": 0.9,
        }
        for (role, prompt), digest in sorted(outputs.items())
    ]
    return {
        "schema": es.SCHEMA,
        "evaluator": {"name": evaluator[0], "version": evaluator[1]},
        "provenance": "two reviewers, rubric v3",
        "scores": rows,
    }


def test_valid_scores_report_rates_and_regressions(bundle):
    _, outputs = es._outputs(bundle)
    prompts = sorted({p for _, p in outputs})
    report = es.check(bundle, _scores(bundle, fail={("candidate", prompts[0])}), TRUST)
    assert report["status"] == "valid" and report["problems"] == []
    assert report["reference_pass_rate"] == 1.0
    assert report["candidate_pass_rate"] == pytest.approx(1 - 1 / len(prompts))
    assert (report["regressions"], report["improvements"]) == (1, 0)
    assert report["outputs_per_role"] == len(prompts)


def test_untrusted_or_mismatched_scores_are_invalid(bundle):
    assert (
        "not trusted"
        in es.check(bundle, _scores(bundle, evaluator=("judge", "9")), TRUST)[
            "problems"
        ][0]
    )
    tampered = _scores(bundle)
    tampered["scores"][0]["output_sha256"] = "0" * 64
    assert "different output" in es.check(bundle, tampered, TRUST)["problems"][0]
    missing = _scores(bundle)
    missing["scores"].pop()
    assert "have no score" in es.check(bundle, missing, TRUST)["problems"][0]
    duplicate = _scores(bundle)
    duplicate["scores"].append(dict(duplicate["scores"][0]))
    assert "duplicate" in es.check(bundle, duplicate, TRUST)["problems"][0]
    extra = _scores(bundle)
    extra["scores"].append({**extra["scores"][0], "prompt_id": "nope"})
    assert "no retained" in es.check(bundle, extra, TRUST)["problems"][0]
    report = es.check(bundle, tampered, TRUST)
    assert report["status"] == "invalid" and "candidate_pass_rate" not in report


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda s: s.update(schema="x"), "schema"),
        (lambda s: s.update(extra=1), "take schema"),
        (lambda s: s.update(evaluator={"name": "a"}), "evaluator"),
        (lambda s: s.update(provenance=5), "provenance"),
        (lambda s: s.update(scores=[]), "1 to"),
        (lambda s: s["scores"][0].update(role="judge"), "role"),
        (lambda s: s["scores"][0].update(output_sha256="abc"), "SHA-256"),
        (lambda s: s["scores"][0].update(passed=1), "passed"),
        (lambda s: s["scores"][0].update(score=float("nan")), "score"),
        (lambda s: s["scores"][0].update(code="import os"), "unknown"),
        (lambda s: s["scores"][0].update(prompt_id=""), "prompt_id"),
    ],
)
def test_malformed_scores(bundle, mutate, match):
    scores = _scores(bundle)
    mutate(scores)
    with pytest.raises(es.ExternalScoresError, match=match):
        es.check(bundle, scores, TRUST)


def test_trust_file_validation(bundle):
    scores = _scores(bundle)
    for trust, match in (
        ({"schema": "x"}, "schema"),
        ({"schema": es.TRUST_SCHEMA, "evaluators": []}, "at least one"),
        ({"schema": es.TRUST_SCHEMA, "evaluators": [{"name": "a"}]}, "exactly name"),
    ):
        with pytest.raises(es.ExternalScoresError, match=match):
            es.check(bundle, scores, trust)


def test_bundles_without_task_checks_are_rejected(tmp_path):
    fixture = _fixture_bundle(tmp_path)[0]
    with pytest.raises(es.ExternalScoresError, match="no complete task-check outputs"):
        es.check(fixture, {}, TRUST)


def test_cli(bundle, tmp_path):
    _, outputs = es._outputs(bundle)
    first = sorted({p for _, p in outputs})[0]
    scores, trust = tmp_path / "scores.json", tmp_path / "trust.json"
    trust.write_text(json.dumps(TRUST), encoding="utf-8")

    def run(*extra, fail=()):
        scores.write_text(json.dumps(_scores(bundle, fail=fail)), encoding="utf-8")
        out = io.StringIO()
        code = main(
            [
                "external-scores",
                str(bundle),
                "--scores",
                str(scores),
                "--trusted",
                str(trust),
                *extra,
            ],
            stdout=out,
            stderr=io.StringIO(),
        )
        return code, out.getvalue()

    code, output = run()
    assert code == 0 and "0 regressions" in output
    code, output = run("--max-regressions", "0", fail={("candidate", first)})
    assert code == 1 and "1 regressions > 0" in output
    code, output = run(
        "--min-candidate-pass-rate", "1.0", "--json", fail={("candidate", first)}
    )
    assert code == 1 and json.loads(output)["threshold_failures"]
    bad = _scores(bundle)
    bad["evaluator"]["version"] = "1"
    scores.write_text(json.dumps(bad), encoding="utf-8")
    out = io.StringIO()
    code = main(
        [
            "external-scores",
            str(bundle),
            "--scores",
            str(scores),
            "--trusted",
            str(trust),
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert code == 3 and "INVALID" in out.getvalue()
