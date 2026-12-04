"""Category-level task-check quality and coverage (#247 step 2)."""

from __future__ import annotations

import pytest

from metria.measurements import category_quality as cq
from metria.policies import _TARGETS


def _row(prompt, passed, check="c"):
    return {"prompt_id": prompt, "check_id": check, "passed": passed}


def _summary(reference, candidate, categories, configured=4, total=4):
    return cq.summarize(
        reference,
        candidate,
        categories,
        configured_prompts=configured,
        total_prompts=total,
    )


CATEGORIES = {"q0": "extract", "q1": "extract", "q2": "classify", "q3": "classify"}


def test_worst_category_and_minimum_prompts():
    reference = [_row(f"q{i}", True) for i in range(4)]
    candidate = [
        _row("q0", True),
        _row("q1", True),
        _row("q2", False),
        _row("q3", True),
    ]
    evidence, values = _summary(reference, candidate, CATEGORIES)
    assert (
        evidence["status"] == "available" and evidence["worst_category"] == "classify"
    )
    assert values == {
        "task_check_coverage": 1.0,
        "candidate_worst_category_pass_rate": 0.5,
        "worst_category_pass_rate_delta": -0.5,
        "min_category_prompts": 2.0,
    }
    rows = {r["category"]: r for r in evidence["categories"]}
    assert (
        rows["extract"]["candidate_pass_rate"] == 1.0
        and rows["classify"]["checks"] == 2
    )


def test_trials_and_seeds_count_as_one_prompt():
    reference = [_row(f"{t}:q0@seed{s}", True) for t in range(2) for s in range(2)]
    candidate = list(reference)
    _, values = _summary(reference, candidate, {"q0": "a"}, configured=1, total=1)
    assert values["min_category_prompts"] == 1.0


def test_missing_or_incomplete_categories_withhold_metrics():
    rows = [_row("q0", True), _row("q1", True)]
    evidence, values = _summary(rows, rows, {}, configured=2, total=3)
    assert evidence["status"] == "unavailable" and values == {
        "task_check_coverage": 2 / 3
    }
    evidence, values = _summary(rows, rows, {"q0": "a"}, configured=2, total=2)
    assert evidence["status"] == "incomplete" and "1 prompts" in evidence["reason"]
    assert "candidate_worst_category_pass_rate" not in values
    evidence, values = _summary(
        rows, [_row("q0", True)], {"q0": "a", "q1": "b"}, configured=2, total=2
    )
    assert evidence["status"] == "incomplete" and "lacks checks" in evidence["reason"]
    assert "min_category_prompts" not in values


def test_zero_prompts_report_no_coverage():
    evidence, values = _summary([], [], {}, configured=0, total=0)
    assert values == {} and "check_coverage" not in evidence


@pytest.mark.parametrize(
    ("target", "metric"),
    [
        ("quality.check_coverage", "task_check_coverage"),
        ("quality.worst_category_pass_rate", "candidate_worst_category_pass_rate"),
        ("quality.worst_category_delta", "worst_category_pass_rate_delta"),
        ("quality.min_category_prompts", "min_category_prompts"),
    ],
)
def test_policy_targets(target, metric):
    definition = _TARGETS[target].metric
    assert definition.name == metric and (definition.method, definition.version) == (
        cq.METHOD,
        cq.VERSION,
    )
