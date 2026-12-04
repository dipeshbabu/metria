"""Exact paired regression bound and fixed-budget trial design (#242 step 2)."""

from __future__ import annotations

import io
import json
import math
import random

import pytest

from metria.cli import main
from metria.measurements import paired_exact as pe
from metria.measurements import paired_quality as pq
from metria.policies import _TARGETS


def _row(prompt, check, passed):
    return {
        "prompt_id": prompt,
        "check_id": check,
        "definition_sha256": "d" * 64,
        "prompt_sha256": "p" * 64,
        "passed": passed,
    }


def _pairs(reference, candidate, *, checks=1):
    ref = [
        _row(f"q{i}", f"c{c}", value)
        for i, value in enumerate(reference)
        for c in range(checks)
    ]
    cand = [
        _row(f"q{i}", f"c{c}", value)
        for i, value in enumerate(candidate)
        for c in range(checks)
    ]
    return ref, cand


def test_binomial_cdf_and_clopper_pearson_known_values():
    assert pe._binomial_cdf(0, 10, 0.1) == pytest.approx(0.9**10)
    assert pe._binomial_cdf(10, 10, 0.3) == pytest.approx(1.0)
    assert pe._binomial_cdf(3, 5, 0.0) == 1.0 and pe._binomial_cdf(3, 5, 1.0) == 0.0
    assert pe._binomial_cdf(5, 5, 1.0) == 1.0
    # Zero events in n trials: the exact upper bound is 1 - alpha^(1/n) (the "rule of three").
    assert pe.clopper_pearson_upper(0, 100) == pytest.approx(
        1 - 0.05 ** (1 / 100), rel=1e-9
    )
    assert pe.clopper_pearson_upper(0, 1) == pytest.approx(0.95, rel=1e-9)
    assert pe.clopper_pearson_upper(7, 7) == 1.0
    # The bound is exactly where the binomial CDF reaches alpha.
    upper = pe.clopper_pearson_upper(3, 50)
    assert pe._binomial_cdf(3, 50, upper) == pytest.approx(0.05, abs=1e-9)
    assert 0.14 < upper < 0.15
    for bad in ((-1, 5), (6, 5), (0, 0)):
        with pytest.raises(ValueError, match="successes"):
            pe.clopper_pearson_upper(*bad)
    with pytest.raises(ValueError, match="confidence"):
        pe.clopper_pearson_upper(1, 5, confidence=1.0)


def test_exact_mcnemar():
    assert pe.mcnemar_exact(0, 0) == 1.0
    assert pe.mcnemar_exact(5, 5) == 1.0
    # 0 regressions vs 10 improvements: 2 * 0.5^10.
    assert pe.mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)
    assert pe.mcnemar_exact(10, 0) == pe.mcnemar_exact(0, 10)
    # R: mcnemar exact == binom.test(2, 12)$p.value = 0.03857
    assert pe.mcnemar_exact(2, 10) == pytest.approx(0.038574, abs=1e-6)
    with pytest.raises(ValueError, match="non-negative"):
        pe.mcnemar_exact(-1, 2)


def test_exact_bound_is_attached_only_to_independent_pairs():
    rng = random.Random(4)
    reference = [rng.random() < 0.8 for _ in range(60)]
    candidate = [value and rng.random() > 0.05 for value in reference]
    evidence, values = pq.paired_comparison(*_pairs(reference, candidate))
    exact = evidence["exact"]
    regressions = evidence["discordant"]["regressions"]
    assert exact["status"] == "available" and exact["pairs"] == 60
    assert values["task_regression_rate_upper"] == exact["regression_rate_upper"]
    assert exact["regression_rate_upper"] == pe.clopper_pearson_upper(regressions, 60)
    clustered, clustered_values = pq.paired_comparison(
        *_pairs(reference, candidate, checks=2)
    )
    assert clustered["exact"]["status"] == "not_applicable"
    assert "task_regression_rate_upper" not in clustered_values


def test_small_samples_get_a_conservative_bound_not_a_pass():
    evidence, values = pq.paired_comparison(*_pairs([True] * 3, [True] * 3))
    assert evidence["status"] == "underpowered"  # the bootstrap interval is withheld
    assert values["task_regression_rate_upper"] == pytest.approx(1 - 0.05 ** (1 / 3))
    assert values["task_regression_rate_upper"] > 0.6  # no tight limit can pass


def test_exact_paired_validation():
    with pytest.raises(ValueError, match="discordant"):
        pe.exact_paired(5, 6, 10)
    with pytest.raises(ValueError, match="discordant"):
        pe.exact_paired(0, 0, 0)


def test_exact_bound_coverage_by_simulation():
    """The one-sided 95% bound covers the true regression probability >= 95% of the time."""

    rng = random.Random(242)
    for true_rate, pairs in ((0.02, 50), (0.1, 30), (0.3, 80)):
        covered = 0
        for _ in range(400):
            regressions = sum(rng.random() < true_rate for _ in range(pairs))
            covered += pe.clopper_pearson_upper(regressions, pairs) >= true_rate
        assert covered / 400 >= 0.93, (true_rate, pairs, covered)


def test_trial_design():
    design = pe.required_prompts(0.02, 0.05)
    z = 1.6448536269514722 + 0.8416212335729143
    assert design["independent_prompts"] == math.ceil((z * math.sqrt(0.05) / 0.02) ** 2)
    assert (
        pe.required_prompts(0.04, 0.05)["independent_prompts"]
        < design["independent_prompts"]
    )
    assert (
        pe.required_prompts(0.02, 0.2)["independent_prompts"]
        > design["independent_prompts"]
    )
    assert "do not add independent units" in design["assumptions"]
    for bad in ((0, 0.1), (0.02, 0), (0.02, 1.5)):
        with pytest.raises(ValueError, match="margin"):
            pe.required_prompts(*bad)
    for alpha, power in ((0.6, 0.8), (0.05, 0.4)):
        with pytest.raises(ValueError, match="alpha"):
            pe.required_prompts(0.02, 0.1, alpha, power)


def test_policy_target_and_metric():
    target = _TARGETS["quality.paired_regression_rate_upper_bound"]
    assert target.metric.name == "task_regression_rate_upper"
    assert (target.metric.method, target.metric.version) == (pe.METHOD, pe.VERSION)
    # The original paired method's identity is unchanged.
    assert (pq.METHOD, pq.VERSION) == ("metria.paired_task_check", "1")


def test_trial_design_cli():
    out = io.StringIO()
    assert (
        main(
            ["trial-design", "--margin", "0.02", "--discordance", "0.05"],
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert out.getvalue().startswith(
        f"{pe.required_prompts(0.02, 0.05)['independent_prompts']} independent prompts"
    )
    out = io.StringIO()
    assert (
        main(
            ["trial-design", "--margin", "0.05", "--discordance", "0.1", "--json"],
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert json.loads(out.getvalue())["method"] == "metria.paired_trial_design"
    assert (
        main(
            ["trial-design", "--margin", "2", "--discordance", "0.1"],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 2
    )


def test_simulation_script_is_reproducible():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "paired_exact_simulation",
        root / "tools/qualification/paired_exact_simulation.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    small = module.run(50)
    assert small == module.run(50)  # seeded
    retained = json.loads(
        (root / "artifacts/qualification/paired-quality/exact.json").read_text(
            encoding="utf-8"
        )
    )
    assert retained["simulations_per_scenario"] == 2000
    for row in retained["results"]:
        assert row["upper_bound_coverage"] >= 0.94, row
        if row["scenario"].startswith("aa-"):
            assert row["mcnemar_rejection_rate"] <= 0.05, row
