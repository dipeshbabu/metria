"""Paired, cluster-aware task-check comparisons (#242)."""

from __future__ import annotations

import random

import pytest
from metria_tests.test_endpoint_verify import servers  # noqa: F401

from metria.measurements import paired_quality as pq
from metria.policies import _TARGETS


def _row(prompt, check, passed, *, definition="d" * 64, prompt_sha="p" * 64):
    return {
        "prompt_id": prompt,
        "check_id": check,
        "definition_sha256": definition,
        "prompt_sha256": prompt_sha,
        "passed": passed,
    }


def _rows(outcomes):
    """outcomes: {prompt_id: [bool per check]}"""
    return [
        _row(prompt, f"c{index}", passed)
        for prompt, values in outcomes.items()
        for index, passed in enumerate(values)
    ]


def test_cluster_id_strips_seed_suffix_only():
    assert pq.cluster_id("q1@seed3") == "q1"
    assert pq.cluster_id("q1@seed-2") == "q1"
    assert pq.cluster_id("q1@seedling") == "q1@seedling"
    assert pq.cluster_id("plain") == "plain"
    assert pq.cluster_id("1:q1@seed3") == "q1"
    assert pq.cluster_id("12:a:b") == "a:b"
    assert pq.cluster_id("x:q") == "x:q"


def test_identical_runs_give_a_zero_interval():
    rows = _rows({f"q{i}": [i % 3 != 0, True] for i in range(20)})
    evidence, values = pq.paired_comparison(rows, rows)
    assert evidence["status"] == "available"
    assert evidence["discordant"] == {"regressions": 0, "improvements": 0}
    assert values["task_pass_rate_paired_delta_lower"] == 0.0
    assert values["task_pass_rate_paired_delta_upper"] == 0.0
    assert values["task_check_clusters"] == 20.0


def test_known_degradation_is_detected():
    reference = _rows({f"q{i}": [True, True] for i in range(30)})
    candidate = _rows({f"q{i}": [i >= 12, True] for i in range(30)})
    evidence, values = pq.paired_comparison(reference, candidate)
    assert evidence["pass_rate_delta"] == pytest.approx(-12 / 60)
    assert evidence["discordant"]["regressions"] == 12
    assert values["task_check_regressions"] == 12.0
    assert values["task_pass_rate_paired_delta_upper"] < 0


def test_seeds_and_trials_are_one_cluster_not_pseudo_replicates():
    reference, candidate = [], []
    for prompt in range(12):
        for seed in range(5):
            for _trial in range(2):
                reference.append(_row(f"q{prompt}@seed{seed}", "c", True))
                candidate.append(_row(f"q{prompt}@seed{seed}", "c", prompt != 0))
    evidence, values = pq.paired_comparison(reference, candidate)
    assert evidence["observations"] == 120
    assert evidence["clusters"] == 12
    # One failing prompt contributes all its correlated outcomes together, so
    # the interval reflects 12 units, not 120 independent trials.
    lower, upper = evidence["interval"]
    assert lower < -1 / 12 + 0.01 and upper == 0.0


def test_occurrence_order_pairs_repeated_trials():
    reference = [_row("q", "c", True), _row("q", "c", False)]
    candidate = [_row("q", "c", False), _row("q", "c", True)]
    evidence, _ = pq.paired_comparison(reference, candidate)
    assert evidence["discordant"] == {"regressions": 1, "improvements": 1}


@pytest.mark.parametrize(
    "candidate",
    [
        _rows({f"q{i}": [True] for i in range(11)}),  # missing pair
        _rows({f"q{i}": [True] for i in range(12)}) + [_row("q0", "c0", True)],
        [_row(f"q{i}", "c0", True, definition="e" * 64) for i in range(12)],
        [_row(f"q{i}", "c0", True, prompt_sha="x" * 64) for i in range(12)],
    ],
)
def test_unmatched_or_duplicated_observations_are_unavailable(candidate):
    reference = _rows({f"q{i}": [True] for i in range(12)})
    evidence, values = pq.paired_comparison(reference, candidate)
    assert evidence["status"] == "unavailable"
    assert evidence["unmatched_observations"] >= 1
    assert values == {}


def test_empty_and_small_samples_withhold_bounds():
    assert pq.paired_comparison([], [])[0]["status"] == "unavailable"
    rows = _rows({f"q{i}": [True] for i in range(pq.MIN_CLUSTERS - 1)})
    evidence, values = pq.paired_comparison(rows, rows)
    assert evidence["status"] == "underpowered"
    assert "task_pass_rate_paired_delta_lower" not in values
    assert values["task_check_clusters"] == pq.MIN_CLUSTERS - 1


def test_unbalanced_categories_are_reported_without_intervals():
    reference = _rows({f"q{i}": [True] for i in range(15)})
    candidate = _rows({f"q{i}": [i not in (0, 1)] for i in range(15)})
    categories = {"q0": "math", "q1": "math", "q2": "math"}
    evidence, _ = pq.paired_comparison(reference, candidate, categories)
    rows = {row["category"]: row for row in evidence["categories"]}
    assert rows["math"] == {
        "category": "math",
        "observations": 3,
        "clusters": 3,
        "pass_rate_delta": -2 / 3,
        "regressions": 2,
        "improvements": 0,
    }
    assert rows["uncategorized"]["observations"] == 12
    assert "descriptive" in evidence["multiplicity"]


def test_bootstrap_is_deterministic():
    reference = _rows({f"q{i}": [i % 2 == 0, True] for i in range(25)})
    candidate = _rows({f"q{i}": [i % 3 == 0, True] for i in range(25)})
    assert pq.paired_comparison(reference, candidate) == pq.paired_comparison(
        reference, candidate
    )


def _simulate(generator, prompts, true_ref, true_cand, correlation):
    reference, candidate = [], []
    for prompt in range(prompts):
        shift = generator.gauss(0, correlation)  # shared prompt difficulty
        for seed in range(3):
            pr = min(max(true_ref + shift, 0), 1)
            pc = min(max(true_cand + shift, 0), 1)
            reference.append(
                _row(f"q{prompt}@seed{seed}", "c", generator.random() < pr)
            )
            candidate.append(
                _row(f"q{prompt}@seed{seed}", "c", generator.random() < pc)
            )
    return reference, candidate


def _rate(simulations, prompts, true_ref, true_cand, predicate, monkeypatch):
    monkeypatch.setattr(pq, "BOOTSTRAP_RESAMPLES", 400)
    generator = random.Random(7)
    hits = 0
    for _ in range(simulations):
        reference, candidate = _simulate(generator, prompts, true_ref, true_cand, 0.2)
        evidence, _ = pq.paired_comparison(reference, candidate)
        hits += predicate(*evidence["interval"])
    return hits / simulations


def test_simulated_type_one_error_is_controlled(monkeypatch):
    # A/A: the interval should exclude zero about 5% of the time.
    rate = _rate(120, 40, 0.7, 0.7, lambda lo, hi: lo > 0 or hi < 0, monkeypatch)
    assert rate <= 0.12


def test_simulated_power_detects_a_real_drop(monkeypatch):
    rate = _rate(60, 40, 0.8, 0.55, lambda lo, hi: hi < 0, monkeypatch)
    assert rate >= 0.8


def test_policy_targets_are_registered():
    for name, metric in (
        ("quality.paired_delta_lower_bound", "task_pass_rate_paired_delta_lower"),
        ("quality.paired_delta_upper_bound", "task_pass_rate_paired_delta_upper"),
        ("quality.independent_prompts", "task_check_clusters"),
        ("quality.check_regressions", "task_check_regressions"),
    ):
        target = _TARGETS[name]
        assert target.metric.name == metric
        assert (target.metric.method, target.metric.version) == (pq.METHOD, pq.VERSION)


def _endpoint_recipe(tmp_path, prompt_count):
    from metria.policies import PolicyCriterion as Criterion
    from metria.policies import VerificationPolicy as Policy
    from metria.preparation_endpoint import prepare_endpoint_recipe

    prompts = [
        {
            "id": f"p{i}",
            "prompt": "ab" + "c" * i,
            "category": "even" if i % 2 == 0 else "odd",
            "checks": [{"id": "answered", "kind": "nonempty"}],
        }
        for i in range(prompt_count)
    ]
    policy = Policy(
        (
            Criterion("quality.paired_delta_lower_bound", "1", minimum=-0.05),
            Criterion("quality.independent_prompts", "1", minimum=10),
        )
    )
    return prepare_endpoint_recipe(
        model_id="served-model",
        tokenizer_dir=tmp_path / "tok",
        prompts=prompts,
        reference_url_env="REF_URL",
        candidate_url_env="CAND_URL",
        reference_key_env="REF_KEY",
        candidate_key_env="CAND_KEY",
        reference_declared={"kv_cache_dtype": "auto"},
        candidate_declared={"kv_cache_dtype": "fp8"},
        policy=policy,
        max_tokens=3,
    )


def test_endpoint_paired_non_inferiority_passes_only_with_enough_prompts(
    servers,  # noqa: F811
    tmp_path,
):
    from metria_tests.test_endpoint_verify import _verify

    result = _verify(_endpoint_recipe(tmp_path, 12), tmp_path / "enough")
    manifest = result.manifest
    assert manifest["verdict"] == "PASS", manifest["policy"]
    impact = next(
        a for a in manifest["analyses"] if a["name"] == "metria.verification_impact"
    )
    paired = impact["diagnostics"]["quality"]["paired"]
    assert paired["status"] == "available" and paired["clusters"] == 12
    assert {row["category"] for row in paired["categories"]} == {"even", "odd"}

    small = _verify(_endpoint_recipe(tmp_path, 2), tmp_path / "small").manifest
    assert small["verdict"] != "PASS"
    results = {
        row["criterion"]["target"]: row["result"] for row in small["policy"]["criteria"]
    }
    assert results["quality.paired_delta_lower_bound"] == "INSUFFICIENT_EVIDENCE"
    assert results["quality.independent_prompts"] == "FAIL"
