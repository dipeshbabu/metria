"""Fixed-context (teacher-forced) top-k KL for endpoint verification."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest

from metria.cli import main
from metria.measurements import fixed_context_kld as fixed
from metria.policies import PolicyCriterion, VerificationPolicy
from metria.protocols import InferenceRequest
from metria.recipes import load_study_recipe, study_recipe_to_json

from .test_endpoint_verify import _recipe, _verify, servers  # noqa: F401

QUALITY = PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0)


def _policy(*criteria: PolicyCriterion) -> VerificationPolicy:
    return VerificationPolicy((QUALITY, *criteria))


def _settings(**overrides):
    value = {
        "top_k": 3,
        "k_values": [1, 3],
        "contexts": [{"id": "a", "continuation": [5, 6]}],
        **overrides,
    }
    return fixed.fixed_context_settings({"fixed_context": value})


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"top_k": 0}, "top_k"),
        ({"top_k": 21}, "top_k"),
        ({"k_values": [1, 5]}, "k_values"),
        ({"k_values": [1]}, "include top_k"),
        ({"contexts": []}, "non-empty"),
        ({"contexts": [{"id": "a"}]}, "exactly id and continuation"),
        (
            {"contexts": [{"id": "a", "continuation": [1]}] * 2},
            "unique",
        ),
        ({"contexts": [{"id": "a", "continuation": []}]}, "token IDs"),
        ({"contexts": [{"id": "a", "continuation": [True]}]}, "token IDs"),
        ({"contexts": [{"id": "a", "continuation": [-1]}]}, "token IDs"),
        (
            {
                "contexts": [
                    {"id": str(i), "continuation": [1] * 1024} for i in range(9)
                ]
            },
            "at most 8192",
        ),
        ({"extra": 1}, "accepts only"),
        ({"source": {"run": 1}}, "source"),
    ],
)
def test_settings_are_validated(overrides, match):
    with pytest.raises(ValueError, match=match):
        _settings(**overrides)


def test_settings_default_and_sort_k_values():
    settings = _settings(k_values=[3, 1, 3])
    assert settings["k_values"] == [1, 3]
    assert fixed.fixed_context_settings({}) is None


def _evidence(shift=0.0, *, context="c" * 64, top_k=3, positions=None):
    base = positions or [[[1, -0.1], [2, -0.2 * (1 + shift)], [3, -3.0]]] * 2
    return {
        "schema": fixed.SCHEMA,
        "method_version": fixed.VERSION,
        "top_k": top_k,
        "contexts_sha256": "d" * 64,
        "contexts": [{"id": "a", "context_sha256": context, "positions": base}],
    }


def test_identical_distributions_score_zero_and_shifts_score_positive():
    same = fixed.compare(_evidence(), _evidence(), [1, 3])
    assert same["by_k"]["3"] == {"mean_kl": 0.0, "max_kl": 0.0}
    assert same["top1_agreement"] == 1.0
    assert same["scored_positions"] == 2
    shifted = fixed.compare(_evidence(), _evidence(shift=2.0), [1, 3])
    assert shifted["by_k"]["3"]["mean_kl"] > 0.0
    assert shifted["per_context"] == [
        {"id": "a", "positions": 2, "mean_kl": shifted["by_k"]["3"]["mean_kl"]}
    ]


@pytest.mark.parametrize(
    ("candidate", "match"),
    [
        (_evidence(context="e" * 64), "conditioned on different tokens"),
        (_evidence(top_k=5), "different top-k"),
        (_evidence(positions=[[[1, -0.1]]]), "positions differ"),
        (_evidence(positions=[[], []]), "no distribution"),
        (_evidence(positions=[[[1, 0.5]], [[1, -0.1]]]), "invalid token"),
        (_evidence(positions=[[[1]], [[1, -0.1]]]), "malformed"),
        ({**_evidence(), "contexts_sha256": "f" * 64}, "different fixed contexts"),
    ],
)
def test_mismatched_or_malformed_evidence_is_rejected(candidate, match):
    with pytest.raises(ValueError, match=match):
        fixed.compare(_evidence(), candidate, [1, 3])


def test_gaps_require_complete_matching_evidence():
    settings = _settings()
    good = {
        "schema": fixed.SCHEMA,
        "method_version": fixed.VERSION,
        "contexts_sha256": fixed.contexts_digest(settings),
        "contexts": [{"id": "a", "positions": [[[1, -0.1]], [[1, -0.1]]]}],
    }
    assert fixed.gaps(good, settings, [{}]) == []
    assert fixed.gaps(None, settings, [{}])
    assert fixed.gaps({**good, "method_version": "0.0.1"}, settings, [{}])
    assert fixed.gaps({**good, "contexts_sha256": "0" * 64}, settings, [{}])
    short = copy.deepcopy(good)
    short["contexts"][0]["positions"] = [[[1, -0.1]]]
    assert fixed.gaps(short, settings, [{}])
    assert fixed.gaps(good, settings, [])


def _bundle(tmp_path: Path, servers, policy=None):  # noqa: F811
    recipe = _recipe(tmp_path, policy=policy or _policy())
    path = tmp_path / "base.json"
    path.write_text(study_recipe_to_json(recipe) + "\n", encoding="utf-8")
    _verify(recipe, tmp_path / "base")
    return path, tmp_path / "base"


def _freeze(tmp_path: Path, recipe: Path, bundle: Path, *extra: str) -> Path:
    output = tmp_path / "fixed.json"
    stdout = io.StringIO()
    code = main(
        [
            "recipe",
            "add-fixed-context",
            str(recipe),
            "--from",
            str(bundle),
            "--output",
            str(output),
            "--top-k",
            "3",
            "--k-values",
            "1,3",
            *extra,
        ],
        stdout=stdout,
    )
    assert code == 0, stdout.getvalue()
    return output


def _with_policy(path: Path, *criteria: PolicyCriterion):
    from dataclasses import replace

    return replace(load_study_recipe(path), policy=_policy(*criteria))


def test_fixed_contexts_score_identical_servers_as_zero(servers, tmp_path):  # noqa: F811
    recipe, bundle = _bundle(tmp_path, servers)
    frozen = _freeze(tmp_path, recipe, bundle)
    data = json.loads(frozen.read_text())
    block = data["measurement_configs"]["kv_fidelity.decode_time_trajectory"][
        "fixed_context"
    ]
    assert [c["id"] for c in block["contexts"]] == ["a", "b"]
    assert block["source"]["run"] == "reference"
    assert "metria.fixed_context_kld" in data["study"]["comparison"]["analyses"]
    criteria = (
        PolicyCriterion("fixed_context.mean_kl", "0.1.0", maximum=1e-9),
        PolicyCriterion("fixed_context.top1_agreement", "0.1.0", minimum=1.0),
    )
    result = _verify(_with_policy(frozen, *criteria), tmp_path / "out")
    manifest = result.manifest
    assert manifest["verdict"] == "PASS", json.dumps(
        manifest["comparison"], default=str
    )[:3000]
    analysis = next(
        a for a in manifest["analyses"] if a["name"] == "metria.fixed_context_kld"
    )
    assert analysis["metrics"]["mean_kl"]["value"] == 0.0
    record = json.loads((result.output_dir / "candidate.run.json").read_text())
    assert len(record["record"]["observed"]["fixed_context_invocations"]) == 2
    assert "fixed_context.mean_kl" in (result.output_dir / "report.md").read_text()


def test_shifted_candidate_fails_the_fixed_context_policy(servers, tmp_path):  # noqa: F811
    recipe, bundle = _bundle(tmp_path, servers)
    frozen = _freeze(tmp_path, recipe, bundle)
    servers[1].logprob_shift = 3.0
    criterion = PolicyCriterion("fixed_context.mean_kl", "0.1.0", maximum=1e-6)
    manifest = _verify(_with_policy(frozen, criterion), tmp_path / "out").manifest
    assert manifest["verdict"] == "FAIL", json.dumps(manifest, default=str)[:3000]


@pytest.mark.parametrize("mode", ["pl_missing_token", "pl_short"])
def test_incomplete_candidate_distributions_never_pass(servers, tmp_path, mode):  # noqa: F811
    recipe, bundle = _bundle(tmp_path, servers)
    frozen = _freeze(tmp_path, recipe, bundle)
    servers[1].mode = mode
    criterion = PolicyCriterion("fixed_context.mean_kl", "0.1.0", maximum=10.0)
    manifest = _verify(_with_policy(frozen, criterion), tmp_path / "out").manifest
    assert manifest["verdict"] != "PASS"


def test_freezing_requires_the_recipe_that_produced_the_bundle(servers, tmp_path):  # noqa: F811
    recipe, bundle = _bundle(tmp_path, servers)
    other = tmp_path / "other.json"
    other.write_text(
        study_recipe_to_json(_recipe(tmp_path, policy=_policy(), reference={})).replace(
            "served-model", "other-model"
        )
        + "\n"
    )
    from metria.fixed_context_recipe import generate

    with pytest.raises(ValueError, match="recipe digest differs"):
        generate(bundle, other)
    frozen = _freeze(tmp_path, recipe, bundle)
    with pytest.raises(ValueError, match="recipe digest differs"):
        generate(bundle, frozen)


def test_freezing_rejects_tampered_bundles(servers, tmp_path):  # noqa: F811
    recipe, bundle = _bundle(tmp_path, servers)
    path = bundle / "reference.run.json"
    path.write_text(path.read_text().replace('"token_ids"', '"token_idz"', 1))
    from metria.fixed_context_recipe import generate

    with pytest.raises(ValueError):
        generate(bundle, recipe)


def test_recipe_validation_rejects_unknown_context_prompts(servers, tmp_path):  # noqa: F811
    from metria.verification_endpoint import validate_endpoint_recipe

    recipe, bundle = _bundle(tmp_path, servers)
    frozen = _freeze(tmp_path, recipe, bundle)
    data = json.loads(frozen.read_text())
    config = data["measurement_configs"]["kv_fidelity.decode_time_trajectory"]
    config["fixed_context"]["contexts"][0]["id"] = "missing"
    from metria.follow_up_recipes import _rederive

    with pytest.raises(ValueError, match="does not contain: missing"):
        _rederive(data)
    validate_endpoint_recipe(load_study_recipe(frozen))


def test_session_rejects_bad_prompt_logprobs(servers, tmp_path):  # noqa: F811
    from metria.runtimes import endpoint

    rows = [None, {"7": {"logprob": -0.1}}]
    assert endpoint._prompt_distribution(rows[1], 1) == {7: -0.1}
    assert endpoint._prompt_distribution({"token_id:7": -0.2}, 1) == {7: -0.2}
    for row, match in (
        ({}, "malformed"),
        ({"x": {"logprob": -0.1}}, "keyed by token ID"),
        ({"7": {"logprob": 0.5}}, "finite and <= 0"),
        ({"7": {"logprob": -0.1}}, "fewer than the requested"),
    ):
        with pytest.raises(RuntimeError, match=match):
            endpoint._prompt_distribution(row, 2 if "fewer" in match else 1)
    session = endpoint.EndpointSession.__new__(endpoint.EndpointSession)
    session.tokenize = None
    with pytest.raises(RuntimeError, match="token-ID flavor"):
        session.score_context(InferenceRequest(prompt="a"), [1], 1)


def test_policy_targets_are_staged():
    from metria.policies import _TARGETS

    for name in ("mean_kl", "max_kl", "top1_agreement"):
        target = _TARGETS[f"fixed_context.{name}"]
        assert target.qualification == "staged"
        assert target.version == fixed.VERSION
