"""Fixed-context greedy token stability certificates (#285)."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import greedy as gr

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/greedy"


def _contract(vocab=4, processors=(), eos=3, max_new=3, **changes):
    return {
        "schema": gr.CONTRACT_SCHEMA,
        "vocab_size": vocab,
        "vocab_sha256": "0" * 64,
        "decoding": "greedy",
        "tie_break": "lowest_index",
        "processors": list(processors),
        "eos_token": eos,
        "max_new_tokens": max_new,
        **changes,
    }


def _uniform(epsilon, **changes):
    return {
        "kind": "uniform",
        "epsilon": epsilon,
        "scope": "all_logits",
        "sound": True,
        "method": "test",
        **changes,
    }


def _intervals(lower, upper, **changes):
    return {
        "kind": "intervals",
        "lower": lower,
        "upper": upper,
        "scope": "all_logits",
        "sound": True,
        "method": "test",
        **changes,
    }


def _outcome(reference, bound, **contract):
    return gr.decide(_contract(**contract), reference, bound)


# --- uniform bounds -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("reference", "epsilon", "outcome"),
    [
        ([3, 1, 0, 0], "0.9", "stable"),  # 2 > 1.8
        (
            [3, 1, 0, 0],
            "1",
            "stable",
        ),  # equality, competitor 1 loses the tie to token 0
        ([3, 1, 0, 0], "1.01", "uncertified"),
        ([1, 3, 0, 0], "1", "uncertified"),  # equality, competitor 0 wins the tie
        ([2, 2, 0, 0], "0", "stable"),  # exact tie, no perturbation, lowest index
        ([2, 2, 0, 0], "0.001", "uncertified"),
        (["5", "-inf", "-inf", "-inf"], "1000", "stable"),  # no finite competitor
    ],
)
def test_uniform_margin_rule(reference, epsilon, outcome):
    found = _outcome(reference, _uniform(epsilon))
    assert found["outcome"] == outcome, found


def test_uncertified_reports_the_competitor_and_never_a_change():
    found = _outcome([1, 3, 0, 0], _uniform("1"))
    assert (found["competitor"], found["margin"], found["required"]) == (0, "2", "2")
    assert "competitor wins the tie" in found["reason"]
    assert "certified_token" not in found
    assert _outcome(["5", "-inf", "-inf", "-inf"], _uniform("1"))["margin"] == "inf"


def test_masks_temperature_and_infinite_logits():
    masked = [{"kind": "mask", "tokens": [0]}]
    found = _outcome([9, 3, 1, 0], _uniform("0.9"), processors=masked)
    assert (found["outcome"], found["token"]) == ("stable", 1)
    every = [{"kind": "mask", "tokens": [0, 1, 2, 3]}]
    assert (
        _outcome([1, 2, 3, 4], _uniform("0"), processors=every)["outcome"]
        == "unavailable"
    )
    hot = [{"kind": "temperature", "value": "2"}]
    assert (
        _outcome([3, 1, 0, 0], _uniform("0.9"), processors=hot)["outcome"] == "stable"
    )
    assert (
        _outcome([3, 1, 0, 0], _uniform("1.01"), processors=hot)["outcome"]
        == "uncertified"
    )
    assert _outcome([3.0, -math.inf, 1, 0], _uniform("0.9"))["outcome"] == "stable"
    for bad, match in (
        ([{"kind": "temperature", "value": "0"}], "temperature"),
        ([{"kind": "mask", "tokens": [9]}], "masked token"),
    ):
        with pytest.raises(gr.GreedyError, match=match):
            _outcome([3, 1, 0, 0], _uniform("1"), processors=bad)
    for logit in (math.nan, math.inf, "x", None, True):
        with pytest.raises(gr.GreedyError, match="reference"):
            _outcome([logit, 1, 0, 0], _uniform("1"))
    for epsilon in ("-1", "-inf"):
        with pytest.raises(gr.GreedyError, match="epsilon"):
            _outcome([3, 1, 0, 0], _uniform(epsilon))


# --- what can never certify -----------------------------------------------------------


@pytest.mark.parametrize(
    ("reference", "bound", "contract", "reason"),
    [
        ([3, 1, 0], _uniform("0"), {}, "omit part of the vocabulary"),
        ([3, 1, 0, 0], _uniform("0", scope="top_k"), {}, "omitted competitors"),
        ([3, 1, 0, 0], _uniform("0", sound=False), {}, "empirical bound"),
        ([3, 1, 0, 0], _intervals([0, 0, 0], [5, 5, 5]), {}, "do not cover"),
        (
            [3, 1, 0, 0],
            _uniform("0"),
            {"decoding": "sampling"},
            "outside the certified scope",
        ),
        ([3, 1, 0, 0], _uniform("0"), {"tie_break": "highest_index"}, "tie-break"),
        (
            [3, 1, 0, 0],
            _uniform("0"),
            {"processors": [{"kind": "repetition_penalty"}]},
            "processor",
        ),
        ([3, 1, 0, 0], _uniform("0"), {"processors": ["mask"]}, "processor"),
    ],
)
def test_unsound_or_unsupported_inputs_are_unavailable(
    reference, bound, contract, reason
):
    found = gr.decide({**_contract(), **contract}, reference, bound)
    assert found["outcome"] == "unavailable" and reason in found["reason"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"schema": "x"}, "schema"),
        ({"extra": 1}, "fields"),
        ({"vocab_size": 1}, "vocab_size"),
        ({"vocab_size": True}, "vocab_size"),
        ({"eos_token": 4}, "eos_token"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"processors": {}}, "processors"),
    ],
)
def test_contract_validation(change, match):
    with pytest.raises(gr.GreedyError, match=match):
        gr.validate_contract({**_contract(), **change})
    with pytest.raises(gr.GreedyError, match="schema"):
        gr.validate_contract([])


def test_unknown_bound_kind_is_an_error():
    with pytest.raises(gr.GreedyError, match="kind"):
        _outcome([3, 1, 0, 0], {"kind": "vibes", "scope": "all_logits", "sound": True})


# --- per-logit intervals ---------------------------------------------------------------


def test_interval_certificates():
    reference = [3, 1, 0, 0]
    stable = _intervals(["2.5", "0", "-1", "-1"], ["3.5", "2", "1", "1"])
    assert _outcome(reference, stable) == {
        **_outcome(reference, stable),
        "outcome": "stable",
        "certified_token": 0,
    }
    boundary = _intervals(["2", "0", "-1", "-1"], ["3.5", "2", "1", "1"])
    assert (
        _outcome(reference, boundary)["outcome"] == "stable"
    )  # lower_0 == upper_1, 0 < 1 wins
    lower_wins = _intervals(["0", "2", "-1", "-1"], ["2", "3.5", "1", "1"])
    assert (
        _outcome([1, 3, 0, 0], lower_wins)["outcome"] == "uncertified"
    )  # token 0 wins the tie
    overlap = _intervals(["2", "0", "-1", "-1"], ["4", "2.5", "1", "1"])
    assert _outcome(reference, overlap)["outcome"] == "uncertified"
    # The candidate's own intervals put token 2 strictly above the reference's
    # argmax (token 0): a proven change.
    change = _intervals(["2", "0", "3.5", "-1"], ["3.2", "2", "5", "1"])
    found = _outcome([3, 1, "2", 0], change)
    assert (found["outcome"], found["token"], found["certified_token"]) == (
        "certified_change",
        0,
        2,
    )
    same = _intervals(["2.9", "0", "3.95", "-1"], ["3.1", "2", "4", "1"])
    found = _outcome([3, 1, "3.96", 0], same)
    assert found["outcome"] == "stable" and found["certified_token"] == 2


def test_interval_change_is_only_reported_when_proven():
    # The reference argmax is token 0 but the candidate's intervals put token 2 strictly above.
    bound = _intervals(["2.9", "0", "3", "-1"], ["3", "2", "3.2", "1"])
    found = _outcome([3, 1, "3", 0], bound)
    assert (
        found["outcome"] == "uncertified"
    )  # 3 == 3 ties, and 0 < 2, so token 0 could still win
    strict = _intervals(["2.9", "0", "3.01", "-1"], ["3", "2", "3.2", "1"])
    found = _outcome(["2.95", 1, "3.1", 0], strict)
    assert (found["token"], found["certified_token"], found["outcome"]) == (
        2,
        2,
        "stable",
    )
    flipped = _outcome(
        ["3", 1, "3", 0], _intervals(["3", "0", "3", "-1"], ["3", "2", "3.2", "1"])
    )
    assert flipped["outcome"] == "uncertified"


def test_masked_and_malformed_intervals():
    masked = [{"kind": "mask", "tokens": [0]}]
    bound = _intervals(["9", "2", "-1", "-1"], ["10", "3", "1", "1"])
    found = _outcome([9, "2.5", 0, 0], bound, processors=masked)
    assert (found["outcome"], found["token"]) == ("stable", 1)
    infinite = _intervals(["-inf", "2", "-1", "-1"], ["-inf", "3", "1", "1"])
    assert _outcome(["-inf", "2.5", 0, 0], infinite)["outcome"] == "stable"
    for bound, match in (
        (_intervals(["4", "0", "-1", "-1"], ["3", "2", "1", "1"]), "malformed"),
        (_intervals(["-inf", "0", "-1", "-1"], ["3", "2", "1", "1"]), "malformed"),
        (_intervals(["x", "0", "-1", "-1"], ["3", "2", "1", "1"]), "lower"),
    ):
        with pytest.raises(gr.GreedyError, match=match):
            _outcome([3, 1, 0, 0], bound)


# --- trajectories and coverage ------------------------------------------------------------


def _step(context, reference, epsilon="0.1"):
    return {
        "context": context,
        "reference_logits": reference,
        "bound": _uniform(epsilon),
    }


EOS_LAST = [0, 0, 0, 5]
TOKEN_1 = [0, 5, 0, 0]


def test_trajectory_certification_by_induction():
    contract = _contract()
    run = [_step([2], TOKEN_1), _step([2, 1], EOS_LAST)]
    assert gr.certify_trajectory(contract, run) == {
        "outcome": "certified",
        "certified_prefix": 2,
        "tokens": [1, 3],
        "terminated": True,
        "stop": "eos",
    }
    limited = gr.certify_trajectory(
        _contract(max_new=2), [_step([2], TOKEN_1), _step([2, 1], TOKEN_1)]
    )
    assert limited["outcome"] == "certified" and limited["stop"] == "max_new_tokens"
    cases = {
        "no steps": [],
        "step 1 context is not the certified prefix": [
            _step([2], TOKEN_1),
            _step([2, 2], EOS_LAST),
        ],
        "step 1 is uncertified": [_step([2], TOKEN_1), _step([2, 1], [0, 0, "4.9", 5])],
        "step 0 is unavailable": [_step([2], [0, 5, 0])],
        "ends before EOS": [_step([2], TOKEN_1)],
        "continue after termination": [_step([2], EOS_LAST), _step([2, 3], TOKEN_1)],
    }
    for reason, steps in cases.items():
        found = gr.certify_trajectory(contract, steps)
        assert found["outcome"] == "partial" and reason in found["reason"], found
        assert "not a sequence guarantee" in found["reason"]


def test_coverage_has_an_explicit_denominator():
    certificates = {
        "a": _outcome([3, 1, 0, 0], _uniform("0.1")),
        "b": _outcome([3, 3, 0, 0], _uniform("0.1")),
        "c": _outcome([3, 1, 0], _uniform("0.1")),
        "z": _outcome([3, 1, 0, 0], _uniform("0.1")),
    }
    report = gr.coverage(["a", "b", "c", "d"], certificates)
    assert (
        report["denominator"],
        report["stable"],
        report["uncertified"],
        report["unavailable"],
    ) == (4, 1, 1, 1)
    assert report["missing"] == ["d"] and report["undeclared"] == ["z"]
    assert report["certified_stable_fraction"] == "1/4" and report["methods"] == [
        "test"
    ]
    assert gr.coverage([], {})["certified_stable_fraction"] == "0/0"


# --- why empirical margins are insufficient ------------------------------------------------


def test_top_k_and_sampled_margins_are_not_certificates():
    examples = gr.insufficiency_examples()
    for name, example in examples.items():
        assert example["candidate_within_sound_bound"], name
        assert example["reference_token"] != example["candidate_token"], name
    top_k = examples["top_k_only"]
    contract = _contract(vocab=5, eos=4)
    naive = _uniform("0.06", scope="top_k", method="captured top-2")
    assert gr.decide(contract, top_k["reference"], naive)["outcome"] == "unavailable"
    honest = gr.decide(contract, top_k["reference"], _uniform(top_k["sound_bound"]))
    assert honest["outcome"] == "uncertified" and honest["competitor"] == 3
    sampled = examples["sampled_difference"]
    empirical = _uniform("0.05", sound=False, method="observed differences")
    assert (
        gr.decide(_contract(), sampled["reference"], empirical)["outcome"]
        == "unavailable"
    )
    assert (
        gr.decide(_contract(), sampled["reference"], _uniform(sampled["sound_bound"]))[
            "outcome"
        ]
        == "uncertified"
    )


# --- CPU worked example and documents -------------------------------------------------------


def test_worked_examples():
    full = gr.worked_example(6)
    assert (
        full["trajectory"]["outcome"] == "certified"
        and full["trajectory"]["stop"] == "eos"
    )
    for step in full["steps"]:
        assert step["certificate"]["outcome"] == "stable"
        assert (
            step["candidate_token"] == step["certificate"]["token"]
        )  # the proof holds for the real candidate
    partial = gr.worked_example(0)
    assert partial["trajectory"]["outcome"] == "partial"
    assert partial["coverage"]["certified_stable_fraction"] == "7/9"
    assert partial["coverage"]["missing"] == ["step-unmeasured"]
    assert gr.worked_example(1)["coverage"]["stable"] == 0


def test_documents():
    requirement = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "greedy.next_token_stability",
        "property_version": "1",
        "min_strength": "theorem",
        "scope": "model",
        "min_trust": "trusted_solver",
    }
    stable = gr.decide(_contract(), [3, 1, 0, 0], _uniform("0.1"))
    obligation, result = gr.documents(stable, "ctx-1")
    assert result["status"] == "PROVED" and fc.satisfies(
        requirement, obligation, result
    ) == (True, [])
    assert not fc.satisfies(
        {**requirement, "scope": "implementation"}, obligation, result
    )[0]
    change = gr.decide(
        _contract(),
        [3, 1, "3", 0],
        _intervals(["2.9", "0", "3", "-1"], ["3", "2", "3.2", "1"]),
    )
    for certificate, status in (
        (gr.decide(_contract(), [3, 3, 0, 0], _uniform("1")), "UNKNOWN"),
        (gr.decide(_contract(), [3, 1, 0], _uniform("1")), "UNSUPPORTED"),
        ({**change, "outcome": "certified_change"}, "COUNTEREXAMPLE"),
    ):
        _, result = gr.documents(certificate, "ctx-2")
        assert result["status"] == status and result["strength"] == "none"


def _bytes(value):
    return (fc.canonical_json(value) + "\n").encode()


@pytest.mark.parametrize("seed", [6, 0])
def test_retained_examples_regenerate_byte_for_byte(seed):
    folder = ARTIFACTS / f"seed-{seed}"
    assert (folder / "example.json").read_bytes() == _bytes(gr.worked_example(seed))
    assert (folder / "insufficiency.json").read_bytes() == _bytes(
        gr.insufficiency_examples()
    )


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    def context(reference, bound):
        path = tmp_path / f"ctx-{len(list(tmp_path.iterdir()))}.json"
        path.write_text(
            json.dumps(
                {"contract": _contract(), "reference_logits": reference, "bound": bound}
            ),
            encoding="utf-8",
        )
        return path

    code, output = _cli(
        "formal", "check-greedy", context([3, 1, 0, 0], _uniform("0.1"))
    )
    assert code == 0 and "stable: token 0 (margin 2)" in output
    intervals = _intervals(["2.9", "0", "3.01", "-1"], ["3", "2", "3.2", "1"])
    same = context([3, 1, "3.1", 0], intervals)  # reference argmax is token 2 too
    code, output = _cli("formal", "check-greedy", same, "--json")
    assert code == 0 and json.loads(output)["certified_token"] == 2
    change = context([3, 1, "3", 0], intervals)  # reference argmax is token 0
    code, output = _cli("formal", "check-greedy", change)
    assert code == 1 and output.startswith("certified_change")
    code, output = _cli("formal", "check-greedy", context([3, 3, 0, 0], _uniform("1")))
    assert code == 3 and "uncertified" in output
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert _cli("formal", "check-greedy", bad)[0] == 2
    out = tmp_path / "example"
    code, output = _cli("formal", "greedy-example", "--output", out)
    assert code == 0 and "trajectory certified (2 tokens)" in output
    assert sorted(p.name for p in out.iterdir()) == [
        "example.json",
        "insufficiency.json",
    ]
    assert _cli("formal", "greedy-example", "--output", out)[0] == 2
