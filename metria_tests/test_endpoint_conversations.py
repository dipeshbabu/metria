"""Multi-turn request contracts and per-request settings for endpoints (#246)."""

from __future__ import annotations

import hashlib
import json

import pytest
from metria_tests.test_endpoint_verify import _verify, servers  # noqa: F401

from metria.measurements import endpoint_requests as er
from metria.policies import PolicyCriterion, VerificationPolicy
from metria.preparation_endpoint import prepare_endpoint_recipe
from metria.runtimes import endpoint_chat

TEMPLATE = (
    "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)
CONVERSATION = [
    {"role": "system", "content": "Answer in JSON."},
    {"role": "user", "content": "Name a colour."},
    {"role": "assistant", "content": '{"colour": "red"}'},
    {"role": "user", "content": "Another?"},
]


@pytest.mark.parametrize(
    ("messages", "match"),
    [
        ("hi", "array of turns"),
        ([], "1-64 turns"),
        ([{"role": "user", "content": "x"}] * 65, "1-64 turns"),
        (["hi"], "must be an object"),
        ([{"role": "user", "content": "x", "tools": []}], "tool definitions"),
        ([{"role": "user", "content": "x", "name": "bob"}], "named participants"),
        ([{"role": "assistant", "content": "", "tool_calls": []}], "tool calls"),
        ([{"role": "tool", "content": "42"}], "tool results"),
        ([{"role": "user", "content": [{"type": "image_url"}]}], "multimodal"),
        ([{"role": "user", "content": "x", "extra": 1}], "exactly role and content"),
        ([{"role": "developer", "content": "x"}], "system, user or assistant"),
        (
            [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}],
            "come first",
        ),
        (
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
            "end with a user",
        ),
        ([{"role": "user", "content": "x" * 32_769}], "exceeds"),
        ([{"role": "user", "content": "x" * 30_000}] * 5, "exceed"),
    ],
)
def test_unsupported_or_malformed_conversations_fail_preflight(messages, match):
    with pytest.raises(ValueError, match=match):
        er.validate_messages(messages, "prompt[0]")


def test_encode_decode_round_trip_and_plain_prompts():
    encoded = er.encode(CONVERSATION + [{"role": "user", "content": "naïve ✓"}][:0])
    assert er.decode(encoded) == CONVERSATION
    assert er.decode("plain prompt") is None
    assert er.encode(CONVERSATION) == er.encode([dict(m) for m in CONVERSATION])
    with pytest.raises(ValueError):
        er.decode(er.MESSAGES_PREFIX + json.dumps([{"role": "tool", "content": "x"}]))


@pytest.mark.parametrize(
    ("generation", "match"),
    [
        ([], "must be an object"),
        ({"repetition_penalty": 1.1}, "would not reach the server"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": True}, "max_tokens"),
        ({"temperature": 3}, "temperature"),
        ({"top_p": 0}, "top_p"),
        ({"seed": 1.5}, "seed"),
        ({"stop": "x"}, "stop"),
        ({"stop": ["x"] * 5}, "stop"),
        ({"stop": [""]}, "stop"),
    ],
)
def test_per_request_settings_are_validated_not_dropped(generation, match):
    with pytest.raises(ValueError, match=match):
        er.validate_generation(generation, "prompt[0]")


def test_normalize_encodes_conversations_and_keeps_legacy_rows():
    config = {
        "prompts": (
            {"id": "a", "prompt": "plain", "category": "c"},
            {"id": "b", "messages": CONVERSATION, "generation": {"max_tokens": 2}},
        ),
        "measured_trials": 1,
    }
    normalized = er.normalize(config)
    assert normalized["prompts"][0] == {"id": "a", "prompt": "plain", "category": "c"}
    assert er.decode(normalized["prompts"][1]["prompt"]) == CONVERSATION
    assert "messages" not in normalized["prompts"][1]
    assert er.has_conversations(config) and er.has_conversations(normalized)
    assert not er.has_conversations({"prompts": [{"id": "a", "prompt": "x"}]})
    with pytest.raises(ValueError, match="either prompt or messages"):
        er.normalize(
            {"prompts": [{"id": "x", "prompt": "p", "messages": CONVERSATION}]}
        )


def _pin_template(directory):
    raw = json.dumps({"chat_template": TEMPLATE, "bos_token": "<s>"}).encode()
    (directory / "tokenizer_config.json").write_bytes(raw)
    return raw


def test_real_template_renders_every_turn(tmp_path):
    pytest.importorskip("jinja2")
    raw = _pin_template(tmp_path)
    chat = endpoint_chat.ChatTemplate(
        str(tmp_path), {"tokenizer_config.json": hashlib.sha256(raw).hexdigest()}
    )
    assert chat.render(er.encode(CONVERSATION)) == (
        "<system>Answer in JSON.</system><user>Name a colour.</user>"
        '<assistant>{"colour": "red"}</assistant><user>Another?</user><assistant>'
    )
    assert chat.render("hi") == "<user>hi</user><assistant>"


def _recipe(tmp_path, prompts, *, chat_template=True):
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
        policy=VerificationPolicy(
            (PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),)
        ),
        max_tokens=3,
        measured_trials=1,
        chat_template=chat_template,
    )


CHECK = [{"id": "a", "kind": "nonempty"}]


def test_conversations_reach_both_servers_as_identical_rendered_tokens(
    servers,  # noqa: F811
    tmp_path,
):
    pytest.importorskip("jinja2")
    _pin_template(tmp_path / "tok")
    prompts = [
        {"id": "multi", "messages": CONVERSATION, "checks": CHECK, "category": "json"},
        {
            "id": "short",
            "messages": [{"role": "user", "content": "Hi"}],
            "checks": CHECK,
            "generation": {"max_tokens": 2},
        },
        {"id": "legacy", "prompt": "plain text", "checks": CHECK},
    ]
    result = _verify(_recipe(tmp_path, prompts), tmp_path / "out")
    assert result.manifest["verdict"] == "PASS", result.manifest["records"]
    reference, candidate = servers
    sent = [body for body in reference.bodies if not body.get("stream")]
    assert [body["prompt"] for body in sent] == [
        body["prompt"] for body in candidate.bodies if not body.get("stream")
    ]
    rendered = "".join(chr(token) for token in sent[0]["prompt"])
    assert rendered.startswith("<system>Answer in JSON.</system>")
    assert rendered.endswith("<user>Another?</user><assistant>")
    assert sent[1]["max_tokens"] == 2 and sent[0]["max_tokens"] == 3
    assert (
        "".join(chr(t) for t in sent[2]["prompt"])
        == "<user>plain text</user><assistant>"
    )


def test_conversations_require_local_template_rendering(servers, tmp_path):  # noqa: F811
    prompts = [{"id": "multi", "messages": CONVERSATION, "checks": CHECK}]
    with pytest.raises(ValueError, match="--chat-template"):
        _recipe(tmp_path, prompts, chat_template=False)


def test_unsupported_requests_fail_at_preparation(servers, tmp_path):  # noqa: F811
    _pin_template(tmp_path / "tok")
    tool = [
        {"id": "t", "messages": [{"role": "tool", "content": "1"}], "checks": CHECK}
    ]
    with pytest.raises(ValueError, match="tool results"):
        _recipe(tmp_path, tool)
    drift = [{"id": "d", "prompt": "x", "checks": CHECK, "generation": {"min_p": 0.1}}]
    with pytest.raises(ValueError, match="would not reach the server"):
        _recipe(tmp_path, drift)
