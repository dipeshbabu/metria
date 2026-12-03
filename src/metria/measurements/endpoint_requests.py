"""Multi-turn request contracts and per-request settings for endpoint workloads.

A workload row may carry ``messages`` (ordered ``system``, ``user`` and
``assistant`` turns ending with a user turn) instead of ``prompt``. Metria
renders the whole conversation through the hash-pinned chat template and sends
token IDs, so both deployments receive byte-identical requests and template
authority stays with Metria. Native chat-completions replay (server-side
templating) is not part of this contract.

Capabilities Metria cannot reproduce exactly fail validation instead of being
silently dropped: tool definitions and tool turns, multimodal content parts,
named participants, response formats, and per-request settings outside the
supported decode keys. Tools are never executed.

Internally a conversation is carried as an encoded ``prompt`` string, so prompt
identity, digests, pairing and task checks cover every turn.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

MESSAGES_PREFIX = "\x1emetria.messages.v1\x1e"
ROLES = frozenset({"system", "user", "assistant"})
MAX_MESSAGES = 64
MAX_CONTENT_CHARS = 32_768
MAX_CONVERSATION_CHARS = 131_072
GENERATION_KEYS = frozenset({"max_tokens", "temperature", "top_p", "stop", "seed"})
_UNSUPPORTED = {
    "tools": "tool definitions",
    "tool_choice": "tool selection",
    "tool_calls": "tool calls",
    "tool_call_id": "tool results",
    "function_call": "function calls",
    "name": "named participants",
    "response_format": "response formats",
    "images": "multimodal input",
}


def _number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_messages(value: Any, where: str) -> list[dict[str, str]]:
    """Return plain ``{role, content}`` turns or raise a precise error."""

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{where}.messages must be an array of turns")
    if not 1 <= len(value) <= MAX_MESSAGES:
        raise ValueError(f"{where}.messages must have 1-{MAX_MESSAGES} turns")
    turns = []
    total = 0
    for index, turn in enumerate(value):
        label = f"{where}.messages[{index}]"
        if not isinstance(turn, Mapping):
            raise ValueError(f"{label} must be an object")
        for key in turn:
            if key in _UNSUPPORTED:
                raise ValueError(
                    f"{label}: {_UNSUPPORTED[key]} are not supported; "
                    "exclude this request from the workload"
                )
        if set(turn) != {"role", "content"}:
            raise ValueError(f"{label} must have exactly role and content")
        role, content = turn["role"], turn["content"]
        if role == "tool":
            raise ValueError(f"{label}: tool results are not supported")
        if role not in ROLES:
            raise ValueError(f"{label}.role must be system, user or assistant")
        if not isinstance(content, str):
            raise ValueError(
                f"{label}.content must be text; multimodal content parts are not supported"
            )
        if len(content) > MAX_CONTENT_CHARS:
            raise ValueError(f"{label}.content exceeds {MAX_CONTENT_CHARS} characters")
        if role == "system" and index != 0:
            raise ValueError(f"{label}: a system turn must come first")
        total += len(content)
        turns.append({"role": role, "content": content})
    if total > MAX_CONVERSATION_CHARS:
        raise ValueError(f"{where}.messages exceed {MAX_CONVERSATION_CHARS} characters")
    if turns[-1]["role"] != "user":
        raise ValueError(f"{where}.messages must end with a user turn")
    return turns


def encode(messages: Sequence[Mapping[str, str]]) -> str:
    return MESSAGES_PREFIX + json.dumps(
        [{"role": m["role"], "content": m["content"]} for m in messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def decode(prompt: str) -> list[dict[str, str]] | None:
    """The conversation carried by ``prompt``, or None for a plain prompt."""

    if not prompt.startswith(MESSAGES_PREFIX):
        return None
    value = json.loads(prompt[len(MESSAGES_PREFIX) :])
    return validate_messages(value, "encoded request")


def validate_generation(value: Any, where: str) -> dict[str, Any]:
    """Per-request settings: only keys every endpoint request honours."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{where}.generation must be an object")
    unknown = set(value) - GENERATION_KEYS
    if unknown:
        raise ValueError(
            f"{where}.generation has unsupported settings: "
            + ", ".join(sorted(unknown))
            + "; they would not reach the server"
        )
    result = dict(value)
    if "max_tokens" in result and (
        isinstance(result["max_tokens"], bool)
        or not isinstance(result["max_tokens"], int)
        or not 1 <= result["max_tokens"] <= 32768
    ):
        raise ValueError(f"{where}.generation.max_tokens must be 1-32768")
    if "temperature" in result and not (
        _number(result["temperature"]) and 0 <= result["temperature"] <= 2
    ):
        raise ValueError(f"{where}.generation.temperature must be 0-2")
    if "top_p" in result and not (
        _number(result["top_p"]) and 0 < result["top_p"] <= 1
    ):
        raise ValueError(f"{where}.generation.top_p must be in (0, 1]")
    if "seed" in result and (
        isinstance(result["seed"], bool) or not isinstance(result["seed"], int)
    ):
        raise ValueError(f"{where}.generation.seed must be an integer")
    stop = result.get("stop", [])
    if (
        isinstance(stop, (str, bytes))
        or not isinstance(stop, Sequence)
        or len(stop) > 4
        or not all(isinstance(item, str) and 0 < len(item) <= 32 for item in stop)
    ):
        raise ValueError(
            f"{where}.generation.stop must be at most 4 strings of 1-32 characters"
        )
    return result


def normalize(config: Mapping[str, Any]) -> dict[str, Any]:
    """Encode conversation rows as prompts and validate per-request settings."""

    prompts = config.get("prompts")
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
        return dict(config)
    rows = []
    for index, row in enumerate(prompts):
        if not isinstance(row, Mapping):
            rows.append(row)
            continue
        where = f"prompt[{index}]"
        item = dict(row)
        if "messages" in item:
            if "prompt" in item:
                raise ValueError(f"{where} takes either prompt or messages, not both")
            item["prompt"] = encode(validate_messages(item.pop("messages"), where))
        if "generation" in item:
            item["generation"] = validate_generation(item["generation"], where)
        rows.append(item)
    return {**config, "prompts": tuple(rows)}


def has_conversations(config: Mapping[str, Any]) -> bool:
    return any(
        isinstance(row, Mapping)
        and (
            "messages" in row
            or (
                isinstance(row.get("prompt"), str)
                and row["prompt"].startswith(MESSAGES_PREFIX)
            )
        )
        for row in config.get("prompts", ())
    )
