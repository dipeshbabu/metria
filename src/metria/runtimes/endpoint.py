"""OpenAI-compatible HTTP endpoint adapter for already-running inference servers.

Metria does not launch the server. Prompts are tokenized locally with a
hash-pinned tokenizer and sent as token IDs, so the server's own tokenization
and chat template cannot silently change the request. Token IDs and top-k
logprobs come from the response; latency is measured on the client clock and
therefore includes the network. Server identity is out of scope here (see the
endpoint identity work): this module records only what Metria itself
observed, plus safe endpoint fields.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..identity import SupportLevel
from ..models import RunSpec
from ..protocols import (
    CaptureRequest,
    InferenceBatch,
    InferenceRequest,
    RuntimeSession,
    SupportReport,
)
from .endpoint_collector import CollectorSession, validate_collector
from .endpoint_http import (
    EndpointConnection,
    _env_name,
    bounded_retries,
    bounded_timeout,
)
from .endpoint_identity import (
    TokenizerCheck,
    check_declared,
    collect_claims,
    identity_evidence,
    validate_declared,
)
from .vllm_logprobs import TOP_LOGPROBS_CAPTURE, TOP_LOGPROBS_K

RUNTIME_NAME = "openai_endpoint"
# Flavors whose completion API returns token IDs and logprobs keyed by ID.
TOKEN_FLAVORS = frozenset({"vllm"})
FLAVORS = TOKEN_FLAVORS | {"generic"}
_RUNTIME_KEYS = frozenset(
    {"name", "flavor", "base_url_env", "api_key_env", "timeout_s", "max_retries"}
)
_DECODE_KEYS = ("max_tokens", "temperature", "seed", "top_p", "stop")
_TOKENIZER_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    }
)


def tokenizer_pins(value: Any) -> dict[str, str]:
    """Validate a tokenizer-only file-to-SHA-256 manifest."""

    if (
        not isinstance(value, Mapping)
        or "tokenizer.json" not in value
        or set(value) - _TOKENIZER_FILES
    ):
        raise ValueError(
            "model.tokenizer_files must pin tokenizer.json and only known "
            "tokenizer files: " + ", ".join(sorted(_TOKENIZER_FILES))
        )
    for digest in value.values():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or set(digest) - set("0123456789abcdef")
        ):
            raise ValueError("tokenizer file pins must be lowercase SHA-256 digests")
    return dict(value)


def _runtime(spec: RunSpec) -> dict[str, Any]:
    runtime = dict(spec.runtime)
    if runtime.get("name") != RUNTIME_NAME:
        raise ValueError(f"runtime.name must be {RUNTIME_NAME!r}")
    if unknown := set(runtime) - _RUNTIME_KEYS - {"declared", "collector"}:
        raise ValueError(
            "unsupported endpoint runtime fields: " + ", ".join(sorted(unknown))
        )
    if runtime.get("flavor") not in FLAVORS:
        raise ValueError("runtime.flavor must be one of: " + ", ".join(sorted(FLAVORS)))
    _env_name(runtime.get("base_url_env"), "base_url_env")
    if runtime.get("api_key_env") is not None:
        _env_name(runtime["api_key_env"], "api_key_env")
    return {
        "name": RUNTIME_NAME,
        "flavor": runtime["flavor"],
        "base_url_env": runtime["base_url_env"],
        "api_key_env": runtime.get("api_key_env"),
        "timeout_s": bounded_timeout(runtime.get("timeout_s", 120)),
        "max_retries": bounded_retries(runtime.get("max_retries", 2)),
    }


def _model(spec: RunSpec, flavor: str) -> dict[str, Any]:
    model = spec.model
    if not isinstance(model.get("id"), str) or not model["id"]:
        raise ValueError("endpoint runs require model.id as served by the endpoint")
    if flavor not in TOKEN_FLAVORS:
        return {"id": model["id"]}
    if not isinstance(model.get("tokenizer_path"), str):
        raise ValueError(
            "token-ID endpoints require model.tokenizer_path and model.tokenizer_files"
        )
    files = tokenizer_pins(model.get("tokenizer_files"))
    return {
        "id": model["id"],
        "tokenizer_path": model["tokenizer_path"],
        "tokenizer_files": files,
    }


def _chat_requested(spec: RunSpec, flavor: str) -> bool:
    chat = spec.scenario.get("chat_template", False)
    if not isinstance(chat, bool):
        raise ValueError("scenario.chat_template must be a boolean")
    if chat and flavor not in TOKEN_FLAVORS:
        raise ValueError(
            "chat templates are rendered locally for token-ID flavors only"
        )
    if chat and "tokenizer_config.json" not in spec.model.get("tokenizer_files", {}):
        raise ValueError(
            "scenario.chat_template requires a pinned tokenizer_config.json"
        )
    return chat


def _decode(scenario: Mapping[str, Any]) -> dict[str, Any]:
    result = {key: scenario[key] for key in _DECODE_KEYS if key in scenario}
    tokens = result.get("max_tokens")
    if (
        isinstance(tokens, bool)
        or not isinstance(tokens, int)
        or not 1 <= tokens <= 32768
    ):
        raise ValueError("scenario.max_tokens must be an integer from 1 to 32768")
    return result


def load_tokenizer(path: str, files: Mapping[str, str]) -> Callable[..., list[int]]:
    """Verify the pinned tokenizer files, then load ``tokenizer.json`` lazily."""

    import hashlib
    from pathlib import Path

    root = Path(path).expanduser().resolve()
    for name, digest in tokenizer_pins(files).items():
        hasher = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                hasher.update(chunk)
        if hasher.hexdigest() != digest:
            raise RuntimeError(f"pinned tokenizer file {name} does not match")
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "token-ID endpoints need the 'tokenizers' package to tokenize prompts locally"
        ) from exc
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))

    def encode(text: str, special: bool = True) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=special).ids)

    return encode


def _token_id(key: Any) -> int:
    if not isinstance(key, str) or not key.startswith("token_id:"):
        raise RuntimeError("endpoint logprobs are not keyed by token ID")
    value = key.removeprefix("token_id:")
    if not value.isdigit():
        raise RuntimeError("endpoint logprob token ID is malformed")
    return int(value)


def _top_logprobs(
    choice: Mapping[str, Any], steps: int
) -> tuple[tuple[tuple[int, float], ...], ...]:
    """Keep exactly the K most likely tokens per step, highest first."""

    logprobs = choice.get("logprobs")
    rows = logprobs.get("top_logprobs") if isinstance(logprobs, Mapping) else None
    if not isinstance(rows, list) or len(rows) != steps:
        raise RuntimeError(
            "endpoint did not return top logprobs for every generated token"
        )
    result = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise RuntimeError("endpoint top-logprob step is malformed")
        pairs = []
        for key, value in row.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value > 0
            ):
                raise RuntimeError("endpoint logprobs must be finite and <= 0")
            pairs.append((_token_id(key), float(value)))
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        if len(pairs) < TOP_LOGPROBS_K:
            raise RuntimeError(
                "endpoint returned fewer than the requested top-k logprobs"
            )
        result.append(tuple(pairs[:TOP_LOGPROBS_K]))
    return tuple(result)


def _prompt_distribution(row: Any, top_k: int) -> dict[int, float]:
    """One ``prompt_logprobs`` position: token ID -> finite log probability."""

    if not isinstance(row, Mapping) or not row:
        raise RuntimeError("endpoint prompt log-probability position is malformed")
    result: dict[int, float] = {}
    for key, entry in row.items():
        value = entry.get("logprob") if isinstance(entry, Mapping) else entry
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value > 0
        ):
            raise RuntimeError(
                "endpoint prompt log probabilities must be finite and <= 0"
            )
        text = key.removeprefix("token_id:") if isinstance(key, str) else ""
        if not text.isdigit():
            raise RuntimeError(
                "endpoint prompt log probabilities are not keyed by token ID"
            )
        result[int(text)] = float(value)
    if len(result) < top_k:
        raise RuntimeError(
            "endpoint returned fewer than the requested top-k prompt log probabilities"
        )
    return result


def _choice(payload: Any) -> Mapping[str, Any]:
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], Mapping)
    ):
        raise RuntimeError("endpoint completion response must contain one choice")
    if not isinstance(choices[0].get("text"), str):
        raise RuntimeError("endpoint completion text is missing")
    return choices[0]


def _token_ids(choice: Mapping[str, Any], prompt_ids: Sequence[int]) -> tuple[int, ...]:
    tokens = choice.get("token_ids")
    if not isinstance(tokens, list) or any(
        isinstance(token, bool) or not isinstance(token, int) or token < 0
        for token in tokens
    ):
        raise RuntimeError("endpoint did not return generated token IDs")
    echoed = choice.get("prompt_token_ids")
    if echoed is not None and list(echoed) != list(prompt_ids):
        raise RuntimeError(
            "endpoint prompt token IDs differ from the locally tokenized prompt"
        )
    return tuple(tokens)


@dataclass
class EndpointSession:
    """One run's view of a remote server; ``close`` does not stop the server."""

    connection: EndpointConnection
    resolved: Mapping[str, Any]
    tokenize: Callable[..., list[int]] | None
    claims: dict[str, dict[str, Any]] = field(default_factory=dict)
    tokenizer_check: TokenizerCheck | None = None
    invocations: list[dict[str, Any]] = field(default_factory=list)
    concurrent_invocations: list[dict[str, Any]] = field(default_factory=list)
    streaming_invocations: list[dict[str, Any]] = field(default_factory=list)
    scheduled_invocations: list[dict[str, Any]] = field(default_factory=list)
    fixed_context_invocations: list[dict[str, Any]] = field(default_factory=list)
    chat: Any = None
    collector: CollectorSession | None = None

    def _prompt_ids(self, prompt: str) -> tuple[str, list[int], bool]:
        """Return the text sent for tokenization, its IDs and the special flag."""

        assert self.tokenize is not None
        if self.chat is None:
            return prompt, self.tokenize(prompt), True
        rendered = self.chat.render(prompt)
        # The template already wrote any BOS/EOS text; do not add them again.
        return rendered, self.tokenize(rendered, special=False), False

    def _body(
        self, request: InferenceRequest, distributions: bool
    ) -> tuple[dict[str, Any], list[int] | None]:
        decode = {**self.resolved["decode"]}
        decode.update(
            {
                key: request.generation[key]
                for key in _DECODE_KEYS
                if key in request.generation
            }
        )
        body: dict[str, Any] = {
            "model": self.resolved["model"]["id"],
            "stream": False,
            **decode,
        }
        if self.tokenize is None:
            body["prompt"] = request.prompt
            return body, None
        _, prompt_ids, _ = self._prompt_ids(request.prompt)
        body.update(prompt=prompt_ids, return_token_ids=True)
        if distributions:
            body.update(logprobs=TOP_LOGPROBS_K, return_tokens_as_token_ids=True)
        return body, prompt_ids

    def infer(
        self,
        requests: Sequence[InferenceRequest],
        capture: Sequence[CaptureRequest] = (),
    ) -> InferenceBatch:
        kinds = {item.kind for item in capture}
        if kinds - {"token_ids", TOP_LOGPROBS_CAPTURE}:
            raise RuntimeError("unsupported endpoint capture requested")
        if kinds and self.tokenize is None:
            raise RuntimeError("this endpoint flavor cannot return token captures")
        distributions = TOP_LOGPROBS_CAPTURE in kinds
        start = len(self.invocations)
        outputs: list[str] = []
        tokens: list[tuple[int, ...]] = []
        tops: list[Any] = []
        for request in requests:
            body, prompt_ids = self._body(request, distributions)
            if self.tokenizer_check is not None and prompt_ids is not None:
                text, _, special = self._prompt_ids(request.prompt)
                self.tokenizer_check.check(text, prompt_ids, special=special)
            first_attempt = len(self.connection.attempts)
            payload, seconds = self.connection.request("POST", "/v1/completions", body)
            choice = _choice(payload)
            outputs.append(choice["text"])
            row: dict[str, Any] = {
                "seconds": seconds,
                "finish_reason": choice.get("finish_reason"),
                "attempts": [dict(a) for a in self.connection.attempts[first_attempt:]],
            }
            if prompt_ids is not None:
                generated = _token_ids(choice, prompt_ids)
                tokens.append(generated)
                row.update(
                    prompt_tokens=len(prompt_ids), completion_tokens=len(generated)
                )
                if distributions:
                    tops.append(_top_logprobs(choice, len(generated)))
                    row["top_logprobs"] = {
                        "top_k": TOP_LOGPROBS_K,
                        "mode": "server_reported",
                        "qualification": "staged",
                    }
            self.invocations.append(row)
        captures: dict[str, Any] = {}
        if "token_ids" in kinds:
            captures["token_ids"] = tokens
        if distributions:
            captures[TOP_LOGPROBS_CAPTURE] = tops
        return InferenceBatch(
            outputs=tuple(outputs),
            captures=captures,
            metadata={"invocations": tuple(self.invocations[start:])},
        )

    def _concurrent_one(
        self, prepared: tuple[dict[str, Any], list[int]]
    ) -> tuple[tuple[int, ...], dict[str, Any]]:
        body, prompt_ids = prepared
        # A private connection keeps each thread's attempt log separate.
        connection = dataclasses.replace(self.connection, attempts=[])
        started = time.perf_counter_ns()
        payload, seconds = connection.request("POST", "/v1/completions", body)
        finished = time.perf_counter_ns()
        generated = _token_ids(_choice(payload), prompt_ids)
        return generated, {
            "seconds": seconds,
            "started_ns": started,
            "finished_ns": finished,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(generated),
            "attempts": [dict(row) for row in connection.attempts],
        }

    def infer_concurrent(
        self, requests: Sequence[InferenceRequest], *, max_in_flight: int
    ) -> tuple[list[tuple[int, ...]], list[dict[str, Any]]]:
        """Send requests with up to ``max_in_flight`` outstanding; keep order."""

        if self.tokenize is None:
            raise RuntimeError("concurrent token capture needs a token-ID flavor")
        prepared = []
        for request in requests:
            body, prompt_ids = self._body(request, False)
            if prompt_ids is None:  # pragma: no cover - guarded above
                raise RuntimeError("concurrent requests require token-ID prompts")
            prepared.append((body, prompt_ids))
        # Build the opener (and TLS context) once; thread copies share it.
        self.connection.opener()
        with ThreadPoolExecutor(max_workers=max_in_flight) as pool:
            results = list(pool.map(self._concurrent_one, prepared))
        origin = min((row["started_ns"] for _, row in results), default=0)
        rows = []
        for _, row in results:
            started, finished = row.pop("started_ns"), row.pop("finished_ns")
            row["start_offset_seconds"] = (started - origin) / 1_000_000_000
            row["end_offset_seconds"] = (finished - origin) / 1_000_000_000
            rows.append(row)
        self.concurrent_invocations.extend(rows)
        return [tokens for tokens, _ in results], rows

    def infer_timed(
        self, request: InferenceRequest
    ) -> tuple[tuple[int, ...], dict[str, Any]]:
        """One request on a private connection, for an arrival schedule.

        Safe to call from several threads; each call is logged separately from
        the sequential and concurrent passes.
        """

        if self.tokenize is None:
            raise RuntimeError("scheduled arrivals need a token-ID flavor")
        body, prompt_ids = self._body(request, False)
        if prompt_ids is None:  # pragma: no cover - guarded above
            raise RuntimeError("scheduled arrivals require token-ID prompts")
        tokens, row = self._concurrent_one((body, prompt_ids))
        row.pop("started_ns", None)
        row.pop("finished_ns", None)
        self.scheduled_invocations.append(dict(row))
        return tokens, row

    def infer_stream(
        self, request: InferenceRequest
    ) -> tuple[dict[str, Any], list[int] | None]:
        """Stream one completion; return its timing summary and native tokens."""

        from .endpoint_stream import stream_completion

        body, _ = self._body(request, False)
        result = stream_completion(self.connection, body)
        summary = result.summary()
        self.streaming_invocations.append(summary)
        return summary, result.token_ids

    def score_context(
        self, request: InferenceRequest, continuation: Sequence[int], top_k: int
    ) -> tuple[list[int], list[dict[int, float]]]:
        """Top-k prompt log probabilities at each continuation position.

        Sends ``prompt + continuation`` token IDs with ``prompt_logprobs``;
        position ``i`` of the reply is the distribution that predicted token
        ``i`` from the tokens before it, so both runs condition on identical
        contexts. Each scored position must include its conditioning token.
        """

        if self.tokenize is None:
            raise RuntimeError("fixed-context scoring needs a token-ID flavor")
        _, prompt_ids, _ = self._prompt_ids(request.prompt)
        context = [*prompt_ids, *continuation]
        body = {
            "model": self.resolved["model"]["id"],
            "prompt": context,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": top_k,
            "stream": False,
        }
        first_attempt = len(self.connection.attempts)
        payload, seconds = self.connection.request("POST", "/v1/completions", body)
        rows = _choice(payload).get("prompt_logprobs")
        if not isinstance(rows, list) or len(rows) != len(context):
            raise RuntimeError(
                "endpoint did not return prompt log probabilities for every position"
            )
        distributions = []
        for position in range(len(prompt_ids), len(context)):
            dist = _prompt_distribution(rows[position], top_k)
            if context[position] not in dist:
                raise RuntimeError(
                    f"prompt log probabilities at position {position} omit the "
                    "conditioning token"
                )
            distributions.append(dist)
        self.fixed_context_invocations.append(
            {
                "seconds": seconds,
                "prompt_tokens": len(prompt_ids),
                "context_tokens": len(context),
                "attempts": [dict(a) for a in self.connection.attempts[first_attempt:]],
            }
        )
        return prompt_ids, distributions

    def reset(self, scope: str = "measurement") -> None:
        if scope != "measurement":
            raise RuntimeError(f"an endpoint session cannot reset {scope!r}")

    def close(self) -> None:
        """Nothing to release: the server's lifecycle is outside Metria."""


class EndpointAdapter:
    """Adapter for an OpenAI-compatible completions endpoint Metria does not own."""

    name = RUNTIME_NAME

    def probe(self, spec: RunSpec, environment: Mapping[str, Any]) -> SupportReport:
        del environment
        try:
            runtime = _runtime(spec)
            _model(spec, runtime["flavor"])
            _decode(spec.scenario)
            EndpointConnection.from_environment(
                runtime["base_url_env"],
                runtime["api_key_env"],
                timeout_s=runtime["timeout_s"],
                max_retries=runtime["max_retries"],
            )
        except ValueError as exc:
            return SupportReport(SupportLevel.UNSUPPORTED, reasons=(str(exc),))
        return SupportReport(
            SupportLevel.SUPPORTED,
            evidence={
                "flavor": runtime["flavor"],
                "network": "client_side_timing_includes_network",
            },
        )

    def probe_captures(
        self,
        spec: RunSpec,
        environment: Mapping[str, Any],
        capture: Sequence[CaptureRequest],
    ) -> SupportReport:
        del environment
        flavor = spec.runtime.get("flavor")
        kinds = {item.kind for item in capture}
        unknown = kinds - {"token_ids", TOP_LOGPROBS_CAPTURE}
        if unknown or (kinds and flavor not in TOKEN_FLAVORS):
            return SupportReport(
                SupportLevel.UNSUPPORTED,
                reasons=(
                    f"endpoint flavor {flavor!r} cannot provide: {', '.join(sorted(kinds))}",
                ),
            )
        if TOP_LOGPROBS_CAPTURE in kinds:
            return SupportReport(
                SupportLevel.EXPERIMENTAL,
                reasons=(
                    "server-reported top-k logprobs are staged pending qualification",
                ),
                evidence={"top_k": TOP_LOGPROBS_K},
            )
        return SupportReport(SupportLevel.SUPPORTED)

    def resolve(self, spec: RunSpec, environment: Mapping[str, Any]) -> dict[str, Any]:
        del environment
        runtime = _runtime(spec)
        return {
            "runtime": runtime,
            "model": _model(spec, runtime["flavor"]),
            "decode": _decode(spec.scenario),
            "declared": validate_declared(spec.runtime.get("declared")),
            "chat_template": _chat_requested(spec, runtime["flavor"]),
            "collector": validate_collector(spec.runtime.get("collector")),
        }

    def launch(
        self, resolved: Mapping[str, Any], environment: Mapping[str, Any]
    ) -> EndpointSession:
        del environment
        runtime = resolved["runtime"]
        connection = EndpointConnection.from_environment(
            runtime["base_url_env"],
            runtime["api_key_env"],
            timeout_s=runtime["timeout_s"],
            max_retries=runtime["max_retries"],
        )
        model = resolved["model"]
        tokenize = None
        if runtime["flavor"] in TOKEN_FLAVORS:
            tokenize = load_tokenizer(model["tokenizer_path"], model["tokenizer_files"])
        claims = collect_claims(connection, runtime["flavor"], model["id"])
        check_declared(resolved["declared"], claims)
        check = TokenizerCheck(connection, model["id"]) if tokenize else None
        session = EndpointSession(connection, resolved, tokenize, claims, check)
        if resolved.get("chat_template"):
            from .endpoint_chat import ChatTemplate

            session.chat = ChatTemplate(
                model["tokenizer_path"], model["tokenizer_files"]
            )
        if resolved.get("collector"):
            session.collector = CollectorSession(
                resolved["collector"], runtime["timeout_s"]
            )
            session.collector.snapshot("before")
        return session

    def observe(self, session: RuntimeSession) -> dict[str, Any]:
        if not isinstance(session, EndpointSession):
            raise TypeError("EndpointAdapter can observe only its own sessions")
        runtime = session.resolved["runtime"]
        try:
            after: dict[str, Any] | None = collect_claims(
                session.connection, runtime["flavor"], session.resolved["model"]["id"]
            )
        except (RuntimeError, ValueError):
            after = None
        endpoint = session.connection.identity()
        collector: dict[str, Any] = {}
        if session.collector is not None:
            session.collector.snapshot("after")
            compared, receipts = session.collector.observed()
            collector = {"collector": compared, "collector_receipts": receipts}
        tokenizer = (
            session.tokenizer_check.evidence() if session.tokenizer_check else None
        )
        return {
            "runtime": {"name": RUNTIME_NAME, "flavor": runtime["flavor"]},
            "identity": identity_evidence(
                session.claims,
                endpoint,
                tokenizer,
                session.chat.evidence() if session.chat is not None else None,
            ),
            "identity_authority": "claimed",
            "identity_snapshots": {
                "before": session.claims,
                "after": after,
                "stable": after == session.claims,
            },
            "declared": dict(session.resolved["declared"]),
            "endpoint": endpoint,
            "configured": {"decode": dict(session.resolved["decode"])},
            "invocations": [dict(row) for row in session.invocations],
            "streaming_invocations": [
                dict(row) for row in session.streaming_invocations
            ],
            "concurrent_invocations": [
                dict(row) for row in session.concurrent_invocations
            ],
            "scheduled_invocations": [
                dict(row) for row in session.scheduled_invocations
            ],
            **collector,
            **(
                {
                    "fixed_context_invocations": [
                        dict(row) for row in session.fixed_context_invocations
                    ]
                }
                if session.fixed_context_invocations
                else {}
            ),
        }
