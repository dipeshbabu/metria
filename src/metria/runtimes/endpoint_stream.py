"""Strict, bounded server-sent-event streaming for OpenAI-compatible completions.

One call sends ``stream: true`` and reads ``data:`` events until ``[DONE]``,
recording when each event arrives on the client's monotonic clock. Timing is
per *event* (chunk): servers may coalesce several tokens into one event, so
event gaps are never reported as token timing. Native per-event token counts
are kept only when the server returns ``token_ids``.

Failure handling:

* HTTP errors and transport failures *before the response headers arrive*
  are retried with the connection's bounded policy. Once headers arrive the
  server has accepted the request, so any later failure is final (retrying
  could serve the request twice).
* Malformed events, oversized lines or bodies, a stream that ends without
  ``[DONE]``, and the overall deadline each end the request with a typed
  error. Error messages never contain the URL, key or response text.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .endpoint_http import _RETRY_STATUS, EndpointConnection

MAX_STREAM_BYTES = 16 * 1024 * 1024
MAX_LINE_BYTES = 1024 * 1024
MAX_EVENTS = 100_000
ERRORS = frozenset(
    {"http_status", "transport", "deadline", "malformed", "oversized", "partial"}
)


class _StreamFailure(Exception):
    def __init__(self, kind: str, *, received: bool) -> None:
        super().__init__(kind)
        self.kind = kind
        self.received = received


@dataclass
class StreamResult:
    """Client-observed timing of one streamed completion."""

    ok: bool
    error: str | None = None
    status: int | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    first_event_s: float | None = None
    end_s: float | None = None
    event_offsets_s: list[float] = field(default_factory=list)
    token_ids: list[int] | None = None
    finish_reason: str | None = None

    def summary(self) -> dict[str, Any]:
        """Bounded evidence row: no text, no URL, no per-token content."""

        gaps = [
            later - earlier
            for earlier, later in zip(
                self.event_offsets_s, self.event_offsets_s[1:], strict=False
            )
        ]
        return {
            "ok": self.ok,
            "error": self.error,
            "status": self.status,
            "attempts": len(self.attempts),
            "first_event_seconds": self.first_event_s,
            "end_seconds": self.end_s,
            "events": len(self.event_offsets_s),
            "max_event_gap_seconds": max(gaps) if gaps else None,
            "completion_tokens": None
            if self.token_ids is None
            else len(self.token_ids),
            "finish_reason": self.finish_reason,
        }


def _event(payload: bytes) -> tuple[bool, list[int] | None, str | None] | None:
    """Parse one ``data:`` payload; return None for ``[DONE]``.

    Returns (has_output, token_ids, finish_reason).
    """

    if payload.strip() == b"[DONE]":
        return None
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        raise _StreamFailure("malformed", received=True) from None
    choices = data.get("choices") if isinstance(data, Mapping) else None
    if not isinstance(choices, list) or len(choices) != 1:
        raise _StreamFailure("malformed", received=True)
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise _StreamFailure("malformed", received=True)
    text = choice.get("text", "")
    if not isinstance(text, str):
        raise _StreamFailure("malformed", received=True)
    tokens = choice.get("token_ids")
    if tokens is not None and (
        not isinstance(tokens, list)
        or any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in tokens)
    ):
        raise _StreamFailure("malformed", received=True)
    finish = choice.get("finish_reason")
    if finish is not None and not isinstance(finish, str):
        raise _StreamFailure("malformed", received=True)
    return bool(text) or bool(tokens), tokens, finish


class _Reader:
    """Accumulates one stream's events against a deadline and byte budget."""

    def __init__(self, started_ns: int, deadline_ns: int) -> None:
        self.started_ns = started_ns
        self.deadline_ns = deadline_ns
        self.received = 0
        self.result = StreamResult(ok=False)
        self.tokens: list[int] = []
        self.native_tokens = True
        self.done = False

    def line(self, raw: bytes) -> None:
        now = time.perf_counter_ns()
        self.received += len(raw)
        if now > self.deadline_ns:
            raise _StreamFailure("deadline", received=True)
        if len(raw) > MAX_LINE_BYTES or self.received > MAX_STREAM_BYTES:
            raise _StreamFailure("oversized", received=True)
        line = raw.rstrip(b"\r\n")
        if self.done:
            if line.strip():
                raise _StreamFailure("malformed", received=True)
            return
        if not line or line.startswith(b":"):
            return  # event separator or SSE comment
        name, _, value = line.partition(b":")
        if name in {b"event", b"id", b"retry"}:
            return
        if name != b"data":
            raise _StreamFailure("malformed", received=True)
        parsed = _event(value[1:] if value.startswith(b" ") else value)
        if parsed is None:
            self.done = True
            self.result.end_s = (now - self.started_ns) / 1e9
            return
        has_output, tokens, finish = parsed
        if len(self.result.event_offsets_s) >= MAX_EVENTS:
            raise _StreamFailure("oversized", received=True)
        offset = (now - self.started_ns) / 1e9
        if has_output:
            self.result.event_offsets_s.append(offset)
            if self.result.first_event_s is None:
                self.result.first_event_s = offset
        if tokens is None:
            self.native_tokens = self.native_tokens and not has_output
        else:
            self.tokens.extend(tokens)
        if finish is not None:
            self.result.finish_reason = finish


def _socket(response: Any) -> Any:
    """The response's socket, when the standard library exposes it."""

    raw = getattr(getattr(response, "fp", None), "raw", None)
    return getattr(raw, "_sock", None)


def _readline(response: Any, reader: _Reader, sock: Any) -> bytes:
    """Read one line, never waiting past the request's overall deadline.

    The socket timeout is reset to the time remaining before every read, so a
    slow or stalled server cannot stretch the request beyond its deadline.
    """

    remaining = (reader.deadline_ns - time.perf_counter_ns()) / 1e9
    if remaining <= 0:
        raise _StreamFailure("deadline", received=True)
    if sock is not None:
        sock.settimeout(remaining)
    try:
        return bytes(response.readline(MAX_LINE_BYTES + 1))
    except TimeoutError:
        raise _StreamFailure("deadline", received=True) from None
    except (OSError, http.client.HTTPException):
        raise _StreamFailure("transport", received=True) from None


def _read_stream(response: Any, reader: _Reader) -> None:
    sock = _socket(response)
    while not reader.done:
        raw = _readline(response, reader, sock)
        if not raw:
            raise _StreamFailure("partial", received=True)
        reader.line(raw)
    # Drain to EOF within the deadline so the connection closes cleanly;
    # anything but blank lines after [DONE] is malformed.
    while True:
        try:
            raw = _readline(response, reader, sock)
        except _StreamFailure:
            return
        if not raw:
            return
        reader.line(raw)


def _attempt(
    connection: EndpointConnection,
    data: bytes,
    headers: dict[str, str],
    deadline_ns: int,
) -> tuple[int, _Reader | None, _StreamFailure | None]:
    started = time.perf_counter_ns()
    reader = _Reader(started, deadline_ns)
    remaining = max((deadline_ns - started) / 1e9, 0.001)
    request = urllib.request.Request(
        connection._url("/v1/completions"), data=data, headers=headers, method="POST"
    )
    status = 0
    try:
        with connection.opener().open(
            request, timeout=min(connection.timeout_s, remaining)
        ) as response:
            status = response.status
            _read_stream(response, reader)
    except urllib.error.HTTPError as exc:
        exc.close()
        return exc.code, None, _StreamFailure("http_status", received=False)
    except _StreamFailure as failure:
        # Response headers arrived, so the server accepted the request. Any
        # later failure is final, even if no body byte reached the client (a
        # connection reset can discard unread bytes): retrying could serve
        # the same request twice.
        failure.received = True
        return status, reader, failure
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        return 0, None, _StreamFailure("transport", received=False)
    return status, reader, None


def stream_completion(
    connection: EndpointConnection, body: Mapping[str, Any]
) -> StreamResult:
    """Stream one completion with bounded retries before the first byte."""

    data = json.dumps({**body, "stream": True}).encode()
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if connection.api_key is not None:
        headers["Authorization"] = f"Bearer {connection.api_key}"
    deadline_ns = time.perf_counter_ns() + int(connection.timeout_s * 1e9)
    attempts: list[dict[str, Any]] = []
    for attempt in range(connection.max_retries + 1):
        status, reader, failure = _attempt(connection, data, headers, deadline_ns)
        attempts.append({"attempt": attempt, "status": status})
        if failure is None and reader is not None:
            result = reader.result
            result.ok, result.status, result.attempts = True, status, attempts
            result.token_ids = reader.tokens if reader.native_tokens else None
            return result
        assert failure is not None
        retryable = (
            not failure.received
            and status in _RETRY_STATUS
            and attempt < connection.max_retries
            and time.perf_counter_ns() < deadline_ns
        )
        if not retryable:
            result = reader.result if reader is not None else StreamResult(ok=False)
            result.ok, result.error, result.status = False, failure.kind, status
            result.attempts = attempts
            result.token_ids = None
            return result
        from . import endpoint_http

        endpoint_http._backoff(min(0.5 * 2**attempt, 8.0))
    raise AssertionError("unreachable")  # pragma: no cover
