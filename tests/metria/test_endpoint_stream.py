"""Strict SSE streaming client: timing, coalescing, failures and retries (#243)."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from metria.runtimes import endpoint_http, endpoint_stream
from metria.runtimes.endpoint_http import EndpointConnection
from metria.runtimes.endpoint_stream import stream_completion


def _event(text="x", tokens=None, finish=None):
    choice = {"text": text, "finish_reason": finish}
    if tokens is not None:
        choice["token_ids"] = tokens
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


class Scripted:
    """Serves one scripted behaviour per request, in order."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"
            disable_nagle_algorithm = True

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((dict(self.headers), body))
                step = outer.script.pop(0)
                if isinstance(step, int):
                    self.send_response(step)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self._play(step)
                except (ConnectionError, OSError):
                    pass  # the client hung up, as some tests intend

            def _play(self, step):
                for part in step:
                    if part == "reset":
                        self.connection.setsockopt(
                            socket.SOL_SOCKET,
                            socket.SO_LINGER,
                            b"\x01\x00\x00\x00\x00\x00\x00\x00",
                        )
                        self.connection.close()
                        return
                    if isinstance(part, float):
                        time.sleep(part)
                        continue
                    self.wfile.write(part)
                    self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def connection(self, timeout=5.0, retries=2, key=None):
        return EndpointConnection(
            urllib.parse.urlsplit(self.url), key, timeout, retries
        )

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(endpoint_http, "_backoff", lambda seconds: None)
    servers = []

    def start(*script):
        server = Scripted(script)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.close()


def test_per_token_events_record_timing_and_native_tokens(serve):
    server = serve(
        [_event("a", [5]), 0.2, _event("b", [6]), _event("c", [7], "length"), DONE]
    )
    result = stream_completion(
        server.connection(key="secret"), {"prompt": [1], "max_tokens": 3}
    )
    assert result.ok and result.error is None and result.status == 200
    assert result.token_ids == [5, 6, 7]
    assert result.finish_reason == "length"
    assert len(result.event_offsets_s) == 3
    assert result.first_event_s <= result.event_offsets_s[1] <= result.end_s
    assert result.event_offsets_s[1] - result.first_event_s >= 0.1
    headers, body = server.requests[0]
    assert body["stream"] is True and headers["Authorization"] == "Bearer secret"
    summary = result.summary()
    assert summary["completion_tokens"] == 3 and summary["events"] == 3
    assert summary["max_event_gap_seconds"] >= 0.1
    assert set(summary) == {
        "ok",
        "error",
        "status",
        "attempts",
        "first_event_seconds",
        "end_seconds",
        "events",
        "max_event_gap_seconds",
        "completion_tokens",
        "finish_reason",
    }  # timing only: no text, URL or token content


def test_coalesced_events_keep_native_token_counts(serve):
    server = serve([_event("ab", [1, 2]), _event("cd", [3, 4], "stop"), DONE])
    result = stream_completion(server.connection(), {})
    assert result.token_ids == [1, 2, 3, 4]
    assert len(result.event_offsets_s) == 2  # events, not tokens


def test_text_only_streams_report_no_token_counts(serve):
    server = serve([_event("a"), _event("b", None, "stop"), DONE])
    result = stream_completion(server.connection(), {})
    assert result.ok and result.token_ids is None
    assert result.summary()["completion_tokens"] is None


def test_mixed_native_and_missing_tokens_are_not_counted(serve):
    server = serve([_event("a", [1]), _event("b"), DONE])
    assert stream_completion(server.connection(), {}).token_ids is None


def test_sse_comments_fields_crlf_and_empty_events_are_accepted(serve):
    server = serve(
        [
            b": keep-alive\r\n\r\n",
            b"event: completion\r\nid: 1\r\nretry: 10\r\n",
            b"data:"
            + json.dumps({"choices": [{"text": "", "token_ids": []}]}).encode()
            + b"\r\n\r\n",
            _event("z", [9], "stop"),
            DONE,
        ]
    )
    result = stream_completion(server.connection(), {})
    assert result.ok and result.token_ids == [9]
    assert len(result.event_offsets_s) == 1  # empty event is not output


@pytest.mark.parametrize(
    ("script", "error"),
    [
        ([_event("a", [1])], "partial"),
        ([_event("a", [1]), b"data: {not json}\n\n"], "malformed"),
        ([b"data: " + json.dumps({"choices": []}).encode() + b"\n\n"], "malformed"),
        (
            [b"data: " + json.dumps({"choices": [{"text": 3}]}).encode() + b"\n\n"],
            "malformed",
        ),
        (
            [
                b"data: "
                + json.dumps({"choices": [{"text": "a", "token_ids": [True]}]}).encode()
                + b"\n\n"
            ],
            "malformed",
        ),
        (
            [
                b"data: "
                + json.dumps({"choices": [{"text": "a", "token_ids": [-1]}]}).encode()
                + b"\n\n"
            ],
            "malformed",
        ),
        (
            [
                b"data: "
                + json.dumps({"choices": [{"text": "a", "finish_reason": 1}]}).encode()
                + b"\n\n"
            ],
            "malformed",
        ),
        ([b"data: " + json.dumps(["x"]).encode() + b"\n\n"], "malformed"),
        ([b"data: " + json.dumps({"choices": ["x"]}).encode() + b"\n\n"], "malformed"),
        ([b"bogus: 1\n\n"], "malformed"),
        ([_event("a", [1]), DONE, b"data: late\n\n"], "malformed"),
    ],
)
def test_broken_streams_fail_with_typed_errors_and_are_not_retried(
    serve, script, error
):
    server = serve(script, [_event("never", [1]), DONE])
    result = stream_completion(server.connection(), {})
    assert not result.ok and result.error == error
    assert result.token_ids is None
    assert len(result.attempts) == 1 and len(server.requests) == 1


def test_disconnect_mid_stream_is_final(serve):
    server = serve([_event("a", [1]), 0.05, "reset"], [_event("b", [2]), DONE])
    result = stream_completion(server.connection(), {})
    assert not result.ok and result.error in {"partial", "transport"}
    assert len(server.requests) == 1


def test_reset_after_headers_is_final_even_without_body_bytes(serve):
    # A reset can discard unread bytes; the accepted request must not be resent.
    # Pause so the client has parsed the headers before the reset; a reset
    # before headers arrive is (correctly) retried as a transport failure.
    server = serve([0.1, "reset"], [_event("b", [2]), DONE])
    result = stream_completion(server.connection(retries=3), {})
    assert not result.ok and result.error in {"transport", "partial"}
    assert len(server.requests) == 1 and len(result.attempts) == 1


def test_deadline_ends_a_slow_stream(serve):
    # The server stalls for 2 s; the 0.5 s deadline must cut the request short.
    # (Margins allow for slow first connections on Windows CI hosts.)
    server = serve([_event("a", [1]), 2.0, _event("b", [2]), DONE])
    started = time.perf_counter()
    result = stream_completion(server.connection(timeout=0.5, retries=3), {})
    assert time.perf_counter() - started < 1.5
    assert not result.ok and result.error == "deadline"
    assert len(server.requests) == 1


def test_deadline_is_checked_on_every_line():
    # Deterministic: no network timing. A line that arrives after the deadline
    # ends the request even if the socket read itself succeeded. (A wall-clock
    # version with a 20 ms deadline was flaky: on a slow CI host the connection
    # itself timed out first, which is correctly reported as transport.)
    started = time.perf_counter_ns()
    expired = endpoint_stream._Reader(started, deadline_ns=started - 1)
    with pytest.raises(endpoint_stream._StreamFailure) as raised:
        expired.line(_event("a", [1]))
    assert raised.value.kind == "deadline" and raised.value.received
    live = endpoint_stream._Reader(started, deadline_ns=started + 10**12)
    live.line(_event("a", [1]))
    assert live.result.first_event_s is not None


def test_oversized_lines_and_bodies_fail(serve, monkeypatch):
    monkeypatch.setattr(endpoint_stream, "MAX_LINE_BYTES", 64)
    server = serve([_event("x" * 200, [1]), DONE])
    assert stream_completion(server.connection(), {}).error == "oversized"
    monkeypatch.setattr(endpoint_stream, "MAX_LINE_BYTES", 1024)
    monkeypatch.setattr(endpoint_stream, "MAX_STREAM_BYTES", 200)
    server = serve([_event("a", [1])] * 10 + [DONE])
    assert stream_completion(server.connection(), {}).error == "oversized"
    monkeypatch.setattr(endpoint_stream, "MAX_STREAM_BYTES", 10**6)
    monkeypatch.setattr(endpoint_stream, "MAX_EVENTS", 2)
    server = serve([_event("a", [1])] * 3 + [DONE])
    assert stream_completion(server.connection(), {}).error == "oversized"


def test_retryable_status_before_first_byte_is_retried(serve):
    server = serve(503, 429, [_event("a", [1], "stop"), DONE])
    result = stream_completion(server.connection(retries=2), {})
    assert result.ok and [a["status"] for a in result.attempts] == [503, 429, 200]
    assert result.summary()["attempts"] == 3


def test_retries_are_bounded_and_client_errors_are_final(serve):
    server = serve(503, 503, 503)
    result = stream_completion(server.connection(retries=2), {})
    assert not result.ok and result.error == "http_status" and result.status == 503
    assert len(result.attempts) == 3
    server = serve(400, [DONE])
    result = stream_completion(server.connection(retries=2), {})
    assert result.error == "http_status" and result.status == 400
    assert len(server.requests) == 1


def test_connection_refused_is_a_retried_transport_error(monkeypatch):
    monkeypatch.setattr(endpoint_http, "_backoff", lambda seconds: None)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    connection = EndpointConnection(
        urllib.parse.urlsplit(f"http://127.0.0.1:{port}"), None, 30.0, 1
    )
    result = stream_completion(connection, {})
    assert not result.ok and result.error == "transport" and result.status == 0
    assert len(result.attempts) == 2


def test_redirects_are_refused(serve):
    server = serve(307)
    result = stream_completion(server.connection(retries=0), {})
    assert result.error == "http_status" and result.status == 307


def test_deadline_is_enforced_per_read_on_the_live_socket(serve, monkeypatch):
    found = []
    real = endpoint_stream._socket

    def recording(response):
        sock = real(response)
        found.append(sock)
        return sock

    monkeypatch.setattr(endpoint_stream, "_socket", recording)
    # Events keep trickling in (each gap shorter than the deadline) but the
    # total exceeds it: the remaining-time socket timeout must stop the read.
    script = [_event("a", [1])] + [0.2, _event("b", [2])] * 20 + [DONE]
    server = serve(script)
    started = time.perf_counter()
    result = stream_completion(server.connection(timeout=0.8, retries=0), {})
    assert time.perf_counter() - started < 2.0
    assert result.error == "deadline"
    assert found and found[0] is not None and hasattr(found[0], "settimeout")
