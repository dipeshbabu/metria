"""Structured (key-based) redaction in traffic import (#245 step 2)."""

from __future__ import annotations

import io
import json

import pytest

from metria.cli import main
from metria.traffic_import import Redactor, import_traffic


def _log(tmp_path, rows):
    path = tmp_path / "traffic.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_json_members_and_key_value_text_are_redacted():
    redactor = Redactor(keys=["password", "API_Key"])
    text = (
        'call {"user": "ann", "password": "p\\"w d", "api_key": 12345, "Password": true} '
        "then password=hunter2; API_KEY: abc123"
    )
    out = redactor.redact(text)
    assert (
        "hunter2" not in out
        and "abc123" not in out
        and "12345" not in out
        and 'p\\"w' not in out
    )
    assert '"user": "ann"' in out  # other members are untouched
    assert (
        out.count("[REDACTED:KEY_PASSWORD]") == 3
        and out.count("[REDACTED:KEY_API_KEY]") == 2
    )
    assert redactor.counts == {"key_api_key": 2, "key_password": 3}
    assert redactor.residual(out) == []
    assert redactor.keys == ["api_key", "password"]


def test_redaction_is_idempotent_and_bounded():
    redactor = Redactor(keys=["token"])
    once = redactor.redact("token=abc")
    assert redactor.redact(once) == once and redactor.counts == {"key_token": 1}
    assert (
        redactor.redact("mytoken=abc tokens=abc") == "mytoken=abc tokens=abc"
    )  # whole key only
    assert redactor.residual('{"token": "left"}') == ["key_token"]
    long = '{"token": "' + "x" * 5000 + '"}'
    redacted = redactor.redact(long)  # long values are redacted, never skipped
    assert "xxxx" not in redacted and redactor.residual(redacted) == []


@pytest.mark.parametrize("key", ["", "a b", "x" * 65, "a|b", "(.*)"])
def test_unsafe_key_names_are_rejected(key):
    with pytest.raises(ValueError, match="redaction keys"):
        Redactor(keys=[key])


def test_import_records_keys_and_never_publishes_values(tmp_path):
    rows = [
        {"prompt": f'reset {{"password": "secret{i}", "id": {i}}}'} for i in range(6)
    ]
    workload, manifest = import_traffic(
        _log(tmp_path, rows), sample=4, seed=1, redact_keys=["password"]
    )
    assert manifest["redacted_keys"] == ["password"]
    assert manifest["redactions"]["key_password"] >= 4
    text = json.dumps(workload) + json.dumps(manifest)
    assert not any(f"secret{i}" in text for i in range(6))
    _, plain = import_traffic(_log(tmp_path, rows), sample=4, seed=1)
    assert plain["redacted_keys"] == [] and "key_password" not in plain["redactions"]


def test_cli_flag(tmp_path):
    source = _log(tmp_path, [{"prompt": "token=abc123 hello"}] * 3)
    out = io.StringIO()
    code = main(
        [
            "recipe",
            "import-traffic",
            "--source",
            str(source),
            "--sample",
            "2",
            "--seed",
            "3",
            "--redact-key",
            "token",
            "--dry-run",
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert (
        code == 0 and '"key_token"' in out.getvalue() and "abc123" not in out.getvalue()
    )
    assert (
        main(
            [
                "recipe",
                "import-traffic",
                "--source",
                str(source),
                "--sample",
                "2",
                "--seed",
                "3",
                "--redact-key",
                "a b",
                "--dry-run",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 2
    )
