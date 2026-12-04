"""Streaming, stratified, privacy-aware traffic import (#245)."""

from __future__ import annotations

import hashlib
import io
import json
import tracemalloc
from pathlib import Path

import pytest

from metria import traffic_import as ti
from metria.cli import main


def _write(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _rows(category_counts, *, prefix="ask"):
    rows = []
    for category, count in category_counts.items():
        rows += [
            {"prompt": f"{prefix} {category} {i}", "meta": {"team": category}}
            for i in range(count)
        ]
    return rows


# --- allocation --------------------------------------------------------------


@pytest.mark.parametrize("allocation", ["proportional", "equal"])
@pytest.mark.parametrize(
    ("populations", "sample"),
    [
        ({"a": 1000, "b": 3}, 10),
        ({"a": 5, "b": 5, "c": 5}, 100),
        ({"a": 1, "b": 1, "c": 1, "d": 1}, 2),
        ({"a": 10}, 3),
        ({"a": 7, "b": 0, "c": 2}, 6),
    ],
)
def test_allocation_invariants(populations, sample, allocation):
    quotas = ti.allocate(populations, sample, allocation)
    assert sum(quotas.values()) == min(sample, sum(populations.values()))
    assert all(quotas[name] <= populations[name] for name in quotas)
    assert "b" not in quotas or populations["b"] > 0
    assert ti.allocate(populations, sample, allocation) == quotas


def test_proportional_keeps_rare_strata_and_equal_fills_evenly():
    assert ti.allocate({"chat": 1000, "billing": 3}, 10, "proportional") == {
        "billing": 1,
        "chat": 9,
    }
    assert ti.allocate({"chat": 1000, "billing": 3}, 10, "equal") == {
        "billing": 3,
        "chat": 7,
    }
    # More strata than the sample: a deterministic subset of strata gets one.
    quotas = ti.allocate({n: 5 for n in "abcde"}, 3, "proportional")
    assert sum(quotas.values()) == 3 and max(quotas.values()) == 1


# --- determinism, stratification and coverage ---------------------------------


def test_stratified_import_is_deterministic_and_preserves_rare_categories(tmp_path):
    source = _write(tmp_path / "log.jsonl", _rows({"chat": 500, "billing": 3}))
    plan = ti.Stratification(category_field="meta.team")
    first = ti.import_traffic(source, sample=10, seed=7, stratification=plan)
    second = ti.import_traffic(source, sample=10, seed=7, stratification=plan)
    assert first == second
    rows, manifest = first
    assert sorted({row["category"] for row in rows}) == ["billing", "chat"]
    strata = {row["stratum"]: row for row in manifest["stratification"]["strata"]}
    assert strata["billing"] == {
        "stratum": "billing",
        "population": 3,
        "selected": 1,
        "weight": 3.0,
    }
    assert strata["chat"]["selected"] == 9
    assert manifest["stratification"]["purpose"] == "representative_estimate"
    other = ti.import_traffic(source, sample=10, seed=8, stratification=plan)[0]
    assert [r["prompt"] for r in other] != [r["prompt"] for r in rows]
    text = ti.workload_text(rows)
    assert manifest["workload_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_equal_allocation_is_labelled_a_stress_subset(tmp_path):
    source = _write(tmp_path / "log.jsonl", _rows({"chat": 50, "billing": 3}))
    plan = ti.Stratification(category_field="meta.team", allocation="equal")
    _, manifest = ti.import_traffic(source, sample=6, seed=1, stratification=plan)
    assert manifest["stratification"]["purpose"] == "stress_test_subset"
    assert {
        s["stratum"]: s["selected"] for s in manifest["stratification"]["strata"]
    } == {
        "billing": 3,
        "chat": 3,
    }


def test_length_buckets_combine_with_categories(tmp_path):
    rows = [{"prompt": "x" * n, "meta": {"team": "a"}} for n in (5, 50, 500)]
    source = _write(tmp_path / "log.jsonl", rows)
    plan = ti.Stratification(category_field="meta.team", length_buckets=(10, 100))
    rows, manifest = ti.import_traffic(source, sample=3, seed=1, stratification=plan)
    names = [s["stratum"] for s in manifest["stratification"]["strata"]]
    assert names == ["a|len<=10", "a|len<=100", "a|len>100"]
    assert {row["category"] for row in rows} == {"a"}
    only_length = ti.Stratification(length_buckets=(10,))
    rows, _ = ti.import_traffic(source, sample=3, seed=1, stratification=only_length)
    assert {row["category"] for row in rows} == {"traffic"}


def test_unsafe_category_labels_are_never_published(tmp_path):
    rows = [
        {"prompt": "hello one", "kind": "jane.doe@example.com"},
        {"prompt": "hello two", "kind": "has spaces"},
        {"prompt": "hello three", "kind": "x" * 100},
        {"prompt": "hello four", "kind": 7},
        {"prompt": "hello five", "kind": "billing"},
    ]
    source = _write(tmp_path / "log.jsonl", rows)
    plan = ti.Stratification(category_field="kind")
    published, manifest = ti.import_traffic(
        source, sample=5, seed=1, stratification=plan
    )
    labels = {row["category"] for row in published}
    assert labels == {"other", "uncategorized", "billing"}
    assert manifest["stratification"]["unsafe_category_labels"] == 3
    assert "jane.doe" not in json.dumps(manifest) + ti.workload_text(published)
    allow = ti.Stratification(category_field="kind", category_allow=frozenset({"vip"}))
    published, _ = ti.import_traffic(source, sample=5, seed=1, stratification=allow)
    assert {row["category"] for row in published} == {"other", "uncategorized"}


def test_strata_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(ti, "MAX_STRATA", 3)
    source = _write(
        tmp_path / "log.jsonl", [{"prompt": f"p {i}", "c": f"c{i}"} for i in range(6)]
    )
    plan = ti.Stratification(category_field="c")
    _, manifest = ti.import_traffic(source, sample=6, seed=1, stratification=plan)
    names = [s["stratum"] for s in manifest["stratification"]["strata"]]
    assert names == ["c0", "c1", "c2", "other"]
    assert manifest["stratification"]["strata_overflow_rows"] == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"allocation": "random"},
        {"length_buckets": (10, 5)},
        {"length_buckets": (0,)},
        {"length_buckets": (5, 5)},
        {"length_buckets": tuple(range(1, 18))},
        {"category_allow": frozenset({"bad label"})},
    ],
)
def test_invalid_stratification(kwargs):
    with pytest.raises(ValueError):
        ti.Stratification(**kwargs)


# --- bounded streaming and malformed input -----------------------------------


def test_malformed_oversized_and_deep_records_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(ti, "MAX_RECORD_BYTES", 200)
    deep = "[" * 100_000 + "]" * 100_000
    content = (
        json.dumps({"prompt": "fine one"}).encode()
        + b"\n"
        + b'{"prompt": "'
        + b"y" * 1000
        + b'"}\n'  # oversized record
        + b"\xff\xfe not utf8\n"
        + b"{not json\n"
        + deep[:150].encode()
        + b"\n"  # truncated deep JSON within the bound
        + b"\n   \n"
        + json.dumps({"prompt": "fine two"}).encode()
        + b"\n"
        + b'{"prompt": "tail'
        + b"z" * 500  # oversized final record, no newline
    )
    source = tmp_path / "log.jsonl"
    source.write_bytes(content)
    rows, manifest = ti.import_traffic(source, sample=5, seed=1)
    assert [row["prompt"] for row in rows] == ["fine one", "fine two"]
    assert manifest["skipped"] == {
        "invalid_json": 2,
        "invalid_utf8": 1,
        "no_prompt": 0,
        "too_long": 0,
        "too_large": 2,
    }
    assert manifest["source_rows"] == 7
    assert manifest["source_bytes"] == len(content)
    assert manifest["source_sha256"] == hashlib.sha256(content).hexdigest()


def test_deeply_nested_json_does_not_crash(tmp_path):
    source = tmp_path / "log.jsonl"
    source.write_text("[" * 50_000 + "]" * 50_000 + "\n" + '{"prompt": "ok"}\n')
    rows, manifest = ti.import_traffic(source, sample=2, seed=1)
    assert [row["prompt"] for row in rows] == ["ok"]
    assert manifest["skipped"]["invalid_json"] + manifest["skipped"]["no_prompt"] == 1


def test_memory_stays_bounded_on_a_large_log(tmp_path):
    source = tmp_path / "big.jsonl"
    with source.open("w", encoding="utf-8") as stream:
        for i in range(20_000):
            stream.write(
                json.dumps(
                    {"prompt": f"request number {i} " + "w" * 200, "t": f"t{i % 5}"}
                )
                + "\n"
            )
    assert source.stat().st_size > 4_000_000
    tracemalloc.start()
    rows, manifest = ti.import_traffic(
        source, sample=50, seed=3, stratification=ti.Stratification(category_field="t")
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(rows) == 50 and manifest["usable_rows"] == 20_000
    assert peak < 1_500_000  # far below the 4+ MB source


def test_source_mutation_between_passes_is_rejected(tmp_path, monkeypatch):
    source = _write(tmp_path / "log.jsonl", _rows({"a": 20}))
    original = ti._scan

    def scan_then_append(*args, **kwargs):
        result = original(*args, **kwargs)
        with source.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"prompt": "late arrival"}) + "\n")
        return result

    monkeypatch.setattr(ti, "_scan", scan_then_append)
    with pytest.raises(ValueError, match="changed during import"):
        ti.import_traffic(source, sample=5, seed=1)


def test_empty_and_unusable_sources(tmp_path):
    source = tmp_path / "log.jsonl"
    source.write_bytes(b"\n\n{bad\n")
    with pytest.raises(ValueError, match="no usable prompts"):
        ti.import_traffic(source, sample=1, seed=1)
    with pytest.raises(ValueError, match="sample must be"):
        ti.import_traffic(source, sample=0, seed=1)


# --- hostile patterns ------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ("ticket=(a+)+$", "nested quantifiers"),
        ("ticket=(\\w*)*x", "nested quantifiers"),
        ("ticket=(?:ab{2,})+", "nested quantifiers"),
        ("ticket=" + "a" * 600, "limited to"),
        ("ticket=[unclosed", "not a valid regex"),
        ("Ticket=abc", "lowercase name"),
        ("ticket", "NAME=REGEX"),
    ],
)
def test_hostile_or_invalid_patterns_are_rejected(rule, message):
    with pytest.raises(ValueError, match=message) as raised:
        ti._rule(rule)
    assert "unclosed" not in str(raised.value)


def test_safe_patterns_are_accepted():
    assert ti._rule("ticket=TCK-[0-9]{6}") == ("ticket", "TCK-[0-9]{6}")
    assert ti._rule("order=(?:ORD|ORX)-\\d+") == ("order", "(?:ORD|ORX)-\\d+")


# --- publication and CLI -----------------------------------------------------------


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_dry_run_writes_nothing(tmp_path):
    source = _write(tmp_path / "log.jsonl", _rows({"chat": 5, "billing": 2}))
    code, output = _cli(
        "recipe",
        "import-traffic",
        "--source",
        source,
        "--sample",
        3,
        "--seed",
        1,
        "--category-field",
        "meta.team",
        "--dry-run",
    )
    assert code == 0 and "nothing was written" in output
    manifest = json.loads(output.split("\nDry run")[0])
    assert manifest["schema"] == "metria.traffic_import.v2"
    assert "ask chat" not in output  # no prompt text in the review output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.jsonl"]


def test_cli_publishes_pair_atomically_and_never_overwrites(tmp_path):
    source = _write(tmp_path / "log.jsonl", _rows({"chat": 5, "billing": 2}))
    out, manifest = tmp_path / "w.jsonl", tmp_path / "m.json"
    args = (
        "recipe",
        "import-traffic",
        "--source",
        source,
        "--sample",
        4,
        "--seed",
        1,
        "--output",
        out,
        "--manifest",
        manifest,
        "--category-field",
        "meta.team",
        "--length-buckets",
        "10,100",
        "--allocation",
        "equal",
        "--category-allow",
        "chat",
    )
    code, output = _cli(*args)
    assert code == 0, output
    data = json.loads(manifest.read_text())
    assert data["workload_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert {json.loads(line)["category"] for line in out.read_text().splitlines()} == {
        "chat",
        "other",
    }
    before = out.read_bytes()
    code, output = _cli(*args)
    assert code == 2 and "already exists" in output and out.read_bytes() == before
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]
    code, output = _cli(
        "recipe", "import-traffic", "--source", source, "--sample", 1, "--seed", 1
    )
    assert code == 2 and "required unless --dry-run" in output
    code, output = _cli(
        "recipe",
        "import-traffic",
        "--source",
        source,
        "--sample",
        1,
        "--seed",
        1,
        "--dry-run",
        "--length-buckets",
        "a,b",
    )
    assert code == 2 and "comma-separated integers" in output


def test_partial_publication_is_rolled_back(tmp_path, monkeypatch):
    first, second = tmp_path / "w.jsonl", tmp_path / "m.json"
    calls = []
    real_link = ti.os.link

    def failing_link(source, target):
        calls.append(target)
        if len(calls) == 2:
            raise OSError("disk full")
        real_link(source, target)

    monkeypatch.setattr(ti.os, "link", failing_link)
    with pytest.raises(OSError, match="disk full"):
        ti._publish_pair([(first, "a\n"), (second, "b\n")])
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_publication_refuses_a_file_created_concurrently(tmp_path):
    first, second = tmp_path / "w.jsonl", tmp_path / "m.json"
    second.write_text("someone else's")
    with pytest.raises(FileExistsError):
        ti._publish_pair([(first, "a\n"), (second, "b\n")])
    assert not first.exists() and second.read_text() == "someone else's"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.json"]
