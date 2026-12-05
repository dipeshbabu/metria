"""Import a redacted, deterministic, stratified sample of production prompts.

``metria recipe import-traffic`` streams a JSONL request log with bounded
memory (each record at most 1 MiB), extracts one prompt per row, assigns rows
to strata (an optional category field and prompt-length buckets), draws a
seeded reservoir sample per stratum, redacts secrets and personal data, and
atomically writes a workload JSONL plus a provenance manifest. Original prompt
text is never written. Only redacted prompts and their hashes are retained,
and the manifest records how many replacements each rule made, never what was
replaced.

Redaction is best effort. After redaction every rule runs again, and the import
refuses to write anything if any rule still matches. Literal secrets supplied
with ``--secret-file`` are both replaced and verified absent.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

SCHEMA = "metria.traffic_import.v2"
MAX_PROMPT_CHARS = 32_768
SKIP_REASONS = ("invalid_json", "invalid_utf8", "no_prompt", "too_long", "too_large")

# Order matters: specific credential formats before generic shapes.
BUILTIN_RULES: tuple[tuple[str, str], ...] = (
    (
        "private_key",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    ),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ("bearer_token", r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    ("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    ("openai_key", r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    (
        "github_token",
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b",
    ),
    ("slack_token", r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    ("url_credentials", r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@[^\s]+"),
    ("email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ("ipv4", r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ("card_number", r"\b(?:\d[ -]?){13,19}\b"),
    (
        "phone",
        r"(?<![\w.])(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?![\w.])",
    ),
    (
        "long_secret",
        r"\b(?=[A-Za-z0-9+/_-]*\d)(?=[A-Za-z0-9+/_-]*[A-Za-z])[A-Za-z0-9+/_-]{40,}={0,2}",
    ),
)


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_PLACEHOLDER = re.compile(r'"?\[REDACTED:[A-Z0-9_]+\]"?')


def _key_patterns(key: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Value patterns for one sensitive key: JSON members and ``key=value`` text."""

    if not _KEY_NAME.fullmatch(key):
        raise ValueError("redaction keys are 1-64 letters, digits, '_', '.' or '-'")
    name = re.escape(key)
    json_member = re.compile(
        rf'(?i)(?P<key>"{name}"\s*:\s*)'
        # Linear patterns with no length cap: a long value must be redacted,
        # never skipped (prompts are already bounded in size).
        r'(?P<value>"(?:[^"\\]|\\.)*"|-?\d[\d.eE+-]{0,63}|true|false|null)'
    )
    text_pair = re.compile(
        rf"(?i)(?<![\w.-])(?P<key>{name}\s*[:=]\s*)(?P<value>[^\s,;\"'{{}}\[\]]+)"
    )
    return json_member, text_pair


class Redactor:
    """Apply named rules and literal secrets; count replacements per rule."""

    def __init__(
        self,
        extra: Sequence[tuple[str, str]] = (),
        secrets: Iterable[str] = (),
        keys: Sequence[str] = (),
    ) -> None:
        self.rules = [
            (name, re.compile(pattern)) for name, pattern in (*BUILTIN_RULES, *extra)
        ]
        self.secrets = sorted({item for item in secrets if item}, key=len, reverse=True)
        # Literal secrets match regardless of case in redaction and the check.
        self._literal = (
            re.compile("|".join(re.escape(s) for s in self.secrets), re.IGNORECASE)
            if self.secrets
            else None
        )
        self.counts: dict[str, int] = {}
        self.keys = sorted({key.lower() for key in keys})
        self._key_rules = [(key, *_key_patterns(key)) for key in self.keys]

    def _redact_keys(self, text: str) -> str:
        for key, json_member, text_pair in self._key_rules:
            label = "key_" + re.sub(r"[^a-z0-9]", "_", key)
            placeholder = f"[REDACTED:{label.upper()}]"

            def substitute(
                match: re.Match[str],
                quoted: bool,
                label: str = label,
                placeholder: str = placeholder,
            ) -> str:
                if _PLACEHOLDER.fullmatch(match.group("value")):
                    return match.group(0)
                self.counts[label] = self.counts.get(label, 0) + 1
                value = f'"{placeholder}"' if quoted else placeholder
                return match.group("key") + value

            text = json_member.sub(lambda m: substitute(m, True), text)
            text = text_pair.sub(lambda m: substitute(m, False), text)
        return text

    def _replace(self, name: str, pattern: re.Pattern[str], text: str) -> str:
        def substitute(match: re.Match[str]) -> str:
            if name == "card_number":
                digits = re.sub(r"\D", "", match.group(0))
                if not 13 <= len(digits) <= 19 or not _luhn(digits):
                    return match.group(0)
            self.counts[name] = self.counts.get(name, 0) + 1
            return f"[REDACTED:{name.upper()}]"

        return pattern.sub(substitute, text)

    def redact(self, text: str) -> str:
        text = self._redact_keys(text)
        if self._literal is not None:
            text, found = self._literal.subn("[REDACTED:SECRET]", text)
            if found:
                self.counts["secret_file"] = self.counts.get("secret_file", 0) + found
        for name, pattern in self.rules:
            text = self._replace(name, pattern, text)
        return text

    def residual(self, text: str) -> list[str]:
        """Rules that still match after redaction (placeholders excluded)."""

        cleaned = re.sub(r"\[REDACTED:[A-Z_]+\]", " ", text)
        found = self._literal is not None and self._literal.search(cleaned)
        hits = ["secret_file"] if found else []
        for key, json_member, text_pair in self._key_rules:
            matches = [*json_member.finditer(text), *text_pair.finditer(text)]
            if any(not _PLACEHOLDER.fullmatch(m.group("value")) for m in matches):
                hits.append("key_" + re.sub(r"[^a-z0-9]", "_", key))
        for name, pattern in self.rules:
            for match in pattern.finditer(cleaned):
                if name == "card_number":
                    digits = re.sub(r"\D", "", match.group(0))
                    if not 13 <= len(digits) <= 19 or not _luhn(digits):
                        continue
                hits.append(name)
                break
        return hits


def _field(row: Any, path: str) -> Any:
    value = row
    for part in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def extract_prompt(row: Any, field: str | None) -> str | None:
    """Take an explicit field, else ``prompt``, ``input`` or the last user message."""

    if field:
        value = _field(row, field)
        return value if isinstance(value, str) else None
    if not isinstance(row, Mapping):
        return None
    for key in ("prompt", "input"):
        if isinstance(row.get(key), str):
            return row[key]
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if (
                isinstance(message, Mapping)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
            ):
                return message["content"]
    return None


MAX_RECORD_BYTES = 1024 * 1024
MAX_STRATA = 64
MAX_PATTERN_CHARS = 512
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# A quantified group that itself contains a quantifier, e.g. (a+)+ or (\w*)*:
# the classic shape of catastrophic backtracking.
_NESTED_QUANTIFIER = re.compile(
    r"\([^()]*(?:[*+]|\{\d+,?\d*\})[^()]*\)\s*(?:[*+]|\{\d+,?\d*\})"
)


@dataclass(frozen=True)
class Stratification:
    """How rows are grouped and how the sample is allocated across groups."""

    category_field: str | None = None
    category_allow: frozenset[str] | None = None
    length_buckets: tuple[int, ...] = ()
    allocation: str = "proportional"

    def __post_init__(self) -> None:
        if self.allocation not in {"proportional", "equal"}:
            raise ValueError("allocation must be proportional or equal")
        buckets = self.length_buckets
        if list(buckets) != sorted(set(buckets)) or any(b <= 0 for b in buckets):
            raise ValueError("length buckets must be increasing positive integers")
        if len(buckets) > 16:
            raise ValueError("at most 16 length buckets")
        for label in self.category_allow or ():
            if not _LABEL.fullmatch(label):
                raise ValueError("allowed categories must be short safe labels")

    @property
    def active(self) -> bool:
        return self.category_field is not None or bool(self.length_buckets)

    def describe(self) -> dict[str, Any]:
        return {
            "category_field": self.category_field,
            "category_allowlist": sorted(self.category_allow)
            if self.category_allow is not None
            else None,
            "length_buckets_chars": list(self.length_buckets),
            "allocation": self.allocation,
            "purpose": "stress_test_subset"
            if self.allocation == "equal"
            else "representative_estimate",
        }


class _Source:
    """Stream nonblank JSONL records with a bounded line size and running digest."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.digest = hashlib.sha256()
        self.size = 0
        self.rows = 0

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        with self.path.open("rb") as stream:
            while True:
                line = stream.readline(MAX_RECORD_BYTES + 1)
                if not line:
                    return
                self._consume(line)
                if len(line) > MAX_RECORD_BYTES and not line.endswith(b"\n"):
                    # Drain the rest of an oversized record without buffering it.
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(MAX_RECORD_BYTES)
                        self._consume(line)
                    self.rows += 1
                    yield "too_large", None
                    continue
                if not line.strip():
                    continue
                self.rows += 1
                yield self._decode(line)

    def _consume(self, data: bytes) -> None:
        self.digest.update(data)
        self.size += len(data)

    @staticmethod
    def _decode(line: bytes) -> tuple[str, Any]:
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError:
            return "invalid_utf8", None
        try:
            return "ok", json.loads(text)
        except (ValueError, RecursionError):
            return "invalid_json", None


def _bucket(length: int, buckets: Sequence[int]) -> str:
    for edge in buckets:
        if length <= edge:
            return f"len<={edge}"
    return f"len>{buckets[-1]}"


class _Strata:
    """Assign rows to bounded, privacy-checked strata in file order."""

    def __init__(self, plan: Stratification, redactor: Redactor) -> None:
        self.plan = plan
        self.redactor = redactor
        self.seen: dict[str, int] = {}
        self.overflow = 0
        self.unsafe_labels = 0
        # Label safety runs every redaction rule; cache verdicts (bounded, so
        # labels that are unique per row cannot grow memory without limit).
        self._verdicts: dict[str, bool] = {}

    def _category(self, record: Any) -> str | None:
        if self.plan.category_field is None:
            return None
        value = _field(record, self.plan.category_field)
        if not isinstance(value, str) or not value:
            return "uncategorized"
        allow = self.plan.category_allow
        if allow is not None:
            return value if value in allow else "other"
        if not self._safe(value):
            # Labels are written to the workload; never publish unsafe ones.
            self.unsafe_labels += 1
            return "other"
        return value

    def _safe(self, value: str) -> bool:
        verdict = self._verdicts.get(value)
        if verdict is None:
            verdict = bool(_LABEL.fullmatch(value)) and not self.redactor.residual(
                value
            )
            if len(self._verdicts) < 4096:
                self._verdicts[value] = verdict
        return verdict

    def assign(self, record: Any, prompt: str) -> str:
        parts = [
            part
            for part in (
                self._category(record),
                _bucket(len(prompt), self.plan.length_buckets)
                if self.plan.length_buckets
                else None,
            )
            if part is not None
        ]
        key = "|".join(parts) or "traffic"
        if key not in self.seen and len(self.seen) >= MAX_STRATA:
            self.overflow += 1
            key = "other"
        self.seen[key] = self.seen.get(key, 0) + 1
        return key


def allocate(
    populations: Mapping[str, int], sample: int, allocation: str
) -> dict[str, int]:
    """Deterministic quotas that never exceed a stratum's population.

    Proportional allocation gives every nonempty stratum at least one row when
    the sample allows (so rare categories survive), then distributes the rest
    by largest remainder. Equal allocation fills strata evenly. Leftover
    capacity from small strata flows to strata that still have rows.
    """

    names = sorted(name for name, count in populations.items() if count > 0)
    total = min(sample, sum(populations[name] for name in names))
    quotas = {name: 0 for name in names}
    if not names or total <= 0:
        return quotas
    if total >= len(names):
        for name in names:
            quotas[name] = 1
    remaining = total - sum(quotas.values())
    if allocation == "proportional" and remaining > 0:
        population = sum(populations[name] for name in names)
        shares = {name: remaining * populations[name] / population for name in names}
        for name in names:
            quotas[name] += min(int(shares[name]), populations[name] - quotas[name])
        order = sorted(names, key=lambda n: (-(shares[n] - int(shares[n])), n))
        remaining = total - sum(quotas.values())
        for name in order:
            if remaining <= 0:
                break
            if quotas[name] < populations[name]:
                quotas[name] += 1
                remaining -= 1
    remaining = total - sum(quotas.values())
    while remaining > 0:  # equal filling, and any capped leftovers
        open_strata = [n for n in names if quotas[n] < populations[n]]
        for name in sorted(open_strata, key=lambda n: (quotas[n], n)):
            if remaining <= 0:
                break
            quotas[name] += 1
            remaining -= 1
    return quotas


def _rng(seed: int, stratum: str) -> random.Random:
    material = hashlib.sha256(f"{seed}\x00{stratum}".encode()).digest()
    return random.Random(int.from_bytes(material[:8], "big"))


def _usable(
    status: str, record: Any, field: str | None, skipped: dict[str, int]
) -> str | None:
    if status != "ok":
        skipped[status] += 1
        return None
    prompt = extract_prompt(record, field)
    if not prompt or not prompt.strip():
        skipped["no_prompt"] += 1
        return None
    if len(prompt) > MAX_PROMPT_CHARS:
        skipped["too_long"] += 1
        return None
    return prompt


def _scan(
    source: Path, field: str | None, strata: _Strata
) -> tuple[_Source, dict[str, int]]:
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    scanned = _Source(source)
    for status, record in scanned:
        prompt = _usable(status, record, field, skipped)
        if prompt is not None:
            strata.assign(record, prompt)
    return scanned, skipped


def _sample(
    source: Path,
    field: str | None,
    strata: _Strata,
    quotas: Mapping[str, int],
    seed: int,
) -> tuple[_Source, list[tuple[str, int, str]]]:
    """Second pass: a deterministic reservoir of exactly ``quota`` rows per stratum."""

    reservoirs: dict[str, list[tuple[int, str]]] = {name: [] for name in quotas}
    generators = {name: _rng(seed, name) for name in quotas}
    seen = dict.fromkeys(quotas, 0)
    scanned = _Source(source)
    index = -1
    for status, record in scanned:
        prompt = _usable(status, record, field, dict.fromkeys(SKIP_REASONS, 0))
        if prompt is None:
            continue
        index += 1
        name = strata.assign(record, prompt)
        quota = quotas.get(name, 0)
        if not quota:
            continue
        position, seen[name] = seen[name], seen[name] + 1
        box = reservoirs[name]
        if position < quota:
            box.append((index, prompt))
        else:
            slot = generators[name].randrange(position + 1)
            if slot < quota:
                box[slot] = (index, prompt)
    chosen = sorted(
        (name, index, prompt)
        for name, box in reservoirs.items()
        for index, prompt in box
    )
    return scanned, chosen


def workload_text(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def import_traffic(
    source: Path,
    *,
    sample: int,
    seed: int,
    field: str | None = None,
    extra_rules: Sequence[tuple[str, str]] = (),
    secrets: Iterable[str] = (),
    checks: Sequence[Mapping[str, Any]] = (),
    stratification: Stratification | None = None,
    redact_keys: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return redacted workload rows and a provenance manifest.

    Reads the source twice with bounded memory: once to count each stratum,
    once to draw a seeded reservoir per stratum. A source that changes between
    passes is rejected.
    """

    if not 1 <= sample <= 10_000:
        raise ValueError("sample must be from 1 to 10000 rows")
    plan = stratification or Stratification()
    redactor = Redactor(extra_rules, secrets, redact_keys)
    counted = _Strata(plan, redactor)
    first, skipped = _scan(source, field, counted)
    if not counted.seen:
        raise ValueError("no usable prompts were found in the traffic log")
    quotas = allocate(counted.seen, sample, plan.allocation)
    second, chosen = _sample(source, field, _Strata(plan, redactor), quotas, seed)
    if (second.size, second.digest.digest()) != (first.size, first.digest.digest()):
        raise ValueError("the traffic log changed during import; nothing was written")
    rows = []
    for number, (name, _, prompt) in enumerate(chosen, start=1):
        text = redactor.redact(prompt)
        if hits := redactor.residual(text):
            raise ValueError(
                "redaction left matches for: "
                + ", ".join(sorted(set(hits)))
                + "; nothing was written"
            )
        category = name.split("|", 1)[0] if plan.category_field else "traffic"
        row: dict[str, Any] = {
            "id": f"traffic-{number:05d}",
            "category": category,
            "prompt": text,
        }
        if checks:
            row["checks"] = [dict(check) for check in checks]
        rows.append(row)
    manifest = {
        "schema": SCHEMA,
        "source_sha256": first.digest.hexdigest(),
        "source_bytes": first.size,
        "source_rows": first.rows,
        "usable_rows": sum(counted.seen.values()),
        "skipped": skipped,
        "selected": len(rows),
        "seed": seed,
        "sampling": "per-stratum reservoir (Algorithm R), seeded by seed and stratum",
        "field": field or "prompt | input | last user message",
        "stratification": {
            **plan.describe(),
            "strata": [
                {
                    "stratum": name,
                    "population": counted.seen[name],
                    "selected": quotas[name],
                    "weight": counted.seen[name] / quotas[name]
                    if quotas[name]
                    else None,
                }
                for name in sorted(counted.seen)
            ],
            "strata_overflow_rows": counted.overflow,
            "unsafe_category_labels": counted.unsafe_labels,
        },
        "rules": [name for name, _ in (*BUILTIN_RULES, *extra_rules)],
        "secret_file_entries": len(redactor.secrets),
        "redacted_keys": redactor.keys,
        "redactions": dict(sorted(redactor.counts.items())),
        "prompt_sha256": [
            hashlib.sha256(row["prompt"].encode()).hexdigest() for row in rows
        ],
        "workload_sha256": hashlib.sha256(workload_text(rows).encode()).hexdigest(),
        "limitation": (
            "Pattern-based redaction is best effort, not anonymization; review the "
            "workload before sharing it. Strata weights describe this sample only; "
            "traffic changes over time."
        ),
    }
    return rows, manifest


def _rule(text: str) -> tuple[str, str]:
    name, separator, pattern = text.partition("=")
    if not separator or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
        raise ValueError("--redact-pattern uses NAME=REGEX with a lowercase name")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise ValueError(
            f"--redact-pattern regexes are limited to {MAX_PATTERN_CHARS} characters"
        )
    if _NESTED_QUANTIFIER.search(pattern):
        raise ValueError(
            "--redact-pattern rejects nested quantifiers such as (a+)+, which can "
            "backtrack catastrophically"
        )
    try:
        re.compile(pattern)
    except re.error:
        raise ValueError(f"--redact-pattern {name} is not a valid regex") from None
    return name, pattern


def _int_list(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in text.split(",") if item.strip())
    except ValueError:
        raise ValueError("--length-buckets takes comma-separated integers") from None


def add_traffic_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "import-traffic",
        help="sample and redact production prompts into a workload JSONL",
    )
    parser.add_argument("--source", type=Path, required=True, help="request log JSONL")
    parser.add_argument("--output", type=Path, help="new workload JSONL")
    parser.add_argument("--manifest", type=Path, help="new provenance JSON")
    parser.add_argument("--sample", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--field", help="dotted path to the prompt in each row")
    parser.add_argument(
        "--redact-pattern", action="append", default=[], metavar="NAME=REGEX"
    )
    parser.add_argument(
        "--redact-key",
        action="append",
        default=[],
        metavar="NAME",
        help="replace the value of this key in JSON or key=value text (repeatable)",
    )
    parser.add_argument(
        "--secret-file",
        type=Path,
        help="file with one literal secret per line to replace and verify absent",
    )
    parser.add_argument(
        "--nonempty-check",
        action="store_true",
        help="attach a nonempty task check to every prompt",
    )
    group = parser.add_argument_group("stratified sampling")
    group.add_argument("--category-field", help="dotted path to a category label")
    group.add_argument(
        "--category-allow", help="comma-separated labels to keep; others become 'other'"
    )
    group.add_argument(
        "--length-buckets", help="comma-separated prompt-length edges in characters"
    )
    group.add_argument(
        "--allocation",
        choices=("proportional", "equal"),
        default="proportional",
        help="proportional (representative, at least one per stratum) or equal (stress)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the manifest for review and write nothing",
    )


def _publish_pair(files: Sequence[tuple[Path, str]]) -> None:
    """Publish all files or none; never overwrite an existing file."""

    staged: list[Path] = []
    published: list[Path] = []
    try:
        for path, text in files:
            handle = tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{path.name}.",
                delete=False,
            )
            with handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            staged.append(Path(handle.name))
        for (path, _), temporary in zip(files, staged, strict=True):
            os.link(temporary, path)  # fails instead of replacing an existing file
            published.append(path)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        for temporary in staged:
            temporary.unlink(missing_ok=True)


def _stratification(args: Any) -> Stratification:
    allow = None
    if args.category_allow is not None:
        allow = frozenset(
            item.strip() for item in args.category_allow.split(",") if item.strip()
        )
    return Stratification(
        category_field=args.category_field,
        category_allow=allow,
        length_buckets=_int_list(args.length_buckets) if args.length_buckets else (),
        allocation=args.allocation,
    )


def import_traffic_command(args: Any, stdout: TextIO) -> int:
    if not args.dry_run:
        if args.output is None or args.manifest is None:
            raise ValueError("--output and --manifest are required unless --dry-run")
        for path in (args.output, args.manifest):
            if path.exists():
                raise FileExistsError(f"{path.name} already exists; choose a new file")
    secrets = []
    if args.secret_file is not None:
        secrets = [
            line.strip()
            for line in args.secret_file.read_text(encoding="utf-8").splitlines()
        ]
    rows, manifest = import_traffic(
        args.source,
        sample=args.sample,
        seed=args.seed,
        field=args.field,
        extra_rules=[_rule(item) for item in args.redact_pattern],
        secrets=secrets,
        checks=[{"id": "answered", "kind": "nonempty"}] if args.nonempty_check else (),
        stratification=_stratification(args),
        redact_keys=args.redact_key,
    )
    if args.dry_run:
        stdout.write(json.dumps(manifest, indent=2) + "\n")
        stdout.write("Dry run: nothing was written. Review strata and redactions.\n")
        return 0
    _publish_pair(
        [
            (args.output, workload_text(rows)),
            (args.manifest, json.dumps(manifest, indent=2) + "\n"),
        ]
    )
    stdout.write(
        f"Imported {manifest['selected']} of {manifest['usable_rows']} usable prompts "
        f"into {args.output}\nRedactions: {manifest['redactions'] or 'none'}\n"
        "Review the workload before sharing it; redaction is best effort.\n"
    )
    return 0
