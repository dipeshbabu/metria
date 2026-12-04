"""Conservative change-to-obligation planner (#280, staged).

Which formal obligations a release needs depends on *what changed*. The
planner classifies the declared change (from the recipe's ``comparison.vary``
and the reference/candidate runtime difference) and any undeclared observed
differences, then maps classes to obligations through a **trusted** release
profile (``metria.formal_release_profile.v1``) that the candidate never
supplies. Candidate metadata cannot waive anything.

It fails closed: an unknown change, a class the profile has no rule for, an
undeclared observed difference, or a mandatory obligation the profile marks
unsupported each block or leave the plan inconclusive. Source-diff hints are
advisory only. Classification uses declared and observed facts; it is not an
exhaustive analysis of source-code impact.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .contracts import FormalContractError, canonical_json, validate_requirement

PROFILE_SCHEMA = "metria.formal_release_profile.v1"
PLAN_SCHEMA = "metria.formal_plan.v1"
CLASSES = (
    "cache_allocation",
    "quantization",
    "kernel_build",
    "scheduler",
    "speculative_decoding",
    "parallelism",
    "unknown",
)
# Runtime keys never part of the change itself (endpoint plumbing).
_PLUMBING = frozenset(
    {"base_url_env", "api_key_env", "collector", "timeout_s", "max_retries"}
)
# Ordered: the first matching pattern decides the class.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("speculative_decoding", re.compile(r"specul|draft|num_speculative")),
    (
        "parallelism",
        re.compile(
            r"tensor_parallel|pipeline_parallel|data_parallel|^threads|threads_batch|cpu_binding"
        ),
    ),
    (
        "quantization",
        re.compile(
            r"kv_cache[._]dtype|cache_dtype|(^|\.)dtype$|quant|gguf|weight_format"
        ),
    ),
    (
        "cache_allocation",
        re.compile(
            r"prefix_cach|block_size|gpu_memory_utilization|swap_space|kv_cache_memory|cache_"
        ),
    ),
    (
        "scheduler",
        re.compile(
            r"max_num_seqs|max_num_batched_tokens|schedul|chunked_prefill|max_model_len|concurrency"
        ),
    ),
    (
        "kernel_build",
        re.compile(
            r"version|^bin_dir$|build|binary|image|engine|attention_backend|flash_attention"
            r"|compile|^cli(_sha256)?$|^completion(_sha256)?$|artifact|distribution"
            r"|runtime_environment|environment_selector"
        ),
    ),
)
# Model-file identity changes as a consequence of a quantization change.
_MODEL_FILE = re.compile(r"^model\.")
_ID = re.compile(r"[a-z][a-z0-9_.-]{0,127}")


def classify(key: str) -> str:
    for name, pattern in _RULES:
        if pattern.search(key):
            return name
    return "unknown"


_ROLE_SEGMENTS = frozenset(
    {
        "runtime",
        "resolved",
        "observed",
        "requested",
        "applied",
        "configured",
        "identity",
        "fields",
        "declared",
        "settings",
    }
)


def _normalize(path: str) -> str | None:
    """``observed.applied.fields.cache.cache_dtype`` -> ``cache.cache_dtype``."""

    parts = [part for part in str(path).split(".") if part]
    while parts and parts[0] in _ROLE_SEGMENTS:
        parts.pop(0)
    if not parts or parts[0] in {"treatments", "endpoint"} or parts[-1] in _PLUMBING:
        return None
    return ".".join(parts)


def _treatments(run: Any) -> dict[str, Any]:
    rows = run.get("treatments") if isinstance(run, Mapping) else None
    result: dict[str, Any] = {}
    for row in rows or ():
        if isinstance(row, Mapping) and isinstance(row.get("name"), str):
            raw = row.get("config")
            config: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
            result[row["name"]] = None
            for key, value in config.items():
                if key not in _PLUMBING:
                    result[f"{row['name']}.{key}"] = _digest(value)
    return result


def declared_changes(recipe: Mapping[str, Any]) -> list[str]:
    """Changed keys from a recipe: comparison.vary, treatments and runtime specs."""

    study = recipe.get("study") or {}
    keys: set[str] = set()
    for path in (study.get("comparison") or {}).get("vary") or ():
        key = _normalize(path)
        if key is not None:
            keys.add(key)
    runs: list[Any] = list(study.get("runs") or [])
    if len(runs) == 2:
        for extract in (_settings, _treatments):
            left, right = extract(runs[0]), extract(runs[1])
            keys |= {k for k in set(left) | set(right) if left.get(k) != right.get(k)}
    return sorted(key for key in keys if key.rsplit(".", 1)[-1] not in _PLUMBING)


def _settings(run: Any) -> dict[str, Any]:
    """Digests of a run's runtime settings, operator declarations flattened in."""

    runtime = dict((run.get("runtime") if isinstance(run, Mapping) else None) or {})
    declared = runtime.pop("declared", None)
    if isinstance(declared, Mapping):
        runtime.update(declared)
    # Only digests are compared, and plumbing (which may name credentials) is
    # never read, so no configured value can reach the plan or its output.
    return {k: _digest(v) for k, v in runtime.items() if k not in _PLUMBING}


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def validate_profile(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != PROFILE_SCHEMA:
        raise FormalContractError(f"release profile must be a {PROFILE_SCHEMA} object")
    if set(value) - {"schema", "version", "rules", "unknown_change"} or not {
        "version",
        "rules",
    } <= set(value):
        raise FormalContractError(
            "release profile takes schema, version, rules and unknown_change"
        )
    if not isinstance(value["version"], str) or not value["version"]:
        raise FormalContractError("release profile version must be text")
    unknown = value.get("unknown_change", "block")
    if unknown not in ("block", "review"):
        raise FormalContractError("unknown_change must be block or review")
    rules = value["rules"]
    if not isinstance(rules, list) or not rules:
        raise FormalContractError("release profile needs at least one rule")
    normalized: dict[str, dict[str, Any]] = {}
    for index, rule in enumerate(rules):
        if not isinstance(rule, Mapping) or set(rule) != {
            "change_class",
            "supported",
            "obligations",
        }:
            raise FormalContractError(
                f"rules[{index}] needs change_class, supported and obligations"
            )
        name = rule["change_class"]
        if name not in CLASSES or name in normalized:
            raise FormalContractError(
                f"rules[{index}].change_class is unknown or repeated"
            )
        if not isinstance(rule["supported"], bool):
            raise FormalContractError(f"rules[{index}].supported must be a boolean")
        normalized[name] = {
            "supported": rule["supported"],
            "obligations": _obligations(rule["obligations"], index),
        }
    return {"version": value["version"], "unknown_change": unknown, "rules": normalized}


def _obligations(value: Any, index: int) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise FormalContractError(f"rules[{index}].obligations must be a list")
    result = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) - {
            "obligation_id",
            "mandatory",
            "requires",
            "requirement",
        }:
            raise FormalContractError(f"rules[{index}] has a malformed obligation")
        name = item.get("obligation_id")
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise FormalContractError(
                f"rules[{index}] obligation_id must be a lowercase identifier"
            )
        if not isinstance(item.get("mandatory"), bool):
            raise FormalContractError(f"obligation {name} needs a boolean mandatory")
        requires = item.get("requires", [])
        if not isinstance(requires, list) or not all(
            isinstance(r, str) for r in requires
        ):
            raise FormalContractError(
                f"obligation {name} requires must list obligation IDs"
            )
        entry: dict[str, Any] = {
            "obligation_id": name,
            "mandatory": item["mandatory"],
            "requires": sorted(set(requires)),
        }
        if "requirement" in item:
            entry["requirement"] = validate_requirement(item["requirement"])
        result.append(entry)
    return result


def _order(obligations: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """Dependency order (stable); returns (order, problems)."""

    order: list[str] = []
    problems: list[str] = []
    state: dict[str, str] = {}

    def visit(name: str, path: tuple[str, ...]) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "active":
            problems.append("dependency cycle: " + " -> ".join((*path, name)))
            return
        if name not in obligations:
            problems.append(
                f"{path[-1]} requires {name}, which no applicable rule provides"
            )
            return
        state[name] = "active"
        for dependency in obligations[name]["requires"]:
            visit(dependency, (*path, name))
        state[name] = "done"
        order.append(name)

    for name in sorted(obligations):
        visit(name, ())
    return order, sorted(set(problems))


def group(keys: Iterable[str]) -> dict[str, list[str]]:
    """Keys by change class; model-file identity follows a quantization change."""

    by_class: dict[str, list[str]] = {}
    for key in sorted(set(keys)):
        by_class.setdefault(classify(key), []).append(key)
    unknown = by_class.get("unknown", [])
    if "quantization" in by_class and unknown:
        moved = [key for key in unknown if _MODEL_FILE.match(key)]
        by_class["quantization"] = sorted(by_class["quantization"] + moved)
        rest = [key for key in unknown if key not in moved]
        if rest:
            by_class["unknown"] = rest
        else:
            del by_class["unknown"]
    return by_class


def plan(
    profile: Mapping[str, Any],
    *,
    declared: Iterable[str],
    undeclared: Iterable[str] = (),
    advisory_hints: Iterable[str] = (),
) -> dict[str, Any]:
    """A deterministic plan: classes, obligations in dependency order, status."""

    release_rules = validate_profile(profile)
    by_class = group(declared)
    blocked: list[str] = []
    review: list[str] = []
    for key in sorted(set(undeclared)):
        blocked.append(f"undeclared observed difference: {key}")
    if "unknown" in by_class:
        message = "unknown change: " + ", ".join(by_class["unknown"])
        (review if release_rules["unknown_change"] == "review" else blocked).append(
            message
        )
    inconclusive = False
    selected: dict[str, dict[str, Any]] = {}
    for name in sorted(by_class):
        if name == "unknown":
            continue
        rule = release_rules["rules"].get(name)
        if rule is None:
            blocked.append(f"no trusted rule for change class {name}")
            continue
        for item in rule["obligations"]:
            current = selected.setdefault(
                item["obligation_id"], {**item, "selected_by": []}
            )
            current["mandatory"] = current["mandatory"] or item["mandatory"]
            current["selected_by"].append(name)
            if item["mandatory"] and not rule["supported"]:
                inconclusive = True
                blocked.append(
                    f"mandatory obligation {item['obligation_id']} for {name} is unsupported"
                )
    order, problems = _order(selected)
    blocked += problems
    status = (
        "blocked"
        if blocked
        else ("inconclusive" if inconclusive or review else "ready")
    )
    hints = sorted({classify(h) for h in advisory_hints} - set(by_class))
    return {
        "schema": PLAN_SCHEMA,
        "profile_version": release_rules["version"],
        "profile_sha256": _digest(release_rules),
        "status": status,
        "change_classes": [
            {"change_class": name, "keys": keys}
            for name, keys in sorted(by_class.items())
        ],
        "obligations": [
            {
                "obligation_id": name,
                "mandatory": selected[name]["mandatory"],
                "requires": selected[name]["requires"],
                "selected_by": sorted(set(selected[name]["selected_by"])),
                "reason": "selected for "
                + ", ".join(sorted(set(selected[name]["selected_by"])))
                + " changes",
            }
            for name in order
        ],
        "blocked": sorted(set(blocked)),
        "review": sorted(set(review)),
        "advisory_classes": hints,
        "limitations": "Classes come from declared and observed configuration "
        "differences, not from source-code impact analysis.",
    }


def undeclared_from_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Dimensions that differ outside the declared change in a bundle."""

    issues = (manifest.get("comparison") or {}).get("issues") or ()
    return sorted(
        {str(issue.get("dimension")) for issue in issues if isinstance(issue, Mapping)}
    )


def explain(result: Mapping[str, Any]) -> Sequence[str]:
    lines = [f"plan {result['status']} (profile {result['profile_version']})"]
    for row in result["change_classes"]:
        lines.append(f"  change {row['change_class']}: {', '.join(row['keys'])}")
    for row in result["obligations"]:
        kind = "mandatory" if row["mandatory"] else "advisory"
        after = f" after {', '.join(row['requires'])}" if row["requires"] else ""
        lines.append(f"  {kind} {row['obligation_id']}: {row['reason']}{after}")
    lines += [f"  blocked: {reason}" for reason in result["blocked"]]
    lines += [f"  review: {reason}" for reason in result["review"]]
    if result["advisory_classes"]:
        lines.append("  advisory hints: " + ", ".join(result["advisory_classes"]))
    return lines
