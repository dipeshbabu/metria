"""Freeze a verified reference run's continuations into a fixed-context recipe.

``metria recipe add-fixed-context RECIPE --from BUNDLE`` reads the bundle that
RECIPE produced, re-validates it, takes the reference run's first measured
token continuation for every workload prompt, and writes a new endpoint
recipe whose workload declares those continuations as ``fixed_context``.
Verifying the new recipe scores both deployments on identical frozen
contexts (see ``measurements.fixed_context_kld``).

The recipe digest must match the bundle, so the contexts come from the same
workload, tokenizer, chat template and deployments the recipe declares. Prompt
digests are checked again per context. Nothing is contacted or run.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from .measurements import fixed_context_kld as fixed

_TRAJECTORY = "kv_fidelity.decode_time_trajectory"


def _reference_tokens(record: Any) -> dict[str, tuple[str, list[int]]]:
    """Prompt ID -> (prompt digest, first measured trial tokens)."""

    measurements = record.evidence.get("measurements")
    capture = (
        measurements.get(_TRAJECTORY) if isinstance(measurements, Mapping) else None
    )
    rows = capture.get("prompts") if isinstance(capture, Mapping) else None
    if not isinstance(rows, Sequence):
        raise ValueError("the bundle's reference run has no trajectory evidence")
    result = {}
    for row in rows:
        trial, _, prompt_id = str(row.get("id")).partition(":")
        tokens = row.get("token_ids")
        if trial == "0" and isinstance(tokens, Sequence):
            result[prompt_id] = (
                str(row.get("prompt_sha256")),
                [int(t) for t in tokens],
            )
    return result


def _contexts(
    rows: Sequence[Mapping[str, Any]], tokens: Mapping[str, tuple[str, list[int]]]
) -> tuple[list[dict[str, Any]], list[str]]:
    contexts, empty = [], []
    for row in rows:
        if row["id"] not in tokens:
            raise ValueError(
                f"the reference run has no output for prompt {row['id']!r}"
            )
        digest, continuation = tokens[row["id"]]
        if digest != hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest():
            raise ValueError(f"prompt {row['id']!r} differs from the bundle's prompt")
        if continuation:
            contexts.append({"id": row["id"], "continuation": continuation})
        else:
            empty.append(row["id"])
    if not contexts:
        raise ValueError("the reference run produced no tokens to freeze")
    return contexts, empty


def generate(
    bundle: str | Path,
    recipe_path: str | Path,
    *,
    top_k: int = fixed.MAX_TOP_K,
    k_values: Sequence[int] = (1, 5, 10, 20),
) -> tuple[Any, dict[str, Any]]:
    """The fixed-context recipe and a summary of what was frozen."""

    from .follow_up_recipes import _rederive
    from .measurements import endpoint_requests as requests
    from .measurements.endpoint_sampling import expand_seeds
    from .measurements.prefix_workload import trajectory_config
    from .measurements.trajectory import _prompt_rows
    from .pilot import _read_evidence_and_records
    from .recipes import load_study_recipe, study_recipe_digest, study_recipe_to_data
    from .verification_endpoint import _core, is_endpoint_recipe

    manifest, hashes, records = _read_evidence_and_records(Path(bundle).resolve())
    recipe = load_study_recipe(recipe_path)
    if manifest.get("recipe_digest") != study_recipe_digest(recipe):
        raise ValueError(
            "the recipe is not the one that produced this bundle (recipe digest differs)"
        )
    if not is_endpoint_recipe(recipe):
        raise ValueError("fixed contexts are declared for endpoint recipes only")
    data = study_recipe_to_data(recipe)
    config = data["measurement_configs"][_TRAJECTORY]
    if fixed.FIXED_CONTEXT_KEY in config:
        raise ValueError("the recipe already declares fixed contexts")
    scenario = recipe.study.runs[0].scenario
    rows = _prompt_rows(
        trajectory_config(_core(expand_seeds(requests.normalize(config), scenario)))
    )
    contexts, empty = _contexts(rows, _reference_tokens(records["reference"]))
    bundle_digest = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    config[fixed.FIXED_CONTEXT_KEY] = {
        "top_k": top_k,
        "k_values": sorted(set(k_values) | {top_k}),
        "source": {
            "bundle_files_sha256": bundle_digest,
            "recipe_digest": str(manifest["recipe_digest"]),
            "run": "reference",
            "trial": "0",
        },
        "contexts": contexts,
    }
    generated = _rederive(data)
    summary = {
        "contexts": len(contexts),
        "positions": sum(len(c["continuation"]) for c in contexts),
        "skipped_empty": empty,
        "source_verdict": manifest.get("verdict"),
    }
    return generated, summary


def add_fixed_context_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "add-fixed-context",
        help="STAGED: freeze a verified reference run's outputs as fixed contexts",
    )
    parser.add_argument("recipe", type=Path, help="the recipe that produced BUNDLE")
    parser.add_argument("--from", dest="bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=fixed.MAX_TOP_K)
    parser.add_argument(
        "--k-values",
        default="1,5,10,20",
        help="comma-separated k values to report (each at most --top-k)",
    )


def add_fixed_context_command(args: Any, out: TextIO) -> int:
    from .recipes import study_recipe_digest, study_recipe_to_json

    if args.output.exists():
        raise FileExistsError("output already exists; choose a new path")
    try:
        k_values = [int(k) for k in str(args.k_values).split(",") if k.strip()]
    except ValueError:
        raise ValueError("--k-values must be comma-separated integers") from None
    recipe, summary = generate(
        args.bundle,
        args.recipe,
        top_k=args.top_k,
        k_values=k_values,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(study_recipe_to_json(recipe) + "\n")
    out.write(
        f"froze {summary['contexts']} contexts ({summary['positions']} positions) "
        f"from the reference run of a {summary['source_verdict']} bundle\n"
    )
    if summary["skipped_empty"]:
        out.write(
            "skipped prompts with no reference tokens: "
            + ", ".join(summary["skipped_empty"])
            + "\n"
        )
    out.write(f"wrote {args.output} (digest {study_recipe_digest(recipe)})\n")
    return 0
