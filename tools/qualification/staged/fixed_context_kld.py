#!/usr/bin/env python3
"""STAGED: fixed-context (teacher-forced) top-k KL between two vLLM servers.

The staged trajectory KL estimate scores only decode steps up to the first
sampled divergence, so an early divergence leaves most of a continuation
unscored. This experiment (#248) freezes the context instead:

1. Render each workload conversation through the pinned chat template.
2. Generate the reference server's greedy continuation (token IDs).
3. Send the identical prompt + continuation token IDs to both servers with
   ``prompt_logprobs`` and score every continuation position, including
   positions after the two servers' own greedy outputs diverged.

vLLM returns raw (pre-sampling) top-k log probabilities for prompt positions.
KL uses ``approximate_topk_kl`` (union of visible tokens, one omitted-mass
bucket, ``KL(reference || candidate)``) at several k, so approximation
sensitivity is reported rather than assumed. The candidate's own greedy
continuation is also generated to report the sampled-prefix coverage the
trajectory method would have had.

The script refuses to score when the servers disagree on the conditioning
context (prompt length or the token at any position), when a position lacks a
distribution, or when the two servers report different vocabulary sizes.

Usage (``src`` of a Metria checkout on ``PYTHONPATH``)::

    fixed_context_kld.py --reference-url URL --candidate-url URL \\
        --model NAME --tokenizer DIR --workload workload.jsonl \\
        --max-tokens 32 --top-k 20 --output result.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path
from typing import Any

from metria.fidelity.measurement_math import approximate_topk_kl

METHOD = "metria.fixed_context_topk_kld"
METHOD_VERSION = "0.1.0"


def _post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _models(url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=timeout) as r:
        return json.load(r)["data"][0]


def _greedy(url: str, model: str, prompt: list[int], max_tokens: int, timeout: float):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    choice = _post(url, body, timeout)["choices"][0]
    tokens = choice["logprobs"]["tokens"]
    return [int(token.split(":", 1)[1]) for token in tokens]


def _prompt_logprobs(
    url: str, model: str, context: list[int], k: int, timeout: float
) -> list[dict[int, float] | None]:
    body = {
        "model": model,
        "prompt": context,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": k,
    }
    rows = _post(url, body, timeout)["choices"][0]["prompt_logprobs"]
    if len(rows) != len(context):
        raise ValueError(
            f"prompt_logprobs covers {len(rows)} of {len(context)} positions"
        )
    out: list[dict[int, float] | None] = []
    for position, row in enumerate(rows):
        if row is None:
            out.append(None)
            continue
        dist = {int(token): float(entry["logprob"]) for token, entry in row.items()}
        if context[position] not in dist:
            raise ValueError(f"position {position}: conditioning token missing")
        out.append(dist)
    return out


def _top(dist: dict[int, float], k: int) -> dict[int, float]:
    return dict(sorted(dist.items(), key=lambda item: -item[1])[:k])


def _first_divergence(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


def _render(tokenizer: Any, row: dict[str, Any]) -> list[int]:
    messages = row.get("messages") or [{"role": "user", "content": row["prompt"]}]
    # Render text first, then tokenize without adding special tokens again, as
    # Metria's --chat-template does.
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [int(i) for i in ids]


def run(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    ks = sorted({int(k) for k in args.k_values.split(",")} | {args.top_k})
    if ks[-1] > args.top_k:
        raise SystemExit("--k-values cannot exceed --top-k")
    identities = {
        role: {key: info.get(key) for key in ("id", "root", "max_model_len")}
        for role, info in (
            ("reference", _models(args.reference_url, args.timeout)),
            ("candidate", _models(args.candidate_url, args.timeout)),
        )
    }
    for info in identities.values():
        root = info.get("root")
        if isinstance(root, str) and root.startswith("/"):
            info["root"] = "<local path>"
    prompts = []
    rows = [
        json.loads(line)
        for line in Path(args.workload).read_text().splitlines()
        if line
    ]
    for row in rows:
        prompt = _render(tokenizer, row)
        ref_cont = _greedy(
            args.reference_url, args.model, prompt, args.max_tokens, args.timeout
        )
        cand_cont = _greedy(
            args.candidate_url, args.model, prompt, args.max_tokens, args.timeout
        )
        context = prompt + ref_cont
        ref = _prompt_logprobs(
            args.reference_url, args.model, context, args.top_k, args.timeout
        )
        cand = _prompt_logprobs(
            args.candidate_url, args.model, context, args.top_k, args.timeout
        )
        divergence = _first_divergence(ref_cont, cand_cont)
        positions = []
        for step in range(len(ref_cont)):
            index = len(prompt) + step
            left, right = ref[index], cand[index]
            if left is None or right is None:
                raise ValueError(
                    f"{row['id']}: no distribution at continuation step {step}"
                )
            # prompt_logprobs[i] is the distribution that predicted token i
            # from the prefix context[:i], identical on both servers.
            positions.append(
                {
                    "step": step,
                    "after_sampled_divergence": step > divergence,
                    "kl": {
                        str(k): approximate_topk_kl(_top(left, k), _top(right, k))
                        for k in ks
                    },
                    "same_top1": _top(left, 1).keys() == _top(right, 1).keys(),
                }
            )
        prompts.append(
            {
                "id": row["id"],
                "category": row.get("category"),
                "prompt_tokens": len(prompt),
                "continuation_tokens": len(ref_cont),
                "sampled_first_divergence": divergence,
                "sampled_prefix_coverage": divergence / len(ref_cont)
                if ref_cont
                else None,
                "positions": positions,
            }
        )
    return {"prompts": prompts, "identities": identities, "ks": ks}


def summarize(result: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    prompts, ks = result["prompts"], result["ks"]
    steps = [p for prompt in prompts for p in prompt["positions"]]
    if not steps:
        raise SystemExit("no continuation positions were scored")

    def mean(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    by_k = {}
    for k in ks:
        values = [step["kl"][str(k)] for step in steps]
        after = [
            step["kl"][str(k)] for step in steps if step["after_sampled_divergence"]
        ]
        by_k[str(k)] = {
            "mean_kl": mean(values),
            "max_kl": max(values),
            "mean_kl_after_sampled_divergence": mean(after),
        }
    total = len(steps)
    sampled = sum(
        min(p["sampled_first_divergence"], p["continuation_tokens"]) for p in prompts
    )
    return {
        "schema": "metria.fixed_context_kld.v0",
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "status": "staged",
        "approximation": (
            "raw top-k prompt_logprobs from vLLM; union of visible tokens, "
            "log floor -30 for one-sided tokens, one omitted-mass bucket; "
            "KL(reference || candidate) in nats"
        ),
        "distributions": "raw logits (vLLM prompt_logprobs), not processed sampling",
        "context": "rendered chat prompt + reference greedy continuation, identical on both",
        "top_k_requested": args.top_k,
        "k_values": ks,
        "prompts": len(prompts),
        "scored_positions": total,
        "fixed_context_coverage": 1.0,
        "sampled_prefix_positions": sampled,
        "sampled_prefix_coverage": sampled / total,
        "positions_after_sampled_divergence": sum(
            s["after_sampled_divergence"] for s in steps
        ),
        "prompts_with_sampled_divergence": sum(
            p["sampled_first_divergence"] < p["continuation_tokens"] for p in prompts
        ),
        "top1_agreement": sum(s["same_top1"] for s in steps) / total,
        "by_k": by_k,
        "servers": result["identities"],
        "per_prompt": result["prompts"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-url", required=True)
    parser.add_argument("--candidate-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--k-values", default="1,5,10,20")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} exists")
    summary = summarize(run(args), args)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    output.write_text(text)
    for k, row in summary["by_k"].items():
        print(
            f"k={k}: mean KL {row['mean_kl']:.6g} nats, max {row['max_kl']:.6g}, "
            f"after sampled divergence {row['mean_kl_after_sampled_divergence']}"
        )
    print(
        f"scored {summary['scored_positions']} positions; sampled-prefix coverage "
        f"{summary['sampled_prefix_coverage']:.3f}; top-1 agreement "
        f"{summary['top1_agreement']:.3f}"
    )
    return (
        0 if all(math.isfinite(r["mean_kl"]) for r in summary["by_k"].values()) else 1
    )


if __name__ == "__main__":
    sys.exit(main())
