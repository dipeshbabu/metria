"""Machine-readable support matrix: what each verification profile covers.

Every entry is keyed by its verification scope (or a feature or candidate
engine) and records the engine and versions it is qualified for, devices,
captures, status, retained native evidence and when it must be reviewed
again. Versions come from the constants the verifier enforces, and tests
check every evidence path exists, so this cannot drift from the code.

Statuses:

* ``qualified``: native evidence is retained and the profile is enforced;
* ``staged``: implemented and tested, with partial or no native evidence;
  results are labelled staged and should not gate releases alone;
* ``candidate``: not supported. Listed so its absence is explicit.

Semantic conformance (unit and fixture tests) is not native evidence; only
``evidence`` paths are.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, TextIO

SCHEMA = "metria.support_matrix.v1"
REVIEW_DAYS = 180
STATUSES = ("qualified", "staged", "candidate")
_LLAMACPP_REVISION = "434ddbbc0e30522e897670681e503b797c12b7c1"
_ENGINE_TRIGGERS = (
    "engine version or build changes",
    "model architecture class changes",
    "capture or method version changes",
)
_GPU_TRIGGERS = (*_ENGINE_TRIGGERS, "CUDA, driver or GPU generation changes")


@dataclass(frozen=True)
class Entry:
    key: str
    kind: str  # profile | feature | formal | engine
    title: str
    status: str
    engine: str
    versions: tuple[str, ...]
    devices: tuple[str, ...]
    captures: tuple[str, ...]
    guide: str | None
    evidence: tuple[str, ...] = ()
    qualified_on: str | None = None
    requalify_when: tuple[str, ...] = field(default=_ENGINE_TRIGGERS)
    notes: str = ""

    @property
    def review_by(self) -> str | None:
        if self.qualified_on is None:
            return None
        return (
            date.fromisoformat(self.qualified_on) + timedelta(days=REVIEW_DAYS)
        ).isoformat()

    def as_mapping(self, today: date | None = None) -> dict[str, Any]:
        data = asdict(self)
        data["review_by"] = self.review_by
        if today is not None and self.review_by is not None:
            data["review_due"] = today.isoformat() > self.review_by
        return data


def _vllm() -> dict[str, tuple[str, ...]]:
    from .verification_kv_precision import QUALIFIED_KV_VERSIONS
    from .verification_parallelism import QUALIFIED_PARALLEL_VERSIONS
    from .verification_upgrade import UPGRADE_VERSIONS
    from .verification_vllm import QUALIFIED_VLLM_VERSIONS

    return {
        "vllm": tuple(sorted(QUALIFIED_VLLM_VERSIONS)),
        "kv": tuple(sorted(QUALIFIED_KV_VERSIONS)),
        "parallel": tuple(sorted(QUALIFIED_PARALLEL_VERSIONS)),
        "upgrade": tuple(UPGRADE_VERSIONS),
    }


def _q(name: str) -> str:
    return f"artifacts/qualification/{name}/README.md"


def _llamacpp_entries(llama: tuple[str, ...]) -> tuple[Entry, ...]:
    from .verification_schema import (
        GGUF_QUANTIZATION_SCOPE,
        LLAMACPP_BUILD_SCOPE,
        VERIFICATION_SCOPE,
    )

    return (
        Entry(
            VERIFICATION_SCOPE,
            "profile",
            "llama.cpp CPU thread changes",
            "qualified",
            "llama.cpp",
            llama,
            ("x86-64 CPU",),
            ("token_ids", "process wall time"),
            "metria-verify.md",
            (_q("llamacpp-cpu-threads"),),
            "2026-09-27",
        ),
        Entry(
            LLAMACPP_BUILD_SCOPE,
            "profile",
            "llama.cpp CPU build changes",
            "qualified",
            "llama.cpp",
            llama,
            ("x86-64 CPU",),
            ("token_ids", "process wall time"),
            "llamacpp-build-verification.md",
            (_q("llamacpp-builds"),),
            "2026-09-28",
        ),
        Entry(
            GGUF_QUANTIZATION_SCOPE,
            "profile",
            "GGUF weight quantization",
            "qualified",
            "llama.cpp",
            llama,
            ("x86-64 CPU",),
            ("token_ids", "process wall time"),
            "gguf-quantization-verification.md",
            (_q("gguf-q8-quantization"),),
            "2026-09-28",
        ),
    )


def _vllm_entries(vllm: dict[str, tuple[str, ...]]) -> tuple[Entry, ...]:
    from .verification_parallelism import PARALLELISM_SCOPE
    from .verification_schema import (
        VLLM_KV_PRECISION_SCOPE,
        VLLM_SERVING_SCOPE,
        VLLM_UPGRADE_SCOPE,
        VLLM_VERIFICATION_SCOPE,
    )

    return (
        Entry(
            VLLM_VERIFICATION_SCOPE,
            "profile",
            "vLLM prefix caching",
            "qualified",
            "vLLM",
            vllm["vllm"],
            ("x86-64 CPU", "NVIDIA GPU"),
            ("token_ids", "per-request latency"),
            "vllm-prefix-verification.md",
            (_q("vllm-prefix-cache"), _q("vllm-0.30.0")),
            "2026-09-28",
        ),
        Entry(
            VLLM_UPGRADE_SCOPE,
            "profile",
            "vLLM CPU runtime upgrade",
            "qualified",
            "vLLM",
            vllm["upgrade"],
            ("x86-64 CPU",),
            ("token_ids", "per-request latency"),
            "runtime-upgrade-verification.md",
            (_q("vllm-cpu-upgrade"),),
            "2026-09-28",
        ),
        Entry(
            VLLM_SERVING_SCOPE,
            "profile",
            "vLLM serving and memory",
            "qualified",
            "vLLM",
            vllm["vllm"],
            ("x86-64 CPU", "NVIDIA GPU"),
            ("token_ids", "TTFT and inter-token timing", "KV and device memory"),
            "serving-measurements.md",
            (_q("vllm-serving"),),
            "2026-09-28",
        ),
        Entry(
            VLLM_KV_PRECISION_SCOPE,
            "profile",
            "vLLM FP8 KV cache",
            "qualified",
            "vLLM",
            vllm["kv"],
            ("NVIDIA GPU, compute capability 8.9+ (L4 qualified)",),
            ("token_ids", "KV capacity"),
            "fp8-kv-cache-verification.md",
            (_q("fp8-kv-cache-verify-l4"), _q("l4-native-gpu")),
            "2026-11-13",
            _GPU_TRIGGERS,
            "Unsupported devices are refused; see artifacts/qualification/fp8-unsupported.",
        ),
        Entry(
            PARALLELISM_SCOPE,
            "profile",
            "vLLM tensor/pipeline parallelism",
            "staged",
            "vLLM",
            vllm["parallel"],
            ("2+ NVIDIA GPUs (2x L4 observed)",),
            ("token_ids", "numerics environment"),
            "parallelism-verification.md",
            (_q("parallelism-l4"),),
            "2026-11-23",
            _GPU_TRIGGERS,
            "PCIe hosts may need NCCL_P2P_DISABLE=1.",
        ),
    )


def _other_entries(vllm: dict[str, tuple[str, ...]]) -> tuple[Entry, ...]:
    from .verification_schema import ENDPOINT_SCOPE

    return (
        Entry(
            ENDPOINT_SCOPE,
            "profile",
            "Remote OpenAI-compatible endpoints",
            "staged",
            "OpenAI-compatible server (vLLM flavor observed)",
            ("server-reported",),
            ("any host reachable over https, or loopback http",),
            ("token_ids", "client latency", "batch invariance", "seeded sampling"),
            "endpoint-verification.md",
            (
                _q("endpoint-cpu"),
                _q("endpoint-sampling-cpu"),
                _q("endpoint-concurrency-cpu"),
                _q("endpoint-fp8-l4"),
            ),
            "2026-11-23",
            (*_ENGINE_TRIGGERS, "server deployment or flavor changes"),
            "Identity is server-claimed unless host collectors are configured.",
        ),
        Entry(
            "feature:trajectory_kld",
            "feature",
            "Trajectory KL divergence",
            "staged",
            "vLLM",
            vllm["vllm"],
            ("x86-64 CPU", "NVIDIA GPU"),
            ("top-k logprobs",),
            "staged-capabilities.md",
            (_q("vllm-trajectory-kld-cpu"), _q("trajectory-kld-qwen05b")),
            "2026-11-13",
            notes="Top-k approximation; not a policy-grade fidelity score yet.",
        ),
        Entry(
            "feature:fixed_context_kld",
            "feature",
            "Fixed-context KL divergence",
            "staged",
            "vLLM server",
            ("metria.fixed_context_kld 0.1.0",),
            ("NVIDIA GPU",),
            ("prompt logprobs",),
            "endpoint-verification.md",
            (_q("fixed-context-kld-l4"),),
            notes=(
                "Top-k approximation on frozen contexts; one model family on one "
                "L4. Ranks changes; no calibrated threshold."
            ),
        ),
        Entry(
            "feature:paired_task_checks",
            "feature",
            "Paired task-check comparisons",
            "qualified",
            "any profile with task checks",
            ("metria.paired_task_check v1",),
            ("any",),
            ("task-check outcomes",),
            "verification-policies.md",
            ("artifacts/qualification/paired-quality/results.json",),
            "2026-12-03",
            ("method version changes",),
            "Qualified by simulation, not native runs.",
        ),
    )


def _endpoint_feature_entries() -> tuple[Entry, ...]:
    return (
        Entry(
            "feature:streaming_latency",
            "feature",
            "Endpoint streaming latency",
            "staged",
            "OpenAI-compatible server",
            ("metria.streaming_latency v1",),
            ("any endpoint host",),
            ("SSE event timing", "native token counts"),
            "endpoint-verification.md",
            (_q("endpoint-load-l4"),),
            notes=(
                "Native A/A and load-change evidence on one L4 with vLLM 0.30.0; "
                "client wall-clock timing includes the network."
            ),
        ),
        Entry(
            "feature:host_collectors",
            "feature",
            "Signed host evidence collectors",
            "staged",
            "vLLM server host",
            ("metria.endpoint_evidence.v1",),
            ("Linux host",),
            ("process flags", "model files", "GPU inventory"),
            "endpoint-collector.md",
            (_q("endpoint-collector-l4"),),
            notes=(
                "Native two-server evidence on one L4 with vLLM 0.30.0; "
                "collector_observed is not hardware attestation."
            ),
        ),
    )


_FORMAL_TRIGGERS = ("model, checker or schema version changes",)
_MODEL_ONLY = (
    "Model-qualified only (scope: model). Implementation claims are unsupported "
    "until engine correspondence is verified."
)


def _formal(key: str, title: str, schema: str, artifact: str, notes: str) -> Entry:
    return Entry(
        f"formal:{key}",
        "formal",
        title,
        "staged",
        "Metria CPU model or reference",
        (schema,),
        ("CPU",),
        (),
        "formal-contracts.md",
        evidence=(f"artifacts/formal/{artifact}/README.md",),
        requalify_when=_FORMAL_TRIGGERS,
        notes=notes,
    )


def _formal_entries() -> tuple[Entry, ...]:
    return (
        _formal(
            "gate",
            "Formal gate requirements",
            "metria.formal_policy.v1",
            "gate-fail-closed",
            "Enforced by metria gate; the decision rule is model-checked.",
        ),
        _formal(
            "kv_cache",
            "KV-cache lifecycle model",
            "metria.kv_cache_model_check.v1",
            "kv-cache",
            _MODEL_ONLY,
        ),
        _formal(
            "kv_trace",
            "KV-cache trace conformance",
            "metria.kv_cache_trace.v1",
            "kv-trace",
            "Qualified for the Metria reference allocator only; the vLLM v1 mapping is staged.",
        ),
        _formal(
            "counterexamples",
            "Replayable counterexamples",
            "metria.formal_counterexample.v1",
            "counterexamples",
            "Model and reference-allocator harnesses only; no engine replay mapping.",
        ),
        _formal(
            "numeric",
            "FP8 E4M3 error bound",
            "metria.numeric_bound_certificate.v1",
            "numeric",
            "Checked certificate for the CPU reference semantics; native kernels unqualified.",
        ),
        _formal(
            "greedy",
            "Greedy token stability",
            "metria.greedy_certificate.v1",
            "greedy",
            "Needs a sound full-vocabulary logit bound; real-model bounds unavailable.",
        ),
        _formal(
            "kernels",
            "Kernel equivalence evidence",
            "metria.kernel_contract.v1",
            "kernels",
            "Built-in integer reduction checker; the Alive2 adapter is not run on this host.",
        ),
        _formal(
            "speculative",
            "Speculative decoding preservation",
            "metria.speculative_contract.v1",
            "speculative",
            _MODEL_ONLY,
        ),
        _formal(
            "scheduler",
            "Scheduler lifecycle model",
            "metria.scheduler_model_check.v1",
            "scheduler",
            _MODEL_ONLY,
        ),
        _formal(
            "distributed",
            "KV-transfer ownership protocol",
            "metria.distributed_model_check.v1",
            "distributed",
            "One prefill and one decode worker; other topologies unsupported.",
        ),
    )


def _candidate_entries() -> tuple[Entry, ...]:
    return (
        Entry(
            "engine:sglang",
            "engine",
            "SGLang",
            "candidate",
            "SGLang",
            (),
            (),
            (),
            None,
            notes="Not supported. Next targeted engine for a specific user change.",
        ),
        Entry(
            "engine:tensorrt-llm",
            "engine",
            "TensorRT-LLM",
            "candidate",
            "TensorRT-LLM",
            (),
            (),
            (),
            None,
            notes="Not supported; awaiting a concrete profile.",
        ),
        Entry(
            "engine:mlx",
            "engine",
            "MLX",
            "candidate",
            "MLX",
            (),
            (),
            (),
            None,
            notes="Not supported; awaiting a concrete profile.",
        ),
    )


def entries() -> tuple[Entry, ...]:
    vllm = _vllm()
    llama = (f"{_LLAMACPP_REVISION[:12]} + Metria capture patch",)
    return (
        *_llamacpp_entries(llama),
        *_vllm_entries(vllm),
        *_other_entries(vllm),
        *_endpoint_feature_entries(),
        *_formal_entries(),
        *_candidate_entries(),
    )


def matrix(today: date | None = None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "review_days": REVIEW_DAYS,
        "entries": [entry.as_mapping(today) for entry in entries()],
    }


def render_markdown() -> str:
    """The generated reference page (no dates relative to today)."""

    lines = [
        "# Support matrix",
        "",
        "<!-- Generated by `metria support --markdown`; do not edit by hand. -->",
        "",
        "What each verification profile is qualified for, from the versions the",
        "verifier enforces and the native evidence retained in this repository.",
        "`qualified` means native evidence is retained; `staged` means implemented and",
        "tested with partial or no native evidence; `candidate` means not supported.",
        f"Each qualification should be reviewed {REVIEW_DAYS} days after it was",
        "recorded, or earlier when a requalification trigger occurs. Run",
        "`metria support` to see which reviews are due.",
        "",
        "| Profile | Status | Engine | Versions | Devices | Review by | Evidence |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in entries():
        title = (
            f"[{entry.title}](../guides/{entry.guide})" if entry.guide else entry.title
        )
        evidence = (
            ", ".join(
                f"[{path.split('/')[-2]}](../../{path})" for path in entry.evidence
            )
            or "none"
        )
        lines.append(
            f"| {title} | {entry.status} | {entry.engine} | "
            f"{', '.join(f'`{v}`' for v in entry.versions) or '-'} | "
            f"{', '.join(entry.devices) or '-'} | {entry.review_by or '-'} | {evidence} |"
        )
    lines += ["", "## Notes", ""]
    for entry in entries():
        triggers = "; ".join(entry.requalify_when)
        note = f" {entry.notes}" if entry.notes else ""
        lines.append(
            f"- **{entry.title}** (`{entry.key}`): requalify when {triggers}.{note}"
        )
    return "\n".join(lines) + "\n"


def add_support_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "support", help="show which profiles, engines and devices are qualified"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", dest="json_output", action="store_true")
    output.add_argument(
        "--markdown", action="store_true", help="print the reference page"
    )


def support_command(args: Any, stdout: TextIO, today: date | None = None) -> int:
    today = today or date.today()
    if args.markdown:
        stdout.write(render_markdown())
        return 0
    data = matrix(today)
    if args.json_output:
        stdout.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
        return 0
    for entry in data["entries"]:
        due = " (review due)" if entry.get("review_due") else ""
        versions = ", ".join(entry["versions"]) or "-"
        stdout.write(
            f"{entry['status']:<9} {entry['title']}: {entry['engine']} {versions}{due}\n"
        )
    return 0
