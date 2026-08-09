"""CLI arguments and benchmark configuration helpers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from offload.benchmarks.paths import (
    DEFAULT_DATA_ROOT,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_VLLM_SOURCE,
)
from offload.integrations.vllm_compat import (
    VLLM_010_PROFILE,
    VLLM_API_PROFILES,
)

POLICY_PHASES = {
    "cpu_offload_preload_policy",
    "cpu_offload_background_prefetch_policy",
}
TTL_ONLY_PHASE = "ttl_only_policy"
NATIVE_CPU_DRAM_PHASE = "cpu_dram_offloading_baseline"
CPU_CAPACITY_LIMITED_PHASE = "cpu_capacity_limited_baseline"
PREFETCH_COVERAGE_PHASE = "cpu_dram_prefetch_coverage"
NATIVE_OFFLOAD_PHASES = POLICY_PHASES | {
    NATIVE_CPU_DRAM_PHASE,
    CPU_CAPACITY_LIMITED_PHASE,
}
VLLM_010_SUPPORTED_PHASES = {
    "baseline_vllm",
    "shared_prefix_only",
}
CONCURRENT_WORKLOAD_GRID = {
    "low": {"concurrency": 1, "prompt_tokens": 768, "gpu_blocks": 256},
    "medium": {"concurrency": 2, "prompt_tokens": 768, "gpu_blocks": 256},
    "high": {"concurrency": 4, "prompt_tokens": 768, "gpu_blocks": 256},
    "extreme": {"concurrency": 4, "prompt_tokens": 1024, "gpu_blocks": 128},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--dataset", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT_ROOT / "dag_policy.json")
    )
    parser.add_argument(
        "--vllm-api-profile",
        choices=VLLM_API_PROFILES,
        default="current",
        help="Select the vLLM API compatibility profile.",
    )
    parser.add_argument(
        "--vllm-source",
        default=DEFAULT_VLLM_SOURCE,
        help=(
            "vLLM import source: auto selects the built Agentrix checkout; "
            "environment uses the package installed in this Python environment; "
            "an absolute path selects an explicit source checkout."
        ),
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--min-subtasks", type=int, default=3)
    parser.add_argument("--branches", type=int, default=3)
    parser.add_argument("--branch-sweep", default=None)
    parser.add_argument("--shared-tokens", type=int, default=256)
    parser.add_argument("--shared-token-sweep", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--output-tokens", type=int, default=4)
    parser.add_argument("--prefetch-output-tokens", type=int, default=1)
    parser.add_argument("--prefetch-timeout-s", type=float, default=30.0)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--num-gpu-blocks-override", type=int, default=256)
    parser.add_argument("--num-gpu-blocks-override-sweep", default=None)
    parser.add_argument(
        "--disable-prefix-caching",
        action="store_true",
        help="Disable vLLM prefix cache for baseline ablation runs.",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--load-format", default=None)
    parser.add_argument("--kv-offloading-size", type=float, default=0.0)
    parser.add_argument("--kv-offloading-size-sweep", default=None)
    parser.add_argument(
        "--lifecycle-accounting",
        action="store_true",
        help="Enable strict canonical KV lifecycle accounting.",
    )
    parser.add_argument(
        "--lifecycle-run-id",
        default=None,
        help="Immutable schedule-slot identifier required by strict accounting.",
    )
    parser.add_argument("--native-protect-shared-prefix", action="store_true")
    parser.add_argument("--native-min-offload-tokens", type=int, default=None)
    parser.add_argument("--native-max-offload-tokens", type=int, default=None)
    parser.add_argument("--native-policy-offload-window-tokens", type=int, default=None)
    parser.add_argument("--native-policy-offload-window-sweep", default=None)
    parser.add_argument("--native-allowed-offload-labels", default="l1")
    parser.add_argument(
        "--native-block-tier-aggregation",
        choices=["highest", "softmax"],
        default="softmax",
        help=(
            "How to adapt mixed-tier tokens inside one KV block before passing "
            "block labels to native vLLM offload. highest keeps the legacy "
            "single strongest tier behavior; softmax keeps per-tier coverage "
            "metadata and selects the effective label from softmax weights."
        ),
    )
    parser.add_argument(
        "--native-block-tier-softmax-temperature",
        type=float,
        default=1.0,
        help="Temperature for softmax mixed-tier block aggregation.",
    )
    parser.add_argument("--native-policy-natural-prefix-pressure", action="store_true")
    parser.add_argument("--native-selective-offload", action="store_true")
    parser.add_argument("--native-selective-min-gpu-pressure", type=float, default=0.85)
    parser.add_argument("--native-selective-min-next-use-distance", type=int, default=1)
    parser.add_argument("--native-selective-max-next-use-distance", type=int, default=0)
    parser.add_argument(
        "--native-selective-restore-ms-per-block", type=float, default=None
    )
    parser.add_argument(
        "--native-selective-min-benefit-ms-per-block", type=float, default=0.0
    )
    parser.add_argument(
        "--native-selective-l0-offload-pressure-threshold",
        type=float,
        default=0.98,
    )
    parser.add_argument(
        "--native-selective-near-next-use-penalty-ms",
        type=float,
        default=0.0,
    )
    parser.add_argument("--native-selective-max-blocks", type=int, default=0)
    parser.add_argument(
        "--native-selective-require-contiguous-prefix",
        action="store_true",
    )
    parser.add_argument(
        "--native-disable-fanout-reuse-admission",
        dest="native_fanout_reuse_admission",
        action="store_false",
        default=True,
        help=(
            "Disable project-side admission bias for shared fanout blocks. "
            "By default, shared candidates are allowed through so new vLLM can "
            "dedupe them with Reuse shared fanout CPU admissions."
        ),
    )
    parser.add_argument("--native-admission-audit", action="store_true")
    parser.add_argument("--native-fair-evict", action="store_true")
    parser.add_argument(
        "--native-evict-after-store-complete",
        action="store_true",
        help=(
            "After native store completes, evict the stored source blocks from "
            "the vLLM GPU prefix-cache index so later prefetch/load observes "
            "CPU residency instead of already_gpu."
        ),
    )
    parser.add_argument("--max-valid-policy-hit-ratio", type=float, default=0.95)
    parser.add_argument("--max-valid-evict-hit-ratio", type=float, default=0.05)
    parser.add_argument("--predicted-tool-ms", type=float, default=300.0)
    parser.add_argument("--ttl-only-duration-ms", type=float, default=None)
    parser.add_argument("--ttl-cost-prefill-ms-per-token", type=float, default=0.05)
    parser.add_argument("--ttl-cost-queue-wait-ms", type=float, default=None)
    parser.add_argument("--ttl-cost-memoryfulness", type=float, default=1.0)
    parser.add_argument("--ttl-cost-pressure-factor", type=float, default=0.0)
    parser.add_argument(
        "--ttl-only-refresh-at",
        choices=["request_start", "after_tool_wait"],
        default="request_start",
    )
    parser.add_argument("--overlap-prefetch-with-tool-gap", action="store_true")
    parser.add_argument(
        "--overlap-gap-source",
        choices=["synthetic", "sibling", "surrogate_tool", "surrogate_tool_sibling"],
        default="synthetic",
    )
    parser.add_argument("--overlap-tool-ms", type=float, default=None)
    parser.add_argument("--surrogate-tool-ms", type=float, default=None)
    parser.add_argument("--surrogate-tool-bytes", type=int, default=65536)
    parser.add_argument("--cache-pollution-tokens", type=int, default=0)
    parser.add_argument("--cache-pollution-requests", type=int, default=0)
    parser.add_argument("--cache-pollution-output-tokens", type=int, default=1)
    parser.add_argument("--cache-pollution-phases", default="shared_prefix_only")
    parser.add_argument("--concurrent-workload-enabled", action="store_true")
    parser.add_argument(
        "--concurrent-workload-source",
        default=str(DEFAULT_DATA_ROOT),
        help=(
            "Agentrix benchmark JSONL file or data directory for all concurrent "
            "requests."
        ),
    )
    parser.add_argument(
        "--concurrent-workload-level",
        choices=["custom", "low", "medium", "high", "extreme"],
        default="custom",
    )
    parser.add_argument("--concurrent-workload-sweep", default=None)
    parser.add_argument("--concurrent-workload-concurrency", type=int, default=1)
    parser.add_argument(
        "--concurrent-workload-execution-batch-size",
        type=int,
        default=0,
        help=(
            "Maximum number of concurrent workload requests submitted to one "
            "llm.generate call. 0 uses --concurrent-workload-concurrency."
        ),
    )
    parser.add_argument("--concurrent-workload-prompt-tokens", type=int, default=768)
    parser.add_argument("--concurrent-workload-seed", type=int, default=0)
    parser.add_argument(
        "--concurrent-workload-phases",
        default="",
        help=(
            "Comma-separated phase names for concurrent workload runs; empty runs all "
            "phases."
        ),
    )
    parser.add_argument(
        "--concurrent-workload-prefetch-before-repeat", action="store_true"
    )
    parser.add_argument(
        "--concurrent-workload-prefetch-max-requests", type=int, default=0
    )
    parser.add_argument("--gpu-pressure", type=float, default=0.9)
    parser.add_argument("--sidecar-gpu-blocks", type=int, default=4096)
    parser.add_argument("--sidecar-cpu-blocks", type=int, default=4096)
    parser.add_argument("--sidecar-block-bytes", type=int, default=256)
    parser.add_argument("--sidecar-preload", action="store_true")
    parser.add_argument("--cpu-capacity-limited-baseline", action="store_true")
    parser.add_argument("--ssd-tier-enabled", action="store_true")
    parser.add_argument(
        "--ssd-tier-policy-scope",
        choices=["background_prefetch", "preload_policy", "policy_phases"],
        default="background_prefetch",
    )
    parser.add_argument("--ssd-tier-cpu-blocks", type=int, default=0)
    parser.add_argument("--ssd-tier-high-watermark", type=float, default=0.8)
    parser.add_argument("--ssd-tier-low-watermark", type=float, default=0.6)
    parser.add_argument("--ssd-tier-prefetch-reserve-blocks", type=int, default=4)
    parser.add_argument("--ssd-tier-demote-lead-nodes", type=int, default=2)
    parser.add_argument("--ssd-tier-warmup-lead-nodes", type=int, default=1)
    parser.add_argument("--ssd-tier-write-ms-per-block", type=float, default=0.05)
    parser.add_argument("--ssd-tier-read-ms-per-block", type=float, default=0.08)
    parser.add_argument(
        "--ssd-tier-io-mode",
        choices=["analytic", "file"],
        default="analytic",
    )
    parser.add_argument(
        "--ssd-tier-io-dir",
        default=str(DEFAULT_OUTPUT_ROOT / "ssd_tier_io"),
    )
    parser.add_argument("--ssd-tier-io-bytes-per-block", type=int, default=256)
    parser.add_argument("--native-ssd-tier-read-threads", type=int, default=16)
    parser.add_argument("--native-ssd-tier-write-threads", type=int, default=16)
    parser.add_argument("--native-secondary-promotion-blocks", type=int, default=None)
    parser.add_argument(
        "--native-prefetch-secondary-promotion-blocks",
        type=int,
        default=0,
    )
    parser.add_argument("--native-prefetch-cost-aware-admission", action="store_true")
    parser.add_argument("--native-prefetch-use-real-gap-budget", action="store_true")
    parser.add_argument(
        "--native-prefetch-profile-ms-per-block", type=float, default=1.5
    )
    parser.add_argument(
        "--native-prefetch-benefit-ms-per-block", type=float, default=None
    )
    parser.add_argument(
        "--native-prefetch-min-benefit-ms-per-block", type=float, default=0.0
    )
    parser.add_argument("--native-prefetch-max-exposed-ms", type=float, default=16.0)
    parser.add_argument(
        "--native-prefetch-require-target-next-use", action="store_true"
    )
    parser.add_argument("--native-prefetch-critical-topk-blocks", type=int, default=0)
    parser.add_argument(
        "--native-prefetch-critical-min-benefit-ms-per-block",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--native-prefetch-require-positive-net-benefit",
        action="store_true",
    )
    parser.add_argument("--profile-recompute-ms-per-block", action="store_true")
    parser.add_argument("--profile-recompute-tokens", type=int, default=256)
    parser.add_argument("--profile-recompute-runs", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup-runs", type=int, default=1)
    args = parser.parse_args()
    if args.lifecycle_accounting and not args.lifecycle_run_id:
        parser.error("--lifecycle-accounting requires --lifecycle-run-id")
    return args


def parse_int_list(raw: str | None) -> list[int]:
    if raw is None or not raw.strip():
        return []
    values = []
    for item in raw.split(","):
        value = item.strip()
        if not value:
            continue
        values.append(int(value))
    return values


def parse_float_list(raw: str | None) -> list[float]:
    if raw is None or not raw.strip():
        return []
    values = []
    for item in raw.split(","):
        value = item.strip()
        if not value:
            continue
        values.append(float(value))
    return values


def parse_str_list(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_concurrent_workload_configs(
    args: argparse.Namespace,
    gpu_block_values: list[int] | None = None,
) -> list[dict[str, int | str]]:
    levels = parse_str_list(args.concurrent_workload_sweep)
    if not levels and args.concurrent_workload_level != "custom":
        levels = [args.concurrent_workload_level]
    if levels:
        configs: list[dict[str, int | str]] = []
        for level in levels:
            if level not in CONCURRENT_WORKLOAD_GRID:
                raise ValueError(f"unknown concurrent workload grid level: {level}")
            grid = CONCURRENT_WORKLOAD_GRID[level]
            configs.append(
                {
                    "level": level,
                    "concurrency": grid["concurrency"],
                    "prompt_tokens": grid["prompt_tokens"],
                    "gpu_blocks": grid["gpu_blocks"],
                }
            )
        return configs

    block_values = gpu_block_values or [args.num_gpu_blocks_override]
    return [
        {
            "level": "custom",
            "concurrency": max(1, int(args.concurrent_workload_concurrency)),
            "prompt_tokens": max(1, int(args.concurrent_workload_prompt_tokens)),
            "gpu_blocks": gpu_blocks,
        }
        for gpu_blocks in block_values
    ]


def concurrent_workload_execution_batch_size(args: argparse.Namespace) -> int:
    configured = int(getattr(args, "concurrent_workload_execution_batch_size", 0) or 0)
    logical_concurrency = max(
        1,
        int(getattr(args, "concurrent_workload_concurrency", 1) or 1),
    )
    if configured <= 0:
        return logical_concurrency
    return max(1, min(configured, logical_concurrency))


def filter_concurrent_workload_phase_specs(
    phase_specs: list[tuple[str, int | None, int | None, bool, str]],
    args: argparse.Namespace,
) -> list[tuple[str, int | None, int | None, bool, str]]:
    selected_phases = set(parse_str_list(args.concurrent_workload_phases))
    known_phases = {phase_name for phase_name, *_ in phase_specs}
    unknown_phases = sorted(selected_phases - known_phases)
    if unknown_phases:
        raise ValueError(
            "unknown concurrent workload phase(s): " + ",".join(unknown_phases)
        )
    if selected_phases:
        phase_specs = [
            phase_spec for phase_spec in phase_specs if phase_spec[0] in selected_phases
        ]
    return filter_phase_specs_for_vllm_profile(phase_specs, args)


def is_vllm_010_profile(args: argparse.Namespace) -> bool:
    return getattr(args, "vllm_api_profile", "current") == VLLM_010_PROFILE


def native_kv_transfer_params_enabled(args: argparse.Namespace) -> bool:
    return not is_vllm_010_profile(args)


def filter_phase_specs_for_vllm_profile(
    phase_specs: list[tuple[Any, ...]],
    args: argparse.Namespace,
) -> list[tuple[Any, ...]]:
    if not is_vllm_010_profile(args):
        return phase_specs
    return [
        phase_spec
        for phase_spec in phase_specs
        if str(phase_spec[0]) in VLLM_010_SUPPORTED_PHASES
    ]


def should_use_ssd_tier(
    *,
    args: argparse.Namespace,
    phase: str,
    background_prefetch: bool,
) -> bool:
    if not args.ssd_tier_enabled:
        return False
    if args.ssd_tier_policy_scope == "background_prefetch":
        return background_prefetch
    if args.ssd_tier_policy_scope == "preload_policy":
        return phase == "cpu_offload_preload_policy"
    if args.ssd_tier_policy_scope == "policy_phases":
        return phase in POLICY_PHASES
    return False


def should_use_cpu_capacity_tier(
    *,
    args: argparse.Namespace,
    phase: str,
) -> bool:
    return args.cpu_capacity_limited_baseline and phase == CPU_CAPACITY_LIMITED_PHASE


def policy_native_max_offload_tokens(
    min_offload_tokens: int | None,
    max_offload_tokens: int | None,
    offload_window_tokens: int | None,
) -> int | None:
    if offload_window_tokens is None:
        return max_offload_tokens
    start = min_offload_tokens or 0
    return start + max(0, offload_window_tokens)


def validate_gpu_block_override_capacity(args: argparse.Namespace) -> None:
    """Reject overrides that cannot admit one maximum-length request."""

    override = int(getattr(args, "num_gpu_blocks_override", 0) or 0)
    if override <= 0:
        return
    block_size = int(getattr(args, "block_size", 16) or 0)
    max_model_len = int(getattr(args, "max_model_len", 0) or 0)
    if block_size <= 0 or max_model_len <= 0:
        return

    required_blocks = (max_model_len + block_size - 1) // block_size
    allocatable_blocks = override - 1
    if required_blocks >= allocatable_blocks:
        raise ValueError(
            f"--num-gpu-blocks-override={override} leaves only "
            f"{allocatable_blocks} allocatable blocks after vLLM reserves one "
            f"null block, while --max-model-len={max_model_len} with "
            f"--block-size={block_size} can require {required_blocks} blocks; "
            f"use an override greater than {required_blocks + 1}"
        )


def build_llm_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    validate_gpu_block_override_capacity(args)
    max_num_seqs = 1
    explicit_max_num_seqs = int(
        getattr(args, "llm_max_num_seqs", 0)
        or getattr(args, "langgraph_max_num_seqs", 0)
        or 0
    )
    if explicit_max_num_seqs > 0:
        max_num_seqs = explicit_max_num_seqs
    elif getattr(args, "concurrent_workload_enabled", False):
        max_num_seqs = concurrent_workload_execution_batch_size(args)
    kwargs: dict[str, Any] = {
        "model": args.model,
        "trust_remote_code": True,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": args.max_model_len * max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": True,
        "disable_log_stats": True,
        "enable_prefix_caching": not bool(
            getattr(args, "disable_prefix_caching", False)
        ),
        "disable_hybrid_kv_cache_manager": True,
    }
    if args.load_format:
        kwargs["load_format"] = args.load_format
    if args.num_gpu_blocks_override:
        kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks_override
    if is_vllm_010_profile(args):
        if args.kv_offloading_size > 0:
            raise ValueError(
                "vLLM 0.10.x has no native kv_offloading_size/OffloadingConnector; "
                "set --kv-offloading-size 0 and run the baseline phases"
            )
        if getattr(args, "ssd_tier_enabled", False):
            raise ValueError("native SSD tier is unavailable with vLLM 0.10.x")
        return kwargs
    if args.kv_offloading_size > 0:
        kwargs["kv_offloading_size"] = args.kv_offloading_size
        native_ssd_config = build_native_ssd_kv_transfer_config(args)
        if native_ssd_config is not None:
            kwargs["kv_transfer_config"] = native_ssd_config
        elif getattr(args, "lifecycle_accounting", False):
            kwargs["kv_transfer_config"] = {
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lifecycle_accounting_enabled": True,
                },
            }
    return kwargs


def native_ssd_tier_enabled(args: argparse.Namespace) -> bool:
    return bool(args.ssd_tier_enabled and args.kv_offloading_size > 0)


def build_native_ssd_kv_transfer_config(
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not native_ssd_tier_enabled(args):
        return None
    root_dir = str(Path(args.ssd_tier_io_dir).resolve())
    extra_config: dict[str, Any] = {
        "spec_name": "TieringOffloadingSpec",
        "block_size": int(args.block_size),
        "secondary_tiers": [
            {
                "type": "fs",
                "root_dir": root_dir,
                "n_read_threads": int(args.native_ssd_tier_read_threads),
                "n_write_threads": int(args.native_ssd_tier_write_threads),
            }
        ],
    }
    if getattr(args, "lifecycle_accounting", False):
        extra_config["lifecycle_accounting_enabled"] = True
    if int(args.ssd_tier_cpu_blocks or 0) > 0:
        extra_config["primary_tier_num_blocks"] = int(args.ssd_tier_cpu_blocks)
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_config,
    }


def build_native_ssd_tier_summary(args: argparse.Namespace) -> dict[str, Any]:
    config = build_native_ssd_kv_transfer_config(args)
    if config is None:
        return {
            "enabled": False,
            "reason": (
                "requires --ssd-tier-enabled together with --kv-offloading-size > 0"
            ),
        }
    extra = config["kv_connector_extra_config"]
    secondary = extra["secondary_tiers"][0]
    return {
        "enabled": True,
        "spec_name": extra["spec_name"],
        "connector": config["kv_connector"],
        "block_size": extra["block_size"],
        "root_dir": secondary["root_dir"],
        "read_threads": secondary["n_read_threads"],
        "write_threads": secondary["n_write_threads"],
        "primary_tier_num_blocks": extra.get("primary_tier_num_blocks"),
        "cpu_capacity_source": (
            "primary_tier_num_blocks"
            if extra.get("primary_tier_num_blocks") is not None
            else "kv_offloading_size_gb"
        ),
    }
