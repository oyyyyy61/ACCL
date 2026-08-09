"""CLI configuration for the Tokencake reproduction."""

from __future__ import annotations

import argparse

from offload.benchmarks.measurement.phase_order import PHASE_ORDER_MODES
from offload.benchmarks.paths import (
    DEFAULT_DATA_ROOT,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_VLLM_SOURCE,
)
from offload.integrations.vllm_compat import VLLM_API_PROFILES

DEFAULT_TOKENCAKE_PHASES = (
    "baseline_vllm",
    "tokencake_time",
    "tokencake_reservation_only",
    "tokencake_priority_only",
    "tokencake_space",
    "tokencake_full",
)
ORACLE_TOKENCAKE_PHASES = (
    "oracle_keep",
    "oracle_prefetch",
    "oracle_lifecycle",
)
TOKENCAKE_PHASES = DEFAULT_TOKENCAKE_PHASES + ORACLE_TOKENCAKE_PHASES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
    )
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATA_ROOT),
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT_ROOT / "tokencake.json")
    )
    parser.add_argument(
        "--vllm-api-profile", choices=VLLM_API_PROFILES, default="current"
    )
    parser.add_argument("--vllm-source", default=DEFAULT_VLLM_SOURCE)
    parser.add_argument("--phases", default=",".join(DEFAULT_TOKENCAKE_PHASES))
    parser.add_argument(
        "--phase-order",
        choices=PHASE_ORDER_MODES,
        default="fixed",
        help=(
            "Execute requested phases in their listed or a reproducibly "
            "shuffled order."
        ),
    )
    parser.add_argument("--phase-order-seed", type=int, default=0)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--workflow-count", type=int, default=8)
    parser.add_argument("--min-subtasks", type=int, default=3)
    parser.add_argument("--branches", type=int, default=3)
    parser.add_argument("--shared-tokens", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument(
        "--audit-logprobs",
        type=int,
        default=0,
        help="Record top-N token logprobs for correctness diagnostics only.",
    )
    parser.add_argument(
        "--output-margin-tolerance",
        type=float,
        default=0.0,
        help=(
            "Accept a first divergent greedy token when either phase's top-2 "
            "logprob margin is within this tolerance; requires --audit-logprobs."
        ),
    )
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    parser.add_argument("--num-gpu-blocks-override", type=int, default=256)
    parser.add_argument("--langgraph-max-num-seqs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--load-format", default=None)
    parser.add_argument("--kv-offloading-size", type=float, default=8.0)
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--prefetch-timeout-s", type=float, default=30.0)
    parser.add_argument("--poll-interval-ms", type=float, default=5.0)
    parser.add_argument("--oracle-ttl-slack-ms", type=float, default=25.0)
    parser.add_argument("--tool-mean-ms", type=float, default=300.0)
    parser.add_argument("--tool-cv", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--throughput-tokens-per-ms", type=float, default=2.0)
    parser.add_argument("--prediction-hint-weight", type=float, default=0.5)
    parser.add_argument("--history-ewma-weight", type=float, default=0.5)
    parser.add_argument("--transfer-fixed-ms", type=float, default=0.0)
    parser.add_argument("--d2h-ms-per-block", type=float, default=0.015)
    parser.add_argument("--h2d-ms-per-block", type=float, default=0.015)
    parser.add_argument("--critical-ratio", type=float, default=0.25)
    parser.add_argument("--static-priority-weight", type=float, default=1.0)
    parser.add_argument("--gpu-usage-high", type=float, default=0.85)
    parser.add_argument("--gpu-usage-low", type=float, default=0.60)
    parser.add_argument("--reserve-adjustment-step", type=float, default=0.05)
    parser.add_argument("--initial-reserve-ratio", type=float, default=0.10)
    parser.add_argument("--min-reserve-ratio", type=float, default=0.0)
    parser.add_argument("--max-reserve-ratio", type=float, default=0.50)
    parser.add_argument("--gradual-reservation-cycles", type=int, default=4)
    parser.add_argument("--cpu-buffer-blocks", type=int, default=8192)
    parser.add_argument("--trace-dir", default=None)
    parser.add_argument("--strict-guardrails", action="store_true")
    parser.add_argument("--allow-zero-time-offload", action="store_true")
    args = parser.parse_args()
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "phase_order", "fixed") not in PHASE_ORDER_MODES:
        raise ValueError(f"phase-order must be one of {PHASE_ORDER_MODES}")
    if args.vllm_api_profile != "current":
        raise ValueError("Tokencake requires the current native offload profile")
    if args.kv_offloading_size <= 0:
        raise ValueError("Tokencake requires --kv-offloading-size > 0")
    if args.workflow_count < 2:
        raise ValueError("--workflow-count must be at least 2")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.audit_logprobs < 0:
        raise ValueError("--audit-logprobs must be non-negative")
    if args.output_margin_tolerance < 0:
        raise ValueError("--output-margin-tolerance must be non-negative")
    if args.output_margin_tolerance > 0 and args.audit_logprobs < 2:
        raise ValueError(
            "--output-margin-tolerance requires --audit-logprobs >= 2"
        )
    if args.tool_mean_ms < 0 or args.tool_cv < 0:
        raise ValueError("tool latency parameters must be non-negative")
    if args.oracle_ttl_slack_ms < 0:
        raise ValueError("--oracle-ttl-slack-ms must be non-negative")
    requested = tuple(item.strip() for item in args.phases.split(",") if item.strip())
    unknown = sorted(set(requested) - set(TOKENCAKE_PHASES))
    if unknown:
        raise ValueError("unknown Tokencake phases: " + ",".join(unknown))
    if not requested:
        raise ValueError("at least one Tokencake phase is required")
    args.requested_phases = requested
    args.concurrent_workload_enabled = False
    args.llm_max_num_seqs = args.langgraph_max_num_seqs
    args.ssd_tier_enabled = False
