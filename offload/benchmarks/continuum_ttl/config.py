"""CLI configuration for the Continuum reproduction."""

from __future__ import annotations

import argparse

from offload.benchmarks.measurement.phase_order import PHASE_ORDER_MODES

PHASES = (
    "vanilla_vllm",
    "program_fcfs",
    "static_ttl",
    "adaptive_ttl",
    "program_fcfs_offload",
    "static_ttl_offload",
    "adaptive_ttl_offload",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--dataset-kind",
        choices=("agencybench", "swebench"),
        default="agencybench",
        help=(
            "Select the Agentrix record schema used to construct the multi-turn "
            "TTL replay."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--vllm-api-profile",
        choices=("vllm010", "current"),
        default="vllm010",
    )
    parser.add_argument("--phases", default=",".join(PHASES))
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
    parser.add_argument("--program-count", type=int, default=24)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--arrival-rate-jps", type=float, default=2.0)
    parser.add_argument("--tool-mean-ms", type=float, default=100.0)
    parser.add_argument("--tool-cv", type=float, default=0.8)
    parser.add_argument("--base-prompt-tokens", type=int, default=1024)
    parser.add_argument("--turn-prompt-tokens", type=int, default=24)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--num-gpu-blocks-override", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--kv-offloading-size", type=float, default=8.0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--load-format", default="auto")
    parser.add_argument(
        "--static-ttl-mode",
        choices=("cost_model", "fixed"),
        default="cost_model",
    )
    parser.add_argument("--static-ttl-ms", type=float, default=150.0)
    parser.add_argument("--static-ttl-reference-tokens", type=int, default=0)
    parser.add_argument("--history-threshold", type=int, default=100)
    parser.add_argument("--history-window", type=int, default=2048)
    parser.add_argument("--history-input", default=None)
    parser.add_argument("--history-output", default=None)
    parser.add_argument("--warmup-program-count", type=int, default=200)
    parser.add_argument("--warmup-seed", type=int, default=100000)
    parser.add_argument(
        "--queue-wait-calibration-program-count",
        type=int,
        default=24,
    )
    parser.add_argument("--queue-wait-calibration-seed", type=int, default=200000)
    parser.add_argument("--pin-headroom-fraction", type=float, default=0.0)
    parser.add_argument(
        "--min-natural-prefix-eviction-probability",
        type=float,
        default=0.5,
    )
    parser.add_argument("--max-ttl-ms", type=float, default=2000.0)
    parser.add_argument("--prefill-ms-per-token", type=float, default=0.0)
    parser.add_argument(
        "--prefill-profile-tokens",
        default="256,512,1024,1536,2048",
    )
    parser.add_argument(
        "--prefill-profile-fit",
        choices=("piecewise", "quadratic"),
        default="quadratic",
    )
    parser.add_argument("--prefill-profile-warmup-runs", type=int, default=1)
    parser.add_argument("--prefill-profile-repeats", type=int, default=3)
    parser.add_argument(
        "--offload-reload-cost-source",
        choices=("native_reference", "prefill"),
        default="native_reference",
        help=(
            "Cost input for TTL phases with native CPU offload. "
            "native_reference derives a per-token restore model from an earlier "
            "program_fcfs_offload phase in the same run."
        ),
    )
    parser.add_argument(
        "--native-reload-cost-multiplier",
        type=float,
        default=1.0,
        help=(
            "Sensitivity multiplier applied to the same-run native CPU-load "
            "cost model used by offload TTL phases."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    validate_args(args)
    return args


def selected_phases(value: str) -> tuple[str, ...]:
    phases = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(phases) - set(PHASES))
    if unknown:
        raise ValueError("unknown Continuum phase(s): " + ",".join(unknown))
    if not phases:
        raise ValueError("at least one Continuum phase is required")
    return phases


def prefill_profile_token_sizes(value: str, max_prompt_tokens: int) -> tuple[int, ...]:
    try:
        requested = {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as exc:
        raise ValueError(
            "prefill profile tokens must be comma-separated integers"
        ) from exc
    if any(tokens <= 0 for tokens in requested):
        raise ValueError("prefill profile token sizes must be positive")
    sizes = {min(tokens, max_prompt_tokens) for tokens in requested}
    sizes.add(max_prompt_tokens)
    return tuple(sorted(tokens for tokens in sizes if tokens > 0))


def validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "phase_order", "fixed") not in PHASE_ORDER_MODES:
        raise ValueError(f"phase-order must be one of {PHASE_ORDER_MODES}")
    if args.program_count <= 0:
        raise ValueError("program-count must be positive")
    if args.turns <= 1:
        raise ValueError("turns must be greater than one")
    if args.arrival_rate_jps <= 0:
        raise ValueError("arrival-rate-jps must be positive")
    if args.output_tokens <= 0:
        raise ValueError("output-tokens must be positive")
    max_prompt_tokens = args.max_model_len - args.output_tokens
    if max_prompt_tokens <= 0:
        raise ValueError("max-model-len must exceed output-tokens")
    if args.base_prompt_tokens > max_prompt_tokens:
        raise ValueError("base-prompt-tokens must fit within the prompt budget")
    if args.warmup_program_count < 0:
        raise ValueError("warmup-program-count cannot be negative")
    if args.queue_wait_calibration_program_count < 0:
        raise ValueError("queue-wait-calibration-program-count cannot be negative")
    if not 0.0 <= args.pin_headroom_fraction < 1.0:
        raise ValueError("pin-headroom-fraction must be in [0, 1)")
    if not 0.0 <= args.min_natural_prefix_eviction_probability <= 1.0:
        raise ValueError("min-natural-prefix-eviction-probability must be in [0, 1]")
    if args.history_window <= 0:
        raise ValueError("history-window must be positive")
    if args.history_threshold < 0:
        raise ValueError("history-threshold cannot be negative")
    if args.static_ttl_ms < 0 or args.max_ttl_ms < 0:
        raise ValueError("TTL values cannot be negative")
    if args.prefill_ms_per_token < 0:
        raise ValueError("prefill-ms-per-token cannot be negative")
    if args.kv_offloading_size <= 0:
        raise ValueError("kv-offloading-size must be positive")
    if args.native_reload_cost_multiplier <= 0:
        raise ValueError("native-reload-cost-multiplier must be positive")
    if args.prefill_profile_warmup_runs < 0:
        raise ValueError("prefill-profile-warmup-runs cannot be negative")
    if args.prefill_profile_repeats <= 0:
        raise ValueError("prefill-profile-repeats must be positive")
    prefill_profile_token_sizes(args.prefill_profile_tokens, max_prompt_tokens)
