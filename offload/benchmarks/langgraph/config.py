"""LangGraph benchmark CLI and mode configuration."""

from __future__ import annotations

import argparse
from typing import Any

from offload.integrations.vllm_compat import VLLM_API_PROFILES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--vllm-api-profile",
        choices=VLLM_API_PROFILES,
        default="current",
        help="Select the vLLM API compatibility profile.",
    )
    parser.add_argument(
        "--vllm-source",
        default="auto",
        help=(
            "vLLM import source: auto selects the built Agentrix checkout; "
            "environment uses the package installed in this Python environment; "
            "an absolute path selects an explicit source checkout."
        ),
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=1)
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
    parser.add_argument(
        "--concurrent-langgraph-workflows",
        type=int,
        default=0,
        help=(
            "Run multiple Agentrix workflows through one shared LLM engine with "
            "step-level interleaving. 0 disables this mode."
        ),
    )
    parser.add_argument(
        "--langgraph-paper-baselines",
        action="store_true",
        help=(
            "For concurrent LangGraph runs, use paper-style baselines: run "
            "baseline_vllm in a separate engine with kv_offloading_size=0, then "
            "run cpu_dram_offloading_baseline and the policy in an offload-enabled "
            "engine."
        ),
    )
    parser.add_argument(
        "--langgraph-phases",
        default="",
        help=(
            "Comma-separated concurrent LangGraph phase names to run. "
            "Empty keeps the default phase set."
        ),
    )
    parser.add_argument("--min-subtasks", type=int, default=3)
    parser.add_argument("--branches", type=int, default=3)
    parser.add_argument("--branch-sweep", default=None)
    parser.add_argument(
        "--dag-branch-prompt-mode",
        choices=["full", "medium", "compact"],
        default="full",
        help=(
            "Control AgencyBench branch source rendering. full preserves the "
            "complete branch-local source; medium/compact use deterministic "
            "source digests for prompt-structure ablations."
        ),
    )
    parser.add_argument(
        "--dag-branch-compact-leading-chars",
        type=int,
        default=0,
        help=(
            "Override leading source chars per branch segment when "
            "--dag-branch-prompt-mode is medium or compact. 0 uses the mode default."
        ),
    )
    parser.add_argument(
        "--dag-branch-compact-constraint-chars",
        type=int,
        default=0,
        help=(
            "Override requirement/constraint chars per branch segment when "
            "--dag-branch-prompt-mode is medium or compact. 0 uses the mode default."
        ),
    )
    parser.add_argument("--shared-tokens", type=int, default=256)
    parser.add_argument("--shared-token-sweep", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--output-tokens", type=int, default=4)
    parser.add_argument("--prefetch-output-tokens", type=int, default=1)
    parser.add_argument("--prefetch-timeout-s", type=float, default=30.0)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--num-gpu-blocks-override", type=int, default=256)
    parser.add_argument(
        "--langgraph-max-num-seqs",
        type=int,
        default=0,
        help="Override vLLM max_num_seqs for concurrent LangGraph runs.",
    )
    parser.add_argument(
        "--langgraph-batched-node-execution",
        action="store_true",
        help="Batch ready planner/reviewer nodes from multiple workflows into one LLM.generate call.",
    )
    parser.add_argument(
        "--langgraph-batched-branch-execution",
        action="store_true",
        help=(
            "Batch same-depth branch nodes across workflows. Scheduler prefetch is "
            "issued before each branch batch instead of using sibling branch LLM as "
            "the overlap gap."
        ),
    )
    parser.add_argument(
        "--langgraph-batched-branch-prefetch-overlap",
        action="store_true",
        help=(
            "When branch-depth batching is enabled, overlap one admitted prefetch "
            "with the current branch batch instead of synchronously prefetching all "
            "admitted next-use targets. This is an ablation because GPU contention "
            "can outweigh lower exposed transfer time."
        ),
    )
    parser.add_argument(
        "--langgraph-batched-branch-prefetch-overlap-topk",
        type=int,
        default=1,
        help=(
            "When branch-depth prefetch overlap is enabled, keep up to this many "
            "admitted prefetch jobs per branch depth. The first overlaps the "
            "branch batch; remaining jobs run immediately after the batch."
        ),
    )
    parser.add_argument(
        "--langgraph-batched-branch-prefetch-topk",
        type=int,
        default=0,
        help=(
            "When branch-depth batching is enabled and synchronous prefetch is used, "
            "prefetch only the top-k admitted next-use targets per branch depth. "
            "0 keeps the previous all-admitted behavior."
        ),
    )
    parser.add_argument(
        "--langgraph-prefetch-branch-shared-once",
        action="store_true",
        help=(
            "Treat the first branch prefetch issued during the planner gap as the "
            "shared-prefix prefetch for all branch nodes in the same workflow. This "
            "avoids repeated branch-depth scheduler prefetch requests for identical "
            "shared KV."
        ),
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--load-format", default=None)
    parser.add_argument(
        "--disable-prefix-caching",
        action="store_true",
        help="Disable vLLM prefix cache for baseline ablation runs.",
    )
    parser.add_argument("--kv-offloading-size", type=float, default=0.0)
    parser.add_argument("--kv-offloading-size-sweep", default=None)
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
            "block labels to native vLLM offload."
        ),
    )
    parser.add_argument(
        "--native-block-tier-softmax-temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument("--native-selective-offload", action="store_true")
    parser.add_argument("--native-selective-min-gpu-pressure", type=float, default=0.85)
    parser.add_argument("--native-selective-min-next-use-distance", type=int, default=1)
    parser.add_argument("--native-selective-max-next-use-distance", type=int, default=0)
    parser.add_argument("--native-selective-restore-ms-per-block", type=float, default=None)
    parser.add_argument("--native-selective-min-benefit-ms-per-block", type=float, default=0.0)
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
            "Disable project-side admission bias for shared fanout blocks; "
            "enabled by default to match new vLLM fanout CPU admission reuse."
        ),
    )
    parser.add_argument("--native-admission-audit", action="store_true")
    parser.add_argument("--native-fair-evict", action="store_true")
    parser.add_argument(
        "--native-evict-after-store-complete",
        action="store_true",
        help=(
            "After native store completes, evict the stored source blocks from "
            "the vLLM GPU prefix-cache index."
        ),
    )
    parser.add_argument("--max-valid-policy-hit-ratio", type=float, default=0.95)
    parser.add_argument("--max-valid-evict-hit-ratio", type=float, default=0.05)
    parser.add_argument("--predicted-tool-ms", type=float, default=300.0)
    parser.add_argument("--gpu-pressure", type=float, default=0.9)
    parser.add_argument("--sidecar-gpu-blocks", type=int, default=4096)
    parser.add_argument("--sidecar-cpu-blocks", type=int, default=4096)
    parser.add_argument("--sidecar-block-bytes", type=int, default=256)
    parser.add_argument("--sidecar-preload", action="store_true")
    parser.add_argument("--ssd-tier-enabled", action="store_true")
    parser.add_argument("--ssd-tier-cpu-blocks", type=int, default=0)
    parser.add_argument(
        "--ssd-tier-io-dir",
        default="offload/experiments/results/ssd_tier_io",
    )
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
    parser.add_argument("--native-prefetch-profile-ms-per-block", type=float, default=1.5)
    parser.add_argument("--native-prefetch-benefit-ms-per-block", type=float, default=None)
    parser.add_argument("--native-prefetch-min-benefit-ms-per-block", type=float, default=0.0)
    parser.add_argument("--native-prefetch-max-exposed-ms", type=float, default=16.0)
    parser.add_argument(
        "--native-prefetch-prompt-scope",
        choices=["shared", "target_prefix"],
        default="target_prefix",
        help=(
            "Build scheduler prefetch prompts from only the workflow shared prefix "
            "or from the target node prompt prefix available at prefetch time."
        ),
    )
    parser.add_argument(
        "--native-prefetch-target-prefix-tokens",
        type=int,
        default=0,
        help=(
            "Optional token cap for target_prefix scheduler prefetch prompts. "
            "Defaults to the model/prefetch output budget when <= 0."
        ),
    )
    parser.add_argument("--native-prefetch-require-target-next-use", action="store_true")
    parser.add_argument(
        "--native-prefetch-enforce-admitted-token-budget",
        action="store_true",
        help=(
            "Physically truncate scheduler prefetch token_ids to the admitted "
            "block budget. By default the budget is an admission/audit signal "
            "only because partial prefetch can move formal loads back onto the "
            "critical path."
        ),
    )
    parser.add_argument("--native-prefetch-critical-topk-blocks", type=int, default=0)
    parser.add_argument(
        "--native-prefetch-critical-min-benefit-ms-per-block",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--native-prefetch-skip-reviewer",
        action="store_true",
        help="Do not issue background scheduler prefetch requests for reviewer nodes.",
    )
    parser.add_argument(
        "--native-prefetch-skip-first-branch",
        action="store_true",
        help=(
            "Skip the planner-gap prefetch for the first branch and only run the "
            "planner gap work."
        ),
    )
    parser.add_argument(
        "--native-prefetch-target-priority",
        choices=["next", "late_branch", "reviewer_first"],
        default="next",
        help="Select the next LangGraph node targeted by background prefetch.",
    )
    parser.add_argument(
        "--native-prefetch-require-positive-net-benefit",
        action="store_true",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument(
        "--planner-gap-source",
        choices=["local_retrieval", "dag_postprocess", "command"],
        default="local_retrieval",
    )
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--retrieval-corpus-limit", type=int, default=512)
    parser.add_argument("--retrieval-repeat", type=int, default=1)
    parser.add_argument("--planner-gap-command", default=None)
    parser.add_argument("--planner-gap-command-timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--disable-original-dag-output-compare",
        action="store_true",
        help="Skip the same-case original-prompt vs DAG-final-output comparison.",
    )
    parser.add_argument(
        "--strict-original-dag-output",
        action="store_true",
        help="Fail strict guardrails when original prompt output and DAG final output differ.",
    )
    parser.add_argument(
        "--original-dag-output-evaluator",
        choices=["normalized_exact", "llm_judge"],
        default="llm_judge",
    )
    parser.add_argument("--original-dag-judge-output-tokens", type=int, default=96)
    parser.add_argument(
        "--alignment-only",
        action="store_true",
        help="Run only original-prompt vs DAG-final-output alignment cases.",
    )
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Run from --sample-index through the end of the dataset.",
    )
    parser.add_argument(
        "--alignment-jsonl",
        default=None,
        help="Optional incremental JSONL detail path for alignment-only runs.",
    )
    parser.add_argument(
        "--alignment-resume",
        action="store_true",
        help="Skip sample indices already present in --alignment-jsonl.",
    )
    parser.add_argument(
        "--dag-final-include-intermediate-notes",
        action="store_true",
        help=(
            "Let the regular LangGraph reviewer see planner/branch notes. "
            "By default, the reviewer uses the original source prompt so final "
            "answers stay aligned with the flat dataset input."
        ),
    )
    parser.add_argument(
        "--disable-dag-final-shared-prefix-reviewer",
        dest="dag_final_shared_prefix_reviewer",
        action="store_false",
        help=(
            "Use the flat original prompt for source-authoritative reviewer nodes "
            "instead of prepending the DAG shared prefix."
        ),
    )
    parser.set_defaults(dag_final_shared_prefix_reviewer=True)
    parser.add_argument(
        "--dag-final-shared-source-reviewer",
        action="store_true",
        help=(
            "Render source-authoritative reviewer prompts from the DAG shared "
            "prefix plus branch source shards, instead of appending the flat "
            "original prompt."
        ),
    )
    parser.add_argument("--strict-guardrails", action="store_true")
    args = parser.parse_args()
    if args.lifecycle_accounting and not args.lifecycle_run_id:
        parser.error("--lifecycle-accounting requires --lifecycle-run-id")
    return args


def langgraph_metadata_mode(phase: str) -> str:
    if phase in {"cpu_offload_preload_policy", "cpu_offload_background_prefetch_policy"}:
        return "full"
    return "none"


def dag_final_prompt_mode(args: argparse.Namespace) -> str:
    if args.dag_final_include_intermediate_notes:
        return "source_task_plus_intermediate_notes"
    if args.dag_final_shared_source_reviewer:
        return "source_authoritative_shared_source_shards"
    if args.dag_final_shared_prefix_reviewer:
        return "source_authoritative_shared_prefix_original_prompt"
    return "source_authoritative_original_prompt"


def dag_branch_prompt_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "mode": args.dag_branch_prompt_mode,
        "leading_chars_override": args.dag_branch_compact_leading_chars,
        "constraint_chars_override": args.dag_branch_compact_constraint_chars,
    }
