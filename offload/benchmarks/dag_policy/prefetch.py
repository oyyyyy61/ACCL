"""Scheduler-prefetch input construction and admission budgets."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

from offload.benchmarks.dag_policy.models import DAGNode, WorkflowSpec
from offload.benchmarks.dag_policy.request_utils import (
    LifecycleRunContext,
    build_kv_transfer_params,
    native_block_labels_for_prompt,
    native_block_tier_distribution_for_prompt,
    trim_prompt_to_token_budget,
)
from offload.benchmarks.dag_policy.ssd_tier import BenchmarkSSDTier
from offload.core.types import SegmentType


def build_scheduler_prefetch_inputs(
    *,
    phase: str,
    target_node: DAGNode,
    workflow: WorkflowSpec,
    tokenizer: Any,
    args: argparse.Namespace,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    trace_file: Path,
    allowed_offload_labels: list[str] | None,
    application_metadata: dict[str, Any] | None = None,
    prefetch_prompt_override: str | None = None,
    lifecycle_context: LifecycleRunContext | None = None,
) -> tuple[str, dict[str, Any]]:
    prefetch_prompt = trim_prompt_to_token_budget(
        prefetch_prompt_override
        if prefetch_prompt_override is not None
        else workflow.shared_text,
        tokenizer,
        max_prompt_tokens=max(1, args.max_model_len - args.prefetch_output_tokens),
    )
    prefetch_token_ids = tokenizer.encode(prefetch_prompt, add_special_tokens=False)
    local_segment_type = (
        target_node.segment_type
        if prefetch_prompt_override is not None
        else SegmentType.L1
    )
    prefetch_labels = native_block_labels_for_prompt(
        prompt_tokens=len(prefetch_token_ids),
        block_size=args.block_size,
        l0_token_count=workflow.l0_token_count,
        shared_token_count=workflow.shared_token_count,
        local_segment_type=local_segment_type,
        aggregation=getattr(args, "native_block_tier_aggregation", "highest"),
        softmax_temperature=getattr(args, "native_block_tier_softmax_temperature", 1.0),
    )
    prefetch_tier_distribution = native_block_tier_distribution_for_prompt(
        prompt_tokens=len(prefetch_token_ids),
        block_size=args.block_size,
        l0_token_count=workflow.l0_token_count,
        shared_token_count=workflow.shared_token_count,
        local_segment_type=local_segment_type,
        aggregation=getattr(args, "native_block_tier_aggregation", "highest"),
        softmax_temperature=getattr(args, "native_block_tier_softmax_temperature", 1.0),
    )
    trace_id = f"{phase}:{target_node.node_id}:scheduler_prefetch:{time.time_ns()}"
    prefetch_params = build_kv_transfer_params(
        min_offload_tokens=native_min_offload_tokens,
        max_offload_tokens=native_max_offload_tokens,
        trace_file=trace_file,
        trace_id=trace_id,
        offload_block_labels=prefetch_labels,
        offload_block_tier_distribution=prefetch_tier_distribution,
        allowed_offload_labels=allowed_offload_labels,
        dag_preload_event="background_prefetch",
        dag_preload_sources=list(target_node.deps),
        application_metadata=application_metadata,
        tier_namespace=phase,
        lifecycle_context=lifecycle_context,
    )
    assert prefetch_params is not None
    prefetch_params["prefetch_target_node_id"] = target_node.node_id
    prefetch_params["prefetch_next_use_node_id"] = target_node.node_id
    prefetch_params["prefetch_target_deps"] = list(target_node.deps)
    prefetch_params["prefetch_prompt_scope"] = (
        "target_prefix" if prefetch_prompt_override is not None else "shared"
    )
    apply_secondary_promotion_guard(
        prefetch_params,
        max_blocks=int(
            getattr(args, "native_prefetch_secondary_promotion_blocks", 0) or 0
        ),
    )
    return prefetch_prompt, prefetch_params


def apply_secondary_promotion_guard(
    kv_transfer_params: dict[str, Any],
    *,
    max_blocks: int,
) -> None:
    secondary_promotion_budget = max(0, int(max_blocks))
    kv_transfer_params["dedupe_secondary_promotion"] = True
    kv_transfer_params["max_secondary_promotion_blocks"] = secondary_promotion_budget
    kv_transfer_params["disable_secondary_promotion"] = secondary_promotion_budget <= 0


def estimate_prefetch_transfer_ms_per_block(
    *,
    args: argparse.Namespace,
    ssd_tier: BenchmarkSSDTier | None = None,
) -> float:
    profiled = getattr(args, "native_prefetch_profile_ms_per_block", None)
    if profiled is not None:
        return max(0.0, float(profiled))
    if ssd_tier is not None:
        return max(0.0, float(ssd_tier.read_ms_per_block))
    return 0.0


def estimate_prefetch_benefit_ms_per_block(
    *,
    args: argparse.Namespace,
    ssd_tier: BenchmarkSSDTier | None = None,
) -> float:
    configured = getattr(args, "native_prefetch_benefit_ms_per_block", None)
    if configured is not None:
        return max(0.0, float(configured))
    if ssd_tier is not None:
        return max(0.0, float(ssd_tier.recompute_ms_per_block))
    return max(
        0.0,
        float(getattr(args, "ttl_cost_prefill_ms_per_token", 0.05))
        * int(getattr(args, "block_size", 16)),
    )


def estimate_prefetch_hidden_budget_ms(
    *,
    args: argparse.Namespace,
    overlap_gap_ms: float | None = None,
) -> float:
    if getattr(args, "native_prefetch_use_real_gap_budget", False):
        return max(0.0, float(overlap_gap_ms or 0.0))
    if not getattr(args, "overlap_prefetch_with_tool_gap", False):
        return 0.0
    if overlap_gap_ms is not None:
        return max(0.0, float(overlap_gap_ms))
    configured_gap = getattr(args, "overlap_tool_ms", None)
    if configured_gap is not None:
        return max(0.0, float(configured_gap))
    surrogate_gap = getattr(args, "surrogate_tool_ms", None)
    if surrogate_gap is not None:
        return max(0.0, float(surrogate_gap))
    return max(0.0, float(getattr(args, "predicted_tool_ms", 0.0) or 0.0))


def compute_cost_aware_prefetch_budget(
    *,
    args: argparse.Namespace,
    admitted_blocks: int,
    ssd_tier: BenchmarkSSDTier | None = None,
    overlap_gap_ms: float | None = None,
) -> dict[str, float | int]:
    admitted_blocks = max(0, int(admitted_blocks))
    transfer_ms_per_block = estimate_prefetch_transfer_ms_per_block(
        args=args,
        ssd_tier=ssd_tier,
    )
    benefit_ms_per_block = estimate_prefetch_benefit_ms_per_block(
        args=args,
        ssd_tier=ssd_tier,
    )
    min_benefit_ms_per_block = max(
        0.0,
        float(getattr(args, "native_prefetch_min_benefit_ms_per_block", 0.0) or 0.0),
    )
    hidden_budget_ms = estimate_prefetch_hidden_budget_ms(
        args=args,
        overlap_gap_ms=overlap_gap_ms,
    )
    exposed_budget_ms = max(
        0.0,
        float(getattr(args, "native_prefetch_max_exposed_ms", 16.0) or 0.0),
    )
    if admitted_blocks <= 0 or benefit_ms_per_block < min_benefit_ms_per_block:
        budget_blocks = 0
    elif transfer_ms_per_block <= 0.0:
        budget_blocks = admitted_blocks
    else:
        budget_blocks = min(
            admitted_blocks,
            int(
                math.floor(
                    (hidden_budget_ms + exposed_budget_ms) / transfer_ms_per_block
                )
            ),
        )
    transfer_ms = budget_blocks * transfer_ms_per_block
    hidden_ms = min(transfer_ms, hidden_budget_ms)
    exposed_ms = max(0.0, transfer_ms - hidden_ms)
    benefit_ms = budget_blocks * benefit_ms_per_block
    net_benefit_ms = benefit_ms - exposed_ms
    if budget_blocks > 0 and getattr(
        args, "native_prefetch_require_positive_net_benefit", False
    ):
        while budget_blocks > 0 and net_benefit_ms <= 0.0:
            budget_blocks -= 1
            transfer_ms = budget_blocks * transfer_ms_per_block
            hidden_ms = min(transfer_ms, hidden_budget_ms)
            exposed_ms = max(0.0, transfer_ms - hidden_ms)
            benefit_ms = budget_blocks * benefit_ms_per_block
            net_benefit_ms = benefit_ms - exposed_ms
    return {
        "budget_blocks": budget_blocks,
        "transfer_ms_per_block": transfer_ms_per_block,
        "benefit_ms_per_block": benefit_ms_per_block,
        "min_benefit_ms_per_block": min_benefit_ms_per_block,
        "estimated_transfer_ms": transfer_ms,
        "estimated_hidden_ms": hidden_ms,
        "estimated_exposed_ms": exposed_ms,
        "estimated_benefit_ms": benefit_ms,
        "estimated_net_benefit_ms": net_benefit_ms,
    }


def critical_prefetch_budget_blocks(
    *,
    args: argparse.Namespace,
    segment_types: list[SegmentType],
    allowed_offload_labels: list[str] | None,
) -> int | None:
    topk = max(0, int(getattr(args, "native_prefetch_critical_topk_blocks", 0) or 0))
    if topk <= 0:
        return None
    allowed = set(allowed_offload_labels or [])
    if not allowed:
        return 0
    benefit_ms_per_block = estimate_prefetch_benefit_ms_per_block(args=args)
    min_benefit = max(
        0.0,
        float(
            getattr(args, "native_prefetch_critical_min_benefit_ms_per_block", 0.0)
            or 0.0
        ),
    )
    if benefit_ms_per_block < min_benefit:
        return 0
    critical_blocks = 0
    for segment_type in segment_types:
        if segment_type.value in allowed:
            critical_blocks += 1
            if critical_blocks >= topk:
                break
    return min(topk, critical_blocks)


def apply_admitted_prefetch_budget(
    kv_transfer_params: dict[str, Any],
    *,
    args: argparse.Namespace,
    admitted_blocks: int,
    ssd_tier: BenchmarkSSDTier | None = None,
    overlap_gap_ms: float | None = None,
    critical_blocks: int | None = None,
) -> int:
    configured_budget = int(
        getattr(args, "native_prefetch_secondary_promotion_blocks", 0) or 0
    )
    dynamic_budget = max(0, int(admitted_blocks))
    if configured_budget > 0:
        dynamic_budget = min(dynamic_budget, configured_budget)
    budget = dynamic_budget
    cost_budget: dict[str, float | int] | None = None
    if getattr(args, "native_prefetch_cost_aware_admission", False):
        cost_budget = compute_cost_aware_prefetch_budget(
            args=args,
            admitted_blocks=dynamic_budget,
            ssd_tier=ssd_tier,
            overlap_gap_ms=overlap_gap_ms,
        )
        budget = int(cost_budget["budget_blocks"])
        if ssd_tier is not None:
            ssd_tier.observe_prefetch_cost_budget(
                admitted_blocks=dynamic_budget,
                budget_blocks=budget,
                estimated_transfer_ms=float(cost_budget["estimated_transfer_ms"]),
                estimated_hidden_ms=float(cost_budget["estimated_hidden_ms"]),
                estimated_exposed_ms=float(cost_budget["estimated_exposed_ms"]),
                estimated_benefit_ms=float(cost_budget["estimated_benefit_ms"]),
            )
    if critical_blocks is not None:
        cost_limited_budget = budget
        budget = min(budget, max(0, int(critical_blocks)))
        if ssd_tier is not None:
            ssd_tier.observe_prefetch_critical_budget(
                cost_budget_blocks=cost_limited_budget,
                critical_budget_blocks=budget,
            )
    if getattr(args, "native_prefetch_require_target_next_use", False):
        target_node_id = kv_transfer_params.get("prefetch_target_node_id")
        next_use_node_id = kv_transfer_params.get("prefetch_next_use_node_id")
        if target_node_id != next_use_node_id:
            budget = 0
    if cost_budget is None:
        transfer_ms_per_block = estimate_prefetch_transfer_ms_per_block(
            args=args,
            ssd_tier=ssd_tier,
        )
        benefit_ms_per_block = estimate_prefetch_benefit_ms_per_block(
            args=args,
            ssd_tier=ssd_tier,
        )
        transfer_ms = budget * transfer_ms_per_block
        hidden_ms = min(
            transfer_ms,
            estimate_prefetch_hidden_budget_ms(
                args=args,
                overlap_gap_ms=overlap_gap_ms,
            ),
        )
        exposed_ms = max(0.0, transfer_ms - hidden_ms)
        benefit_ms = budget * benefit_ms_per_block
        net_benefit_ms = benefit_ms - exposed_ms
    else:
        transfer_ms = float(cost_budget["estimated_transfer_ms"])
        hidden_ms = float(cost_budget["estimated_hidden_ms"])
        exposed_ms = float(cost_budget["estimated_exposed_ms"])
        benefit_ms = float(cost_budget["estimated_benefit_ms"])
        net_benefit_ms = float(cost_budget["estimated_net_benefit_ms"])
        if budget != int(cost_budget["budget_blocks"]):
            transfer_ms_per_block = float(cost_budget["transfer_ms_per_block"])
            benefit_ms_per_block = float(cost_budget["benefit_ms_per_block"])
            transfer_ms = budget * transfer_ms_per_block
            hidden_budget_ms = estimate_prefetch_hidden_budget_ms(
                args=args,
                overlap_gap_ms=overlap_gap_ms,
            )
            hidden_ms = min(transfer_ms, hidden_budget_ms)
            exposed_ms = max(0.0, transfer_ms - hidden_ms)
            benefit_ms = budget * benefit_ms_per_block
            net_benefit_ms = benefit_ms - exposed_ms
    hidden_ratio = hidden_ms / transfer_ms if transfer_ms > 0.0 else None
    kv_transfer_params["native_prefetch_admission"] = {
        "candidate_blocks": max(0, int(admitted_blocks)),
        "admitted_blocks": max(0, int(budget)),
        "hidden_ratio": round(hidden_ratio, 6) if hidden_ratio is not None else None,
        "exposed_ms": round(exposed_ms, 6),
        "saved_recompute_ms": round(benefit_ms, 6),
        "net_benefit_ms": round(net_benefit_ms, 6),
        "require_target_next_use": bool(
            getattr(args, "native_prefetch_require_target_next_use", False)
        ),
        "target_node_id": kv_transfer_params.get("prefetch_target_node_id"),
        "next_use_node_id": kv_transfer_params.get("prefetch_next_use_node_id"),
    }
    apply_secondary_promotion_guard(kv_transfer_params, max_blocks=budget)
    return budget
