"""Native offload admission and audit helpers."""

from __future__ import annotations

import argparse
from dataclasses import replace

from offload.benchmarks.dag_policy.models import (
    DAGNode,
    NativeAdmissionDecision,
    RequestMetric,
)
from offload.core.types import SegmentType


def estimate_next_use_index(
    nodes: list[DAGNode],
    node_index: int,
) -> int | None:
    node_id = nodes[node_index].node_id
    for index in range(node_index + 1, len(nodes)):
        if node_id in nodes[index].deps:
            return index
    if nodes[node_index].node_type == "planner":
        for index in range(node_index + 1, len(nodes)):
            if nodes[index].deps:
                return index
    return None


def estimate_segment_next_use_distance(
    nodes: list[DAGNode],
    node_index: int,
    segment_type: SegmentType,
) -> int | None:
    if segment_type == SegmentType.L0:
        for index in range(node_index + 1, len(nodes)):
            return index - node_index
        return None
    if segment_type == SegmentType.L1:
        for index in range(node_index + 1, len(nodes)):
            if nodes[index].deps or nodes[index].node_type in {"branch", "reviewer"}:
                return index - node_index
        return None
    next_use = estimate_next_use_index(nodes, node_index)
    if next_use is None:
        return None
    return max(0, next_use - node_index)


def estimate_segment_future_fanout(
    nodes: list[DAGNode],
    node_index: int,
    segment_type: SegmentType,
) -> int:
    future_nodes = nodes[node_index + 1 :]
    if segment_type == SegmentType.L0:
        return len(future_nodes)
    if segment_type == SegmentType.L1:
        return sum(
            1
            for node in future_nodes
            if node.deps or node.node_type in {"branch", "reviewer"}
        )
    node_id = nodes[node_index].node_id
    return sum(1 for node in future_nodes if node_id in node.deps)


def native_admission_recompute_ms_per_block(args: argparse.Namespace) -> float:
    return max(
        0.0,
        float(getattr(args, "profiled_recompute_ms_per_block", None) or 0.0)
        or (
            float(getattr(args, "ttl_cost_prefill_ms_per_token", 0.05))
            * int(getattr(args, "block_size", 16))
        ),
    )


def native_admission_restore_ms_per_block(args: argparse.Namespace) -> float:
    restore_ms_per_block = getattr(args, "native_selective_restore_ms_per_block", None)
    if restore_ms_per_block is None:
        restore_ms_per_block = getattr(args, "ssd_tier_read_ms_per_block", 0.08)
    return max(0.0, float(restore_ms_per_block))


def token_window_contains_block(
    *,
    block_index: int,
    block_size: int,
    min_offload_tokens: int | None,
    max_offload_tokens: int | None,
    prompt_tokens: int | None = None,
) -> bool:
    block_start = block_index * block_size
    start_token = min_offload_tokens or 0
    end_token = max_offload_tokens if max_offload_tokens is not None else prompt_tokens
    if block_start < start_token:
        return False
    return end_token is None or block_start < end_token


def decide_native_offload_admission(
    *,
    args: argparse.Namespace,
    nodes: list[DAGNode],
    node_index: int,
    segment_types: list[SegmentType],
    allowed_offload_labels: list[str] | None,
    min_offload_tokens: int | None = None,
    max_offload_tokens: int | None = None,
    prompt_tokens: int | None = None,
) -> NativeAdmissionDecision:
    labels = [segment_type.value for segment_type in segment_types]
    if (
        not getattr(args, "native_selective_offload", False)
        or not allowed_offload_labels
    ):
        allowed = set(allowed_offload_labels or [])
        admitted = sum(
            1
            for block_index, label in enumerate(labels)
            if (not allowed or label in allowed)
            and token_window_contains_block(
                block_index=block_index,
                block_size=int(getattr(args, "block_size", 16)),
                min_offload_tokens=min_offload_tokens,
                max_offload_tokens=max_offload_tokens,
                prompt_tokens=prompt_tokens,
            )
        )
        return NativeAdmissionDecision(
            labels=labels,
            candidates=admitted,
            admitted_blocks=admitted,
        )
    if float(getattr(args, "gpu_pressure", 0.0) or 0.0) < float(
        getattr(args, "native_selective_min_gpu_pressure", 0.85)
    ):
        return NativeAdmissionDecision(labels=["skip" for _ in labels])

    allowed = set(allowed_offload_labels)
    gpu_pressure = float(getattr(args, "gpu_pressure", 0.0) or 0.0)
    min_distance = max(
        0,
        int(getattr(args, "native_selective_min_next_use_distance", 1) or 0),
    )
    max_distance = max(
        0,
        int(getattr(args, "native_selective_max_next_use_distance", 0) or 0),
    )
    l0_pressure_threshold = float(
        getattr(args, "native_selective_l0_offload_pressure_threshold", 0.95) or 0.0
    )
    min_benefit = max(
        0.0,
        float(getattr(args, "native_selective_min_benefit_ms_per_block", 0.0) or 0.0),
    )
    near_penalty_ms = max(
        0.0,
        float(getattr(args, "native_selective_near_next_use_penalty_ms", 0.0) or 0.0),
    )
    fanout_reuse_admission = bool(getattr(args, "native_fanout_reuse_admission", True))
    recompute_ms_per_block = native_admission_recompute_ms_per_block(args)
    restore_ms_per_block = native_admission_restore_ms_per_block(args)
    block_size = int(getattr(args, "block_size", 16))

    candidates: list[tuple[float, int | None, int, int]] = []
    rejected_near = 0
    rejected_negative = 0
    rejected_l0 = 0
    for block_index, segment_type in enumerate(segment_types):
        if segment_type.value not in allowed:
            continue
        if not token_window_contains_block(
            block_index=block_index,
            block_size=block_size,
            min_offload_tokens=min_offload_tokens,
            max_offload_tokens=max_offload_tokens,
            prompt_tokens=prompt_tokens,
        ):
            continue
        if segment_type == SegmentType.L0 and gpu_pressure < l0_pressure_threshold:
            rejected_l0 += 1
            continue
        distance = estimate_segment_next_use_distance(nodes, node_index, segment_type)
        fanout = max(1, estimate_segment_future_fanout(nodes, node_index, segment_type))
        reuse_candidate = fanout_reuse_admission and fanout > 1
        if distance is not None and distance < min_distance and not reuse_candidate:
            rejected_near += 1
            continue
        if max_distance > 0 and distance is not None and distance > max_distance:
            rejected_negative += 1
            continue
        expected_benefit_ms = recompute_ms_per_block * min(fanout, 4)
        if reuse_candidate:
            expected_benefit_ms += recompute_ms_per_block * max(0, fanout - 1)
        if distance is None:
            expected_benefit_ms += recompute_ms_per_block * max(1.0, gpu_pressure)
            restore_cost_ms = 0.0
        else:
            distance_discount = 1.0 / max(1, distance)
            if not reuse_candidate:
                expected_benefit_ms *= min(1.0, 0.5 + distance_discount)
            restore_cost_ms = restore_ms_per_block
        if distance is not None and near_penalty_ms > 0.0 and not reuse_candidate:
            expected_benefit_ms -= near_penalty_ms / max(1, distance)
        score = expected_benefit_ms - restore_cost_ms
        if score < min_benefit or score <= 0.0:
            rejected_negative += 1
            continue
        candidates.append((score, distance, fanout, block_index))

    max_blocks = max(0, int(getattr(args, "native_selective_max_blocks", 0) or 0))
    ranked = sorted(
        candidates,
        key=lambda item: (
            item[0],
            item[1] is None,
            item[1] if item[1] is not None else 10**9,
            item[2],
        ),
        reverse=True,
    )
    if max_blocks > 0:
        admitted = ranked[:max_blocks]
        rejected_no_budget = max(0, len(ranked) - len(admitted))
    else:
        admitted = ranked
        rejected_no_budget = 0
    selected = [block_index for _, _, _, block_index in admitted]
    if max_blocks > 0:
        selected = selected[:max_blocks]
    if selected and getattr(args, "native_selective_require_contiguous_prefix", False):
        candidate_indices = {block_index for _, _, _, block_index in ranked}
        selected = [
            block_index
            for block_index in range(max(selected) + 1)
            if block_index in candidate_indices
        ]
    selected_set = set(selected)
    score_sum = sum(score for score, _, _, _ in admitted)
    return NativeAdmissionDecision(
        labels=[
            label if block_index in selected_set else "skip"
            for block_index, label in enumerate(labels)
        ],
        candidates=len(candidates) + rejected_near + rejected_negative + rejected_l0,
        admitted_blocks=len(selected_set),
        rejected_near_next_use=rejected_near,
        rejected_negative_benefit=rejected_negative,
        rejected_l0_protected=rejected_l0,
        rejected_no_budget=rejected_no_budget,
        score_sum=score_sum,
        score_count=len(admitted),
    )


def selective_native_offload_labels(
    *,
    args: argparse.Namespace,
    nodes: list[DAGNode],
    node_index: int,
    segment_types: list[SegmentType],
    allowed_offload_labels: list[str] | None,
) -> list[str]:
    return decide_native_offload_admission(
        args=args,
        nodes=nodes,
        node_index=node_index,
        segment_types=segment_types,
        allowed_offload_labels=allowed_offload_labels,
    ).labels


def estimate_native_admitted_blocks_from_labels(
    *,
    labels: list[str],
    block_size: int,
    allowed_offload_labels: list[str] | None,
    min_offload_tokens: int | None,
    max_offload_tokens: int | None,
    prompt_tokens: int | None = None,
) -> int:
    if not allowed_offload_labels or max_offload_tokens == 0:
        return 0
    allowed = set(allowed_offload_labels)
    blocks = 0
    for block_index, label in enumerate(labels):
        if label == "skip" or label not in allowed:
            continue
        if not token_window_contains_block(
            block_index=block_index,
            block_size=block_size,
            min_offload_tokens=min_offload_tokens,
            max_offload_tokens=max_offload_tokens,
            prompt_tokens=prompt_tokens,
        ):
            continue
        blocks += 1
    return blocks


def attach_native_admission_to_metric(
    metric: RequestMetric,
    decision: NativeAdmissionDecision | None,
) -> RequestMetric:
    if decision is None:
        return metric
    return replace(
        metric,
        native_admission_candidates=decision.candidates,
        native_admission_admitted_blocks=decision.admitted_blocks,
        native_admission_rejected_near_next_use=decision.rejected_near_next_use,
        native_admission_rejected_negative_benefit=(decision.rejected_negative_benefit),
        native_admission_rejected_l0_protected=decision.rejected_l0_protected,
        native_admission_rejected_no_budget=decision.rejected_no_budget,
        native_admission_score_sum=round(decision.score_sum, 6),
        native_admission_score_count=decision.score_count,
    )
