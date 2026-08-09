"""Single-workflow benchmark phase execution."""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import threading
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from offload.benchmarks.dag_policy.admission import (
    attach_native_admission_to_metric,
    decide_native_offload_admission,
    estimate_native_admitted_blocks_from_labels,
)
from offload.benchmarks.dag_policy.application_metadata import (
    build_live_application_metadata,
    build_phase_application_metadata,
)
from offload.benchmarks.dag_policy.config import (
    NATIVE_OFFLOAD_PHASES,
    POLICY_PHASES,
    PREFETCH_COVERAGE_PHASE,
    native_kv_transfer_params_enabled,
    native_ssd_tier_enabled,
    parse_str_list,
    should_use_cpu_capacity_tier,
    should_use_ssd_tier,
)
from offload.benchmarks.dag_policy.models import (
    CachePollutionMetric,
    DAGNode,
    NativeAdmissionDecision,
    PreloadMetric,
    RequestMetric,
    SidecarEvent,
    WorkflowSpec,
)
from offload.benchmarks.dag_policy.native_trace import (
    attach_native_trace,
    prepare_native_trace_file,
    prepare_overlap_trace_file,
    read_native_trace,
    summarize_native_trace,
    wait_for_trace_quiescence,
    write_jsonl,
)
from offload.benchmarks.dag_policy.prefetch import (
    apply_admitted_prefetch_budget,
    apply_secondary_promotion_guard,
    build_scheduler_prefetch_inputs,
    critical_prefetch_budget_blocks,
)
from offload.benchmarks.dag_policy.request_utils import (
    build_kv_transfer_params,
    lifecycle_context_from_args,
    native_block_labels_for_prompt,
    native_block_tier_distribution_for_prompt,
    trim_prompt_to_token_budget,
    with_kv_transfer_params,
)
from offload.benchmarks.dag_policy.sidecar import (
    SidecarRunner,
    effective_segment_types_for_prompt,
    segment_types_for_prompt,
)
from offload.benchmarks.dag_policy.ssd_tier import BenchmarkSSDTier
from offload.benchmarks.dag_policy.summaries import summarize
from offload.core.types import SegmentType
from offload.integrations.vllm_compat import reset_prefix_cache

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def phase_evidence_metadata(phase: str) -> dict[str, Any]:
    if phase == PREFETCH_COVERAGE_PHASE:
        return {
            "evidence_scope": "lifecycle_action_coverage_only",
            "performance_claim_eligible": False,
        }
    return {
        "evidence_scope": "performance_evaluation",
        "performance_claim_eligible": True,
    }


def run_phase(
    *,
    phase: str,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: WorkflowSpec,
    reset_each_node: bool,
    use_sidecar: bool,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    background_prefetch: bool,
    metadata_mode: str,
    lifecycle_workflow_id: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    outputs_by_node: dict[str, str] = {}
    metrics: list[RequestMetric] = []
    prefetch_metrics: list[RequestMetric] = []
    cache_pollution_metrics: list[CachePollutionMetric] = []
    sidecar_events: list[SidecarEvent] = []
    overlap_events: list[dict[str, Any]] = []
    sidecar = SidecarRunner(args) if use_sidecar else None
    use_ssd_tier = should_use_ssd_tier(
        args=args,
        phase=phase,
        background_prefetch=background_prefetch,
    )
    use_cpu_capacity_tier = should_use_cpu_capacity_tier(args=args, phase=phase)
    ssd_tier = (
        BenchmarkSSDTier(
            args=args,
            nodes=workflow.nodes,
            native_max_offload_tokens=native_max_offload_tokens,
            enable_ssd=use_ssd_tier,
        )
        if use_ssd_tier or use_cpu_capacity_tier
        else None
    )
    trace_file = prepare_native_trace_file(args, phase)
    lifecycle_context = lifecycle_context_from_args(
        args,
        phase=phase,
        workflow_id=lifecycle_workflow_id,
    )
    overlap_trace_file = (
        prepare_overlap_trace_file(args, phase)
        if background_prefetch and args.overlap_prefetch_with_tool_gap
        else None
    )
    phase_started = time.perf_counter()
    prefetched_node_ids: set[str] = set()
    nodes = workflow.nodes
    for node_index, node in enumerate(nodes):
        if ssd_tier is not None:
            ssd_tier.before_node(node_index)
        preload_metric = (
            sidecar.preload_for_node(node) if sidecar is not None else PreloadMetric()
        )
        if reset_each_node and node.node_id not in prefetched_node_ids:
            reset_prefix_cache(llm)
        allowed_offload_labels = (
            parse_str_list(args.native_allowed_offload_labels)
            if phase in NATIVE_OFFLOAD_PHASES
            else None
        )
        uses_real_gap_scheduler_prefetch = (
            args.overlap_prefetch_with_tool_gap
            and args.overlap_gap_source in {"sibling", "surrogate_tool_sibling"}
        )
        if background_prefetch and node.deps and not uses_real_gap_scheduler_prefetch:
            prefetch_token_count = len(
                tokenizer.encode(
                    trim_prompt_to_token_budget(
                        workflow.shared_text,
                        tokenizer,
                        max_prompt_tokens=max(
                            1,
                            args.max_model_len - args.prefetch_output_tokens,
                        ),
                    ),
                    add_special_tokens=False,
                )
            )
            prefetch_segment_types = segment_types_for_prompt(
                block_count=max(1, math.ceil(prefetch_token_count / args.block_size)),
                block_size=args.block_size,
                l0_token_count=workflow.l0_token_count,
                shared_token_count=workflow.shared_token_count,
                local_segment_type=SegmentType.L1,
            )
            prefetch_blocks = max(1, math.ceil(prefetch_token_count / args.block_size))
            prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                phase=phase,
                target_node=node,
                workflow=workflow,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                trace_file=trace_file,
                allowed_offload_labels=allowed_offload_labels,
                lifecycle_context=lifecycle_context,
                application_metadata=build_live_application_metadata(
                    phase=phase,
                    workflow=workflow,
                    node=node,
                    request_id=f"{phase}:{node.node_id}:prefetch",
                    prompt_token_count=prefetch_token_count,
                    segment_types=prefetch_segment_types,
                    block_size=args.block_size,
                    predicted_tool_ms=args.predicted_tool_ms,
                    gpu_pressure=args.gpu_pressure,
                    current_time_ms=(time.perf_counter() - phase_started) * 1000,
                    prefetch_request=True,
                ),
            )
            admitted_prefetch_blocks = (
                prefetch_blocks
                if ssd_tier is None
                else ssd_tier.admit_prefetch(
                    node_index=node_index,
                    prefetch_blocks=prefetch_blocks,
                )
            )
            prefetch_admitted = admitted_prefetch_blocks > 0
            if prefetch_admitted:
                prefetch_budget_blocks = apply_admitted_prefetch_budget(
                    prefetch_params,
                    args=args,
                    admitted_blocks=admitted_prefetch_blocks,
                    ssd_tier=ssd_tier,
                    overlap_gap_ms=(
                        args.overlap_tool_ms
                        if args.overlap_tool_ms is not None
                        else args.predicted_tool_ms
                    ),
                    critical_blocks=critical_prefetch_budget_blocks(
                        args=args,
                        segment_types=prefetch_segment_types,
                        allowed_offload_labels=allowed_offload_labels,
                    ),
                )
                prefetch_admitted = prefetch_budget_blocks > 0
            if prefetch_admitted and args.overlap_prefetch_with_tool_gap:
                prefetch_metric, overlap_event = run_scheduler_prefetch_with_tool_gap(
                    phase,
                    node,
                    prefetch_prompt,
                    llm,
                    tokenizer,
                    prefetch_params,
                    timeout_s=args.prefetch_timeout_s,
                    phase_started=phase_started,
                    tool_gap_ms=(
                        args.overlap_tool_ms
                        if args.overlap_tool_ms is not None
                        else args.predicted_tool_ms
                    ),
                )
                overlap_events.append(overlap_event)
            elif prefetch_admitted:
                prefetch_metric = run_scheduler_prefetch(
                    phase,
                    node,
                    prefetch_prompt,
                    llm,
                    tokenizer,
                    prefetch_params,
                    timeout_s=args.prefetch_timeout_s,
                )
            if prefetch_admitted:
                prefetch_metrics.append(prefetch_metric)
        if (
            background_prefetch
            and args.overlap_prefetch_with_tool_gap
            and args.overlap_gap_source in {"surrogate_tool", "surrogate_tool_sibling"}
            and node.node_type == "branch"
            and node.deps
            and node.node_id not in prefetched_node_ids
        ):
            prefetch_token_count = len(
                tokenizer.encode(
                    trim_prompt_to_token_budget(
                        workflow.shared_text,
                        tokenizer,
                        max_prompt_tokens=max(
                            1,
                            args.max_model_len - args.prefetch_output_tokens,
                        ),
                    ),
                    add_special_tokens=False,
                )
            )
            prefetch_segment_types = segment_types_for_prompt(
                block_count=max(1, math.ceil(prefetch_token_count / args.block_size)),
                block_size=args.block_size,
                l0_token_count=workflow.l0_token_count,
                shared_token_count=workflow.shared_token_count,
                local_segment_type=SegmentType.L1,
            )
            prefetch_blocks = max(1, math.ceil(prefetch_token_count / args.block_size))
            prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                phase=phase,
                target_node=node,
                workflow=workflow,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                trace_file=trace_file,
                allowed_offload_labels=allowed_offload_labels,
                lifecycle_context=lifecycle_context,
                application_metadata=build_live_application_metadata(
                    phase=phase,
                    workflow=workflow,
                    node=node,
                    request_id=f"{phase}:{node.node_id}:prefetch",
                    prompt_token_count=prefetch_token_count,
                    segment_types=prefetch_segment_types,
                    block_size=args.block_size,
                    predicted_tool_ms=args.predicted_tool_ms,
                    gpu_pressure=args.gpu_pressure,
                    current_time_ms=(time.perf_counter() - phase_started) * 1000,
                    prefetch_request=True,
                ),
            )

            def run_surrogate_gap(current_node: DAGNode = node) -> dict[str, Any]:
                return run_surrogate_tool_gap(workflow, current_node, args)

            admitted_prefetch_blocks = (
                prefetch_blocks
                if ssd_tier is None
                else ssd_tier.admit_prefetch(
                    node_index=node_index,
                    prefetch_blocks=prefetch_blocks,
                )
            )
            prefetch_admitted = admitted_prefetch_blocks > 0
            if prefetch_admitted:
                prefetch_budget_blocks = apply_admitted_prefetch_budget(
                    prefetch_params,
                    args=args,
                    admitted_blocks=admitted_prefetch_blocks,
                    ssd_tier=ssd_tier,
                    overlap_gap_ms=(
                        args.surrogate_tool_ms
                        if args.surrogate_tool_ms is not None
                        else args.predicted_tool_ms
                    ),
                    critical_blocks=critical_prefetch_budget_blocks(
                        args=args,
                        segment_types=prefetch_segment_types,
                        allowed_offload_labels=allowed_offload_labels,
                    ),
                )
                prefetch_admitted = prefetch_budget_blocks > 0
            if prefetch_admitted:
                prefetch_metric, overlap_event, _ = (
                    run_scheduler_prefetch_with_real_gap(
                        phase,
                        node,
                        prefetch_prompt,
                        llm,
                        tokenizer,
                        prefetch_params,
                        timeout_s=args.prefetch_timeout_s,
                        phase_started=phase_started,
                        gap_source="surrogate_planner_tool",
                        gap_node=nodes[node_index - 1] if node_index > 0 else node,
                        gap_fn=run_surrogate_gap,
                    )
                )
                prefetch_metrics.append(prefetch_metric)
                overlap_events.append(overlap_event)
                prefetched_node_ids.add(node.node_id)
        prompt = render_prompt(workflow.shared_text, node, outputs_by_node)
        prompt = trim_prompt_to_token_budget(
            prompt,
            tokenizer,
            max_prompt_tokens=max(1, args.max_model_len - args.output_tokens),
        )
        prompt_token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
        prompt_segment_types = segment_types_for_prompt(
            block_count=max(1, math.ceil(prompt_token_count / args.block_size)),
            block_size=args.block_size,
            l0_token_count=workflow.l0_token_count,
            shared_token_count=workflow.shared_token_count,
            local_segment_type=node.segment_type,
        )
        effective_prompt_segment_types = effective_segment_types_for_prompt(
            prompt_tokens=prompt_token_count,
            block_count=max(1, math.ceil(prompt_token_count / args.block_size)),
            block_size=args.block_size,
            l0_token_count=workflow.l0_token_count,
            shared_token_count=workflow.shared_token_count,
            local_segment_type=node.segment_type,
            aggregation=getattr(args, "native_block_tier_aggregation", "highest"),
            softmax_temperature=getattr(
                args, "native_block_tier_softmax_temperature", 1.0
            ),
        )
        offload_block_tier_distribution = native_block_tier_distribution_for_prompt(
            prompt_tokens=prompt_token_count,
            block_size=args.block_size,
            l0_token_count=workflow.l0_token_count,
            shared_token_count=workflow.shared_token_count,
            local_segment_type=node.segment_type,
            aggregation=getattr(args, "native_block_tier_aggregation", "highest"),
            softmax_temperature=getattr(
                args, "native_block_tier_softmax_temperature", 1.0
            ),
        )
        native_admission_decision: NativeAdmissionDecision | None = None
        if phase in POLICY_PHASES and getattr(args, "native_selective_offload", False):
            native_admission_decision = decide_native_offload_admission(
                args=args,
                nodes=nodes,
                node_index=node_index,
                segment_types=effective_prompt_segment_types,
                allowed_offload_labels=allowed_offload_labels,
                min_offload_tokens=native_min_offload_tokens,
                max_offload_tokens=native_max_offload_tokens,
                prompt_tokens=prompt_token_count,
            )
            offload_block_labels = native_admission_decision.labels
        else:
            offload_block_labels = native_block_labels_for_prompt(
                prompt_tokens=prompt_token_count,
                block_size=args.block_size,
                l0_token_count=workflow.l0_token_count,
                shared_token_count=workflow.shared_token_count,
                local_segment_type=node.segment_type,
                aggregation=getattr(args, "native_block_tier_aggregation", "highest"),
                softmax_temperature=getattr(
                    args, "native_block_tier_softmax_temperature", 1.0
                ),
            )
        kv_transfer_params = build_kv_transfer_params(
            min_offload_tokens=native_min_offload_tokens,
            max_offload_tokens=native_max_offload_tokens,
            trace_file=trace_file,
            trace_id=f"{phase}:{node.node_id}:{time.time_ns()}",
            offload_block_labels=offload_block_labels,
            offload_block_tier_distribution=offload_block_tier_distribution,
            allowed_offload_labels=allowed_offload_labels,
            dag_preload_event="deps_ready"
            if phase in POLICY_PHASES and node.deps
            else None,
            dag_preload_sources=list(node.deps)
            if phase in POLICY_PHASES and node.deps
            else None,
            application_metadata=build_phase_application_metadata(
                mode=metadata_mode,
                phase=phase,
                workflow=workflow,
                node=node,
                request_id=f"{phase}:{node.node_id}",
                prompt_token_count=prompt_token_count,
                segment_types=prompt_segment_types,
                block_size=args.block_size,
                predicted_tool_ms=args.predicted_tool_ms,
                gpu_pressure=args.gpu_pressure,
                current_time_ms=(time.perf_counter() - phase_started) * 1000,
                ttl_only_duration_ms=args.ttl_only_duration_ms,
                ttl_only_refresh_at=args.ttl_only_refresh_at,
                ttl_cost_prefill_ms_per_token=args.ttl_cost_prefill_ms_per_token,
                ttl_cost_queue_wait_ms=args.ttl_cost_queue_wait_ms,
                ttl_cost_memoryfulness=args.ttl_cost_memoryfulness,
                ttl_cost_pressure_factor=args.ttl_cost_pressure_factor,
            ),
            tier_namespace=phase,
            evict_after_store_complete=args.native_evict_after_store_complete,
            lifecycle_context=lifecycle_context,
            workflow_terminal=node.node_type == "reviewer",
        )
        if not native_kv_transfer_params_enabled(args):
            kv_transfer_params = None
        if kv_transfer_params is not None and native_ssd_tier_enabled(args):
            foreground_promotion_budget = args.native_secondary_promotion_blocks
            if foreground_promotion_budget is None:
                foreground_promotion_budget = max(
                    1,
                    math.ceil(prompt_token_count / args.block_size),
                )
            apply_secondary_promotion_guard(
                kv_transfer_params,
                max_blocks=foreground_promotion_budget,
            )
        sibling_prefetch_target = None
        if (
            background_prefetch
            and args.overlap_prefetch_with_tool_gap
            and args.overlap_gap_source in {"sibling", "surrogate_tool_sibling"}
            and node.node_type == "branch"
        ):
            sibling_prefetch_target = next(
                (
                    candidate
                    for candidate in nodes[node_index + 1 :]
                    if candidate.deps
                    and candidate.node_id not in prefetched_node_ids
                    and candidate.node_type in {"branch", "reviewer"}
                ),
                None,
            )

        if sibling_prefetch_target is not None:
            prefetch_token_count = len(
                tokenizer.encode(
                    trim_prompt_to_token_budget(
                        workflow.shared_text,
                        tokenizer,
                        max_prompt_tokens=max(
                            1,
                            args.max_model_len - args.prefetch_output_tokens,
                        ),
                    ),
                    add_special_tokens=False,
                )
            )
            prefetch_segment_types = segment_types_for_prompt(
                block_count=max(1, math.ceil(prefetch_token_count / args.block_size)),
                block_size=args.block_size,
                l0_token_count=workflow.l0_token_count,
                shared_token_count=workflow.shared_token_count,
                local_segment_type=SegmentType.L1,
            )
            prefetch_blocks = max(1, math.ceil(prefetch_token_count / args.block_size))
            prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                phase=phase,
                target_node=sibling_prefetch_target,
                workflow=workflow,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                trace_file=trace_file,
                allowed_offload_labels=allowed_offload_labels,
                lifecycle_context=lifecycle_context,
                application_metadata=build_live_application_metadata(
                    phase=phase,
                    workflow=workflow,
                    node=sibling_prefetch_target,
                    request_id=f"{phase}:{sibling_prefetch_target.node_id}:prefetch",
                    prompt_token_count=prefetch_token_count,
                    segment_types=prefetch_segment_types,
                    block_size=args.block_size,
                    predicted_tool_ms=args.predicted_tool_ms,
                    gpu_pressure=args.gpu_pressure,
                    current_time_ms=(time.perf_counter() - phase_started) * 1000,
                    prefetch_request=True,
                ),
            )

            def run_current_node(
                current_node: DAGNode = node,
                current_prompt: str = prompt,
                current_kv_transfer_params: dict[str, Any] | None = kv_transfer_params,
            ) -> tuple[RequestMetric, str]:
                return run_one(
                    phase,
                    current_node,
                    current_prompt,
                    llm,
                    sampling,
                    kv_transfer_params=current_kv_transfer_params,
                )

            admitted_prefetch_blocks = (
                prefetch_blocks
                if ssd_tier is None
                else ssd_tier.admit_prefetch(
                    node_index=node_index,
                    prefetch_blocks=prefetch_blocks,
                )
            )
            prefetch_admitted = admitted_prefetch_blocks > 0
            if prefetch_admitted:
                prefetch_budget_blocks = apply_admitted_prefetch_budget(
                    prefetch_params,
                    args=args,
                    admitted_blocks=admitted_prefetch_blocks,
                    ssd_tier=ssd_tier,
                    overlap_gap_ms=args.predicted_tool_ms,
                    critical_blocks=critical_prefetch_budget_blocks(
                        args=args,
                        segment_types=prefetch_segment_types,
                        allowed_offload_labels=allowed_offload_labels,
                    ),
                )
                prefetch_admitted = prefetch_budget_blocks > 0
            if prefetch_admitted:
                prefetch_metric, overlap_event, request_result = (
                    run_scheduler_prefetch_with_real_gap(
                        phase,
                        sibling_prefetch_target,
                        prefetch_prompt,
                        llm,
                        tokenizer,
                        prefetch_params,
                        timeout_s=args.prefetch_timeout_s,
                        phase_started=phase_started,
                        gap_source="sibling_branch_llm",
                        gap_node=node,
                        gap_fn=run_current_node,
                    )
                )
                prefetch_metrics.append(prefetch_metric)
                overlap_events.append(overlap_event)
                prefetched_node_ids.add(sibling_prefetch_target.node_id)
                metric, generated_text = request_result
            else:
                metric, generated_text = run_current_node()
        else:
            metric, generated_text = run_one(
                phase,
                node,
                prompt,
                llm,
                sampling,
                kv_transfer_params=kv_transfer_params,
            )
        metric = attach_native_admission_to_metric(metric, native_admission_decision)
        metrics.append(metric)
        outputs_by_node[node.node_id] = generated_text
        if ssd_tier is not None:
            store_blocks = estimate_native_admitted_blocks_from_labels(
                labels=offload_block_labels,
                block_size=args.block_size,
                allowed_offload_labels=allowed_offload_labels,
                min_offload_tokens=native_min_offload_tokens,
                max_offload_tokens=native_max_offload_tokens,
                prompt_tokens=prompt_token_count,
            )
            ssd_tier.observe_store(
                node=node,
                node_index=node_index,
                blocks=store_blocks,
            )
        if sidecar is not None:
            sidecar_events.append(
                sidecar.process_node(
                    phase=phase,
                    node=node,
                    prompt_tokens=metric.prompt_tokens,
                    workflow=workflow,
                    preload_metric=preload_metric,
                )
            )
        if node_index < len(nodes) - 1:
            cache_pollution_metrics.extend(
                run_cache_pollution(
                    phase=phase,
                    after_node=node,
                    llm=llm,
                    sampling=sampling,
                    tokenizer=tokenizer,
                    workflow=workflow,
                    args=args,
                    request_sequence_start=len(cache_pollution_metrics),
                )
            )
    wall_ms = (time.perf_counter() - phase_started) * 1000
    cache_pollution_wall_ms = sum(
        metric.e2e_latency_ms for metric in cache_pollution_metrics
    )
    workflow_wall_ms = max(0.0, wall_ms - cache_pollution_wall_ms)
    if lifecycle_context is not None:
        reset_prefix_cache(llm, reset_connector=True)
    wait_for_trace_quiescence(trace_file)
    native_trace = read_native_trace(trace_file)
    metrics = attach_native_trace(metrics, native_trace)
    prefetch_metrics = attach_native_trace(prefetch_metrics, native_trace)
    if overlap_trace_file is not None:
        write_jsonl(overlap_trace_file, overlap_events)

    return {
        "name": phase,
        **phase_evidence_metadata(phase),
        "summary": summarize(
            metrics,
            sidecar_events,
            workflow_wall_ms,
            prefetch_metrics,
            overlap_events,
            block_size=args.block_size,
            sidecar_block_bytes=args.sidecar_block_bytes,
            cache_pollution_metrics=cache_pollution_metrics,
            raw_phase_wall_ms=wall_ms,
            ssd_tier_summary=ssd_tier.summary() if ssd_tier is not None else None,
        ),
        "requests": [asdict(metric) for metric in metrics],
        "prefetch_requests": [asdict(metric) for metric in prefetch_metrics],
        "cache_pollution_requests": [
            asdict(metric) for metric in cache_pollution_metrics
        ],
        "overlap_events": overlap_events,
        "sidecar_events": [asdict(event) for event in sidecar_events],
        "native_trace_file": str(trace_file),
        "overlap_trace_file": str(overlap_trace_file) if overlap_trace_file else None,
        "native_trace_summary": summarize_native_trace(native_trace),
    }


def render_prompt(
    shared_text: str,
    node: DAGNode,
    outputs_by_node: dict[str, str],
) -> str:
    if node.node_type == "planner":
        return (
            shared_text
            + "\n\nPlanner agent: identify the execution order and shared context."
        )
    if node.node_type == "branch":
        planner = outputs_by_node.get("planner", "")
        return (
            shared_text
            + "\n\nPlanner output:\n"
            + planner
            + "\n\nBranch-local subtask:\n"
            + node.segment_text
            + "\n\nAgent response:"
        )
    branch_outputs = "\n".join(
        f"{node_id}: {text}" for node_id, text in sorted(outputs_by_node.items())
    )
    return (
        shared_text
        + "\n\nReviewer agent: merge branch outputs and verify consistency.\n"
        + branch_outputs
        + "\n\nFinal review:"
    )


def should_run_cache_pollution(phase: str, args: argparse.Namespace) -> bool:
    if args.cache_pollution_tokens <= 0 or args.cache_pollution_requests <= 0:
        return False
    phases = set(parse_str_list(args.cache_pollution_phases))
    return phase in phases


def build_cache_pollution_prompt(
    *,
    workflow: WorkflowSpec,
    request_sequence_index: int,
    tokenizer: Any,
    target_tokens: int,
) -> str:
    if request_sequence_index >= len(workflow.cache_pollution_texts):
        raise RuntimeError(
            "cache pollution prompt index exceeds preloaded Agentrix benchmark texts"
        )
    prompt = workflow.cache_pollution_texts[request_sequence_index]
    return trim_prompt_to_token_budget(prompt, tokenizer, target_tokens)


def pollution_sampling_params(
    sampling: SamplingParams,
    output_tokens: int,
) -> SamplingParams:
    request_sampling = copy.copy(sampling)
    request_sampling.max_tokens = max(1, output_tokens)
    request_sampling.extra_args = {}
    return request_sampling


def run_cache_pollution(
    *,
    phase: str,
    after_node: DAGNode,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: WorkflowSpec,
    args: argparse.Namespace,
    request_sequence_start: int,
) -> list[CachePollutionMetric]:
    if not should_run_cache_pollution(phase, args):
        return []
    max_prompt_tokens = max(1, args.max_model_len - args.cache_pollution_output_tokens)
    target_tokens = min(args.cache_pollution_tokens, max_prompt_tokens)
    request_sampling = pollution_sampling_params(
        sampling,
        args.cache_pollution_output_tokens,
    )
    metrics: list[CachePollutionMetric] = []
    for request_index in range(args.cache_pollution_requests):
        prompt = build_cache_pollution_prompt(
            workflow=workflow,
            request_sequence_index=request_sequence_start + request_index,
            tokenizer=tokenizer,
            target_tokens=target_tokens,
        )
        started = time.perf_counter()
        outputs = llm.generate([prompt], request_sampling, use_tqdm=False)
        e2e_ms = (time.perf_counter() - started) * 1000
        output = outputs[0]
        prompt_tokens = len(output.prompt_token_ids or [])
        cached_tokens = output.num_cached_tokens or 0
        output_tokens = sum(len(completion.token_ids) for completion in output.outputs)
        metrics.append(
            CachePollutionMetric(
                phase=phase,
                after_node_id=after_node.node_id,
                request_index=request_index,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                computed_prompt_tokens=max(0, prompt_tokens - cached_tokens),
                e2e_latency_ms=round(e2e_ms, 3),
                output_tokens=output_tokens,
            )
        )
    return metrics


def run_one(
    phase: str,
    node: DAGNode,
    prompt: str,
    llm: LLM,
    sampling: SamplingParams,
    kv_transfer_params: dict[str, Any] | None = None,
) -> tuple[RequestMetric, str]:
    request_sampling = with_kv_transfer_params(sampling, kv_transfer_params)
    started = time.perf_counter()
    outputs = llm.generate([prompt], request_sampling, use_tqdm=False)
    e2e_ms = (time.perf_counter() - started) * 1000
    output = outputs[0]
    prompt_tokens = len(output.prompt_token_ids or [])
    cached_tokens = output.num_cached_tokens or 0
    req_metrics = output.metrics
    ttft_ms = (
        req_metrics.first_token_latency * 1000
        if req_metrics is not None and req_metrics.first_token_latency
        else None
    )
    output_tokens = sum(len(completion.token_ids) for completion in output.outputs)
    generated_text = "".join(completion.text for completion in output.outputs)
    return (
        RequestMetric(
            phase=phase,
            node_id=node.node_id,
            agent_id=node.agent_id,
            deps=node.deps,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            computed_prompt_tokens=max(0, prompt_tokens - cached_tokens),
            e2e_latency_ms=round(e2e_ms, 3),
            ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
            output_tokens=output_tokens,
            native_trace_id=(
                kv_transfer_params.get("offload_trace_id")
                if kv_transfer_params is not None
                else None
            ),
        ),
        generated_text,
    )


def run_scheduler_prefetch(
    phase: str,
    node: DAGNode,
    prompt: str | list[int],
    llm: LLM,
    tokenizer: Any,
    kv_transfer_params: dict[str, Any],
    timeout_s: float,
) -> RequestMetric:
    prefetch_kv_cache = getattr(llm, "prefetch_kv_cache", None)
    if not callable(prefetch_kv_cache):
        raise RuntimeError(
            "the loaded vLLM runtime has no scheduler prefetch API; "
            "vLLM 0.10.x supports only baseline phases in this project"
        )
    if isinstance(prompt, str):
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    else:
        token_ids = list(prompt)
    trace_id = kv_transfer_params.get("offload_trace_id")
    request_id = f"__kv_prefetch:{trace_id or phase}:{time.time_ns()}"
    result = prefetch_kv_cache(
        prompt_token_ids=token_ids,
        kv_transfer_params=kv_transfer_params,
        request_id=request_id,
        timeout_s=timeout_s,
    )
    prefetch_admission = kv_transfer_params.get("native_prefetch_admission")
    if not isinstance(prefetch_admission, dict):
        prefetch_admission = {}
    return RequestMetric(
        phase=f"{phase}:scheduler_prefetch",
        node_id=node.node_id,
        agent_id=node.agent_id,
        deps=node.deps,
        prompt_tokens=len(token_ids),
        cached_tokens=int(result.get("local_gpu_hit_tokens", 0) or 0),
        computed_prompt_tokens=0,
        e2e_latency_ms=float(result.get("wall_ms", 0.0) or 0.0),
        ttft_ms=None,
        output_tokens=0,
        native_trace_id=trace_id if isinstance(trace_id, str) else None,
        prefetch_mode="scheduler",
        scheduler_prefetch_started=bool(result.get("started", False)),
        scheduler_prefetch_completed=bool(result.get("completed", False)),
        scheduler_prefetch_reason=result.get("reason")
        if isinstance(result.get("reason"), str)
        else None,
        scheduler_prefetch_steps=int(result.get("steps", 0) or 0),
        scheduler_prefetch_loaded_tokens=int(result.get("loaded_tokens", 0) or 0),
        scheduler_prefetch_coalesced=bool(result.get("coalesced", False)),
        scheduler_prefetch_partial_coalesced=bool(
            result.get("partial_coalesced", False)
        ),
        scheduler_prefetch_coalesced_common_blocks=int(
            result.get("coalesced_common_blocks", 0) or 0
        ),
        scheduler_prefetch_coalesced_common_tokens=int(
            result.get("coalesced_common_tokens", 0) or 0
        ),
        native_prefetch_hidden_ratio=(
            float(prefetch_admission["hidden_ratio"])
            if prefetch_admission.get("hidden_ratio") is not None
            else None
        ),
        native_prefetch_exposed_ms=float(
            prefetch_admission.get("exposed_ms", 0.0) or 0.0
        ),
        native_prefetch_saved_recompute_ms=float(
            prefetch_admission.get("saved_recompute_ms", 0.0) or 0.0
        ),
        native_prefetch_net_benefit_ms=float(
            prefetch_admission.get("net_benefit_ms", 0.0) or 0.0
        ),
    )


def build_prefetch_timeout_metric(
    phase: str,
    node: DAGNode,
    prompt_tokens: int,
    trace_id: Any,
    elapsed_ms: float,
    reason: str,
) -> RequestMetric:
    return RequestMetric(
        phase=f"{phase}:scheduler_prefetch",
        node_id=node.node_id,
        agent_id=node.agent_id,
        deps=node.deps,
        prompt_tokens=prompt_tokens,
        cached_tokens=0,
        computed_prompt_tokens=0,
        e2e_latency_ms=elapsed_ms,
        ttft_ms=None,
        output_tokens=0,
        native_trace_id=trace_id if isinstance(trace_id, str) else None,
        prefetch_mode="scheduler",
        scheduler_prefetch_started=True,
        scheduler_prefetch_completed=False,
        scheduler_prefetch_reason=reason,
    )


def run_scheduler_prefetch_with_tool_gap(
    phase: str,
    node: DAGNode,
    prompt: str,
    llm: LLM,
    tokenizer: Any,
    kv_transfer_params: dict[str, Any],
    timeout_s: float,
    phase_started: float,
    tool_gap_ms: float,
) -> tuple[RequestMetric, dict[str, Any]]:
    result: dict[str, RequestMetric] = {}
    errors: list[BaseException] = []
    timing: dict[str, float] = {}

    def prefetch_target() -> None:
        timing["prefetch_start"] = time.perf_counter()
        try:
            result["metric"] = run_scheduler_prefetch(
                phase,
                node,
                prompt,
                llm,
                tokenizer,
                kv_transfer_params,
                timeout_s=timeout_s,
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            timing["prefetch_end"] = time.perf_counter()

    thread = threading.Thread(
        target=prefetch_target,
        name=f"kv-prefetch-{phase}-{node.node_id}",
        daemon=True,
    )
    thread.start()
    tool_start = time.perf_counter()
    time.sleep(max(0.0, tool_gap_ms) / 1000.0)
    tool_end = time.perf_counter()
    join_timeout_s = max(1.0, timeout_s + 5.0)
    thread.join(timeout=join_timeout_s)
    if thread.is_alive():
        prefetch_start = timing.get("prefetch_start", tool_start)
        prefetch_end = time.perf_counter()
        metric = build_prefetch_timeout_metric(
            phase,
            node,
            len(tokenizer.encode(prompt, add_special_tokens=False)),
            kv_transfer_params.get("offload_trace_id"),
            round((prefetch_end - prefetch_start) * 1000, 3),
            "prefetch_thread_timeout",
        )
        overlap_s = max(
            0.0,
            min(prefetch_end, tool_end) - max(prefetch_start, tool_start),
        )
        prefetch_s = max(0.0, prefetch_end - prefetch_start)
        tool_s = max(0.0, tool_end - tool_start)
        overlapped_wall_s = max(prefetch_end, tool_end) - min(
            prefetch_start, tool_start
        )
        serial_s = prefetch_s + tool_s
        return metric, {
            "event": "scheduler_prefetch_tool_gap_overlap",
            "phase": phase,
            "node_id": node.node_id,
            "agent_id": node.agent_id,
            "deps": list(node.deps),
            "prefetch_trace_id": metric.native_trace_id,
            "prefetch_completed": False,
            "prefetch_loaded_tokens": 0,
            "prefetch_steps": 0,
            "prefetch_timeout": True,
            "prefetch_error": "prefetch_thread_timeout",
            "prefetch_start_ms": round((prefetch_start - phase_started) * 1000, 3),
            "prefetch_end_ms": round((prefetch_end - phase_started) * 1000, 3),
            "tool_gap_start_ms": round((tool_start - phase_started) * 1000, 3),
            "tool_gap_end_ms": round((tool_end - phase_started) * 1000, 3),
            "prefetch_wall_ms": round(prefetch_s * 1000, 3),
            "tool_gap_wall_ms": round(tool_s * 1000, 3),
            "overlap_ms": round(overlap_s * 1000, 3),
            "exposed_prefetch_ms": round(max(0.0, prefetch_s - overlap_s) * 1000, 3),
            "serialized_prefetch_plus_tool_ms": round(serial_s * 1000, 3),
            "overlapped_prefetch_plus_tool_ms": round(overlapped_wall_s * 1000, 3),
            "wall_saved_ms": round(max(0.0, serial_s - overlapped_wall_s) * 1000, 3),
            "prefetch_hidden_ratio": round(overlap_s / prefetch_s, 4)
            if prefetch_s > 0
            else None,
        }
    if errors:
        raise errors[0]

    metric = result["metric"]
    prefetch_start = timing["prefetch_start"]
    prefetch_end = timing["prefetch_end"]
    overlap_s = max(0.0, min(prefetch_end, tool_end) - max(prefetch_start, tool_start))
    prefetch_s = max(0.0, prefetch_end - prefetch_start)
    tool_s = max(0.0, tool_end - tool_start)
    overlapped_wall_s = max(prefetch_end, tool_end) - min(prefetch_start, tool_start)
    serial_s = prefetch_s + tool_s
    event = {
        "event": "scheduler_prefetch_tool_gap_overlap",
        "phase": phase,
        "node_id": node.node_id,
        "agent_id": node.agent_id,
        "deps": list(node.deps),
        "prefetch_trace_id": metric.native_trace_id,
        "prefetch_completed": metric.scheduler_prefetch_completed,
        "prefetch_loaded_tokens": metric.scheduler_prefetch_loaded_tokens,
        "prefetch_steps": metric.scheduler_prefetch_steps,
        "prefetch_start_ms": round((prefetch_start - phase_started) * 1000, 3),
        "prefetch_end_ms": round((prefetch_end - phase_started) * 1000, 3),
        "tool_gap_start_ms": round((tool_start - phase_started) * 1000, 3),
        "tool_gap_end_ms": round((tool_end - phase_started) * 1000, 3),
        "prefetch_wall_ms": round(prefetch_s * 1000, 3),
        "tool_gap_wall_ms": round(tool_s * 1000, 3),
        "overlap_ms": round(overlap_s * 1000, 3),
        "exposed_prefetch_ms": round(max(0.0, prefetch_s - overlap_s) * 1000, 3),
        "serialized_prefetch_plus_tool_ms": round(serial_s * 1000, 3),
        "overlapped_prefetch_plus_tool_ms": round(overlapped_wall_s * 1000, 3),
        "wall_saved_ms": round(max(0.0, serial_s - overlapped_wall_s) * 1000, 3),
        "prefetch_hidden_ratio": round(overlap_s / prefetch_s, 4)
        if prefetch_s > 0
        else None,
    }
    return metric, event


def run_surrogate_tool_gap(
    workflow: WorkflowSpec,
    node: DAGNode,
    args: argparse.Namespace,
) -> dict[str, Any]:
    target_ms = (
        args.surrogate_tool_ms
        if args.surrogate_tool_ms is not None
        else (
            args.overlap_tool_ms
            if args.overlap_tool_ms is not None
            else args.predicted_tool_ms
        )
    )
    target_ms = max(0.0, float(target_ms))
    payload_size = max(1024, int(args.surrogate_tool_bytes))
    seed = (
        workflow.shared_text[:4096]
        + "\n"
        + node.node_id
        + "\n"
        + node.agent_id
        + "\n"
        + ",".join(node.deps)
    ).encode("utf-8", errors="ignore")
    if not seed:
        seed = b"surrogate-tool-gap"
    payload = (seed * math.ceil(payload_size / len(seed)))[:payload_size]
    digest = hashlib.sha256(payload).digest()
    iterations = 0
    started = time.perf_counter()
    deadline = started + target_ms / 1000.0
    while time.perf_counter() < deadline:
        digest = hashlib.sha256(payload + digest).digest()
        iterations += 1
        if iterations % 64 == 0:
            time.sleep(0)
    ended = time.perf_counter()
    return {
        "tool_kind": "surrogate_cpu_hash",
        "target_ms": round(target_ms, 3),
        "wall_ms": round((ended - started) * 1000, 3),
        "payload_bytes": len(payload),
        "iterations": iterations,
        "digest_prefix": digest.hex()[:16],
    }


def run_scheduler_prefetch_with_real_gap(
    phase: str,
    node: DAGNode,
    prompt: str | list[int],
    llm: LLM,
    tokenizer: Any,
    kv_transfer_params: dict[str, Any],
    timeout_s: float,
    phase_started: float,
    gap_source: str,
    gap_node: DAGNode,
    gap_fn: Any,
) -> tuple[RequestMetric, dict[str, Any], Any]:
    result: dict[str, RequestMetric] = {}
    gap_result: dict[str, Any] = {}
    errors: list[BaseException] = []
    timing: dict[str, float] = {}

    def prefetch_target() -> None:
        timing["prefetch_start"] = time.perf_counter()
        try:
            result["metric"] = run_scheduler_prefetch(
                phase,
                node,
                prompt,
                llm,
                tokenizer,
                kv_transfer_params,
                timeout_s=timeout_s,
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            timing["prefetch_end"] = time.perf_counter()

    thread = threading.Thread(
        target=prefetch_target,
        name=f"kv-prefetch-{phase}-{node.node_id}",
        daemon=True,
    )
    thread.start()
    gap_start = time.perf_counter()
    try:
        gap_result["value"] = gap_fn()
    except BaseException as exc:
        errors.append(exc)
    finally:
        gap_end = time.perf_counter()
    join_timeout_s = max(1.0, timeout_s + 5.0)
    thread.join(timeout=join_timeout_s)
    if thread.is_alive():
        prefetch_start = timing.get("prefetch_start", gap_start)
        prefetch_end = time.perf_counter()
        trace_id = kv_transfer_params.get("offload_trace_id")
        metric = build_prefetch_timeout_metric(
            phase,
            node,
            len(tokenizer.encode(prompt, add_special_tokens=False))
            if isinstance(prompt, str)
            else len(prompt),
            trace_id,
            round((prefetch_end - prefetch_start) * 1000, 3),
            "prefetch_thread_timeout",
        )
        gap_value = gap_result.get("value")
        overlap_s = max(
            0.0,
            min(prefetch_end, gap_end) - max(prefetch_start, gap_start),
        )
        prefetch_s = max(0.0, prefetch_end - prefetch_start)
        gap_s = max(0.0, gap_end - gap_start)
        overlapped_wall_s = max(prefetch_end, gap_end) - min(prefetch_start, gap_start)
        serial_s = prefetch_s + gap_s
        event = {
            "event": "scheduler_prefetch_real_gap_overlap",
            "phase": phase,
            "node_id": node.node_id,
            "agent_id": node.agent_id,
            "deps": list(node.deps),
            "gap_source": gap_source,
            "gap_node_id": gap_node.node_id,
            "gap_agent_id": gap_node.agent_id,
            "prefetch_trace_id": metric.native_trace_id,
            "prefetch_completed": False,
            "prefetch_loaded_tokens": 0,
            "prefetch_steps": 0,
            "prefetch_timeout": True,
            "prefetch_error": "prefetch_thread_timeout",
            "prefetch_start_ms": round((prefetch_start - phase_started) * 1000, 3),
            "prefetch_end_ms": round((prefetch_end - phase_started) * 1000, 3),
            "tool_gap_start_ms": round((gap_start - phase_started) * 1000, 3),
            "tool_gap_end_ms": round((gap_end - phase_started) * 1000, 3),
            "prefetch_wall_ms": round(prefetch_s * 1000, 3),
            "tool_gap_wall_ms": round(gap_s * 1000, 3),
            "overlap_ms": round(overlap_s * 1000, 3),
            "exposed_prefetch_ms": round(max(0.0, prefetch_s - overlap_s) * 1000, 3),
            "serialized_prefetch_plus_tool_ms": round(serial_s * 1000, 3),
            "overlapped_prefetch_plus_tool_ms": round(overlapped_wall_s * 1000, 3),
            "wall_saved_ms": round(max(0.0, serial_s - overlapped_wall_s) * 1000, 3),
            "prefetch_hidden_ratio": round(overlap_s / prefetch_s, 4)
            if prefetch_s > 0
            else None,
        }
        if isinstance(gap_value, dict):
            event["gap_metadata"] = gap_value
        return metric, event, gap_value
    if errors:
        raise errors[0]

    metric = result["metric"]
    gap_value = gap_result.get("value")
    prefetch_start = timing["prefetch_start"]
    prefetch_end = timing["prefetch_end"]
    overlap_s = max(0.0, min(prefetch_end, gap_end) - max(prefetch_start, gap_start))
    prefetch_s = max(0.0, prefetch_end - prefetch_start)
    gap_s = max(0.0, gap_end - gap_start)
    overlapped_wall_s = max(prefetch_end, gap_end) - min(prefetch_start, gap_start)
    serial_s = prefetch_s + gap_s
    event = {
        "event": "scheduler_prefetch_real_gap_overlap",
        "phase": phase,
        "node_id": node.node_id,
        "agent_id": node.agent_id,
        "deps": list(node.deps),
        "gap_source": gap_source,
        "gap_node_id": gap_node.node_id,
        "gap_agent_id": gap_node.agent_id,
        "prefetch_trace_id": metric.native_trace_id,
        "prefetch_completed": metric.scheduler_prefetch_completed,
        "prefetch_loaded_tokens": metric.scheduler_prefetch_loaded_tokens,
        "prefetch_steps": metric.scheduler_prefetch_steps,
        "prefetch_start_ms": round((prefetch_start - phase_started) * 1000, 3),
        "prefetch_end_ms": round((prefetch_end - phase_started) * 1000, 3),
        "tool_gap_start_ms": round((gap_start - phase_started) * 1000, 3),
        "tool_gap_end_ms": round((gap_end - phase_started) * 1000, 3),
        "prefetch_wall_ms": round(prefetch_s * 1000, 3),
        "tool_gap_wall_ms": round(gap_s * 1000, 3),
        "overlap_ms": round(overlap_s * 1000, 3),
        "exposed_prefetch_ms": round(max(0.0, prefetch_s - overlap_s) * 1000, 3),
        "serialized_prefetch_plus_tool_ms": round(serial_s * 1000, 3),
        "overlapped_prefetch_plus_tool_ms": round(overlapped_wall_s * 1000, 3),
        "wall_saved_ms": round(max(0.0, serial_s - overlapped_wall_s) * 1000, 3),
        "prefetch_hidden_ratio": round(overlap_s / prefetch_s, 4)
        if prefetch_s > 0
        else None,
    }
    if isinstance(gap_value, dict):
        event["gap_metadata"] = gap_value
    return metric, event, gap_result["value"]
