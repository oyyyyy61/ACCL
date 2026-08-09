"""LangGraph construction and LLM node execution."""

from __future__ import annotations

import argparse
import math
import time
from langgraph.graph import (
    END,
    StateGraph,
)
from offload.benchmarks.agentrix_dag_adapter import render_dag_prompt
from offload.benchmarks.dag_policy.admission import (
    attach_native_admission_to_metric,
    decide_native_offload_admission,
    estimate_native_admitted_blocks_from_labels,
)
from offload.benchmarks.dag_policy.application_metadata import (
    build_live_application_metadata,
    build_phase_application_metadata,
)
from offload.benchmarks.dag_policy.models import (
    DAGNode,
    PreloadMetric,
    RequestMetric,
)
from offload.benchmarks.dag_policy.config import native_kv_transfer_params_enabled
from offload.benchmarks.dag_policy.phase_runner import (
    run_one,
    run_scheduler_prefetch_with_real_gap,
)
from offload.benchmarks.dag_policy.prefetch import (
    apply_admitted_prefetch_budget,
    build_scheduler_prefetch_inputs,
    critical_prefetch_budget_blocks,
)
from offload.benchmarks.dag_policy.request_utils import (
    build_kv_transfer_params,
    lifecycle_context_for_workflow,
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
from pathlib import Path
from typing import TYPE_CHECKING, Any
from offload.benchmarks.langgraph.alignment import trim_prompt_for_alignment
from offload.benchmarks.langgraph.config import langgraph_metadata_mode
from offload.benchmarks.langgraph.models import LangGraphState
from offload.benchmarks.langgraph.state import (
    append_llm_result,
    append_state,
    next_prefetch_target,
    prefetch_audit_event,
    prefetch_budget_rejection_reason,
    prefetch_residency_rejection,
    update_prefetch_residency_hint,
)
from offload.benchmarks.langgraph.tools import (
    build_branch_tasks,
    planner_gap_trace_source,
    run_planner_gap,
)
from offload.benchmarks.langgraph.tracing import attach_prefetch_decision_metadata
from offload.integrations.vllm_compat import reset_prefix_cache

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def build_langgraph(
    *,
    phase: str,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: Any,
    reset_each_node: bool,
    sidecar: SidecarRunner | None,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    background_prefetch: bool,
    args: argparse.Namespace,
    phase_started: float,
    trace_file: Path,
    allowed_offload_labels: list[str] | None,
) -> Any:
    builder = StateGraph(LangGraphState)
    nodes_by_id = {node.node_id: node for node in workflow.nodes}
    planner = nodes_by_id["planner"]
    branch_nodes = [node for node in workflow.nodes if node.node_type == "branch"]
    reviewer = next(node for node in workflow.nodes if node.node_type == "reviewer")
    first_branch = branch_nodes[0]
    lifecycle_context = lifecycle_context_for_workflow(
        args,
        phase=phase,
        workflow=workflow,
    )

    def planner_node(state: LangGraphState) -> LangGraphState:
        return run_traced_node(
            state=state,
            graph_node="planner",
            dag_node=planner,
            phase_started=phase_started,
            body=lambda current: run_llm_node(
                state=current,
                phase=phase,
                node=planner,
                llm=llm,
                sampling=sampling,
                tokenizer=tokenizer,
                workflow=workflow,
                reset_each_node=reset_each_node,
                sidecar=sidecar,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                    trace_file=trace_file,
                    allowed_offload_labels=allowed_offload_labels,
                    phase_started=phase_started,
                    prefetched=False,
                    args=args,
                ),
        )

    def planner_gap_node(state: LangGraphState) -> LangGraphState:
        gap_node = DAGNode(
            node_id=args.planner_gap_source,
            agent_id=args.planner_gap_source,
            node_type="tool",
            deps=("planner",),
        )

        def body(current: LangGraphState) -> LangGraphState:
            if background_prefetch and args.native_prefetch_skip_first_branch:
                gap_result = run_planner_gap(
                    args=args,
                    workflow=workflow,
                    state=current,
                    tokenizer=tokenizer,
                )
                return append_state(
                    current,
                    tool_result={args.planner_gap_source: gap_result},
                    branch_tasks=build_branch_tasks(workflow, current, tokenizer),
                    prefetch_audit_event=prefetch_audit_event(
                        target_node=first_branch,
                        reason="skip_first_branch",
                        outcome="rejected",
                        source="planner_gap",
                    ),
                )
            if background_prefetch:
                if (
                    reset_each_node
                    and first_branch.node_id
                    not in current.get("prefetched_node_ids", set())
                ):
                    reset_prefix_cache(llm)
                prefetch_prompt_override = build_langgraph_prefetch_prompt(
                    workflow=workflow,
                    target_node=first_branch,
                    state=current,
                    tokenizer=tokenizer,
                    args=args,
                )
                prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                    phase=phase,
                    target_node=first_branch,
                    workflow=workflow,
                    tokenizer=tokenizer,
                    args=args,
                    native_min_offload_tokens=native_min_offload_tokens,
                    native_max_offload_tokens=native_max_offload_tokens,
                    trace_file=trace_file,
                    allowed_offload_labels=allowed_offload_labels,
                    lifecycle_context=lifecycle_context,
                    prefetch_prompt_override=prefetch_prompt_override,
                    application_metadata=build_langgraph_prefetch_metadata(
                        phase=phase,
                        workflow=workflow,
                        target_node=first_branch,
                        tokenizer=tokenizer,
                        args=args,
                        phase_started=phase_started,
                        prefetch_prompt_override=prefetch_prompt_override,
                    ),
                )
                prefetch_admitted = apply_langgraph_prefetch_admission(
                    prefetch_prompt=prefetch_prompt,
                    prefetch_params=prefetch_params,
                    target_node=first_branch,
                    workflow=workflow,
                    tokenizer=tokenizer,
                    args=args,
                    native_min_offload_tokens=native_min_offload_tokens,
                    native_max_offload_tokens=native_max_offload_tokens,
                    allowed_offload_labels=allowed_offload_labels,
                    overlap_gap_ms=args.predicted_tool_ms,
                )
                if not prefetch_admitted:
                    gap_result = run_planner_gap(
                        args=args,
                        workflow=workflow,
                        state=current,
                        tokenizer=tokenizer,
                    )
                    return append_state(
                        current,
                        tool_result={args.planner_gap_source: gap_result},
                        branch_tasks=build_branch_tasks(workflow, current, tokenizer),
                        prefetch_audit_event=prefetch_audit_event(
                            target_node=first_branch,
                            reason=prefetch_budget_rejection_reason(
                                prefetch_params=prefetch_params,
                                overlap_gap_ms=args.predicted_tool_ms,
                            ),
                            outcome="rejected",
                            trace_id=prefetch_params.get("offload_trace_id"),
                            admission=prefetch_params.get(
                                "native_prefetch_admission"
                            ),
                            source="planner_gap",
                        ),
                    )
                prefetch_prompt = apply_prefetch_prompt_budget(
                    prefetch_prompt=prefetch_prompt,
                    prefetch_params=prefetch_params,
                    tokenizer=tokenizer,
                    args=args,
                )
                prefetch_metric, overlap_event, gap_result = (
                    run_scheduler_prefetch_with_real_gap(
                        phase,
                        first_branch,
                        prefetch_prompt,
                        llm,
                        tokenizer,
                        prefetch_params,
                        timeout_s=args.prefetch_timeout_s,
                        phase_started=phase_started,
                        gap_source=planner_gap_trace_source(args),
                        gap_node=gap_node,
                        gap_fn=lambda: run_planner_gap(
                            args=args,
                            workflow=workflow,
                            state=current,
                            tokenizer=tokenizer,
                        ),
                    )
                )
                attach_prefetch_decision_metadata(
                    overlap_event,
                    target_node=first_branch,
                    prefetch_params=prefetch_params,
                )
                next_state = append_state(
                    current,
                    prefetch_metric=prefetch_metric,
                    overlap_event=overlap_event,
                    prefetched_node_id=first_branch.node_id,
                    tool_result={args.planner_gap_source: gap_result},
                    branch_tasks=build_branch_tasks(workflow, current, tokenizer),
                )
                return update_prefetch_residency_hint(next_state, prefetch_metric)
            gap_result = run_planner_gap(
                args=args,
                workflow=workflow,
                state=current,
                tokenizer=tokenizer,
            )
            return append_state(
                current,
                tool_result={args.planner_gap_source: gap_result},
                branch_tasks=build_branch_tasks(workflow, current, tokenizer),
            )

        return run_traced_node(
            state=state,
            graph_node=args.planner_gap_source,
            dag_node=gap_node,
            phase_started=phase_started,
            body=body,
        )

    def make_branch_node(index: int, node: DAGNode) -> Any:
        graph_node = f"branch_{index}"

        def branch_node(state: LangGraphState) -> LangGraphState:
            def body(current: LangGraphState) -> LangGraphState:
                def run_current_node() -> tuple[RequestMetric, str]:
                    return run_node_request(
                        phase=phase,
                        node=node,
                        llm=llm,
                        sampling=sampling,
                        tokenizer=tokenizer,
                        workflow=workflow,
                        state=current,
                        native_min_offload_tokens=native_min_offload_tokens,
                        native_max_offload_tokens=native_max_offload_tokens,
                        trace_file=trace_file,
                        allowed_offload_labels=allowed_offload_labels,
                        phase_started=phase_started,
                        args=args,
                    )

                target = next_prefetch_target(
                    current=current,
                    nodes=workflow.nodes,
                    current_node=node,
                    background_prefetch=background_prefetch,
                    skip_reviewer=not (
                        args.dag_final_include_intermediate_notes
                        or args.dag_final_shared_prefix_reviewer
                        or args.dag_final_shared_source_reviewer
                    )
                    or args.native_prefetch_skip_reviewer,
                    target_priority=args.native_prefetch_target_priority,
                )
                if target is None:
                    return run_llm_node(
                        state=current,
                        phase=phase,
                        node=node,
                        llm=llm,
                        sampling=sampling,
                        tokenizer=tokenizer,
                        workflow=workflow,
                        reset_each_node=reset_each_node,
                        sidecar=sidecar,
                        native_min_offload_tokens=native_min_offload_tokens,
                        native_max_offload_tokens=native_max_offload_tokens,
                        trace_file=trace_file,
                        allowed_offload_labels=allowed_offload_labels,
                        phase_started=phase_started,
                        prefetched=node.node_id
                        in current.get("prefetched_node_ids", set()),
                        args=args,
                    )
                prefetch_prompt_override = build_langgraph_prefetch_prompt(
                    workflow=workflow,
                    target_node=target,
                    state=current,
                    tokenizer=tokenizer,
                    args=args,
                )
                prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                    phase=phase,
                    target_node=target,
                    workflow=workflow,
                    tokenizer=tokenizer,
                    args=args,
                    native_min_offload_tokens=native_min_offload_tokens,
                    native_max_offload_tokens=native_max_offload_tokens,
                    trace_file=trace_file,
                    allowed_offload_labels=allowed_offload_labels,
                    lifecycle_context=lifecycle_context,
                    prefetch_prompt_override=prefetch_prompt_override,
                    application_metadata=build_langgraph_prefetch_metadata(
                        phase=phase,
                        workflow=workflow,
                        target_node=target,
                        tokenizer=tokenizer,
                        args=args,
                        phase_started=phase_started,
                        prefetch_prompt_override=prefetch_prompt_override,
                    ),
                )
                prefetch_prompt_tokens = len(
                    tokenizer.encode(prefetch_prompt, add_special_tokens=False)
                )
                residency_rejection = prefetch_residency_rejection(
                    state=current,
                    trace_file=trace_file,
                    target_node=target,
                    source="branch_node",
                    workflow=workflow,
                    prefetch_prompt_tokens=prefetch_prompt_tokens,
                )
                if residency_rejection is not None:
                    metric, generated_text = run_current_node()
                    return append_llm_result(
                        state=current,
                        node=node,
                        metric=metric,
                        generated_text=generated_text,
                        sidecar=sidecar,
                        workflow=workflow,
                        preload_metric=PreloadMetric(),
                        prefetch_audit_event=residency_rejection,
                    )
                prefetch_admitted = apply_langgraph_prefetch_admission(
                    prefetch_prompt=prefetch_prompt,
                    prefetch_params=prefetch_params,
                    target_node=target,
                    workflow=workflow,
                    tokenizer=tokenizer,
                    args=args,
                    native_min_offload_tokens=native_min_offload_tokens,
                    native_max_offload_tokens=native_max_offload_tokens,
                    allowed_offload_labels=allowed_offload_labels,
                    overlap_gap_ms=args.predicted_tool_ms,
                )

                if not prefetch_admitted:
                    metric, generated_text = run_current_node()
                    return append_llm_result(
                        state=current,
                        node=node,
                        metric=metric,
                        generated_text=generated_text,
                        sidecar=sidecar,
                        workflow=workflow,
                        preload_metric=PreloadMetric(),
                        prefetch_audit_event=prefetch_audit_event(
                            target_node=target,
                            reason=prefetch_budget_rejection_reason(
                                prefetch_params=prefetch_params,
                                overlap_gap_ms=args.predicted_tool_ms,
                            ),
                            outcome="rejected",
                            trace_id=prefetch_params.get("offload_trace_id"),
                            admission=prefetch_params.get(
                                "native_prefetch_admission"
                            ),
                            source="branch_node",
                        ),
                    )
                prefetch_prompt = apply_prefetch_prompt_budget(
                    prefetch_prompt=prefetch_prompt,
                    prefetch_params=prefetch_params,
                    tokenizer=tokenizer,
                    args=args,
                )
                prefetch_metric, overlap_event, request_result = (
                    run_scheduler_prefetch_with_real_gap(
                        phase,
                        target,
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
                attach_prefetch_decision_metadata(
                    overlap_event,
                    target_node=target,
                    prefetch_params=prefetch_params,
                )
                metric, generated_text = request_result
                next_state = append_llm_result(
                    state=current,
                    node=node,
                    metric=metric,
                    generated_text=generated_text,
                    sidecar=sidecar,
                    workflow=workflow,
                    preload_metric=PreloadMetric(),
                    prefetch_metric=prefetch_metric,
                    overlap_event=overlap_event,
                    prefetched_node_id=target.node_id,
                )
                return update_prefetch_residency_hint(next_state, prefetch_metric)

            return run_traced_node(
                state=state,
                graph_node=graph_node,
                dag_node=node,
                phase_started=phase_started,
                body=body,
            )

        return branch_node

    def reviewer_node(state: LangGraphState) -> LangGraphState:
        return run_traced_node(
            state=state,
            graph_node="reviewer",
            dag_node=reviewer,
            phase_started=phase_started,
            body=lambda current: run_llm_node(
                state=current,
                phase=phase,
                node=reviewer,
                llm=llm,
                sampling=sampling,
                tokenizer=tokenizer,
                workflow=workflow,
                reset_each_node=reset_each_node,
                sidecar=sidecar,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                trace_file=trace_file,
                allowed_offload_labels=allowed_offload_labels,
                phase_started=phase_started,
                prefetched=reviewer.node_id
                in current.get("prefetched_node_ids", set()),
                args=args,
            ),
        )

    builder.add_node("planner", planner_node)
    builder.add_node(args.planner_gap_source, planner_gap_node)
    for index, node in enumerate(branch_nodes, 1):
        builder.add_node(f"branch_{index}", make_branch_node(index, node))
    builder.add_node("reviewer", reviewer_node)

    builder.set_entry_point("planner")
    builder.add_edge("planner", args.planner_gap_source)
    previous = args.planner_gap_source
    for index in range(1, len(branch_nodes) + 1):
        current = f"branch_{index}"
        builder.add_edge(previous, current)
        previous = current
    builder.add_edge(previous, "reviewer")
    builder.add_edge("reviewer", END)
    return builder.compile()


def run_traced_node(
    *,
    state: LangGraphState,
    graph_node: str,
    dag_node: DAGNode,
    phase_started: float,
    body: Any,
) -> LangGraphState:
    started = time.perf_counter()
    status = "ok"
    error = None
    try:
        next_state = body(state)
        return next_state
    except BaseException as exc:
        status = "error"
        error = repr(exc)
        raise
    finally:
        ended = time.perf_counter()
        trace = {
            "event": "langgraph_node_span",
            "graph_node": graph_node,
            "dag_node_id": dag_node.node_id,
            "agent_id": dag_node.agent_id,
            "node_type": dag_node.node_type,
            "deps": list(dag_node.deps),
            "status": status,
            "start_ms": round((started - phase_started) * 1000, 3),
            "end_ms": round((ended - phase_started) * 1000, 3),
            "wall_ms": round((ended - started) * 1000, 3),
        }
        if error is not None:
            trace["error"] = error
        state.setdefault("dag_trace", []).append(trace)


def build_langgraph_prefetch_metadata(
    *,
    phase: str,
    workflow: Any,
    target_node: DAGNode,
    tokenizer: Any,
    args: argparse.Namespace,
    phase_started: float,
    prefetch_prompt_override: str | None = None,
) -> dict[str, Any] | None:
    if langgraph_metadata_mode(phase) == "none":
        return None
    prefetch_prompt = trim_prompt_to_token_budget(
        prefetch_prompt_override
        if prefetch_prompt_override is not None
        else workflow.shared_text,
        tokenizer,
        max_prompt_tokens=max(1, args.max_model_len - args.prefetch_output_tokens),
    )
    prefetch_token_count = len(
        tokenizer.encode(prefetch_prompt, add_special_tokens=False)
    )
    segment_types = segment_types_for_prompt(
        block_count=max(1, (prefetch_token_count + args.block_size - 1) // args.block_size),
        block_size=args.block_size,
        l0_token_count=workflow.l0_token_count,
        shared_token_count=workflow.shared_token_count,
        local_segment_type=target_node.segment_type,
    )
    return build_live_application_metadata(
        phase=phase,
        workflow=workflow,
        node=target_node,
        request_id=f"{phase}:{target_node.node_id}:prefetch",
        prompt_token_count=prefetch_token_count,
        segment_types=segment_types,
        block_size=args.block_size,
        predicted_tool_ms=args.predicted_tool_ms,
        gpu_pressure=args.gpu_pressure,
        current_time_ms=(time.perf_counter() - phase_started) * 1000,
        prefetch_request=True,
    )


def build_langgraph_prefetch_prompt(
    *,
    workflow: Any,
    target_node: DAGNode,
    state: LangGraphState,
    tokenizer: Any,
    args: argparse.Namespace,
) -> str | None:
    if getattr(args, "native_prefetch_prompt_scope", "shared") != "target_prefix":
        return None
    prompt = render_dag_prompt(
        workflow=workflow,
        node=target_node,
        outputs_by_node=state.get("outputs_by_node", {}),
        reviewer_source_only=(
            target_node.node_type == "reviewer"
            and not args.dag_final_include_intermediate_notes
        ),
        reviewer_shared_prefix=args.dag_final_shared_prefix_reviewer,
        reviewer_shared_source=args.dag_final_shared_source_reviewer,
        branch_prompt_mode=args.dag_branch_prompt_mode,
        branch_compact_leading_chars=args.dag_branch_compact_leading_chars,
        branch_compact_constraint_chars=args.dag_branch_compact_constraint_chars,
    )
    max_tokens = int(getattr(args, "native_prefetch_target_prefix_tokens", 0) or 0)
    if max_tokens <= 0:
        max_tokens = max(1, args.max_model_len - args.prefetch_output_tokens)
    return trim_prompt_to_token_budget(prompt, tokenizer, max_prompt_tokens=max_tokens)


def apply_langgraph_prefetch_admission(
    *,
    prefetch_prompt: str,
    prefetch_params: dict[str, Any],
    target_node: DAGNode,
    workflow: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    allowed_offload_labels: list[str] | None,
    overlap_gap_ms: float | None,
) -> bool:
    prefetch_token_count = len(
        tokenizer.encode(prefetch_prompt, add_special_tokens=False)
    )
    block_count = max(1, math.ceil(prefetch_token_count / args.block_size))
    segment_types = segment_types_for_prompt(
        block_count=block_count,
        block_size=args.block_size,
        l0_token_count=workflow.l0_token_count,
        shared_token_count=workflow.shared_token_count,
        local_segment_type=target_node.segment_type,
    )
    effective_segment_types = effective_segment_types_for_prompt(
        prompt_tokens=prefetch_token_count,
        block_count=block_count,
        block_size=args.block_size,
        l0_token_count=workflow.l0_token_count,
        shared_token_count=workflow.shared_token_count,
        local_segment_type=target_node.segment_type,
        aggregation=getattr(args, "native_block_tier_aggregation", "highest"),
        softmax_temperature=getattr(
            args, "native_block_tier_softmax_temperature", 1.0
        ),
    )
    admitted_blocks = estimate_native_admitted_blocks_from_labels(
        labels=[segment_type.value for segment_type in effective_segment_types],
        block_size=args.block_size,
        allowed_offload_labels=allowed_offload_labels,
        min_offload_tokens=native_min_offload_tokens,
        max_offload_tokens=native_max_offload_tokens,
        prompt_tokens=prefetch_token_count,
    )
    budget = apply_admitted_prefetch_budget(
        prefetch_params,
        args=args,
        admitted_blocks=admitted_blocks,
        overlap_gap_ms=overlap_gap_ms,
        critical_blocks=critical_prefetch_budget_blocks(
            args=args,
            segment_types=effective_segment_types,
            allowed_offload_labels=allowed_offload_labels,
        ),
    )
    return budget > 0


def apply_prefetch_prompt_budget(
    *,
    prefetch_prompt: str,
    prefetch_params: dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
) -> str | list[int]:
    if not getattr(args, "native_prefetch_enforce_admitted_token_budget", False):
        return prefetch_prompt
    admission = prefetch_params.get("native_prefetch_admission")
    if not isinstance(admission, dict):
        return prefetch_prompt
    admitted_blocks = int(admission.get("admitted_blocks", 0) or 0)
    if admitted_blocks <= 0:
        return []
    token_ids = tokenizer.encode(prefetch_prompt, add_special_tokens=False)
    max_tokens = admitted_blocks * args.block_size
    if max_tokens <= 0 or max_tokens >= len(token_ids):
        return prefetch_prompt
    effective_blocks = max(1, math.ceil(max_tokens / args.block_size))
    tier_distribution = list(
        prefetch_params.get("offload_block_tier_distribution") or []
    )
    if tier_distribution:
        prefetch_params["offload_block_tier_distribution"] = tier_distribution[
            :effective_blocks
        ]
    prefetch_params["prefetch_effective_prompt_tokens"] = max_tokens
    prefetch_params["prefetch_original_prompt_tokens"] = len(token_ids)
    return token_ids[:max_tokens]


def run_llm_node(
    *,
    state: LangGraphState,
    phase: str,
    node: DAGNode,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: Any,
    reset_each_node: bool,
    sidecar: SidecarRunner | None,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    trace_file: Path,
    allowed_offload_labels: list[str] | None,
    phase_started: float,
    prefetched: bool,
    args: argparse.Namespace,
) -> LangGraphState:
    if reset_each_node and not prefetched:
        reset_prefix_cache(llm)
    preload_metric = sidecar.preload_for_node(node) if sidecar is not None else None
    metric, generated_text = run_node_request(
        phase=phase,
        node=node,
        llm=llm,
        sampling=sampling,
        tokenizer=tokenizer,
        workflow=workflow,
        state=state,
        native_min_offload_tokens=native_min_offload_tokens,
        native_max_offload_tokens=native_max_offload_tokens,
        trace_file=trace_file,
        allowed_offload_labels=allowed_offload_labels,
        phase_started=phase_started,
        args=args,
    )
    return append_llm_result(
        state=state,
        node=node,
        metric=metric,
        generated_text=generated_text,
        sidecar=sidecar,
        workflow=workflow,
        preload_metric=preload_metric or PreloadMetric(),
    )


def run_node_request(
    *,
    phase: str,
    node: DAGNode,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: Any,
    state: LangGraphState,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    trace_file: Path,
    allowed_offload_labels: list[str] | None,
    phase_started: float,
    args: argparse.Namespace,
) -> tuple[RequestMetric, str]:
    prompt, kv_transfer_params, native_admission_decision = build_node_request_inputs(
        phase=phase,
        node=node,
        tokenizer=tokenizer,
        workflow=workflow,
        state=state,
        native_min_offload_tokens=native_min_offload_tokens,
        native_max_offload_tokens=native_max_offload_tokens,
        trace_file=trace_file,
        allowed_offload_labels=allowed_offload_labels,
        phase_started=phase_started,
        args=args,
    )
    metric, generated_text = run_one(
        phase,
        node,
        prompt,
        llm,
        sampling,
        kv_transfer_params=kv_transfer_params,
    )
    return (
        attach_native_admission_to_metric(metric, native_admission_decision),
        generated_text,
    )


def build_node_request_inputs(
    *,
    phase: str,
    node: DAGNode,
    tokenizer: Any,
    workflow: Any,
    state: LangGraphState,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    trace_file: Path,
    allowed_offload_labels: list[str] | None,
    phase_started: float,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any] | None, Any]:
    prompt = render_dag_prompt(
        workflow=workflow,
        node=node,
        outputs_by_node=state.get("outputs_by_node", {}),
        reviewer_source_only=(
            node.node_type == "reviewer"
            and not args.dag_final_include_intermediate_notes
        ),
        reviewer_shared_prefix=args.dag_final_shared_prefix_reviewer,
        reviewer_shared_source=args.dag_final_shared_source_reviewer,
        branch_prompt_mode=args.dag_branch_prompt_mode,
        branch_compact_leading_chars=args.dag_branch_compact_leading_chars,
        branch_compact_constraint_chars=args.dag_branch_compact_constraint_chars,
    )
    prompt = trim_prompt_for_alignment(
        prompt,
        tokenizer,
        max_prompt_tokens=max(1, args.max_model_len - args.output_tokens),
    )
    if phase == "baseline_vllm":
        return prompt, None, None
    prompt_token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
    effective_native_max_offload_tokens = (
        prompt_token_count
        if native_min_offload_tokens is not None
        and native_max_offload_tokens is None
        else native_max_offload_tokens
    )
    segment_types = segment_types_for_prompt(
        block_count=max(1, math.ceil(prompt_token_count / args.block_size)),
        block_size=args.block_size,
        l0_token_count=workflow.l0_token_count,
        shared_token_count=workflow.shared_token_count,
        local_segment_type=node.segment_type,
    )
    effective_segment_types = effective_segment_types_for_prompt(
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
    native_admission_decision = None
    if (
        phase in {"cpu_offload_preload_policy", "cpu_offload_background_prefetch_policy"}
        and getattr(args, "native_selective_offload", False)
    ):
        native_admission_decision = decide_native_offload_admission(
            args=args,
            nodes=workflow.nodes,
            node_index=workflow.nodes.index(node),
            segment_types=effective_segment_types,
            allowed_offload_labels=allowed_offload_labels,
            min_offload_tokens=native_min_offload_tokens,
            max_offload_tokens=effective_native_max_offload_tokens,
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
        max_offload_tokens=effective_native_max_offload_tokens,
        trace_file=trace_file,
        trace_id=f"{phase}:{node.node_id}:{time.time_ns()}",
        offload_block_labels=offload_block_labels,
        offload_block_tier_distribution=offload_block_tier_distribution,
        allowed_offload_labels=allowed_offload_labels,
        dag_preload_event="deps_ready"
        if phase
        in {"cpu_offload_preload_policy", "cpu_offload_background_prefetch_policy"}
        and node.deps
        else None,
        dag_preload_sources=list(node.deps)
        if phase
        in {"cpu_offload_preload_policy", "cpu_offload_background_prefetch_policy"}
        and node.deps
        else None,
        application_metadata=build_phase_application_metadata(
            mode=langgraph_metadata_mode(phase),
            phase=phase,
            workflow=workflow,
            node=node,
            request_id=f"{phase}:{node.node_id}",
            prompt_token_count=prompt_token_count,
            segment_types=segment_types,
            block_size=args.block_size,
            predicted_tool_ms=args.predicted_tool_ms,
            gpu_pressure=args.gpu_pressure,
            current_time_ms=(time.perf_counter() - phase_started) * 1000,
        ),
        tier_namespace=phase,
        evict_after_store_complete=args.native_evict_after_store_complete,
        lifecycle_context=lifecycle_context_for_workflow(
            args,
            phase=phase,
            workflow=workflow,
        ),
        workflow_terminal=node.node_type == "reviewer",
    )
    if (
        not native_kv_transfer_params_enabled(args)
        or (args.kv_offloading_size <= 0 and native_min_offload_tokens is None)
    ):
        kv_transfer_params = None
    return prompt, kv_transfer_params, native_admission_decision


def run_node_request_batch(
    *,
    phase: str,
    items: list[tuple[dict[str, Any], DAGNode]],
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    native_bounds_by_slot_id: dict[int, tuple[int | None, int | None]],
    trace_file: Path,
    allowed_offload_labels: list[str] | None,
    phase_started: float,
    args: argparse.Namespace,
) -> list[tuple[dict[str, Any], DAGNode, RequestMetric, str]]:
    prompts: list[str] = []
    request_samplings: list[SamplingParams] = []
    admissions: list[Any] = []
    kv_params_list: list[dict[str, Any] | None] = []
    for slot, node in items:
        workflow = slot["workflow"]
        native_min, native_max = native_bounds_by_slot_id[id(slot)]
        prompt, kv_transfer_params, admission = build_node_request_inputs(
            phase=phase,
            node=node,
            tokenizer=tokenizer,
            workflow=workflow,
            state=slot["state"],
            native_min_offload_tokens=native_min,
            native_max_offload_tokens=native_max,
            trace_file=trace_file,
            allowed_offload_labels=allowed_offload_labels,
            phase_started=phase_started,
            args=args,
        )
        prompts.append(prompt)
        kv_params_list.append(kv_transfer_params)
        admissions.append(admission)
        request_samplings.append(with_kv_transfer_params(sampling, kv_transfer_params))

    started = time.perf_counter()
    outputs = llm.generate(prompts, request_samplings, use_tqdm=False)
    e2e_ms = (time.perf_counter() - started) * 1000
    results: list[tuple[dict[str, Any], DAGNode, RequestMetric, str]] = []
    for (slot, node), output, kv_transfer_params, admission in zip(
        items,
        outputs,
        kv_params_list,
        admissions,
    ):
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
        metric = RequestMetric(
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
        )
        results.append(
            (
                slot,
                node,
                attach_native_admission_to_metric(metric, admission),
                generated_text,
            )
        )
    return results
