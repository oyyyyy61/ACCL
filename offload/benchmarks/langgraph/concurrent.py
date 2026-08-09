"""Concurrent LangGraph workflow execution and analysis."""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from dataclasses import asdict
from offload.benchmarks.agentrix_dag_adapter import (
    build_workflow,
    text_digest,
)
from offload.benchmarks.dag_policy.config import (
    NATIVE_CPU_DRAM_PHASE,
    build_llm_kwargs,
    filter_phase_specs_for_vllm_profile,
    is_vllm_010_profile,
    parse_str_list,
    policy_native_max_offload_tokens,
)
from offload.benchmarks.dag_policy.models import (
    DAGNode,
    PreloadMetric,
    RequestMetric,
)
from offload.benchmarks.dag_policy.request_utils import (
    lifecycle_context_for_workflow,
)
from offload.benchmarks.dag_policy.native_trace import (
    attach_native_trace,
    prepare_native_trace_file,
    prepare_overlap_trace_file,
    read_native_trace,
    summarize_native_trace,
    write_jsonl,
)
from offload.benchmarks.dag_policy.phase_runner import (
    run_scheduler_prefetch,
    run_scheduler_prefetch_with_real_gap,
)
from offload.benchmarks.dag_policy.prefetch import build_scheduler_prefetch_inputs
from offload.benchmarks.dag_policy.runtime_utils import (
    run_warmup,
    shutdown_llm,
)
from offload.benchmarks.dag_policy.summaries import (
    build_comparisons,
    summarize,
)
from offload.benchmarks.dag_policy.workloads import load_agency_record
from pathlib import Path
from typing import TYPE_CHECKING, Any
from offload.benchmarks.langgraph.config import (
    dag_branch_prompt_config,
    dag_final_prompt_mode,
)
from offload.benchmarks.langgraph.graph_runtime import (
    apply_langgraph_prefetch_admission,
    apply_prefetch_prompt_budget,
    build_langgraph_prefetch_metadata,
    build_langgraph_prefetch_prompt,
    run_node_request,
    run_node_request_batch,
)
from offload.benchmarks.langgraph.models import LangGraphState
from offload.benchmarks.langgraph.state import (
    append_llm_result,
    append_state,
    initial_langgraph_state,
    next_prefetch_target,
    prefetch_audit_event,
    prefetch_budget_rejection_reason,
    prefetch_residency_rejection,
    update_prefetch_residency_hint,
)
from offload.benchmarks.langgraph.tools import (
    build_branch_tasks,
    planner_gap_trace_source,
    prepare_retrieval_index,
    run_planner_gap,
)
from offload.benchmarks.langgraph.tracing import (
    attach_prefetch_decision_metadata,
    enrich_overlap_events_with_native_guardrails,
    read_jsonl,
)
from offload.integrations.vllm_compat import reset_prefix_cache

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def run_concurrent_langgraph_benchmark(
    *,
    args: argparse.Namespace,
    LLM: type[LLM],
    SamplingParams: type[SamplingParams],
    tokenizer: Any,
    output_path: Path,
) -> None:
    workflow_count = max(2, int(args.concurrent_langgraph_workflows))
    sample_indices = list(range(args.sample_index, args.sample_index + workflow_count))
    records = [
        load_agency_record(Path(args.dataset), sample_index, args.min_subtasks)
        for sample_index in sample_indices
    ]
    workflows = [
        build_workflow(
            record=record,
            tokenizer=tokenizer,
            target_shared_tokens=args.shared_tokens,
            branches=args.branches,
        )
        for record in records
    ]
    if args.planner_gap_source == "local_retrieval":
        prepare_retrieval_index(Path(args.dataset), args.retrieval_corpus_limit)

    def run_phase_group(
        *,
        run_args: argparse.Namespace,
        phase_specs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        selected_phases = set(parse_str_list(getattr(run_args, "langgraph_phases", "")))
        if selected_phases:
            known_phases = {str(spec["phase"]) for spec in phase_specs}
            unknown_phases = sorted(selected_phases - known_phases)
            if unknown_phases:
                raise ValueError(
                    "unknown LangGraph phase(s): " + ",".join(unknown_phases)
                )
            phase_specs = [
                spec for spec in phase_specs if str(spec["phase"]) in selected_phases
            ]
            if not phase_specs:
                raise ValueError("--langgraph-phases selected no phases")
        phase_specs = filter_phase_specs_for_vllm_profile(
            [
                (
                    str(spec["phase"]),
                    spec,
                )
                for spec in phase_specs
            ],
            run_args,
        )
        phase_specs = [spec for _, spec in phase_specs]
        if not phase_specs:
            raise ValueError("vLLM 0.10 profile selected no supported phases")
        llm = LLM(**build_llm_kwargs(run_args))
        sampling = SamplingParams(
            max_tokens=run_args.output_tokens,
            temperature=0.0,
            seed=0,
        )
        run_warmup(llm, sampling, run_args.warmup_runs)
        try:
            return [
                run_interleaved_langgraph_phase(
                    phase=str(spec["phase"]),
                    workflows=workflows,
                    sample_indices=sample_indices,
                    llm=llm,
                    sampling=sampling,
                    tokenizer=tokenizer,
                    background_prefetch=bool(spec.get("background_prefetch", False)),
                    args=run_args,
                    native_bounds_override=spec.get("native_bounds_override"),
                )
                for spec in phase_specs
            ]
        finally:
            shutdown_llm(llm)

    paper_baselines = bool(args.langgraph_paper_baselines)
    if paper_baselines and is_vllm_010_profile(args):
        raise ValueError(
            "--langgraph-paper-baselines requires native KV offload and is "
            "unavailable with vLLM 0.10.x"
        )
    if paper_baselines and args.kv_offloading_size <= 0:
        raise ValueError(
            "--langgraph-paper-baselines requires --kv-offloading-size > 0 for "
            "the CPU DRAM and policy engine"
        )
    if paper_baselines:
        vanilla_args = copy.copy(args)
        vanilla_args.kv_offloading_size = 0.0
        phases = run_phase_group(
            run_args=vanilla_args,
            phase_specs=[
                {
                    "phase": "baseline_vllm",
                    "background_prefetch": False,
                    "native_bounds_override": (None, None),
                }
            ],
        )
        phases.extend(
            run_phase_group(
                run_args=args,
                phase_specs=[
                    {
                        "phase": NATIVE_CPU_DRAM_PHASE,
                        "background_prefetch": False,
                        "native_bounds_override": (
                            0,
                            args.native_max_offload_tokens,
                        ),
                    },
                    {
                        "phase": "cpu_offload_background_prefetch_policy",
                        "background_prefetch": True,
                        "native_bounds_override": None,
                    },
                ],
            )
        )
    else:
        phases = run_phase_group(
            run_args=args,
            phase_specs=[
                {
                    "phase": "baseline_vllm",
                    "background_prefetch": False,
                    "native_bounds_override": (None, None),
                },
                {
                    "phase": "cpu_offload_background_prefetch_policy",
                    "background_prefetch": True,
                    "native_bounds_override": None,
                },
            ],
        )
    guardrail = build_concurrent_langgraph_guardrail(phases)
    comparisons = build_comparisons(phases)
    result = {
        "benchmark": "langgraph_concurrent_interleaved",
        "model": args.model,
        "dataset": args.dataset,
        "vllm_api_profile": args.vllm_api_profile,
        "vllm_source": args.vllm_source,
        "sample_indices": sample_indices,
        "workflow_count": workflow_count,
        "step_scheduler": concurrent_step_scheduler_name(args),
        "reset_scope": "phase_start_only",
        "shared_engine": not paper_baselines,
        "baseline_scope": (
            "paper_vanilla_vllm_separate_engine"
            if paper_baselines
            else "same_engine_no_policy_internal_baseline"
        ),
        "paper_baselines_enabled": paper_baselines,
        "dag_final_prompt_mode": dag_final_prompt_mode(args),
        "dag_branch_prompt": dag_branch_prompt_config(args),
        "output_guardrail": guardrail,
        "phases": phases,
        "comparisons": comparisons,
        "bottleneck_analysis": build_concurrent_bottleneck_analysis(phases),
        "critical_path_analysis": build_concurrent_critical_path_analysis(phases),
        "aggregate": {phase["name"]: phase["summary"] for phase in phases},
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"output_guardrail": guardrail}, ensure_ascii=False, indent=2))
    print(f"RESULT_JSON={output_path}")


def concurrent_step_scheduler_name(args: argparse.Namespace) -> str:
    if args.langgraph_batched_branch_execution:
        if args.langgraph_batched_branch_prefetch_overlap:
            return (
                "planner_all_then_gap_all_then_branch_depth_batches_with_prefetch_"
                "overlap_then_reviewer_all"
            )
        return (
            "planner_all_then_gap_all_then_branch_depth_batches_then_reviewer_all"
        )
    return "planner_all_then_gap_all_then_branch_round_robin_then_reviewer_all"


def build_concurrent_bottleneck_analysis(
    phases: list[dict[str, Any]],
) -> dict[str, Any]:
    by_name = {phase["name"]: phase for phase in phases}
    baseline = by_name.get("baseline_vllm", {})
    cpu_dram = by_name.get(NATIVE_CPU_DRAM_PHASE, {})
    policy = by_name.get("cpu_offload_background_prefetch_policy", {})
    baseline_nodes = summarize_requests_by_node(
        baseline.get("requests", []),
        execution=baseline.get("execution", {}),
    )
    cpu_dram_nodes = summarize_requests_by_node(
        cpu_dram.get("requests", []),
        execution=cpu_dram.get("execution", {}),
    )
    policy_nodes = summarize_requests_by_node(
        policy.get("requests", []),
        execution=policy.get("execution", {}),
    )
    baseline_node_comparison = compare_node_summaries(baseline_nodes, policy_nodes)
    cpu_dram_node_comparison = (
        compare_node_summaries(cpu_dram_nodes, policy_nodes)
        if cpu_dram_nodes
        else {}
    )
    slowest_policy_nodes = sorted(
        policy_nodes.items(),
        key=lambda item: float(item[1].get("stage_wall_ms", 0.0) or 0.0),
        reverse=True,
    )
    return {
        "baseline_by_node": baseline_nodes,
        "cpu_dram_by_node": cpu_dram_nodes,
        "policy_by_node": policy_nodes,
        "policy_vs_baseline_by_node": baseline_node_comparison,
        "policy_vs_cpu_dram_by_node": cpu_dram_node_comparison,
        "slowest_policy_nodes": [
            {"node_id": node_id, **summary}
            for node_id, summary in slowest_policy_nodes[:5]
        ],
        "primary_bottleneck_node": slowest_policy_nodes[0][0]
        if slowest_policy_nodes
        else None,
    }


def build_concurrent_critical_path_analysis(
    phases: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        phase.get("name", "unknown"): estimate_phase_critical_path(phase)
        for phase in phases
    }


def estimate_phase_critical_path(phase: dict[str, Any]) -> dict[str, Any]:
    execution = phase.get("execution", {})
    requests = phase.get("requests", [])
    summary = phase.get("summary", {})
    batched_nodes = bool(execution.get("batched_node_execution"))
    batched_branches = bool(execution.get("batched_branch_execution"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for request in requests:
        grouped[str(request.get("node_id") or "unknown")].append(request)

    def stage_ms(node_id: str, *, batched: bool) -> float:
        rows = grouped.get(node_id, [])
        if not rows:
            return 0.0
        values = [float(row.get("e2e_latency_ms", 0.0) or 0.0) for row in rows]
        return max(values) if batched else sum(values)

    planner_ms = stage_ms("planner", batched=batched_nodes)
    branch_nodes = sorted(node_id for node_id in grouped if node_id.startswith("agent_"))
    branch_ms = sum(
        stage_ms(node_id, batched=batched_branches) for node_id in branch_nodes
    )
    reviewer_ms = stage_ms("reviewer", batched=batched_nodes)
    foreground_ms = planner_ms + branch_ms + reviewer_ms
    workflow_wall_ms = float(summary.get("workflow_wall_ms", 0.0) or 0.0)
    return {
        "planner_stage_ms": round(planner_ms, 3),
        "branch_stage_ms": round(branch_ms, 3),
        "reviewer_stage_ms": round(reviewer_ms, 3),
        "foreground_stage_estimate_ms": round(foreground_ms, 3),
        "workflow_wall_ms": round(workflow_wall_ms, 3),
        "wall_minus_foreground_stage_ms": round(workflow_wall_ms - foreground_ms, 3),
        "batched_node_execution": batched_nodes,
        "batched_branch_execution": batched_branches,
        "branch_nodes": branch_nodes,
    }


def summarize_requests_by_node(
    requests: list[dict[str, Any]],
    *,
    execution: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    execution = execution or {}
    batched_nodes = bool(execution.get("batched_node_execution"))
    batched_branches = bool(execution.get("batched_branch_execution"))

    def node_stage_wall_ms(node_id: str, rows: list[dict[str, Any]]) -> float:
        values = [float(row.get("e2e_latency_ms", 0.0) or 0.0) for row in rows]
        if not values:
            return 0.0
        if node_id in {"planner", "reviewer"} and batched_nodes:
            return max(values)
        if node_id.startswith("agent_") and batched_branches:
            return max(values)
        return sum(values)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for request in requests:
        node_id = str(request.get("node_id") or "unknown")
        grouped[node_id].append(request)
    summaries: dict[str, dict[str, Any]] = {}
    for node_id, rows in grouped.items():
        e2e_sum = sum(float(row.get("e2e_latency_ms", 0.0) or 0.0) for row in rows)
        stage_wall_ms = node_stage_wall_ms(node_id, rows)
        prompt_tokens = sum(int(row.get("prompt_tokens", 0) or 0) for row in rows)
        cached_tokens = sum(int(row.get("cached_tokens", 0) or 0) for row in rows)
        computed_tokens = sum(
            int(row.get("computed_prompt_tokens", 0) or 0) for row in rows
        )
        output_tokens = sum(int(row.get("output_tokens", 0) or 0) for row in rows)
        summaries[node_id] = {
            "request_count": len(rows),
            "e2e_latency_ms_sum": round(e2e_sum, 3),
            "e2e_latency_ms_mean": round(e2e_sum / len(rows), 3) if rows else 0.0,
            "stage_wall_ms": round(stage_wall_ms, 3),
            "stage_wall_accounting": (
                "max_for_batched" if stage_wall_ms != e2e_sum else "sum"
            ),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "computed_prompt_tokens": computed_tokens,
            "cache_hit_ratio": round(cached_tokens / prompt_tokens, 4)
            if prompt_tokens
            else 0.0,
            "output_tokens": output_tokens,
            "native_gpu_hit_tokens": sum(
                int(row.get("native_gpu_hit_tokens", 0) or 0) for row in rows
            ),
            "native_load_hit_tokens": sum(
                int(row.get("native_load_hit_tokens", 0) or 0) for row in rows
            ),
            "native_load_completed_keys": sum(
                int(row.get("native_load_completed_keys", 0) or 0) for row in rows
            ),
            "native_store_completed_keys": sum(
                int(row.get("native_store_completed_keys", 0) or 0) for row in rows
            ),
        }
    return dict(sorted(summaries.items()))


def compare_node_summaries(
    baseline: dict[str, dict[str, Any]],
    policy: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    comparisons: dict[str, dict[str, Any]] = {}
    for node_id in sorted(set(baseline) | set(policy)):
        base = baseline.get(node_id, {})
        cand = policy.get(node_id, {})
        base_stage = float(base.get("stage_wall_ms", 0.0) or 0.0)
        cand_stage = float(cand.get("stage_wall_ms", 0.0) or 0.0)
        base_computed = int(base.get("computed_prompt_tokens", 0) or 0)
        cand_computed = int(cand.get("computed_prompt_tokens", 0) or 0)
        comparisons[node_id] = {
            "stage_wall_ms_reference": round(base_stage, 3),
            "stage_wall_ms_candidate": round(cand_stage, 3),
            "stage_wall_speedup": round(base_stage / cand_stage, 4)
            if cand_stage > 0
            else None,
            "e2e_latency_ms_sum_reference": base.get("e2e_latency_ms_sum", 0.0),
            "e2e_latency_ms_sum_candidate": cand.get("e2e_latency_ms_sum", 0.0),
            "computed_prompt_tokens_reference": base_computed,
            "computed_prompt_tokens_candidate": cand_computed,
            "computed_prompt_token_reduction": base_computed - cand_computed,
            "cache_hit_ratio_reference": base.get("cache_hit_ratio", 0.0),
            "cache_hit_ratio_candidate": cand.get("cache_hit_ratio", 0.0),
            "native_load_hit_tokens_candidate": cand.get(
                "native_load_hit_tokens", 0
            ),
        }
    return comparisons


def workflow_native_bounds(
    workflow: Any,
    args: argparse.Namespace,
) -> tuple[int | None, int | None]:
    policy_min_offload_tokens = (
        args.native_min_offload_tokens
        if args.native_min_offload_tokens is not None
        else 0
    ) if args.native_protect_shared_prefix else None
    default_policy_window = (
        workflow.shared_token_count if args.native_protect_shared_prefix else None
    )
    policy_window_tokens = (
        args.native_policy_offload_window_tokens
        if args.native_policy_offload_window_tokens is not None
        else default_policy_window
    )
    return (
        policy_min_offload_tokens,
        policy_native_max_offload_tokens(
            policy_min_offload_tokens,
            args.native_max_offload_tokens,
            policy_window_tokens,
        ),
    )


def run_interleaved_langgraph_phase(
    *,
    phase: str,
    workflows: list[Any],
    sample_indices: list[int],
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    background_prefetch: bool,
    args: argparse.Namespace,
    native_bounds_override: tuple[int | None, int | None] | None = None,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    trace_file = prepare_native_trace_file(args, phase)
    overlap_trace_file = prepare_overlap_trace_file(args, phase) if background_prefetch else None
    phase_started = time.perf_counter()
    if phase == NATIVE_CPU_DRAM_PHASE:
        allowed_offload_labels = ["l0", "l1", "l2"]
    elif phase in {
        "cpu_offload_preload_policy",
        "cpu_offload_background_prefetch_policy",
    }:
        allowed_offload_labels = parse_str_list(args.native_allowed_offload_labels)
    else:
        allowed_offload_labels = None
    slots: list[dict[str, Any]] = [
        {
            "sample_index": sample_index,
            "workflow": workflow,
            "state": initial_langgraph_state(),
        }
        for sample_index, workflow in zip(sample_indices, workflows)
    ]

    def native_bounds_for_workflow(workflow: Any) -> tuple[int | None, int | None]:
        if native_bounds_override is not None:
            return native_bounds_override
        return workflow_native_bounds(workflow, args)

    def mark_prefetched_node_ids(
        state: LangGraphState,
        workflow: Any,
        node: DAGNode,
    ) -> LangGraphState:
        prefetched = set(state.get("prefetched_node_ids", set()))
        prefetched.add(node.node_id)
        if (
            node.node_type == "branch"
            and getattr(args, "langgraph_prefetch_branch_shared_once", False)
        ):
            prefetched.update(
                candidate.node_id
                for candidate in workflow.nodes
                if candidate.node_type == "branch"
            )
        next_state = dict(state)
        next_state["prefetched_node_ids"] = prefetched
        return next_state

    def prefetch_job_score(job: dict[str, Any]) -> tuple[int, int, int, int]:
        admission = job["params"].get("native_prefetch_admission") or {}
        target = job["target"]
        return (
            int(admission.get("admitted_blocks", 0) or 0),
            int(admission.get("candidate_blocks", 0) or 0),
            1 if target.node_type == "branch" else 0,
            1 if target.node_type == "reviewer" else 0,
        )

    def run_slot_node(slot: dict[str, Any], node: DAGNode) -> None:
        workflow = slot["workflow"]
        native_min, native_max = native_bounds_for_workflow(workflow)
        metric, generated_text = run_node_request(
            phase=phase,
            node=node,
            llm=llm,
            sampling=sampling,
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
        slot["state"] = append_llm_result(
            state=slot["state"],
            node=node,
            metric=metric,
            generated_text=generated_text,
            sidecar=None,
            workflow=workflow,
            preload_metric=PreloadMetric(),
        )

    def run_ready_node_batch(items: list[tuple[dict[str, Any], DAGNode]]) -> None:
        native_bounds_by_slot_id = {
            id(slot): native_bounds_for_workflow(slot["workflow"])
            for slot, _node in items
        }
        for slot, node, metric, generated_text in run_node_request_batch(
            phase=phase,
            items=items,
            llm=llm,
            sampling=sampling,
            tokenizer=tokenizer,
            native_bounds_by_slot_id=native_bounds_by_slot_id,
            trace_file=trace_file,
            allowed_offload_labels=allowed_offload_labels,
            phase_started=phase_started,
            args=args,
        ):
            slot["state"] = append_llm_result(
                state=slot["state"],
                node=node,
                metric=metric,
                generated_text=generated_text,
                sidecar=None,
                workflow=slot["workflow"],
                preload_metric=PreloadMetric(),
            )

    planner_items = [
        (
            slot,
            next(node for node in slot["workflow"].nodes if node.node_id == "planner"),
        )
        for slot in slots
    ]
    if args.langgraph_batched_node_execution:
        run_ready_node_batch(planner_items)
    else:
        for slot, planner in planner_items:
            run_slot_node(slot, planner)

    for slot in slots:
        workflow = slot["workflow"]
        branch_nodes = [node for node in workflow.nodes if node.node_type == "branch"]
        first_branch = branch_nodes[0]
        gap_node = DAGNode(
            node_id=args.planner_gap_source,
            agent_id=args.planner_gap_source,
            node_type="tool",
            deps=("planner",),
        )
        native_min, native_max = native_bounds_for_workflow(workflow)
        prefetch_admitted = False
        prefetch_prompt = ""
        prefetch_params: dict[str, Any] = {}
        if background_prefetch and args.native_prefetch_skip_first_branch:
            slot["state"] = append_state(
                slot["state"],
                prefetch_audit_event=prefetch_audit_event(
                    target_node=first_branch,
                    reason="skip_first_branch",
                    outcome="rejected",
                    source="planner_gap",
                ),
            )
        elif background_prefetch:
            prefetch_prompt_override = build_langgraph_prefetch_prompt(
                workflow=workflow,
                target_node=first_branch,
                state=slot["state"],
                tokenizer=tokenizer,
                args=args,
            )
            prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                phase=phase,
                target_node=first_branch,
                workflow=workflow,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min,
                native_max_offload_tokens=native_max,
                trace_file=trace_file,
                allowed_offload_labels=allowed_offload_labels,
                lifecycle_context=lifecycle_context_for_workflow(
                    args,
                    phase=phase,
                    workflow=workflow,
                ),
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
                native_min_offload_tokens=native_min,
                native_max_offload_tokens=native_max,
                allowed_offload_labels=allowed_offload_labels,
                overlap_gap_ms=args.predicted_tool_ms,
            )
            if not prefetch_admitted:
                slot["state"] = append_state(
                    slot["state"],
                    prefetch_audit_event=prefetch_audit_event(
                        target_node=first_branch,
                        reason=prefetch_budget_rejection_reason(
                            prefetch_params=prefetch_params,
                            overlap_gap_ms=args.predicted_tool_ms,
                        ),
                        outcome="rejected",
                        trace_id=prefetch_params.get("offload_trace_id"),
                        admission=prefetch_params.get("native_prefetch_admission"),
                        source="planner_gap",
                    ),
                )
        if prefetch_admitted:
            prefetch_prompt = apply_prefetch_prompt_budget(
                prefetch_prompt=prefetch_prompt,
                prefetch_params=prefetch_params,
                tokenizer=tokenizer,
                args=args,
            )
            prefetch_metric, overlap_event, gap_result = run_scheduler_prefetch_with_real_gap(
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
                gap_fn=lambda workflow=workflow, state=slot["state"]: run_planner_gap(
                    args=args,
                    workflow=workflow,
                    state=state,
                    tokenizer=tokenizer,
                ),
            )
            attach_prefetch_decision_metadata(
                overlap_event,
                target_node=first_branch,
                prefetch_params=prefetch_params,
            )
            slot["state"] = append_state(
                slot["state"],
                prefetch_metric=prefetch_metric,
                overlap_event=overlap_event,
                prefetched_node_id=first_branch.node_id,
                tool_result={args.planner_gap_source: gap_result},
                branch_tasks=build_branch_tasks(workflow, slot["state"], tokenizer),
            )
            slot["state"] = mark_prefetched_node_ids(
                slot["state"],
                workflow,
                first_branch,
            )
            slot["state"] = update_prefetch_residency_hint(
                slot["state"],
                prefetch_metric,
            )
        else:
            gap_result = run_planner_gap(
                args=args,
                workflow=workflow,
                state=slot["state"],
                tokenizer=tokenizer,
            )
            slot["state"] = append_state(
                slot["state"],
                tool_result={args.planner_gap_source: gap_result},
                branch_tasks=build_branch_tasks(workflow, slot["state"], tokenizer),
            )

    max_branches = max(
        sum(1 for node in workflow.nodes if node.node_type == "branch")
        for workflow in workflows
    )
    for branch_index in range(max_branches):
        if args.langgraph_batched_branch_execution:
            batch_items: list[tuple[dict[str, Any], DAGNode]] = []
            prefetch_jobs: list[dict[str, Any]] = []
            for slot in slots:
                workflow = slot["workflow"]
                branch_nodes = [
                    node for node in workflow.nodes if node.node_type == "branch"
                ]
                if branch_index >= len(branch_nodes):
                    continue
                node = branch_nodes[branch_index]
                batch_items.append((slot, node))
                native_min, native_max = native_bounds_for_workflow(workflow)
                target = next_prefetch_target(
                    current=slot["state"],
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
                    continue
                prefetch_prompt_override = build_langgraph_prefetch_prompt(
                    workflow=workflow,
                    target_node=target,
                    state=slot["state"],
                    tokenizer=tokenizer,
                    args=args,
                )
                prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                    phase=phase,
                    target_node=target,
                    workflow=workflow,
                    tokenizer=tokenizer,
                    args=args,
                    native_min_offload_tokens=native_min,
                    native_max_offload_tokens=native_max,
                    trace_file=trace_file,
                    allowed_offload_labels=allowed_offload_labels,
                    lifecycle_context=lifecycle_context_for_workflow(
                        args,
                        phase=phase,
                        workflow=workflow,
                    ),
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
                    state=slot["state"],
                    trace_file=trace_file,
                    target_node=target,
                    source="branch_batch",
                    workflow=workflow,
                    prefetch_prompt_tokens=prefetch_prompt_tokens,
                )
                if residency_rejection is not None:
                    slot["state"] = append_state(
                        slot["state"],
                        prefetch_audit_event=residency_rejection,
                    )
                    continue
                prefetch_admitted = apply_langgraph_prefetch_admission(
                    prefetch_prompt=prefetch_prompt,
                    prefetch_params=prefetch_params,
                    target_node=target,
                    workflow=workflow,
                    tokenizer=tokenizer,
                    args=args,
                    native_min_offload_tokens=native_min,
                    native_max_offload_tokens=native_max,
                    allowed_offload_labels=allowed_offload_labels,
                    overlap_gap_ms=(
                        args.predicted_tool_ms
                        if args.langgraph_batched_branch_prefetch_overlap
                        else 0.0
                    ),
                )
                if not prefetch_admitted:
                    slot["state"] = append_state(
                        slot["state"],
                        prefetch_audit_event=prefetch_audit_event(
                            target_node=target,
                            reason=prefetch_budget_rejection_reason(
                                prefetch_params=prefetch_params,
                                overlap_gap_ms=(
                                    args.predicted_tool_ms
                                    if args.langgraph_batched_branch_prefetch_overlap
                                    else 0.0
                                ),
                            ),
                            outcome="rejected",
                            trace_id=prefetch_params.get("offload_trace_id"),
                            admission=prefetch_params.get(
                                "native_prefetch_admission"
                            ),
                            source="branch_batch",
                        ),
                    )
                    continue
                prefetch_prompt = apply_prefetch_prompt_budget(
                    prefetch_prompt=prefetch_prompt,
                    prefetch_params=prefetch_params,
                    tokenizer=tokenizer,
                    args=args,
                )
                prefetch_jobs.append(
                    {
                        "slot": slot,
                        "target": target,
                        "prompt": prefetch_prompt,
                        "params": prefetch_params,
                    }
                )
            if not batch_items:
                continue

            def run_current_branch_batch() -> dict[str, Any]:
                if args.langgraph_batched_node_execution:
                    run_ready_node_batch(batch_items)
                else:
                    for slot, node in batch_items:
                        run_slot_node(slot, node)
                return {
                    "batch_size": len(batch_items),
                    "batch_branch_index": branch_index,
                    "batch_node_ids": [node.node_id for _slot, node in batch_items],
                }

            def record_prefetch_job(
                prefetch_job: dict[str, Any],
                prefetch_metric: PreloadMetric,
                overlap_event: dict[str, Any] | None = None,
            ) -> None:
                kwargs: dict[str, Any] = {
                    "prefetch_metric": prefetch_metric,
                    "prefetched_node_id": prefetch_job["target"].node_id,
                }
                if overlap_event is not None:
                    kwargs["overlap_event"] = overlap_event
                prefetch_job["slot"]["state"] = append_state(
                    prefetch_job["slot"]["state"],
                    **kwargs,
                )
                prefetch_job["slot"]["state"] = mark_prefetched_node_ids(
                    prefetch_job["slot"]["state"],
                    prefetch_job["slot"]["workflow"],
                    prefetch_job["target"],
                )
                prefetch_job["slot"]["state"] = update_prefetch_residency_hint(
                    prefetch_job["slot"]["state"],
                    prefetch_metric,
                )

            if not prefetch_jobs:
                run_current_branch_batch()
                continue

            if not args.langgraph_batched_branch_prefetch_overlap:
                topk = max(
                    0,
                    int(
                        getattr(args, "langgraph_batched_branch_prefetch_topk", 0)
                        or 0
                    ),
                )
                if topk > 0 and len(prefetch_jobs) > topk:
                    prefetch_jobs = sorted(
                        prefetch_jobs,
                        key=prefetch_job_score,
                        reverse=True,
                    )[:topk]
                for prefetch_job in prefetch_jobs:
                    prefetch_metric = run_scheduler_prefetch(
                        phase,
                        prefetch_job["target"],
                        prefetch_job["prompt"],
                        llm,
                        tokenizer,
                        prefetch_job["params"],
                        timeout_s=args.prefetch_timeout_s,
                    )
                    record_prefetch_job(prefetch_job, prefetch_metric)
                run_current_branch_batch()
                continue

            overlap_topk = max(
                1,
                int(
                    getattr(args, "langgraph_batched_branch_prefetch_overlap_topk", 1)
                    or 1
                ),
            )
            selected_prefetch_jobs = sorted(
                prefetch_jobs,
                key=prefetch_job_score,
                reverse=True,
            )[:overlap_topk]
            prefetch_job = selected_prefetch_jobs[0]
            prefetch_metric, overlap_event, _batch_result = (
                run_scheduler_prefetch_with_real_gap(
                    phase,
                    prefetch_job["target"],
                    prefetch_job["prompt"],
                    llm,
                    tokenizer,
                    prefetch_job["params"],
                    timeout_s=args.prefetch_timeout_s,
                    phase_started=phase_started,
                    gap_source="batched_branch_llm",
                    gap_node=batch_items[0][1],
                    gap_fn=run_current_branch_batch,
                )
            )
            attach_prefetch_decision_metadata(
                overlap_event,
                target_node=prefetch_job["target"],
                prefetch_params=prefetch_job["params"],
            )
            record_prefetch_job(prefetch_job, prefetch_metric, overlap_event)
            for trailing_prefetch_job in selected_prefetch_jobs[1:]:
                trailing_prefetch_metric = run_scheduler_prefetch(
                    phase,
                    trailing_prefetch_job["target"],
                    trailing_prefetch_job["prompt"],
                    llm,
                    tokenizer,
                    trailing_prefetch_job["params"],
                    timeout_s=args.prefetch_timeout_s,
                )
                record_prefetch_job(
                    trailing_prefetch_job,
                    trailing_prefetch_metric,
                )
            continue

        for slot in slots:
            workflow = slot["workflow"]
            branch_nodes = [node for node in workflow.nodes if node.node_type == "branch"]
            if branch_index >= len(branch_nodes):
                continue
            node = branch_nodes[branch_index]
            native_min, native_max = native_bounds_for_workflow(workflow)
            target = next_prefetch_target(
                current=slot["state"],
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

            def run_current_node(
                slot: dict[str, Any] = slot,
                node: DAGNode = node,
                workflow: Any = workflow,
                native_min: int | None = native_min,
                native_max: int | None = native_max,
            ) -> tuple[RequestMetric, str]:
                return run_node_request(
                    phase=phase,
                    node=node,
                    llm=llm,
                    sampling=sampling,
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

            if target is None:
                metric, generated_text = run_current_node()
                slot["state"] = append_llm_result(
                    state=slot["state"],
                    node=node,
                    metric=metric,
                    generated_text=generated_text,
                    sidecar=None,
                    workflow=workflow,
                    preload_metric=PreloadMetric(),
                )
                continue

            prefetch_prompt_override = build_langgraph_prefetch_prompt(
                workflow=workflow,
                target_node=target,
                state=slot["state"],
                tokenizer=tokenizer,
                args=args,
            )
            prefetch_prompt, prefetch_params = build_scheduler_prefetch_inputs(
                phase=phase,
                target_node=target,
                workflow=workflow,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min,
                native_max_offload_tokens=native_max,
                trace_file=trace_file,
                allowed_offload_labels=allowed_offload_labels,
                lifecycle_context=lifecycle_context_for_workflow(
                    args,
                    phase=phase,
                    workflow=workflow,
                ),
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
                state=slot["state"],
                trace_file=trace_file,
                target_node=target,
                source="branch_round_robin",
                workflow=workflow,
                prefetch_prompt_tokens=prefetch_prompt_tokens,
            )
            if residency_rejection is not None:
                metric, generated_text = run_current_node()
                slot["state"] = append_llm_result(
                    state=slot["state"],
                    node=node,
                    metric=metric,
                    generated_text=generated_text,
                    sidecar=None,
                    workflow=workflow,
                    preload_metric=PreloadMetric(),
                    prefetch_audit_event=residency_rejection,
                )
                continue
            prefetch_admitted = apply_langgraph_prefetch_admission(
                prefetch_prompt=prefetch_prompt,
                prefetch_params=prefetch_params,
                target_node=target,
                workflow=workflow,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min,
                native_max_offload_tokens=native_max,
                allowed_offload_labels=allowed_offload_labels,
                overlap_gap_ms=args.predicted_tool_ms,
            )
            if prefetch_admitted:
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
                slot["state"] = append_llm_result(
                    state=slot["state"],
                    node=node,
                    metric=metric,
                    generated_text=generated_text,
                    sidecar=None,
                    workflow=workflow,
                    preload_metric=PreloadMetric(),
                    prefetch_metric=prefetch_metric,
                    overlap_event=overlap_event,
                    prefetched_node_id=target.node_id,
                )
                slot["state"] = update_prefetch_residency_hint(
                    slot["state"],
                    prefetch_metric,
                )
            else:
                metric, generated_text = run_current_node()
                slot["state"] = append_llm_result(
                    state=slot["state"],
                    node=node,
                    metric=metric,
                    generated_text=generated_text,
                    sidecar=None,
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
                        admission=prefetch_params.get("native_prefetch_admission"),
                        source="branch_round_robin",
                    ),
                )

    reviewer_items = [
        (
            slot,
            next(node for node in slot["workflow"].nodes if node.node_type == "reviewer"),
        )
        for slot in slots
    ]
    if args.langgraph_batched_node_execution:
        run_ready_node_batch(reviewer_items)
    else:
        for slot, reviewer in reviewer_items:
            run_slot_node(slot, reviewer)

    wall_ms = (time.perf_counter() - phase_started) * 1000
    if getattr(args, "lifecycle_accounting", False):
        reset_prefix_cache(llm, reset_connector=True)
    native_trace = read_native_trace(trace_file)
    native_trace_rows = read_jsonl(trace_file)
    metrics = attach_native_trace(
        [metric for slot in slots for metric in slot["state"].get("metrics", [])],
        native_trace,
    )
    prefetch_metrics = attach_native_trace(
        [
            metric
            for slot in slots
            for metric in slot["state"].get("prefetch_metrics", [])
        ],
        native_trace,
    )
    overlap_events = [
        event for slot in slots for event in slot["state"].get("overlap_events", [])
    ]
    prefetch_audit_events = [
        event
        for slot in slots
        for event in slot["state"].get("prefetch_audit_events", [])
    ]
    enrich_overlap_events_with_native_guardrails(overlap_events, native_trace_rows)
    if overlap_trace_file is not None:
        write_jsonl(overlap_trace_file, overlap_events)
    outputs_by_workflow = {
        str(slot["sample_index"]): slot["state"].get("outputs_by_node", {})
        for slot in slots
    }
    return {
        "name": phase,
        "execution": {
            "batched_node_execution": bool(args.langgraph_batched_node_execution),
            "batched_branch_execution": bool(args.langgraph_batched_branch_execution),
            "batched_branch_prefetch_overlap": bool(
                args.langgraph_batched_branch_prefetch_overlap
            ),
            "batched_branch_prefetch_topk": int(
                args.langgraph_batched_branch_prefetch_topk or 0
            ),
            "prefetch_branch_shared_once": bool(
                args.langgraph_prefetch_branch_shared_once
            ),
            "native_prefetch_skip_first_branch": bool(
                args.native_prefetch_skip_first_branch
            ),
            "native_prefetch_target_priority": args.native_prefetch_target_priority,
            "langgraph_max_num_seqs": int(args.langgraph_max_num_seqs or 0),
            "dag_final_prompt_mode": dag_final_prompt_mode(args),
        },
        "summary": summarize(
            metrics,
            [],
            wall_ms,
            prefetch_metrics,
            overlap_events,
            prefetch_audit_events,
        ),
        "requests": [asdict(metric) for metric in metrics],
        "prefetch_requests": [asdict(metric) for metric in prefetch_metrics],
        "overlap_events": overlap_events,
        "prefetch_audit_events": prefetch_audit_events,
        "outputs_by_workflow": outputs_by_workflow,
        "reviewer_digest_by_workflow": {
            sample_index: text_digest(outputs.get("reviewer", ""))
            for sample_index, outputs in outputs_by_workflow.items()
        },
        "native_trace_file": str(trace_file),
        "overlap_trace_file": str(overlap_trace_file) if overlap_trace_file else None,
        "native_trace_summary": summarize_native_trace(native_trace),
    }


def build_concurrent_langgraph_guardrail(
    phases: list[dict[str, Any]],
) -> dict[str, Any]:
    by_name = {phase["name"]: phase for phase in phases}
    baseline = by_name.get("baseline_vllm", {})
    policy = by_name.get("cpu_offload_background_prefetch_policy", {})
    baseline_digest = baseline.get("reviewer_digest_by_workflow", {})
    policy_digest = policy.get("reviewer_digest_by_workflow", {})
    phase_digest_mismatches: dict[str, list[str]] = {}
    for phase_name, phase in by_name.items():
        if phase_name == "baseline_vllm":
            continue
        phase_digest = phase.get("reviewer_digest_by_workflow", {})
        mismatched = [
            sample_index
            for sample_index, digest in baseline_digest.items()
            if phase_digest.get(sample_index) != digest
        ]
        if mismatched:
            phase_digest_mismatches[phase_name] = mismatched
    mismatches = phase_digest_mismatches.get(
        "cpu_offload_background_prefetch_policy",
        [],
    )
    policy_summary = policy.get("summary", {})
    cpu_dram = by_name.get(NATIVE_CPU_DRAM_PHASE, {})
    cpu_dram_summary = cpu_dram.get("summary", {})
    baseline_summary = baseline.get("summary", {})
    prefetch_rejects = sum(
        int(policy_summary.get(key, 0) or 0)
        for key in (
            "prefetch_rejected_already_gpu",
            "prefetch_rejected_not_stored",
            "prefetch_rejected_no_gap",
            "prefetch_rejected_negative_benefit",
            "prefetch_duplicate_target_suppressed",
        )
    )
    failures = []
    if phase_digest_mismatches:
        failures.append("reviewer_digest_mismatch")
    if int(baseline_summary.get("native_store_completed_keys", 0) or 0) > 0:
        failures.append("baseline_native_store_leak")
    if int(baseline_summary.get("native_load_completed_keys", 0) or 0) > 0:
        failures.append("baseline_native_load_leak")
    if int(policy_summary.get("native_store_completed_keys", 0) or 0) <= 0:
        failures.append("native_store_missing")
    if int(policy_summary.get("native_load_completed_keys", 0) or 0) <= 0:
        failures.append("native_load_missing")
    if (
        int(policy_summary.get("native_scheduler_prefetch_completed", 0) or 0) <= 0
        and prefetch_rejects <= 0
    ):
        failures.append("scheduler_prefetch_completed_missing")
    if (
        int(policy_summary.get("native_prefetch_load_completed_keys", 0) or 0) <= 0
        and prefetch_rejects <= 0
    ):
        failures.append("scheduler_prefetch_load_missing")
    if cpu_dram and int(cpu_dram_summary.get("native_store_completed_keys", 0) or 0) <= 0:
        failures.append("cpu_dram_store_missing")
    if cpu_dram and int(cpu_dram_summary.get("native_load_completed_keys", 0) or 0) <= 0:
        failures.append("cpu_dram_load_missing")
    return {
        "passed": not failures,
        "failures": failures,
        "digest_mismatch_sample_indices": mismatches,
        "phase_digest_mismatches": phase_digest_mismatches,
        "baseline_reviewer_digest_by_workflow": baseline_digest,
        "policy_reviewer_digest_by_workflow": policy_digest,
        "cpu_dram_reviewer_digest_by_workflow": cpu_dram.get(
            "reviewer_digest_by_workflow",
            {},
        ),
        "baseline_native_store_completed_keys": int(
            baseline_summary.get("native_store_completed_keys", 0) or 0
        ),
        "baseline_native_load_completed_keys": int(
            baseline_summary.get("native_load_completed_keys", 0) or 0
        ),
        "policy_native_store_completed_keys": int(
            policy_summary.get("native_store_completed_keys", 0) or 0
        ),
        "policy_native_load_completed_keys": int(
            policy_summary.get("native_load_completed_keys", 0) or 0
        ),
        "policy_scheduler_prefetch_completed": int(
            policy_summary.get("native_scheduler_prefetch_completed", 0) or 0
        ),
        "policy_prefetch_load_completed_keys": int(
            policy_summary.get("native_prefetch_load_completed_keys", 0) or 0
        ),
        "policy_prefetch_rejects": prefetch_rejects,
        "cpu_dram_native_store_completed_keys": int(
            cpu_dram_summary.get("native_store_completed_keys", 0) or 0
        ),
        "cpu_dram_native_load_completed_keys": int(
            cpu_dram_summary.get("native_load_completed_keys", 0) or 0
        ),
    }
