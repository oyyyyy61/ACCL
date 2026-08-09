"""Top-level LangGraph benchmark orchestration."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from offload.benchmarks.agentrix_dag_adapter import (
    build_original_vs_dag_output_guardrail,
    build_workflow,
    build_workflow_input_fidelity_audit,
)
from offload.benchmarks.dag_policy.config import (
    build_llm_kwargs,
    filter_phase_specs_for_vllm_profile,
    parse_float_list,
    parse_int_list,
    parse_str_list,
    policy_native_max_offload_tokens,
)
from offload.benchmarks.dag_policy.guardrails import (
    build_final_accuracy_guardrail,
    build_output_consistency_guardrail,
    output_digest_by_node,
)
from offload.benchmarks.dag_policy.native_trace import (
    attach_native_trace,
    prepare_native_trace_file,
    prepare_overlap_trace_file,
    read_native_trace,
    summarize_native_trace,
    write_jsonl,
)
from offload.benchmarks.dag_policy.runtime_utils import (
    load_vllm_runtime,
    run_warmup,
    shutdown_llm,
)
from offload.benchmarks.dag_policy.sidecar import SidecarRunner
from offload.benchmarks.dag_policy.summaries import (
    aggregate_cases,
    aggregate_pressure_audit,
    build_comparisons,
    build_pressure_audit,
    summarize,
)
from offload.benchmarks.dag_policy.workloads import load_agency_record
from offload.integrations.token_mapping import load_tokenizer
from offload.integrations.vllm_compat import reset_prefix_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from offload.benchmarks.langgraph.alignment import (
    run_alignment_only_benchmark,
    run_original_dag_equivalence_judge,
    run_original_prompt_reference,
)
from offload.benchmarks.langgraph.concurrent import run_concurrent_langgraph_benchmark
from offload.benchmarks.langgraph.config import (
    dag_branch_prompt_config,
    dag_final_prompt_mode,
    parse_args,
)
from offload.benchmarks.langgraph.graph_runtime import build_langgraph
from offload.benchmarks.langgraph.guardrails import (
    aggregate_guardrail_audit,
    build_case_guardrail_audit,
    build_phase_guardrail_audit,
)
from offload.benchmarks.langgraph.tracing import (
    enrich_overlap_events_with_native_guardrails,
    prepare_langgraph_trace_file,
    read_jsonl,
    summarize_langgraph_trace,
)

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def main() -> None:
    args = parse_args()
    LLM, SamplingParams = load_vllm_runtime(
        source=args.vllm_source,
        api_profile=args.vllm_api_profile,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer or args.model)
    if args.alignment_only:
        run_alignment_only_benchmark(
            args=args,
            LLM=LLM,
            SamplingParams=SamplingParams,
            tokenizer=tokenizer,
            output_path=output_path,
        )
        return
    if args.concurrent_langgraph_workflows > 1:
        run_concurrent_langgraph_benchmark(
            args=args,
            LLM=LLM,
            SamplingParams=SamplingParams,
            tokenizer=tokenizer,
            output_path=output_path,
        )
        return

    shared_token_values = parse_int_list(args.shared_token_sweep) or [args.shared_tokens]
    branch_values = parse_int_list(args.branch_sweep) or [args.branches]
    kv_offloading_values = (
        parse_float_list(args.kv_offloading_size_sweep) or [args.kv_offloading_size]
    )
    window_values = (
        parse_int_list(args.native_policy_offload_window_sweep)
        or [args.native_policy_offload_window_tokens]
    )
    sample_indices = list(range(args.sample_index, args.sample_index + args.sample_count))

    cases: list[dict[str, Any]] = []
    for kv_offloading_size in kv_offloading_values:
        for offload_window_tokens in window_values:
            run_args = copy.copy(args)
            run_args.kv_offloading_size = kv_offloading_size
            run_args.native_policy_offload_window_tokens = offload_window_tokens
            llm = LLM(**build_llm_kwargs(run_args))
            sampling = SamplingParams(
                max_tokens=run_args.output_tokens,
                temperature=0.0,
                seed=0,
            )
            run_warmup(llm, sampling, run_args.warmup_runs)
            try:
                for sample_index in sample_indices:
                    record = load_agency_record(
                        Path(run_args.dataset),
                        sample_index,
                        run_args.min_subtasks,
                    )
                    for shared_tokens in shared_token_values:
                        for branches in branch_values:
                            for repeat_index in range(run_args.repeat):
                                cases.append(
                                    run_benchmark_case(
                                        args=run_args,
                                        llm=llm,
                                        sampling=sampling,
                                        tokenizer=tokenizer,
                                        record=record,
                                        sample_index=sample_index,
                                        repeat_index=repeat_index,
                                        shared_tokens=shared_tokens,
                                        branches=branches,
                                    )
                                )
            finally:
                shutdown_llm(llm)

    aggregate = aggregate_cases(cases)
    pressure_audit = aggregate_pressure_audit(cases)
    if pressure_audit:
        aggregate["pressure_audit"] = pressure_audit
    guardrail_audit = aggregate_guardrail_audit(cases)
    if guardrail_audit:
        aggregate["guardrail_audit"] = guardrail_audit

    result: dict[str, Any] = {
        "benchmark": "langgraph_real_dag",
        "model": args.model,
        "dataset": args.dataset,
        "vllm_api_profile": args.vllm_api_profile,
        "vllm_source": args.vllm_source,
        "block_size": args.block_size,
        "output_tokens": args.output_tokens,
        "warmup_runs": args.warmup_runs,
        "repeat": args.repeat,
        "sample_indices": sample_indices,
        "requested_shared_token_values": shared_token_values,
        "requested_branch_values": branch_values,
        "requested_kv_offloading_size_values_gb": kv_offloading_values,
        "requested_native_policy_offload_window_values": window_values,
        "native_vllm_kv_offloading_size_gb": args.kv_offloading_size,
        "native_protect_shared_prefix": args.native_protect_shared_prefix,
        "native_min_offload_tokens_override": args.native_min_offload_tokens,
        "native_max_offload_tokens": args.native_max_offload_tokens,
        "native_policy_offload_window_tokens": args.native_policy_offload_window_tokens,
        "native_selective_offload": {
            "enabled": args.native_selective_offload,
            "min_gpu_pressure": args.native_selective_min_gpu_pressure,
            "min_next_use_distance": args.native_selective_min_next_use_distance,
            "max_next_use_distance": args.native_selective_max_next_use_distance,
            "min_benefit_ms_per_block": (
                args.native_selective_min_benefit_ms_per_block
            ),
            "l0_offload_pressure_threshold": (
                args.native_selective_l0_offload_pressure_threshold
            ),
            "near_next_use_penalty_ms": (
                args.native_selective_near_next_use_penalty_ms
            ),
            "max_blocks": args.native_selective_max_blocks,
            "admission_audit": args.native_admission_audit,
        },
        "native_prefetch_admission": {
            "cost_aware": args.native_prefetch_cost_aware_admission,
            "use_real_gap_budget": args.native_prefetch_use_real_gap_budget,
            "skip_first_branch": args.native_prefetch_skip_first_branch,
            "target_priority": args.native_prefetch_target_priority,
            "min_benefit_ms_per_block": args.native_prefetch_min_benefit_ms_per_block,
            "max_exposed_ms": args.native_prefetch_max_exposed_ms,
            "require_target_next_use": args.native_prefetch_require_target_next_use,
            "enforce_admitted_token_budget": (
                args.native_prefetch_enforce_admitted_token_budget
            ),
            "critical_topk_blocks": args.native_prefetch_critical_topk_blocks,
        },
        "native_fair_evict": args.native_fair_evict,
        "native_evict_after_store_complete": args.native_evict_after_store_complete,
        "sidecar_preload_enabled": args.sidecar_preload,
        "planner_gap_source": args.planner_gap_source,
        "dag_final_prompt_mode": dag_final_prompt_mode(args),
        "dag_branch_prompt": dag_branch_prompt_config(args),
        "integration_scope": {
            "dag_runtime": "LangGraph StateGraph compiled and invoked per phase",
            "langchain_dependency": "langchain installed for ecosystem parity",
            "planner_gap_source": args.planner_gap_source,
            "dag_final_prompt_mode": dag_final_prompt_mode(args),
            "dag_branch_prompt": dag_branch_prompt_config(args),
            "vllm_generate": "real",
            "native_background_prefetch": (
                "unavailable in vLLM 0.10 profile"
                if args.vllm_api_profile == "v0.10"
                else "scheduler-owned no-generate prefetch via LLM.prefetch_kv_cache"
            ),
        },
        "cases": cases,
        "aggregate": aggregate,
    }
    if len(cases) == 1:
        result.update(cases[0])
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
    print(f"RESULT_JSON={output_path}")


def run_benchmark_case(
    *,
    args: argparse.Namespace,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    record: dict[str, Any],
    sample_index: int,
    repeat_index: int,
    shared_tokens: int,
    branches: int,
) -> dict[str, Any]:
    workflow = build_workflow(
        record=record,
        tokenizer=tokenizer,
        target_shared_tokens=shared_tokens,
        branches=branches,
    )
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
    policy_max_offload_tokens = policy_native_max_offload_tokens(
        policy_min_offload_tokens,
        args.native_max_offload_tokens,
        policy_window_tokens,
    )
    phase_specs = [
        ("baseline_vllm", True, False, None, 0, False),
        ("shared_prefix_only", False, False, None, 0, False),
        (
            "cpu_offload_preload_policy",
            True,
            True,
            policy_min_offload_tokens,
            policy_max_offload_tokens,
            False,
        ),
        (
            "cpu_offload_background_prefetch_policy",
            True,
            True,
            policy_min_offload_tokens,
            policy_max_offload_tokens,
            True,
        ),
    ]
    phase_specs = filter_phase_specs_for_vllm_profile(phase_specs, args)

    phases = []
    for (
        phase_name,
        reset_each_node,
        use_sidecar,
        native_min_offload_tokens,
        native_max_offload_tokens,
        background_prefetch,
    ) in phase_specs:
        phases.append(
            run_langgraph_phase(
                phase=phase_name,
                llm=llm,
                sampling=sampling,
                tokenizer=tokenizer,
                workflow=workflow,
                reset_each_node=reset_each_node,
                use_sidecar=use_sidecar,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                background_prefetch=background_prefetch,
                args=args,
            )
        )
    original_reference = None
    original_vs_dag_guardrail = None
    if not args.disable_original_dag_output_compare:
        original_reference = run_original_prompt_reference(
            llm=llm,
            sampling=sampling,
            tokenizer=tokenizer,
            record=record,
            args=args,
        )
        baseline_phase = next(
            phase for phase in phases if phase["name"] == "baseline_vllm"
        )
        semantic_evaluator = None
        if args.original_dag_output_evaluator == "llm_judge":
            semantic_evaluator = run_original_dag_equivalence_judge(
                llm=llm,
                sampling=sampling,
                record=record,
                original_output=original_reference["generated_text"],
                dag_output=baseline_phase.get("outputs_by_node", {}).get(
                    "reviewer", ""
                ),
                args=args,
            )
        original_vs_dag_guardrail = build_original_vs_dag_output_guardrail(
            original_output=original_reference["generated_text"],
            dag_outputs_by_node=baseline_phase.get("outputs_by_node", {}),
            semantic_evaluator=semantic_evaluator,
        )
    case = {
        "sample_index": sample_index,
        "repeat_index": repeat_index,
        "native_vllm_kv_offloading_size_gb": args.kv_offloading_size,
        "num_gpu_blocks_override": args.num_gpu_blocks_override,
        "native_policy_offload_window_tokens": args.native_policy_offload_window_tokens,
        "native_effective_policy_min_offload_tokens": policy_min_offload_tokens,
        "native_effective_policy_max_offload_tokens": policy_max_offload_tokens,
        "native_effective_policy_window_tokens": policy_window_tokens,
        "branches": branches,
        "dag_final_prompt_mode": dag_final_prompt_mode(args),
        "shared_token_count": workflow.shared_token_count,
        "l0_token_count": workflow.l0_token_count,
        "node_count": len(workflow.nodes),
        "langgraph_node_count": len(workflow.nodes) + 1,
        "dag_input_fidelity_audit": build_workflow_input_fidelity_audit(workflow),
        "original_prompt_reference": original_reference,
        "original_vs_dag_output_guardrail": original_vs_dag_guardrail,
        "phases": phases,
        "comparisons": build_comparisons(phases),
    }
    case["output_consistency_guardrail"] = build_output_consistency_guardrail(phases)
    case["final_accuracy_guardrail"] = build_final_accuracy_guardrail(case)
    case["pressure_audit"] = build_pressure_audit(case, args)
    case["guardrail_audit"] = build_case_guardrail_audit(case, args)
    if args.strict_guardrails and not case["guardrail_audit"]["valid_stage5_guardrails"]:
        raise RuntimeError(
            "Stage 5 guardrails failed: "
            + json.dumps(case["guardrail_audit"], ensure_ascii=False)
        )
    return case


def run_langgraph_phase(
    *,
    phase: str,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: Any,
    reset_each_node: bool,
    use_sidecar: bool,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    background_prefetch: bool,
    args: argparse.Namespace,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    sidecar = SidecarRunner(args) if use_sidecar else None
    trace_file = prepare_native_trace_file(args, phase)
    overlap_trace_file = (
        prepare_overlap_trace_file(args, phase) if background_prefetch else None
    )
    dag_trace_file = prepare_langgraph_trace_file(args, phase)
    phase_started = time.perf_counter()

    allowed_offload_labels = (
        parse_str_list(args.native_allowed_offload_labels)
        if phase
        in {"cpu_offload_preload_policy", "cpu_offload_background_prefetch_policy"}
        else None
    )

    graph = build_langgraph(
        phase=phase,
        llm=llm,
        sampling=sampling,
        tokenizer=tokenizer,
        workflow=workflow,
        reset_each_node=reset_each_node,
        sidecar=sidecar,
        native_min_offload_tokens=native_min_offload_tokens,
        native_max_offload_tokens=native_max_offload_tokens,
        background_prefetch=background_prefetch,
        args=args,
        phase_started=phase_started,
        trace_file=trace_file,
        allowed_offload_labels=allowed_offload_labels,
    )
    final_state = graph.invoke(
        {
            "outputs_by_node": {},
            "tool_results": {},
            "branch_tasks": {},
            "metrics": [],
            "prefetch_metrics": [],
            "sidecar_events": [],
            "overlap_events": [],
            "prefetch_audit_events": [],
            "dag_trace": [],
            "prefetched_node_ids": set(),
            "prefetch_shared_residency": "unknown",
        }
    )
    wall_ms = (time.perf_counter() - phase_started) * 1000
    if getattr(args, "lifecycle_accounting", False):
        reset_prefix_cache(llm, reset_connector=True)
    native_trace = read_native_trace(trace_file)
    native_trace_rows = read_jsonl(trace_file)
    metrics = attach_native_trace(final_state.get("metrics", []), native_trace)
    prefetch_metrics = attach_native_trace(
        final_state.get("prefetch_metrics", []),
        native_trace,
    )
    overlap_events = final_state.get("overlap_events", [])
    prefetch_audit_events = final_state.get("prefetch_audit_events", [])
    dag_trace = final_state.get("dag_trace", [])
    enrich_overlap_events_with_native_guardrails(overlap_events, native_trace_rows)
    phase_guardrail_audit = build_phase_guardrail_audit(
        phase=phase,
        workflow=workflow,
        metrics=metrics,
        prefetch_metrics=prefetch_metrics,
        overlap_events=overlap_events,
        prefetch_audit_events=prefetch_audit_events,
        native_trace_rows=native_trace_rows,
        dag_trace=dag_trace,
        args=args,
        background_prefetch=background_prefetch,
    )
    write_jsonl(dag_trace_file, dag_trace)
    if overlap_trace_file is not None:
        write_jsonl(overlap_trace_file, overlap_events)

    return {
        "name": phase,
        "summary": summarize(
            metrics,
            final_state.get("sidecar_events", []),
            wall_ms,
            prefetch_metrics,
            overlap_events,
            prefetch_audit_events,
        ),
        "requests": [asdict(metric) for metric in metrics],
        "prefetch_requests": [asdict(metric) for metric in prefetch_metrics],
        "overlap_events": overlap_events,
        "prefetch_audit_events": prefetch_audit_events,
        "sidecar_events": [
            asdict(event) for event in final_state.get("sidecar_events", [])
        ],
        "langgraph_trace_file": str(dag_trace_file),
        "langgraph_trace_summary": summarize_langgraph_trace(dag_trace),
        "native_trace_file": str(trace_file),
        "overlap_trace_file": str(overlap_trace_file) if overlap_trace_file else None,
        "native_trace_summary": summarize_native_trace(native_trace),
        "guardrail_audit": phase_guardrail_audit,
        "outputs_by_node": final_state.get("outputs_by_node", {}),
        "output_digest_by_node": output_digest_by_node(
            final_state.get("outputs_by_node", {})
        ),
    }
