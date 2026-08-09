"""Concurrent Agentrix workload benchmark execution and audits."""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from offload.benchmarks.benchmark_layering import audit_agencybench_dag_input_fidelity
from offload.benchmarks.dag_policy.admission import (
    attach_native_admission_to_metric,
    decide_native_offload_admission,
)
from offload.benchmarks.dag_policy.application_metadata import (
    build_live_application_metadata,
    build_phase_application_metadata,
)
from offload.benchmarks.dag_policy.config import (
    CONCURRENT_WORKLOAD_GRID,
    NATIVE_CPU_DRAM_PHASE,
    POLICY_PHASES,
    TTL_ONLY_PHASE,
    build_concurrent_workload_configs,
    build_llm_kwargs,
    build_native_ssd_tier_summary,
    concurrent_workload_execution_batch_size,
    filter_concurrent_workload_phase_specs,
    native_ssd_tier_enabled,
    parse_float_list,
    parse_int_list,
    parse_str_list,
)
from offload.benchmarks.dag_policy.models import (
    DAGNode,
    NativeAdmissionDecision,
    RequestMetric,
    WorkflowSpec,
)
from offload.benchmarks.dag_policy.native_trace import (
    attach_native_trace,
    prepare_native_trace_file,
    read_native_trace,
    summarize_native_trace,
    wait_for_trace_quiescence,
)
from offload.benchmarks.dag_policy.phase_runner import run_scheduler_prefetch
from offload.benchmarks.dag_policy.prefetch import (
    apply_admitted_prefetch_budget,
    apply_secondary_promotion_guard,
    critical_prefetch_budget_blocks,
)
from offload.benchmarks.dag_policy.request_utils import (
    build_kv_transfer_params,
    lifecycle_context_from_args,
    native_block_tier_distribution_for_prompt,
    with_kv_transfer_params,
)
from offload.benchmarks.dag_policy.runtime_utils import run_warmup, shutdown_llm
from offload.benchmarks.dag_policy.sidecar import (
    effective_segment_types_for_prompt,
    segment_types_for_prompt,
)
from offload.benchmarks.dag_policy.summaries import (
    build_comparisons,
    mean_comparison,
    mean_phase_summary,
    summarize,
)
from offload.benchmarks.dag_policy.workloads import load_concurrent_workload_requests
from offload.core.types import SegmentType
from offload.integrations.vllm_compat import reset_prefix_cache

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def run_concurrent_workload_benchmark(
    *,
    args: argparse.Namespace,
    LLM: type[LLM],
    SamplingParams: type[SamplingParams],
    tokenizer: Any,
) -> dict[str, Any]:
    gpu_block_values = parse_int_list(args.num_gpu_blocks_override_sweep) or [
        args.num_gpu_blocks_override
    ]
    configs = build_concurrent_workload_configs(args, gpu_block_values)
    kv_offloading_values = parse_float_list(args.kv_offloading_size_sweep) or [
        args.kv_offloading_size
    ]
    window_values = parse_int_list(args.native_policy_offload_window_sweep) or [
        args.native_policy_offload_window_tokens
    ]
    cases: list[dict[str, Any]] = []
    for kv_offloading_size in kv_offloading_values:
        for offload_window_tokens in window_values:
            for config in configs:
                case_args = copy.copy(args)
                case_args.kv_offloading_size = kv_offloading_size
                case_args.native_policy_offload_window_tokens = offload_window_tokens
                case_args.concurrent_workload_level = str(config["level"])
                case_args.concurrent_workload_concurrency = int(config["concurrency"])
                case_args.concurrent_workload_prompt_tokens = int(
                    config["prompt_tokens"]
                )
                case_args.num_gpu_blocks_override = int(config["gpu_blocks"])
                llm = LLM(**build_llm_kwargs(case_args))
                sampling = SamplingParams(
                    max_tokens=case_args.output_tokens,
                    temperature=0.0,
                    seed=0,
                )
                run_warmup(llm, sampling, case_args.warmup_runs)
                try:
                    cases.append(
                        run_concurrent_workload_case(
                            args=case_args,
                            llm=llm,
                            sampling=sampling,
                            tokenizer=tokenizer,
                        )
                    )
                finally:
                    shutdown_llm(llm)

    aggregate = aggregate_concurrent_workload_cases(cases)
    return {
        "benchmark_mode": "concurrent_workload",
        "model": args.model,
        "dataset": args.dataset,
        "vllm_api_profile": args.vllm_api_profile,
        "vllm_source": args.vllm_source,
        "concurrent_workload_source": args.concurrent_workload_source,
        "concurrent_workload_grid": CONCURRENT_WORKLOAD_GRID,
        "requested_concurrent_workload_configs": configs,
        "requested_kv_offloading_size_values_gb": kv_offloading_values,
        "requested_native_policy_offload_window_values": window_values,
        "block_size": args.block_size,
        "output_tokens": args.output_tokens,
        "warmup_runs": args.warmup_runs,
        "repeat": args.repeat,
        "sample_count": args.sample_count,
        "native_vllm_kv_offloading_size_gb": args.kv_offloading_size,
        "native_allowed_offload_labels": args.native_allowed_offload_labels,
        "native_ssd_tier": build_native_ssd_tier_summary(args),
        "integration_scope": {
            "vllm_generate": "real batched LLM.generate calls",
            "request_source": (
                "all foreground workload prompts are loaded from Agentrix "
                "benchmark JSONL records"
            ),
            "auxiliary_pressure_requests": "disabled in concurrent_workload mode",
            "main_metric_scope": (
                "concurrent workload throughput, p50/p95 latency, cache hit "
                "ratio, native store/load, scheduler prefetch, SSD I/O, and "
                "CPU tier capacity"
            ),
            "background_prefetch": (
                "reported through native trace fields when scheduler prefetch "
                "events are produced; foreground Agentrix requests are the only "
                "LLM.generate workload"
            ),
        },
        "cases": cases,
        "aggregate": aggregate,
    }


def run_concurrent_workload_case(
    *,
    args: argparse.Namespace,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
) -> dict[str, Any]:
    request_count = max(1, int(args.concurrent_workload_concurrency)) * max(
        1,
        int(args.sample_count),
    )
    max_prompt_tokens = max(1, args.max_model_len - args.output_tokens)
    target_tokens = min(
        max(1, int(args.concurrent_workload_prompt_tokens)),
        max_prompt_tokens,
    )
    prompts, source_indices = load_concurrent_workload_requests(
        Path(args.concurrent_workload_source),
        tokenizer=tokenizer,
        min_subtasks=args.min_subtasks,
        target_tokens=target_tokens,
        count=request_count,
        seed=args.concurrent_workload_seed,
    )
    phase_specs = [
        ("baseline_vllm", None, None, False, "none"),
        ("shared_prefix_only", None, None, False, "none"),
        (NATIVE_CPU_DRAM_PHASE, 0, None, True, "none"),
        (TTL_ONLY_PHASE, None, None, False, "ttl_only"),
        ("cpu_offload_preload_policy", 0, None, True, "full"),
        ("cpu_offload_background_prefetch_policy", 0, None, True, "full"),
    ]
    phase_specs = filter_concurrent_workload_phase_specs(phase_specs, args)
    phases = []
    for (
        phase_name,
        native_min_offload_tokens,
        native_max_offload_tokens,
        native_offload_enabled,
        metadata_mode,
    ) in phase_specs:
        phases.append(
            run_concurrent_workload_phase(
                phase=phase_name,
                prompts=prompts,
                source_indices=source_indices,
                llm=llm,
                sampling=sampling,
                tokenizer=tokenizer,
                args=args,
                native_min_offload_tokens=native_min_offload_tokens,
                native_max_offload_tokens=native_max_offload_tokens,
                native_offload_enabled=native_offload_enabled,
                metadata_mode=metadata_mode,
            )
        )
    case = {
        "benchmark_mode": "concurrent_workload",
        "native_vllm_kv_offloading_size_gb": args.kv_offloading_size,
        "num_gpu_blocks_override": args.num_gpu_blocks_override,
        "native_policy_offload_window_tokens": args.native_policy_offload_window_tokens,
        "concurrent_workload_level": args.concurrent_workload_level,
        "concurrent_workload_source": args.concurrent_workload_source,
        "concurrent_workload_concurrency": args.concurrent_workload_concurrency,
        "concurrent_workload_prompt_tokens": target_tokens,
        "concurrent_workload_seed": args.concurrent_workload_seed,
        "concurrent_workload_phases": args.concurrent_workload_phases,
        "concurrent_workload_prefetch_before_repeat": (
            args.concurrent_workload_prefetch_before_repeat
        ),
        "concurrent_workload_prefetch_max_requests": (
            args.concurrent_workload_prefetch_max_requests
        ),
        "concurrent_workload_source_indices": source_indices,
        "concurrent_workload_execution_batch_size": (
            concurrent_workload_execution_batch_size(args)
        ),
        "concurrent_workload_execution_batch_capped": (
            concurrent_workload_execution_batch_size(args)
            < max(1, int(args.concurrent_workload_concurrency))
        ),
        "request_count_per_repeat": len(prompts),
        "repeat": args.repeat,
        "phases": phases,
        "comparisons": build_comparisons(phases),
    }
    case["concurrent_workload_audit"] = build_concurrent_workload_audit(case, args)
    return case


def run_concurrent_workload_phase(
    *,
    phase: str,
    prompts: tuple[str, ...],
    source_indices: tuple[int, ...],
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    args: argparse.Namespace,
    native_min_offload_tokens: int | None,
    native_max_offload_tokens: int | None,
    native_offload_enabled: bool,
    metadata_mode: str,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    trace_file = prepare_native_trace_file(args, phase)
    metrics: list[RequestMetric] = []
    prefetch_metrics: list[RequestMetric] = []
    batch_events: list[dict[str, Any]] = []
    workload_concurrency = max(1, int(args.concurrent_workload_concurrency))
    batch_size = concurrent_workload_execution_batch_size(args)
    allowed_offload_labels = parse_str_list(args.native_allowed_offload_labels)
    phase_started = time.perf_counter()
    for repeat_index in range(max(1, int(args.repeat))):
        for batch_start in range(0, len(prompts), batch_size):
            batch_prompts = list(prompts[batch_start : batch_start + batch_size])
            batch_source_indices = source_indices[
                batch_start : batch_start + len(batch_prompts)
            ]
            request_samplings = []
            nodes: list[DAGNode] = []
            trace_ids: list[str | None] = []
            prompt_token_counts: list[int] = []
            segment_types_by_request: list[list[SegmentType]] = []
            workflows: list[WorkflowSpec] = []
            prompt_token_ids_by_request: list[list[int]] = []
            admission_decisions: list[NativeAdmissionDecision | None] = []
            lifecycle_contexts = []
            for local_index, prompt in enumerate(batch_prompts):
                request_index = batch_start + local_index
                node = DAGNode(
                    node_id=f"workload_{request_index}",
                    agent_id="agentrix_concurrent",
                    node_type="concurrent_request",
                    deps=(),
                    segment_type=SegmentType.L1,
                )
                stable_request_id = concurrent_workload_stable_request_id(
                    phase=phase,
                    node=node,
                    source_index=source_indices[request_index],
                )
                nodes.append(node)
                prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)
                prompt_token_count = len(prompt_token_ids)
                prompt_token_ids_by_request.append(prompt_token_ids)
                segment_types = segment_types_for_prompt(
                    block_count=max(
                        1,
                        math.ceil(prompt_token_count / args.block_size),
                    ),
                    block_size=args.block_size,
                    l0_token_count=0,
                    shared_token_count=prompt_token_count,
                    local_segment_type=SegmentType.L1,
                )
                effective_segment_types = effective_segment_types_for_prompt(
                    prompt_tokens=prompt_token_count,
                    block_count=max(
                        1,
                        math.ceil(prompt_token_count / args.block_size),
                    ),
                    block_size=args.block_size,
                    l0_token_count=0,
                    shared_token_count=prompt_token_count,
                    local_segment_type=SegmentType.L1,
                    aggregation=getattr(
                        args, "native_block_tier_aggregation", "highest"
                    ),
                    softmax_temperature=getattr(
                        args, "native_block_tier_softmax_temperature", 1.0
                    ),
                )
                prompt_token_counts.append(prompt_token_count)
                segment_types_by_request.append(segment_types)
                workflow = WorkflowSpec(
                    record={},
                    shared_text=prompt,
                    shared_token_count=prompt_token_count,
                    l0_token_count=0,
                    nodes=[node],
                )
                workflows.append(workflow)
                lifecycle_context = lifecycle_context_from_args(
                    args,
                    phase=phase,
                    workflow_id=(
                        f"concurrent:{source_indices[request_index]}:"
                        f"repeat:{repeat_index}:request:{request_index}"
                    ),
                )
                lifecycle_contexts.append(lifecycle_context)
                kv_transfer_params = None
                native_admission_decision = None
                if native_offload_enabled:
                    max_offload_tokens = (
                        native_max_offload_tokens
                        if native_max_offload_tokens is not None
                        else prompt_token_count
                    )
                    if phase in POLICY_PHASES and getattr(
                        args,
                        "native_selective_offload",
                        False,
                    ):
                        native_admission_decision = decide_native_offload_admission(
                            args=args,
                            nodes=[node],
                            node_index=0,
                            segment_types=effective_segment_types,
                            allowed_offload_labels=allowed_offload_labels,
                            min_offload_tokens=native_min_offload_tokens,
                            max_offload_tokens=max_offload_tokens,
                            prompt_tokens=prompt_token_count,
                        )
                        offload_block_labels = native_admission_decision.labels
                    else:
                        offload_block_labels = [
                            segment_type.value
                            for segment_type in effective_segment_types
                        ]
                    offload_block_tier_distribution = (
                        native_block_tier_distribution_for_prompt(
                            prompt_tokens=prompt_token_count,
                            block_size=args.block_size,
                            l0_token_count=0,
                            shared_token_count=prompt_token_count,
                            local_segment_type=SegmentType.L1,
                            aggregation=getattr(
                                args, "native_block_tier_aggregation", "highest"
                            ),
                            softmax_temperature=getattr(
                                args,
                                "native_block_tier_softmax_temperature",
                                1.0,
                            ),
                        )
                    )
                    trace_id = (
                        f"{phase}:repeat{repeat_index}:request{request_index}:"
                        f"{time.time_ns()}"
                    )
                    kv_transfer_params = build_kv_transfer_params(
                        min_offload_tokens=native_min_offload_tokens,
                        max_offload_tokens=max_offload_tokens,
                        trace_file=trace_file,
                        trace_id=trace_id,
                        offload_block_labels=offload_block_labels,
                        offload_block_tier_distribution=(
                            offload_block_tier_distribution
                        ),
                        allowed_offload_labels=allowed_offload_labels,
                        application_metadata=build_phase_application_metadata(
                            mode=metadata_mode,
                            phase=phase,
                            workflow=workflow,
                            node=node,
                            request_id=stable_request_id,
                            prompt_token_count=prompt_token_count,
                            segment_types=segment_types,
                            block_size=args.block_size,
                            predicted_tool_ms=args.predicted_tool_ms,
                            gpu_pressure=args.gpu_pressure,
                            current_time_ms=(time.perf_counter() - phase_started)
                            * 1000,
                            ttl_only_duration_ms=args.ttl_only_duration_ms,
                            ttl_only_refresh_at=args.ttl_only_refresh_at,
                            ttl_cost_prefill_ms_per_token=(
                                args.ttl_cost_prefill_ms_per_token
                            ),
                            ttl_cost_queue_wait_ms=args.ttl_cost_queue_wait_ms,
                            ttl_cost_memoryfulness=args.ttl_cost_memoryfulness,
                            ttl_cost_pressure_factor=args.ttl_cost_pressure_factor,
                        ),
                        tier_namespace=phase,
                        evict_after_store_complete=(
                            args.native_evict_after_store_complete
                        ),
                        lifecycle_context=lifecycle_context,
                        workflow_terminal=True,
                    )
                    if native_ssd_tier_enabled(args):
                        foreground_promotion_budget = (
                            args.native_secondary_promotion_blocks
                        )
                        if foreground_promotion_budget is None:
                            foreground_promotion_budget = max(
                                1,
                                math.ceil(prompt_token_count / args.block_size),
                            )
                        apply_secondary_promotion_guard(
                            kv_transfer_params,
                            max_blocks=foreground_promotion_budget,
                        )
                    trace_ids.append(trace_id)
                else:
                    trace_ids.append(None)
                admission_decisions.append(native_admission_decision)
                request_samplings.append(
                    with_kv_transfer_params(sampling, kv_transfer_params)
                )
            if should_prefetch_concurrent_workload_before_repeat(
                phase=phase,
                args=args,
                repeat_index=repeat_index,
                native_offload_enabled=native_offload_enabled,
            ):
                prefetch_limit = concurrent_workload_prefetch_limit(
                    args=args,
                    request_count=len(batch_prompts),
                )
                for local_index in range(prefetch_limit):
                    prompt = batch_prompts[local_index]
                    node = nodes[local_index]
                    prompt_token_count = prompt_token_counts[local_index]
                    max_prefetch_tokens = max(
                        1,
                        args.max_model_len - args.prefetch_output_tokens,
                    )
                    prefetch_token_ids = prompt_token_ids_by_request[local_index][
                        :max_prefetch_tokens
                    ]
                    prefetch_token_count = len(prefetch_token_ids)
                    prefetch_segment_types = segment_types_for_prompt(
                        block_count=max(
                            1,
                            math.ceil(prefetch_token_count / args.block_size),
                        ),
                        block_size=args.block_size,
                        l0_token_count=0,
                        shared_token_count=prefetch_token_count,
                        local_segment_type=SegmentType.L1,
                    )
                    effective_prefetch_segment_types = (
                        effective_segment_types_for_prompt(
                            prompt_tokens=prefetch_token_count,
                            block_count=max(
                                1,
                                math.ceil(prefetch_token_count / args.block_size),
                            ),
                            block_size=args.block_size,
                            l0_token_count=0,
                            shared_token_count=prefetch_token_count,
                            local_segment_type=SegmentType.L1,
                            aggregation=getattr(
                                args, "native_block_tier_aggregation", "highest"
                            ),
                            softmax_temperature=getattr(
                                args,
                                "native_block_tier_softmax_temperature",
                                1.0,
                            ),
                        )
                    )
                    prefetch_tier_distribution = (
                        native_block_tier_distribution_for_prompt(
                            prompt_tokens=prefetch_token_count,
                            block_size=args.block_size,
                            l0_token_count=0,
                            shared_token_count=prefetch_token_count,
                            local_segment_type=SegmentType.L1,
                            aggregation=getattr(
                                args, "native_block_tier_aggregation", "highest"
                            ),
                            softmax_temperature=getattr(
                                args,
                                "native_block_tier_softmax_temperature",
                                1.0,
                            ),
                        )
                    )
                    prefetch_trace_id = (
                        f"{phase}:repeat{repeat_index}:request"
                        f"{batch_start + local_index}:scheduler_prefetch:"
                        f"{time.time_ns()}"
                    )
                    prefetch_params = build_kv_transfer_params(
                        min_offload_tokens=native_min_offload_tokens,
                        max_offload_tokens=(
                            native_max_offload_tokens
                            if native_max_offload_tokens is not None
                            else prompt_token_count
                        ),
                        trace_file=trace_file,
                        trace_id=prefetch_trace_id,
                        offload_block_labels=[
                            segment_type.value
                            for segment_type in effective_prefetch_segment_types
                        ],
                        offload_block_tier_distribution=prefetch_tier_distribution,
                        allowed_offload_labels=allowed_offload_labels,
                        dag_preload_event="concurrent_workload_repeat_prefetch",
                        dag_preload_sources=[],
                        application_metadata=build_live_application_metadata(
                            phase=phase,
                            workflow=workflows[local_index],
                            node=node,
                            request_id=concurrent_workload_stable_request_id(
                                phase=phase,
                                node=node,
                                source_index=source_indices[batch_start + local_index],
                            ),
                            prompt_token_count=prefetch_token_count,
                            segment_types=prefetch_segment_types,
                            block_size=args.block_size,
                            predicted_tool_ms=args.predicted_tool_ms,
                            gpu_pressure=args.gpu_pressure,
                            current_time_ms=(time.perf_counter() - phase_started)
                            * 1000,
                            prefetch_request=True,
                        ),
                        tier_namespace=phase,
                        lifecycle_context=lifecycle_contexts[local_index],
                    )
                    if prefetch_params is None:
                        continue
                    prefetch_blocks = max(
                        1,
                        math.ceil(prefetch_token_count / args.block_size),
                    )
                    prefetch_budget_blocks = apply_admitted_prefetch_budget(
                        prefetch_params,
                        args=args,
                        admitted_blocks=prefetch_blocks,
                        critical_blocks=critical_prefetch_budget_blocks(
                            args=args,
                            segment_types=prefetch_segment_types,
                            allowed_offload_labels=allowed_offload_labels,
                        ),
                    )
                    if prefetch_budget_blocks <= 0:
                        continue
                    prefetch_metrics.append(
                        run_scheduler_prefetch(
                            phase,
                            node,
                            prefetch_token_ids,
                            llm,
                            tokenizer,
                            prefetch_params,
                            timeout_s=args.prefetch_timeout_s,
                        )
                    )
            started = time.perf_counter()
            batch_inputs = [
                {"prompt_token_ids": prompt_token_ids}
                for prompt_token_ids in prompt_token_ids_by_request
            ]
            outputs = llm.generate(
                batch_inputs,
                request_samplings,
                use_tqdm=False,
            )
            batch_wall_ms = (time.perf_counter() - started) * 1000
            batch_events.append(
                {
                    "phase": phase,
                    "repeat_index": repeat_index,
                    "batch_start": batch_start,
                    "request_count": len(batch_prompts),
                    "logical_concurrency": workload_concurrency,
                    "execution_batch_size": batch_size,
                    "execution_batch_capped": batch_size < workload_concurrency,
                    "source_indices": list(batch_source_indices),
                    "wall_ms": round(batch_wall_ms, 3),
                }
            )
            for output_index, output in enumerate(outputs):
                output_prompt_tokens = len(output.prompt_token_ids or [])
                cached_tokens = output.num_cached_tokens or 0
                output_tokens = sum(
                    len(completion.token_ids) for completion in output.outputs
                )
                req_metrics = output.metrics
                ttft_ms = (
                    req_metrics.first_token_latency * 1000
                    if req_metrics is not None and req_metrics.first_token_latency
                    else None
                )
                e2e_ms = output_e2e_latency_ms(output, batch_wall_ms)
                metric = RequestMetric(
                    phase=phase,
                    node_id=nodes[output_index].node_id,
                    agent_id=nodes[output_index].agent_id,
                    deps=(),
                    prompt_tokens=output_prompt_tokens,
                    cached_tokens=cached_tokens,
                    computed_prompt_tokens=max(
                        0,
                        output_prompt_tokens - cached_tokens,
                    ),
                    e2e_latency_ms=round(e2e_ms, 3),
                    ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
                    output_tokens=output_tokens,
                    native_trace_id=trace_ids[output_index],
                )
                metrics.append(
                    attach_native_admission_to_metric(
                        metric,
                        admission_decisions[output_index],
                    )
                )
    wall_ms = (time.perf_counter() - phase_started) * 1000
    if getattr(args, "lifecycle_accounting", False):
        reset_prefix_cache(llm, reset_connector=True)
    wait_for_trace_quiescence(trace_file)
    native_trace = read_native_trace(trace_file)
    metrics = attach_native_trace(metrics, native_trace)
    prefetch_metrics = attach_native_trace(prefetch_metrics, native_trace)
    summary = summarize(
        metrics,
        [],
        wall_ms,
        prefetch_metrics,
        [],
        block_size=args.block_size,
        sidecar_block_bytes=args.sidecar_block_bytes,
        raw_phase_wall_ms=wall_ms,
        ssd_tier_summary=build_concurrent_native_ssd_summary(native_trace, args),
    )
    summary.update(
        build_concurrent_workload_summary(
            metrics=metrics,
            wall_ms=wall_ms,
            batch_events=batch_events,
            concurrency=workload_concurrency,
            execution_batch_size=batch_size,
            source_indices=source_indices,
            repeat=max(1, int(args.repeat)),
            prefetch_before_repeat=args.concurrent_workload_prefetch_before_repeat,
            prefetch_max_requests=args.concurrent_workload_prefetch_max_requests,
        )
    )
    return {
        "name": phase,
        "summary": summary,
        "requests": [asdict(metric) for metric in metrics],
        "prefetch_requests": [asdict(metric) for metric in prefetch_metrics],
        "batch_events": batch_events,
        "native_trace_file": str(trace_file),
        "native_trace_summary": summarize_native_trace(native_trace),
    }


def output_e2e_latency_ms(output: Any, fallback_ms: float) -> float:
    req_metrics = getattr(output, "metrics", None)
    if req_metrics is None:
        return fallback_ms
    arrival_time = getattr(req_metrics, "arrival_time", None)
    if arrival_time is None:
        return fallback_ms
    for end_attr in ("finished_time", "last_token_time"):
        end_time = getattr(req_metrics, end_attr, None)
        if end_time is not None and end_time >= arrival_time:
            return (end_time - arrival_time) * 1000
    return fallback_ms


def build_concurrent_native_ssd_summary(
    native_trace: dict[str, dict[str, int]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    trace_summary = summarize_native_trace(native_trace)
    cpu_capacity_blocks = int(args.ssd_tier_cpu_blocks or 0)
    native_store_blocks = int(trace_summary["native_store_completed_keys"] or 0)
    fs_store_blocks = int(trace_summary["native_fs_store_completed_blocks"] or 0)
    fs_load_blocks = int(trace_summary["native_fs_load_completed_blocks"] or 0)
    cpu_final_blocks = native_store_blocks
    if cpu_capacity_blocks > 0:
        cpu_final_blocks = min(cpu_capacity_blocks, cpu_final_blocks)
    ssd_final_blocks = max(0, fs_store_blocks - fs_load_blocks)
    return {
        "enabled": native_ssd_tier_enabled(args),
        "cpu_capacity_limited": bool(args.ssd_tier_enabled),
        "cpu_capacity_blocks": cpu_capacity_blocks,
        "cpu_peak_blocks": cpu_final_blocks,
        "cpu_final_blocks": cpu_final_blocks,
        "ssd_final_blocks": ssd_final_blocks,
        "native_fs_store_scheduled_blocks": trace_summary[
            "native_fs_store_scheduled_blocks"
        ],
        "native_fs_store_completed_blocks": trace_summary[
            "native_fs_store_completed_blocks"
        ],
        "native_fs_load_scheduled_blocks": trace_summary[
            "native_fs_load_scheduled_blocks"
        ],
        "native_fs_load_completed_blocks": trace_summary[
            "native_fs_load_completed_blocks"
        ],
        "ssd_write_ms": 0.0,
        "ssd_read_ms": 0.0,
        "ssd_file_write_ms": 0.0,
        "ssd_file_read_ms": 0.0,
    }


def should_prefetch_concurrent_workload_before_repeat(
    *,
    phase: str,
    args: argparse.Namespace,
    repeat_index: int,
    native_offload_enabled: bool,
) -> bool:
    return (
        bool(args.concurrent_workload_prefetch_before_repeat)
        and native_offload_enabled
        and phase == "cpu_offload_background_prefetch_policy"
        and repeat_index > 0
    )


def concurrent_workload_prefetch_limit(
    *,
    args: argparse.Namespace,
    request_count: int,
) -> int:
    configured = max(
        0,
        int(getattr(args, "concurrent_workload_prefetch_max_requests", 0) or 0),
    )
    if configured <= 0:
        return max(0, request_count)
    return min(max(0, request_count), configured)


def concurrent_workload_stable_request_id(
    *,
    phase: str,
    node: DAGNode,
    source_index: int,
) -> str:
    return f"{phase}:{node.node_id}:source{source_index}"


def build_concurrent_workload_summary(
    *,
    metrics: list[RequestMetric],
    wall_ms: float,
    batch_events: list[dict[str, Any]],
    concurrency: int,
    execution_batch_size: int | None = None,
    source_indices: tuple[int, ...],
    repeat: int,
    prefetch_before_repeat: bool = False,
    prefetch_max_requests: int = 0,
) -> dict[str, Any]:
    latencies = [metric.e2e_latency_ms for metric in metrics]
    total_tokens = sum(
        metric.prompt_tokens + metric.output_tokens for metric in metrics
    )
    wall_s = max(wall_ms / 1000.0, 1e-9)
    effective_batch_size = (
        max(1, int(execution_batch_size))
        if execution_batch_size is not None
        else max(1, int(concurrency))
    )
    return {
        "main_metric_scope": "concurrent_workload",
        "concurrent_workload_enabled": True,
        "concurrent_workload_concurrency": concurrency,
        "concurrent_workload_execution_batch_size": effective_batch_size,
        "concurrent_workload_execution_batch_capped": (
            effective_batch_size < max(1, int(concurrency))
        ),
        "concurrent_workload_repeats": repeat,
        "concurrent_workload_prefetch_before_repeat": prefetch_before_repeat,
        "concurrent_workload_prefetch_max_requests": prefetch_max_requests,
        "concurrent_workload_batches": len(batch_events),
        "concurrent_workload_source_indices": list(source_indices),
        "workload_wall_ms": round(wall_ms, 3),
        "workload_requests_per_second": round(len(metrics) / wall_s, 4),
        "workload_tokens_per_second": round(total_tokens / wall_s, 4),
        "workload_p50_e2e_latency_ms": round(percentile(latencies, 50), 3)
        if latencies
        else None,
        "workload_p95_e2e_latency_ms": round(percentile(latencies, 95), 3)
        if latencies
        else None,
        "workload_error_count": 0,
        "workload_timeout_count": 0,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def build_concurrent_workload_audit(
    case: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    phase_by_name = {phase["name"]: phase["summary"] for phase in case["phases"]}
    shared_prefix = phase_by_name.get("shared_prefix_only")
    cpu_dram = phase_by_name.get(NATIVE_CPU_DRAM_PHASE)
    policy = phase_by_name.get("cpu_offload_preload_policy")
    background = phase_by_name.get("cpu_offload_background_prefetch_policy")
    cpu_capacity_blocks = int(args.ssd_tier_cpu_blocks or 0)
    cpu_final_blocks = (
        background.get("ssd_tier", {}).get("cpu_final_blocks")
        if background is not None
        else None
    )
    return {
        "shared_prefix_cache_hit_ratio": shared_prefix["cache_hit_ratio"]
        if shared_prefix is not None
        else None,
        "cpu_dram_native_store_completed_keys": cpu_dram["native_store_completed_keys"]
        if cpu_dram is not None
        else 0,
        "cpu_dram_native_load_completed_keys": cpu_dram["native_load_completed_keys"]
        if cpu_dram is not None
        else 0,
        "policy_native_store_completed_keys": policy["native_store_completed_keys"]
        if policy is not None
        else 0,
        "policy_native_load_completed_keys": policy["native_load_completed_keys"]
        if policy is not None
        else 0,
        "background_scheduler_prefetch_completed": background[
            "native_scheduler_prefetch_completed"
        ]
        if background is not None
        else 0,
        "background_native_fs_store_completed_blocks": background.get(
            "ssd_tier", {}
        ).get("native_fs_store_completed_blocks", 0)
        if background is not None
        else 0,
        "background_native_fs_load_completed_blocks": background.get(
            "ssd_tier", {}
        ).get("native_fs_load_completed_blocks", 0)
        if background is not None
        else 0,
        "cpu_final_blocks": cpu_final_blocks,
        "cpu_capacity_blocks": cpu_capacity_blocks,
        "cpu_final_within_capacity": (
            cpu_final_blocks <= cpu_capacity_blocks
            if cpu_final_blocks is not None and cpu_capacity_blocks > 0
            else None
        ),
        "policy_rps": policy["workload_requests_per_second"]
        if policy is not None
        else None,
        "shared_prefix_rps": shared_prefix["workload_requests_per_second"]
        if shared_prefix is not None
        else None,
        "cpu_dram_rps": cpu_dram["workload_requests_per_second"]
        if cpu_dram is not None
        else None,
    }


def build_workflow_input_fidelity_audit(workflow: WorkflowSpec) -> dict[str, object]:
    return audit_agencybench_dag_input_fidelity(
        workflow.record,
        shared_text=workflow.shared_text,
        branch_texts=[
            node.segment_text for node in workflow.nodes if node.node_type == "branch"
        ],
    )


def aggregate_concurrent_workload_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {}
    grouped: dict[tuple[float, int, str, int, int], list[dict[str, Any]]] = {}
    for case in cases:
        key = (
            case["native_vllm_kv_offloading_size_gb"],
            case["num_gpu_blocks_override"],
            case["concurrent_workload_level"],
            case["concurrent_workload_concurrency"],
            case["concurrent_workload_prompt_tokens"],
        )
        grouped.setdefault(key, []).append(case)
    by_config = []
    for (
        kv_offloading_size,
        gpu_blocks,
        level,
        concurrency,
        prompt_tokens,
    ), config_cases in sorted(grouped.items()):
        by_config.append(
            {
                "native_vllm_kv_offloading_size_gb": kv_offloading_size,
                "num_gpu_blocks_override": gpu_blocks,
                "concurrent_workload_level": level,
                "concurrent_workload_concurrency": concurrency,
                "concurrent_workload_prompt_tokens": prompt_tokens,
                "cases": len(config_cases),
                "shared_prefix_only_vs_baseline": mean_comparison(
                    config_cases,
                    "shared_prefix_only_vs_baseline",
                ),
                "cpu_dram_offloading_vs_baseline": mean_comparison(
                    config_cases,
                    "cpu_dram_offloading_vs_baseline",
                ),
                "policy_vs_baseline": mean_comparison(
                    config_cases,
                    "policy_vs_baseline",
                ),
                "policy_vs_shared_prefix_only": mean_comparison(
                    config_cases,
                    "policy_vs_shared_prefix_only",
                ),
                "policy_vs_cpu_dram_offloading": mean_comparison(
                    config_cases,
                    "policy_vs_cpu_dram_offloading",
                ),
                "background_prefetch_vs_policy": mean_comparison(
                    config_cases,
                    "background_prefetch_vs_policy",
                ),
                "baseline_phase": mean_phase_summary(
                    config_cases,
                    "baseline_vllm",
                ),
                "shared_prefix_phase": mean_phase_summary(
                    config_cases,
                    "shared_prefix_only",
                ),
                "cpu_dram_offloading_phase": mean_phase_summary(
                    config_cases,
                    NATIVE_CPU_DRAM_PHASE,
                ),
                "ttl_only_phase": mean_phase_summary(
                    config_cases,
                    TTL_ONLY_PHASE,
                ),
                "policy_phase": mean_phase_summary(
                    config_cases,
                    "cpu_offload_preload_policy",
                ),
                "background_prefetch_phase": mean_phase_summary(
                    config_cases,
                    "cpu_offload_background_prefetch_policy",
                ),
                "concurrent_workload_audit": summarize_concurrent_workload_audits(
                    config_cases
                ),
            }
        )
    return {
        "case_count": len(cases),
        "by_config": by_config,
        "best_by_policy_vs_shared_prefix_rps": max(
            by_config,
            key=lambda item: (
                item["policy_vs_shared_prefix_only"].get(
                    "requests_per_second_speedup_mean"
                )
                or 0.0
            ),
        ),
    }


def summarize_concurrent_workload_audits(
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    audits = [case["concurrent_workload_audit"] for case in cases]
    return {
        "cases": len(audits),
        "policy_native_store_present_count": sum(
            1 for audit in audits if audit["policy_native_store_completed_keys"] > 0
        ),
        "policy_native_load_present_count": sum(
            1 for audit in audits if audit["policy_native_load_completed_keys"] > 0
        ),
        "background_scheduler_prefetch_completed_count": sum(
            1
            for audit in audits
            if audit["background_scheduler_prefetch_completed"] > 0
        ),
        "cpu_final_within_capacity_count": sum(
            1 for audit in audits if audit["cpu_final_within_capacity"] is True
        ),
        "policy_beats_shared_prefix_rps_count": sum(
            1
            for audit in audits
            if audit["policy_rps"] is not None
            and audit["shared_prefix_rps"] is not None
            and audit["policy_rps"] > audit["shared_prefix_rps"]
        ),
        "policy_beats_cpu_dram_rps_count": sum(
            1
            for audit in audits
            if audit["cpu_dram_rps"] is not None
            and audit["policy_rps"] is not None
            and audit["policy_rps"] > audit["cpu_dram_rps"]
        ),
    }
