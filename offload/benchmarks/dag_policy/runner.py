"""Top-level DAG-policy benchmark orchestration."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from offload.benchmarks.dag_policy.concurrent import (
    build_workflow_input_fidelity_audit,
    run_concurrent_workload_benchmark,
)
from offload.benchmarks.dag_policy.config import (
    CPU_CAPACITY_LIMITED_PHASE,
    PREFETCH_COVERAGE_PHASE,
    TTL_ONLY_PHASE,
    build_llm_kwargs,
    build_native_ssd_tier_summary,
    filter_phase_specs_for_vllm_profile,
    parse_args,
    parse_float_list,
    parse_int_list,
    parse_str_list,
    policy_native_max_offload_tokens,
)
from offload.benchmarks.dag_policy.phase_runner import run_phase
from offload.benchmarks.dag_policy.runtime_utils import (
    load_vllm_runtime,
    profile_recompute_ms_per_block,
    run_warmup,
    shutdown_llm,
)
from offload.benchmarks.dag_policy.summaries import (
    aggregate_cases,
    aggregate_pressure_audit,
    build_comparisons,
    build_pressure_audit,
)
from offload.benchmarks.dag_policy.workloads import (
    build_workflow,
    load_agency_record,
    load_cache_pollution_texts,
)
from offload.integrations.token_mapping import load_tokenizer

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


PhaseSpec = tuple[str, bool, bool, int | None, int | None, bool, str]


def strict_prefetch_coverage_phase_spec(
    args: argparse.Namespace,
) -> PhaseSpec | None:
    """Build the strict-only phase used to exercise real CPU prefetch."""

    if not args.lifecycle_accounting or args.kv_offloading_size <= 0:
        return None
    return (
        PREFETCH_COVERAGE_PHASE,
        True,
        False,
        0,
        None,
        True,
        "none",
    )


def main() -> None:
    args = parse_args()
    LLM, SamplingParams = load_vllm_runtime(
        source=args.vllm_source,
        api_profile=args.vllm_api_profile,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer or args.model)
    if args.concurrent_workload_enabled:
        result = run_concurrent_workload_benchmark(
            args=args,
            LLM=LLM,
            SamplingParams=SamplingParams,
            tokenizer=tokenizer,
        )
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
        print(f"RESULT_JSON={output_path}")
        return

    shared_token_values = parse_int_list(args.shared_token_sweep) or [
        args.shared_tokens
    ]
    branch_values = parse_int_list(args.branch_sweep) or [args.branches]
    kv_offloading_values = parse_float_list(args.kv_offloading_size_sweep) or [
        args.kv_offloading_size
    ]
    window_values = parse_int_list(args.native_policy_offload_window_sweep) or [
        args.native_policy_offload_window_tokens
    ]
    gpu_block_values = parse_int_list(args.num_gpu_blocks_override_sweep) or [
        args.num_gpu_blocks_override
    ]
    sample_indices = list(
        range(args.sample_index, args.sample_index + args.sample_count)
    )
    cases = []
    for kv_offloading_size in kv_offloading_values:
        for offload_window_tokens in window_values:
            for gpu_blocks in gpu_block_values:
                run_args = copy.copy(args)
                run_args.kv_offloading_size = kv_offloading_size
                run_args.native_policy_offload_window_tokens = offload_window_tokens
                run_args.num_gpu_blocks_override = gpu_blocks
                llm = LLM(**build_llm_kwargs(run_args))
                sampling = SamplingParams(
                    max_tokens=run_args.output_tokens,
                    temperature=0.0,
                    seed=0,
                )
                run_warmup(llm, sampling, run_args.warmup_runs)
                run_args.recompute_profile = {"enabled": False}
                run_args.profiled_recompute_ms_per_block = None
                if run_args.profile_recompute_ms_per_block:
                    run_args.recompute_profile = profile_recompute_ms_per_block(
                        llm=llm,
                        tokenizer=tokenizer,
                        args=run_args,
                    )
                    run_args.profiled_recompute_ms_per_block = (
                        run_args.recompute_profile["ms_per_block"]
                    )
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

    result: dict[str, Any] = {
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
        "requested_num_gpu_blocks_override_values": [
            gpu_blocks for gpu_blocks in gpu_block_values
        ],
        "native_vllm_kv_offloading_size_gb": args.kv_offloading_size,
        "native_protect_shared_prefix": args.native_protect_shared_prefix,
        "native_min_offload_tokens_override": args.native_min_offload_tokens,
        "native_max_offload_tokens": args.native_max_offload_tokens,
        "native_policy_offload_window_tokens": (
            args.native_policy_offload_window_tokens
        ),
        "native_policy_natural_prefix_pressure": (
            args.native_policy_natural_prefix_pressure
        ),
        "native_selective_offload": {
            "enabled": args.native_selective_offload,
            "min_gpu_pressure": args.native_selective_min_gpu_pressure,
            "min_next_use_distance": args.native_selective_min_next_use_distance,
            "max_next_use_distance": args.native_selective_max_next_use_distance,
            "restore_ms_per_block": args.native_selective_restore_ms_per_block,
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
            "require_contiguous_prefix": (
                args.native_selective_require_contiguous_prefix
            ),
            "admission_audit": args.native_admission_audit,
        },
        "native_fair_evict": args.native_fair_evict,
        "native_evict_after_store_complete": args.native_evict_after_store_complete,
        "ttl_model": (
            "fixed" if args.ttl_only_duration_ms is not None else "cost_benefit"
        ),
        "ttl_only_duration_ms": args.ttl_only_duration_ms,
        "ttl_only_refresh_at": args.ttl_only_refresh_at,
        "ttl_cost_prefill_ms_per_token": args.ttl_cost_prefill_ms_per_token,
        "ttl_cost_queue_wait_ms": args.ttl_cost_queue_wait_ms,
        "ttl_cost_memoryfulness": args.ttl_cost_memoryfulness,
        "ttl_cost_pressure_factor": args.ttl_cost_pressure_factor,
        "recompute_profile": getattr(args, "recompute_profile", {"enabled": False}),
        "cache_pollution": {
            "source": "agentrix_dataset_records",
            "dataset": args.dataset,
            "tokens": args.cache_pollution_tokens,
            "requests": args.cache_pollution_requests,
            "output_tokens": args.cache_pollution_output_tokens,
            "phases": parse_str_list(args.cache_pollution_phases),
            "wall_time_accounting": (
                "cache pollution simulates external GPU prefix-cache pressure; "
                "workflow_wall_ms excludes pollution request latency and "
                "raw_phase_wall_ms keeps the observed phase elapsed time"
            ),
        },
        "ssd_tier": {
            "enabled": args.ssd_tier_enabled,
            "policy_scope": args.ssd_tier_policy_scope,
            "cpu_blocks": args.ssd_tier_cpu_blocks,
            "high_watermark": args.ssd_tier_high_watermark,
            "low_watermark": args.ssd_tier_low_watermark,
            "prefetch_reserve_blocks": args.ssd_tier_prefetch_reserve_blocks,
            "demote_lead_nodes": args.ssd_tier_demote_lead_nodes,
            "warmup_lead_nodes": args.ssd_tier_warmup_lead_nodes,
            "write_ms_per_block": args.ssd_tier_write_ms_per_block,
            "read_ms_per_block": args.ssd_tier_read_ms_per_block,
            "io_mode": args.ssd_tier_io_mode,
            "io_dir": args.ssd_tier_io_dir,
            "io_bytes_per_block": args.ssd_tier_io_bytes_per_block,
            "prefetch_critical_topk_blocks": (
                args.native_prefetch_critical_topk_blocks
            ),
            "prefetch_critical_min_benefit_ms_per_block": (
                args.native_prefetch_critical_min_benefit_ms_per_block
            ),
            "prefetch_use_real_gap_budget": args.native_prefetch_use_real_gap_budget,
            "prefetch_min_benefit_ms_per_block": (
                args.native_prefetch_min_benefit_ms_per_block
            ),
            "prefetch_max_exposed_ms": args.native_prefetch_max_exposed_ms,
            "prefetch_require_target_next_use": (
                args.native_prefetch_require_target_next_use
            ),
        },
        "native_ssd_tier": build_native_ssd_tier_summary(args),
        "sidecar_preload_enabled": args.sidecar_preload,
        "integration_scope": {
            "vllm_generate": "real",
            "vllm_prefix_cache_metrics": "real RequestOutput.num_cached_tokens",
            "dag_policy": "prototype sidecar driven by DAG node events",
            "kv_offload": "prototype sidecar D2H/H2D payload copy",
            "cpu_kv_preload": "prototype sidecar H2D before dependent DAG nodes",
            "vllm_scheduler_block_table_integration": (
                "native mixed-tier per-offload-block metadata with "
                "fanout planner-led store admission"
            ),
            "native_dag_preload_event": (
                "DAG dependency metadata stays in benchmark-side audit; "
                "native connector admission is driven by the fanout planner"
            ),
            "native_background_prefetch": (
                "unavailable in vLLM 0.10 profile"
                if args.vllm_api_profile == "v0.10"
                else "benchmark phase issues a DAG-triggered scheduler-internal "
                "KV prefetch before the measured dependent request"
            ),
            "native_background_prefetch_overlap": (
                "optional mode runs scheduler prefetch in a background thread "
                "while a measured DAG tool-gap window elapses; overlap traces "
                "report real wall-clock interval intersections"
            ),
            "strict_prefetch_coverage": (
                "strict-accounting-only phase that stores an unrestricted CPU "
                "prefix and exercises canonical prefetch lifecycle events; its "
                "latency is excluded from performance comparisons"
            ),
            "native_policy_natural_prefix_pressure": (
                "optional mode keeps the per-phase reset for isolation but "
                "does not force reset_prefix_cache before every policy DAG "
                "node, allowing vLLM eviction pressure to arise naturally"
            ),
            "native_selective_offload": (
                "optional policy filter relabels low-value blocks as skip "
                "before native store/load filtering, using next-use distance, "
                "recompute-vs-restore cost, GPU pressure, and optional "
                "contiguous-prefix protection"
            ),
            "native_prefetch_critical_topk": (
                "optional scheduler prefetch admission cap that keeps only "
                "the first k critical contiguous prefix blocks after cost "
                "budgeting"
            ),
            "cpu_dram_offloading_baseline": (
                "paper-style CPU DRAM offloading baseline: GPU prefix cache is "
                "reset between DAG turns, native CPU KV store/load is enabled "
                "through block labels, and application DAG/TTL policy metadata "
                "is omitted"
            ),
            "ttl_only_policy": (
                "paper-scope TTL-only phase: GPU prefix cache is retained "
                "between DAG turns, native CPU store/load is disabled, DAG "
                "next-use and background prefetch are disabled, and request "
                "metadata contains only TTL-derived segments/intents for audit"
            ),
            "surrogate_tool_gap": (
                "optional surrogate_tool_sibling mode uses a deterministic "
                "local CPU hash workload to create the first planner-to-branch "
                "gap, then uses sibling branch LLM execution for later gaps; "
                "this is a benchmark surrogate, not an external production tool"
            ),
            "benchmark_ssd_tier": (
                "optional benchmark-layer CPU-SSD tier simulation; it models "
                "CPU high/low watermarks, cold CPU-to-SSD demotion, SSD-to-CPU "
                "warmup, and policy/prefetch admission"
            ),
            "native_ssd_tier": (
                "when --ssd-tier-enabled and native KV offloading are active, "
                "the LLM is configured with TieringOffloadingSpec plus an FS "
                "secondary tier, so SSD I/O is on the native connector path"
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
    if args.cache_pollution_tokens > 0 and args.cache_pollution_requests > 0:
        max_pollution_prompt_tokens = max(
            1,
            args.max_model_len - args.cache_pollution_output_tokens,
        )
        cache_pollution_texts = load_cache_pollution_texts(
            Path(args.dataset),
            tokenizer=tokenizer,
            min_subtasks=args.min_subtasks,
            sample_index=sample_index,
            target_tokens=min(args.cache_pollution_tokens, max_pollution_prompt_tokens),
            count=args.cache_pollution_requests * max(0, len(workflow.nodes) - 1),
        )
        workflow = replace(workflow, cache_pollution_texts=cache_pollution_texts)
    policy_min_offload_tokens = (
        (
            args.native_min_offload_tokens
            if args.native_min_offload_tokens is not None
            else 0
        )
        if args.native_protect_shared_prefix
        else None
    )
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
    cpu_dram_min_offload_tokens = 0 if args.kv_offloading_size > 0 else None
    cpu_dram_max_offload_tokens = args.native_max_offload_tokens
    policy_reset_each_node = not bool(args.native_policy_natural_prefix_pressure)
    phase_specs = [
        (
            "baseline_vllm",
            True,
            False,
            None,
            0,
            False,
            "full",
        ),
        (
            "shared_prefix_only",
            False,
            False,
            None,
            0,
            False,
            "full",
        ),
        (
            "cpu_dram_offloading_baseline",
            True,
            False,
            cpu_dram_min_offload_tokens,
            cpu_dram_max_offload_tokens,
            False,
            "none",
        ),
        (
            TTL_ONLY_PHASE,
            False,
            False,
            None,
            0,
            False,
            "ttl_only",
        ),
        (
            "cpu_offload_preload_policy",
            policy_reset_each_node,
            True,
            policy_min_offload_tokens,
            policy_max_offload_tokens,
            False,
            "full",
        ),
        (
            "cpu_offload_background_prefetch_policy",
            policy_reset_each_node,
            True,
            policy_min_offload_tokens,
            policy_max_offload_tokens,
            True,
            "full",
        ),
    ]
    prefetch_coverage_spec = strict_prefetch_coverage_phase_spec(args)
    if prefetch_coverage_spec is not None:
        phase_specs.append(prefetch_coverage_spec)
    if args.cpu_capacity_limited_baseline:
        phase_specs.insert(
            3,
            (
                CPU_CAPACITY_LIMITED_PHASE,
                True,
                False,
                cpu_dram_min_offload_tokens,
                cpu_dram_max_offload_tokens,
                False,
                "none",
            ),
        )
    phase_specs = filter_phase_specs_for_vllm_profile(phase_specs, args)

    phases = []
    for (
        phase_name,
        reset_each_node,
        use_sidecar,
        native_min_offload_tokens,
        native_max_offload_tokens,
        background_prefetch,
        metadata_mode,
    ) in phase_specs:
        phases.append(
            run_phase(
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
                metadata_mode=metadata_mode,
                lifecycle_workflow_id=(f"agency:{sample_index}:repeat:{repeat_index}"),
                args=args,
            )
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
        "native_effective_cpu_dram_min_offload_tokens": cpu_dram_min_offload_tokens,
        "native_effective_cpu_dram_max_offload_tokens": cpu_dram_max_offload_tokens,
        "recompute_profile": getattr(args, "recompute_profile", {"enabled": False}),
        "branches": branches,
        "shared_token_count": workflow.shared_token_count,
        "l0_token_count": workflow.l0_token_count,
        "node_count": len(workflow.nodes),
        "dag_input_fidelity_audit": build_workflow_input_fidelity_audit(workflow),
        "phases": phases,
        "comparisons": build_comparisons(phases),
    }
    case["pressure_audit"] = build_pressure_audit(case, args)
    return case
