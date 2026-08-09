"""Full Tokencake reproduction over concurrent Agentrix DAG workflows."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from offload.benchmarks.agentrix_dag_adapter import build_workflow, render_dag_prompt
from offload.benchmarks.dag_policy.config import build_llm_kwargs
from offload.benchmarks.dag_policy.models import DAGNode, RequestMetric
from offload.benchmarks.dag_policy.native_trace import (
    attach_native_trace,
    prepare_native_trace_file,
    read_native_trace,
    summarize_native_trace,
    wait_for_trace_quiescence,
)
from offload.benchmarks.dag_policy.request_utils import with_kv_transfer_params
from offload.benchmarks.dag_policy.runtime_utils import (
    load_vllm_runtime,
    run_warmup,
    shutdown_llm,
)
from offload.benchmarks.dag_policy.summaries import compare, summarize
from offload.benchmarks.dag_policy.workloads import load_agency_record
from offload.benchmarks.langgraph.alignment import trim_prompt_for_alignment
from offload.benchmarks.measurement.phase_order import build_phase_order
from offload.benchmarks.tokencake.config import parse_args
from offload.core.tokencake import (
    AgentSnapshot,
    SpaceReservationPlan,
    SpaceSchedulerPolicy,
    TimeSchedulerDecision,
    TokencakeConfig,
    WaitingRequest,
)
from offload.integrations.token_mapping import load_tokenizer
from offload.integrations.tokencake_vllm import (
    TokencakeKVSnapshot,
    TokencakePrefetchResult,
    TokencakeVLLMAdapter,
)
from offload.integrations.vllm_compat import reset_prefix_cache
from offload.runtime.tokencake import (
    CPUBlockBuffer,
    FunctionCallState,
    TokencakeAction,
    TokencakeActionKind,
    TokencakeTimeScheduler,
)

ORACLE_TIME_PHASES = {"oracle_prefetch", "oracle_lifecycle"}
ORACLE_TTL_PHASES = {"oracle_keep", "oracle_lifecycle"}
TIME_PHASES = {"tokencake_time", "tokencake_full"} | ORACLE_TIME_PHASES
SPACE_PLAN_PHASES = {
    "tokencake_reservation_only",
    "tokencake_priority_only",
    "tokencake_space",
    "tokencake_full",
}
SPACE_RESERVATION_PHASES = {
    "tokencake_reservation_only",
    "tokencake_space",
    "tokencake_full",
}
SPACE_PRIORITY_PHASES = {
    "tokencake_priority_only",
    "tokencake_space",
    "tokencake_full",
}


@dataclass
class NodeRunState:
    node: DAGNode
    status: str = "pending"
    ready_since_ms: float = 0.0
    pre_prompt: str | None = None
    pre_token_ids: list[int] = field(default_factory=list)
    pre_output: str = ""
    tool_result: str = ""
    tool_future: Future[dict[str, Any]] | None = None
    tool_started_ms: float | None = None
    call_id: str | None = None
    cpu_blocks: tuple[int, ...] = ()
    offload_decision: TimeSchedulerDecision | None = None


@dataclass
class WorkflowRunState:
    workflow_index: int
    sample_index: int
    workflow: Any
    nodes: dict[str, NodeRunState]
    outputs_by_node: dict[str, str] = field(default_factory=dict)
    generated_token_ids_by_turn: dict[str, list[int]] = field(default_factory=dict)
    generated_token_logprobs_by_turn: dict[str, list[dict[str, Any]]] = field(
        default_factory=dict
    )
    completed_ms: float | None = None


@dataclass(frozen=True)
class ReadyJob:
    slot: WorkflowRunState
    node_state: NodeRunState
    turn: str
    prompt: str
    prompt_token_ids: list[int]
    prompt_tokens: int


@dataclass
class PhaseContext:
    phase: str
    args: argparse.Namespace
    llm: Any
    sampling: Any
    tokenizer: Any
    workflows: list[WorkflowRunState]
    trace_file: Path
    tool_durations_ms: dict[tuple[int, str], float]
    started_mono: float
    tokencake_config: TokencakeConfig
    time_scheduler: TokencakeTimeScheduler
    space_scheduler: SpaceSchedulerPolicy
    cpu_buffer: CPUBlockBuffer
    vllm_adapter: TokencakeVLLMAdapter
    continuum_adapter: Any | None = None
    metrics: list[RequestMetric] = field(default_factory=list)
    prefetch_metrics: list[RequestMetric] = field(default_factory=list)
    transfer_events: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    space_plans: list[dict[str, Any]] = field(default_factory=list)
    active_calls: dict[str, tuple[WorkflowRunState, NodeRunState]] = field(
        default_factory=dict
    )
    latest_space_plan: SpaceReservationPlan | None = None
    space_deferred_dispatches: int = 0
    initial_kv_snapshot: TokencakeKVSnapshot | None = None
    latest_kv_snapshot: TokencakeKVSnapshot | None = None
    kv_usage_ratio_samples: list[float] = field(default_factory=list)
    critical_wait_ms: list[float] = field(default_factory=list)
    batch_sizes: list[int] = field(default_factory=list)
    prefix_affinity_blocks: list[int] = field(default_factory=list)
    gpu_busy_batch_wall_ms: float = 0.0
    reserved_block_ms: float = 0.0

    def now_ms(self) -> float:
        return (time.perf_counter() - self.started_mono) * 1000.0


def main() -> None:
    args = parse_args()
    llm_cls, sampling_cls = load_vllm_runtime(
        source=args.vllm_source,
        api_profile=args.vllm_api_profile,
    )
    tokenizer = load_tokenizer(args.tokenizer or args.model)
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workflows, tool_durations = _load_workloads(args, tokenizer)
    matched_sync_scheduler = bool(
        ORACLE_TTL_PHASES & set(args.requested_phases)
    )
    args.oracle_scheduler_matched = matched_sync_scheduler
    phase_order = build_phase_order(
        args.requested_phases,
        mode=args.phase_order,
        workload_seed=args.seed,
        order_seed=args.phase_order_seed,
    )
    phases = []
    for phase in phase_order.execution_order:
        phase_args = copy.copy(args)
        if phase in {"baseline_vllm", "oracle_keep"}:
            phase_args.kv_offloading_size = 0.0
        llm_kwargs = build_llm_kwargs(phase_args)
        if matched_sync_scheduler:
            llm_kwargs.update(
                {
                    "async_scheduling": False,
                    "scheduling_policy": "fcfs",
                    "scheduler_cls": (
                        "offload.integrations.vllm_current_continuum."
                        "CurrentVLLMContinuumScheduler"
                    ),
                }
            )
        llm = llm_cls(**llm_kwargs)
        sampling_kwargs: dict[str, Any] = dict(
            max_tokens=args.output_tokens,
            temperature=0.0,
            seed=0,
        )
        if args.audit_logprobs > 0:
            sampling_kwargs["logprobs"] = args.audit_logprobs
        sampling = sampling_cls(**sampling_kwargs)
        run_warmup(llm, sampling, args.warmup_runs)
        try:
            phases.append(
                _run_phase(
                    phase=phase,
                    args=phase_args,
                    llm=llm,
                    sampling=sampling,
                    tokenizer=tokenizer,
                    workflow_specs=workflows,
                    tool_durations_ms=tool_durations,
                )
            )
        finally:
            shutdown_llm(llm)
    result = {
        "schema_version": "tokencake_reproduction_v1",
        "paper": "Tokencake (arXiv:2510.18586v2)",
        "model": args.model,
        "dataset": str(Path(args.dataset).resolve()),
        "config": vars(args),
        "phase_order": phase_order.to_dict(),
        "methodology": {
            "agent_lifecycle": "LLM1 -> function call -> LLM2",
            "function_calls": "deterministic-seed lognormal real sleeps",
            "offload": "native vLLM OffloadingConnector GPU-to-CPU store",
            "prefetch": "scheduler-owned CPU-to-GPU prefix load",
            "space_reservation": "allocator reserved_blocks metadata gate",
            "cpu_block_buffer": "native connector plus audited logical free-list",
            "oracle_controls": (
                "perfect target tool duration; real current-vLLM KV execution"
            ),
            "scheduler_control": (
                "all phases use the same synchronous Continuum scheduler class "
                "when TTL Oracle phases are selected"
            ),
            "forkattention": False,
        },
        "phases": phases,
        "comparisons": _build_tokencake_comparisons(phases),
    }
    result["guardrail"] = _build_guardrail(
        phases,
        output_margin_tolerance=args.output_margin_tolerance,
        allow_zero_time_offload=args.allow_zero_time_offload,
    )
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.strict_guardrails and not result["guardrail"]["valid"]:
        raise RuntimeError(
            "Tokencake guardrail failed: "
            + json.dumps(result["guardrail"], ensure_ascii=False)
        )
    print(json.dumps(result["guardrail"], ensure_ascii=False, indent=2))
    print(f"RESULT_JSON={output_path}")


def _tokencake_config(args: argparse.Namespace) -> TokencakeConfig:
    return TokencakeConfig(
        prediction_hint_weight=args.prediction_hint_weight,
        history_ewma_weight=args.history_ewma_weight,
        cold_start_function_ms=args.tool_mean_ms,
        transfer_fixed_ms=args.transfer_fixed_ms,
        d2h_ms_per_block=args.d2h_ms_per_block,
        h2d_ms_per_block=args.h2d_ms_per_block,
        critical_ratio=args.critical_ratio,
        static_priority_weight=args.static_priority_weight,
        gpu_usage_high=args.gpu_usage_high,
        gpu_usage_low=args.gpu_usage_low,
        reserve_adjustment_step=args.reserve_adjustment_step,
        initial_reserve_ratio=args.initial_reserve_ratio,
        min_reserve_ratio=args.min_reserve_ratio,
        max_reserve_ratio=args.max_reserve_ratio,
        gradual_reservation_cycles=args.gradual_reservation_cycles,
    )


def _load_workloads(
    args: argparse.Namespace,
    tokenizer: Any,
) -> tuple[list[Any], dict[tuple[int, str], float]]:
    workflow_specs = []
    tool_durations: dict[tuple[int, str], float] = {}
    for offset in range(args.workflow_count):
        sample_index = args.sample_index + offset
        record = load_agency_record(
            Path(args.dataset),
            sample_index,
            args.min_subtasks,
        )
        workflow = build_workflow(
            record=record,
            tokenizer=tokenizer,
            target_shared_tokens=args.shared_tokens,
            branches=args.branches,
        )
        workflow_specs.append(workflow)
        for node in workflow.nodes:
            if node.node_type == "reviewer":
                continue
            rng = random.Random(f"{args.seed}:{sample_index}:{node.node_id}")
            tool_durations[(offset, node.node_id)] = _lognormal_ms(
                rng,
                args.tool_mean_ms,
                args.tool_cv,
            )
    return workflow_specs, tool_durations


def _run_phase(
    *,
    phase: str,
    args: argparse.Namespace,
    llm: Any,
    sampling: Any,
    tokenizer: Any,
    workflow_specs: list[Any],
    tool_durations_ms: dict[tuple[int, str], float],
) -> dict[str, Any]:
    continuum_adapter = None
    if phase in ORACLE_TTL_PHASES:
        from offload.integrations.vllm_current_continuum import (
            CurrentVLLMContinuumAdapter,
        )

        continuum_adapter = CurrentVLLMContinuumAdapter(
            block_size=args.block_size
        )
    reset_prefix_cache(llm, reset_connector=True)
    started = time.perf_counter()
    config = _tokencake_config(args)
    workflow_states = [
        WorkflowRunState(
            workflow_index=index,
            sample_index=args.sample_index + index,
            workflow=workflow,
            nodes={node.node_id: NodeRunState(node=node) for node in workflow.nodes},
        )
        for index, workflow in enumerate(workflow_specs)
    ]
    context = PhaseContext(
        phase=phase,
        args=args,
        llm=llm,
        sampling=sampling,
        tokenizer=tokenizer,
        workflows=workflow_states,
        trace_file=prepare_native_trace_file(args, phase),
        tool_durations_ms=tool_durations_ms,
        started_mono=started,
        tokencake_config=config,
        time_scheduler=TokencakeTimeScheduler(config),
        space_scheduler=SpaceSchedulerPolicy(config),
        cpu_buffer=CPUBlockBuffer(args.cpu_buffer_blocks),
        vllm_adapter=TokencakeVLLMAdapter(
            llm,
            block_size=args.block_size,
            timeout_s=args.prefetch_timeout_s,
        ),
        continuum_adapter=continuum_adapter,
    )
    context.initial_kv_snapshot = context.vllm_adapter.kv_cache_snapshot()
    context.latest_kv_snapshot = context.initial_kv_snapshot
    context.kv_usage_ratio_samples.append(
        context.initial_kv_snapshot.interval_peak_usage_ratio
    )
    with ThreadPoolExecutor(
        max_workers=max(2, len(workflow_states)),
        thread_name_prefix=f"tokencake-tool-{phase}",
    ) as tool_pool:
        while not _all_workflows_complete(context.workflows):
            _refresh_ready_nodes(context)
            _poll_predictive_actions(context)
            _collect_finished_tools(context)
            _refresh_ready_nodes(context)
            ready = _ready_jobs(context)
            if ready:
                plan = _update_space_plan(context, ready)
                selected, queued = _select_batch(context, ready, plan)
                if _should_defer_for_space(context, selected, plan):
                    context.space_deferred_dispatches += 1
                    time.sleep(max(0.001, args.poll_interval_ms / 1000.0))
                    continue
                _run_ready_batch(context, selected, queued, plan, tool_pool)
                continue
            if not context.active_calls:
                pending = _pending_debug(context.workflows)
                raise RuntimeError(f"Tokencake executor deadlocked: {pending}")
            time.sleep(max(0.001, args.poll_interval_ms / 1000.0))

    wall_ms = context.now_ms()
    wait_for_trace_quiescence(context.trace_file)
    native_trace = read_native_trace(context.trace_file)
    context.metrics = attach_native_trace(context.metrics, native_trace)
    context.prefetch_metrics = attach_native_trace(
        context.prefetch_metrics,
        native_trace,
    )
    summary = summarize(
        context.metrics,
        [],
        wall_ms,
        prefetch_metrics=context.prefetch_metrics,
        block_size=args.block_size,
    )
    final_kv_snapshot = context.vllm_adapter.kv_cache_snapshot()
    context.latest_kv_snapshot = final_kv_snapshot
    context.kv_usage_ratio_samples.append(
        final_kv_snapshot.interval_peak_usage_ratio
    )
    initial_evictions = (
        context.initial_kv_snapshot.prefix_cache_evicted_blocks
        if context.initial_kv_snapshot is not None
        else 0
    )
    prefix_evictions = max(
        0,
        final_kv_snapshot.prefix_cache_evicted_blocks - initial_evictions,
    )
    summary.update(
        {
            "workflow_wall_ms": round(wall_ms, 3),
            "workflows": len(context.workflows),
            "workflows_per_second": round(
                len(context.workflows) / max(1e-9, wall_ms / 1000.0),
                6,
            ),
            "workflow_completion_ms_mean": round(
                statistics.fmean(
                    slot.completed_ms or wall_ms for slot in context.workflows
                ),
                3,
            ),
            "tokencake_time": context.time_scheduler.summary(),
            "tokencake_cpu_buffer": context.cpu_buffer.stats(),
            "tokencake_transfer_events": len(context.transfer_events),
            "tokencake_space_updates": len(context.space_plans),
            "tokencake_space_deferred_dispatches": (
                context.space_deferred_dispatches
            ),
            "prefix_cache_evicted_blocks": prefix_evictions,
            "critical_path_wait_ms_mean": _mean_or_zero(
                context.critical_wait_ms
            ),
            "critical_path_wait_ms_total": round(
                sum(context.critical_wait_ms), 3
            ),
            "reserved_block_ms": round(context.reserved_block_ms, 3),
            "effective_batch_size_mean": _mean_or_zero(context.batch_sizes),
            "effective_batch_size_min": min(context.batch_sizes, default=0),
            "effective_batch_size_max": max(context.batch_sizes, default=0),
            "gpu_busy_batch_wall_ms": round(
                context.gpu_busy_batch_wall_ms, 3
            ),
            "gpu_idle_ms": round(
                max(0.0, wall_ms - context.gpu_busy_batch_wall_ms), 3
            ),
            "gpu_kv_usage_ratio_samples": [
                round(value, 6) for value in context.kv_usage_ratio_samples
            ],
            "prefix_affinity_blocks_mean": _mean_or_zero(
                context.prefix_affinity_blocks
            ),
            "engine_core_module_file": final_kv_snapshot.engine_core_module_file,
            "ttl_retention": dict(final_kv_snapshot.ttl_retention),
            "native_trace": summarize_native_trace(native_trace),
        }
    )
    return {
        "name": phase,
        "summary": summary,
        "requests": [asdict(metric) for metric in context.metrics],
        "prefetch_requests": [asdict(metric) for metric in context.prefetch_metrics],
        "tool_events": context.tool_events,
        "transfer_events": context.transfer_events,
        "space_plans": context.space_plans,
        "workflow_results": [
            {
                "workflow_index": slot.workflow_index,
                "sample_index": slot.sample_index,
                "completed_ms": slot.completed_ms,
                "output_node_ids": sorted(slot.outputs_by_node),
                "output_digests": {
                    node_id: _text_digest(text)
                    for node_id, text in sorted(slot.outputs_by_node.items())
                },
                "generated_token_ids_by_turn": dict(
                    sorted(slot.generated_token_ids_by_turn.items())
                ),
                "generated_token_logprobs_by_turn": dict(
                    sorted(slot.generated_token_logprobs_by_turn.items())
                ),
            }
            for slot in context.workflows
        ],
        "trace_file": str(context.trace_file),
    }


def _refresh_ready_nodes(context: PhaseContext) -> None:
    now = context.now_ms()
    for slot in context.workflows:
        for node_state in slot.nodes.values():
            if node_state.status != "pending":
                continue
            if all(slot.nodes[dep].status == "done" for dep in node_state.node.deps):
                node_state.status = "ready_pre"
                node_state.ready_since_ms = now


def _ready_jobs(context: PhaseContext) -> list[ReadyJob]:
    jobs: list[ReadyJob] = []
    for slot in context.workflows:
        for node_state in slot.nodes.values():
            if node_state.status not in {"ready_pre", "ready_post"}:
                continue
            turn = "pre" if node_state.status == "ready_pre" else "post"
            prompt = _render_turn_prompt(context, slot, node_state, turn)
            token_ids = context.tokenizer.encode(prompt, add_special_tokens=False)
            jobs.append(
                ReadyJob(
                    slot=slot,
                    node_state=node_state,
                    turn=turn,
                    prompt=prompt,
                    prompt_token_ids=list(token_ids),
                    prompt_tokens=len(token_ids),
                )
            )
    return jobs


def _render_turn_prompt(
    context: PhaseContext,
    slot: WorkflowRunState,
    node_state: NodeRunState,
    turn: str,
) -> str:
    if turn == "post":
        assert node_state.pre_prompt is not None
        prompt = (
            node_state.pre_prompt
            + node_state.pre_output
            + f"\nTool result: {node_state.tool_result}"
            + "\nContinue the task using the tool result:"
        )
    else:
        prompt = render_dag_prompt(
            workflow=slot.workflow,
            node=node_state.node,
            outputs_by_node=slot.outputs_by_node,
            reviewer_source_only=True,
        )
    return trim_prompt_for_alignment(
        prompt,
        context.tokenizer,
        max_prompt_tokens=max(
            1, context.args.max_model_len - context.args.output_tokens
        ),
    )


def _update_space_plan(
    context: PhaseContext,
    ready: list[ReadyJob],
) -> SpaceReservationPlan | None:
    if context.phase not in SPACE_PLAN_PHASES:
        context.latest_space_plan = None
        return None
    kv_snapshot = context.vllm_adapter.kv_cache_snapshot()
    context.latest_kv_snapshot = kv_snapshot
    context.kv_usage_ratio_samples.append(kv_snapshot.interval_peak_usage_ratio)
    grouped: dict[str, list[tuple[int, int, float, int, int]]] = {}
    for job in ready:
        node = job.node_state.node
        grouped.setdefault(node.agent_id, []).append(
            (
                job.prompt_tokens,
                0,
                max(0.0, context.now_ms() - job.node_state.ready_since_ms),
                _node_depth(job.slot.workflow, node.node_id),
                _node_out_degree(job.slot.workflow, node.node_id),
            )
        )
    for _call_id, (slot, node_state) in context.active_calls.items():
        record = context.time_scheduler.calls.get(node_state.call_id or "")
        if record is None:
            gpu_blocks = math.ceil(
                len(node_state.pre_token_ids) / context.args.block_size
            )
            started_ms = node_state.tool_started_ms or node_state.ready_since_ms
        else:
            gpu_blocks = (
                record.reserved_blocks
                if record.state
                in {FunctionCallState.RESERVING, FunctionCallState.GPU_READY}
                else (0 if record.decision.should_offload else record.num_blocks)
            )
            started_ms = record.started_ms
        grouped.setdefault(node_state.node.agent_id, []).append(
            (
                len(node_state.pre_token_ids),
                gpu_blocks,
                max(0.0, context.now_ms() - started_ms),
                _node_depth(slot.workflow, node_state.node.node_id),
                _node_out_degree(slot.workflow, node_state.node.node_id),
            )
        )
    snapshots = tuple(
        AgentSnapshot(
            agent_type=agent_id,
            node_depth=max(item[3] for item in items),
            node_out_degree=max(item[4] for item in items),
            wait_ms=max(item[2] for item in items),
            request_tokens=max(item[0] for item in items),
            gpu_blocks=sum(item[1] for item in items),
        )
        for agent_id, items in sorted(grouped.items())
    )
    plan = context.space_scheduler.update(
        used_gpu_blocks=kv_snapshot.interval_peak_used_blocks,
        total_gpu_blocks=kv_snapshot.total_blocks,
        agents=snapshots,
    )
    context.latest_space_plan = plan
    context.space_plans.append(_serialize_space_plan(context, plan))
    return plan


def _active_critical_agents(
    context: PhaseContext,
    plan: SpaceReservationPlan,
) -> frozenset[str]:
    critical = frozenset(plan.critical_agents)
    return frozenset(
        node_state.node.agent_id
        for _slot, node_state in context.active_calls.values()
        if node_state.node.agent_id in critical
    )


def _effective_space_reservation(
    context: PhaseContext,
    agent_id: str,
    plan: SpaceReservationPlan | None,
) -> tuple[int, int]:
    if plan is None:
        return 0, 0
    protected_agents = set(_active_critical_agents(context, plan))
    if agent_id in plan.critical_agents:
        protected_agents.add(agent_id)
    total_reserved = sum(
        plan.reserved_blocks_by_agent.get(name, 0) for name in protected_agents
    )
    agent_reserved = (
        plan.reserved_blocks_by_agent.get(agent_id, 0)
        if agent_id in plan.critical_agents
        else 0
    )
    return total_reserved, agent_reserved


def _should_defer_for_space(
    context: PhaseContext,
    selected: list[ReadyJob],
    plan: SpaceReservationPlan | None,
) -> bool:
    if (
        context.phase not in SPACE_RESERVATION_PHASES
        or plan is None
        or not selected
    ):
        return False
    active_critical = _active_critical_agents(context, plan)
    if not active_critical:
        return False
    if any(
        job.node_state.node.agent_id in plan.critical_agents for job in selected
    ):
        return False
    total_reserved, _agent_reserved = _effective_space_reservation(
        context,
        selected[0].node_state.node.agent_id,
        plan,
    )
    total_blocks = (
        context.latest_kv_snapshot.total_blocks
        if context.latest_kv_snapshot is not None
        else context.args.num_gpu_blocks_override
    )
    used_blocks = round(plan.gpu_usage_ratio * total_blocks)
    required_blocks = sum(
        math.ceil(
            (job.prompt_tokens + context.args.output_tokens)
            / context.args.block_size
        )
        for job in selected
    )
    shared_free_blocks = max(
        0,
        total_blocks - used_blocks - total_reserved,
    )
    return required_blocks > shared_free_blocks


def _serialize_space_plan(
    context: PhaseContext,
    plan: SpaceReservationPlan,
) -> dict[str, Any]:
    snapshot = context.latest_kv_snapshot
    return {
        "time_ms": round(context.now_ms(), 3),
        "gpu_usage_ratio": round(plan.gpu_usage_ratio, 6),
        "total_reserve_ratio": round(plan.total_reserve_ratio, 6),
        "total_reserved_blocks": plan.total_reserved_blocks,
        "critical_agents": list(plan.critical_agents),
        "reserved_blocks_by_agent": dict(plan.reserved_blocks_by_agent),
        "priorities": {
            name: asdict(priority) for name, priority in plan.priorities.items()
        },
        "kv_cache_snapshot": asdict(snapshot) if snapshot is not None else None,
    }


def _select_batch(
    context: PhaseContext,
    ready: list[ReadyJob],
    plan: SpaceReservationPlan | None,
) -> tuple[list[ReadyJob], list[ReadyJob]]:
    batch_size = min(context.args.batch_size, context.args.langgraph_max_num_seqs)
    if plan is None or context.phase not in SPACE_PRIORITY_PHASES:
        ordered = sorted(ready, key=_fcfs_job_key)
    else:
        ordered = _prefix_friendly_priority_order(
            ready,
            plan,
            block_size=context.args.block_size,
            batch_size=batch_size,
        )
    return ordered[:batch_size], ordered[batch_size:]


def _fcfs_job_key(job: ReadyJob) -> tuple[float, int, str, str]:
    return (
        job.node_state.ready_since_ms,
        job.slot.workflow_index,
        job.node_state.node.node_id,
        job.turn,
    )


def _prefix_friendly_priority_order(
    ready: list[ReadyJob],
    plan: SpaceReservationPlan,
    *,
    block_size: int,
    batch_size: int,
) -> list[ReadyJob]:
    """Keep an FCFS anchor, then fill its criticality tier by prefix locality."""

    remaining = sorted(ready, key=_fcfs_job_key)
    ordered: list[ReadyJob] = []
    critical_agents = frozenset(plan.critical_agents)
    while remaining:
        critical_ready = [
            job
            for job in remaining
            if job.node_state.node.agent_id in critical_agents
        ]
        tier = critical_ready or remaining
        anchor = min(tier, key=_fcfs_job_key)
        ordered.append(anchor)
        remaining.remove(anchor)
        slots = batch_size - 1
        while slots > 0:
            same_tier = [
                job
                for job in remaining
                if (
                    (job.node_state.node.agent_id in critical_agents)
                    == (anchor.node_state.node.agent_id in critical_agents)
                )
            ]
            if not same_tier:
                break
            candidate = max(
                same_tier,
                key=lambda job: (
                    _common_prefix_blocks(
                        anchor.prompt_token_ids,
                        job.prompt_token_ids,
                        block_size,
                    ),
                    _cache_survival_blocks(job, block_size),
                    -job.node_state.ready_since_ms,
                    -job.slot.workflow_index,
                ),
            )
            ordered.append(candidate)
            remaining.remove(candidate)
            slots -= 1
    return ordered


def _cache_survival_blocks(job: ReadyJob, block_size: int) -> int:
    if job.turn != "post":
        return 0
    return len(job.node_state.pre_token_ids) // block_size


def _common_prefix_blocks(
    left: list[int],
    right: list[int],
    block_size: int,
) -> int:
    shared_tokens = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        shared_tokens += 1
    return shared_tokens // block_size


def _run_ready_batch(
    context: PhaseContext,
    selected: list[ReadyJob],
    queued: list[ReadyJob],
    plan: SpaceReservationPlan | None,
    tool_pool: ThreadPoolExecutor,
) -> None:
    context.batch_sizes.append(len(selected))
    if plan is not None:
        critical_agents = frozenset(plan.critical_agents)
        context.critical_wait_ms.extend(
            max(0.0, context.now_ms() - job.node_state.ready_since_ms)
            for job in selected
            if job.node_state.node.agent_id in critical_agents
        )
    context.prefix_affinity_blocks.append(
        _batch_prefix_affinity(selected, context.args.block_size)
    )
    waiting = tuple(
        WaitingRequest(
            request_id=_job_id(job),
            total_tokens=job.prompt_tokens + context.args.output_tokens,
            required_blocks=math.ceil(job.prompt_tokens / context.args.block_size),
            wait_ms=max(0.0, context.now_ms() - job.node_state.ready_since_ms),
        )
        for job in queued
    )
    previews: dict[str, TimeSchedulerDecision] = {}
    params_list: list[dict[str, Any] | None] = []
    request_samplings = []
    for job in selected:
        preview = _preview_time_decision(context, job, waiting)
        previews[_job_id(job)] = preview
        params = _build_request_params(context, job, preview, plan)
        params_list.append(params)
        request_samplings.append(with_kv_transfer_params(context.sampling, params))
    started = time.perf_counter()
    outputs = context.llm.generate(
        [job.prompt for job in selected],
        request_samplings,
        use_tqdm=False,
    )
    batch_wall_ms = (time.perf_counter() - started) * 1000.0
    context.gpu_busy_batch_wall_ms += batch_wall_ms
    if context.phase in SPACE_RESERVATION_PHASES:
        reserved_blocks = max(
            (
                int(params.get("tokencake_total_reserved_blocks", 0) or 0)
                for params in params_list
                if params is not None
            ),
            default=0,
        )
        context.reserved_block_ms += reserved_blocks * batch_wall_ms
    for job, output, params in zip(selected, outputs, params_list):
        metric, generated_text, generated_token_ids, token_logprobs = (
            _metric_from_output(
                context,
                job,
                output,
                params,
                batch_wall_ms,
            )
        )
        context.metrics.append(metric)
        turn_id = f"{job.node_state.node.node_id}:{job.turn}"
        job.slot.generated_token_ids_by_turn[turn_id] = generated_token_ids
        if token_logprobs:
            job.slot.generated_token_logprobs_by_turn[turn_id] = token_logprobs
        if job.turn == "post" or job.node_state.node.node_type == "reviewer":
            _complete_node_turn(context, job, generated_text)
            continue
        _start_tool_call(
            context,
            job,
            generated_text,
            waiting,
            previews[_job_id(job)],
            tool_pool,
        )


def _batch_prefix_affinity(selected: list[ReadyJob], block_size: int) -> int:
    if len(selected) < 2:
        return 0
    return sum(
        _common_prefix_blocks(
            selected[index].prompt_token_ids,
            selected[index + 1].prompt_token_ids,
            block_size,
        )
        for index in range(len(selected) - 1)
    )


def _preview_time_decision(
    context: PhaseContext,
    job: ReadyJob,
    waiting: tuple[WaitingRequest, ...],
) -> TimeSchedulerDecision:
    num_blocks = math.ceil(job.prompt_tokens / context.args.block_size)
    if (
        context.phase in ORACLE_TIME_PHASES
        and job.turn == "pre"
        and job.node_state.node.node_type != "reviewer"
    ):
        predicted = _actual_tool_duration_ms(context, job)
    else:
        predicted = context.time_scheduler.predictor.predict(
            _function_type(job),
            context.args.tool_mean_ms,
        )
    if (
        context.phase not in TIME_PHASES
        or job.turn != "pre"
        or job.node_state.node.node_type == "reviewer"
    ):
        decision = context.time_scheduler.policy.decide(
            predicted_function_ms=0.0,
            num_blocks=num_blocks,
            throughput_tokens_per_ms=context.args.throughput_tokens_per_ms,
            waiting_requests=(),
        )
        return decision
    return context.time_scheduler.policy.decide(
        predicted_function_ms=predicted,
        num_blocks=num_blocks,
        throughput_tokens_per_ms=context.args.throughput_tokens_per_ms,
        waiting_requests=waiting,
    )


def _build_request_params(
    context: PhaseContext,
    job: ReadyJob,
    decision: TimeSchedulerDecision,
    plan: SpaceReservationPlan | None,
) -> dict[str, Any] | None:
    if context.phase == "baseline_vllm":
        return None
    agent_id = job.node_state.node.agent_id
    critical = plan is not None and agent_id in plan.critical_agents
    total_reserved, agent_reserved = _effective_space_reservation(
        context,
        agent_id,
        plan,
    )
    params: dict[str, Any] = {
        "max_offload_tokens": job.prompt_tokens if decision.should_offload else 0,
        "offload_trace_file": str(context.trace_file),
        "offload_trace_id": f"{context.phase}:{_job_id(job)}:{time.time_ns()}",
        "offload_tier_namespace": context.phase,
        "evict_after_store_complete": bool(decision.should_offload),
        "tokencake_enabled": context.phase in SPACE_RESERVATION_PHASES,
        "tokencake_critical": critical,
        "tokencake_total_reserved_blocks": total_reserved,
        "tokencake_agent_reserved_blocks": agent_reserved,
        "tokencake_agent_id": agent_id,
        "tokencake_turn": job.turn,
        "tokencake_predicted_function_ms": decision.predicted_function_ms,
        "tokencake_should_offload": decision.should_offload,
        "tokencake_selected_waiting_request": decision.selected_request_id,
    }
    if context.phase in ORACLE_TTL_PHASES:
        assert context.continuum_adapter is not None
        has_tool_continuation = (
            job.turn == "pre"
            and job.node_state.node.node_type != "reviewer"
        )
        target_duration_ms = (
            _actual_tool_duration_ms(context, job)
            if has_tool_continuation
            else None
        )
        keep_on_gpu = (
            has_tool_continuation
            and (
                context.phase == "oracle_keep"
                or not decision.should_offload
            )
        )
        ttl_ms = (
            float(target_duration_ms) + context.args.oracle_ttl_slack_ms
            if keep_on_gpu
            else 0.0
        )
        cpu_connector_enabled = (
            context.phase == "oracle_lifecycle"
            and has_tool_continuation
            and decision.should_offload
        )
        params.update(
            context.continuum_adapter.build_kv_params(
                program_id=(
                    f"wf{job.slot.workflow_index}:"
                    f"{job.node_state.node.node_id}"
                ),
                program_order=job.slot.workflow_index,
                turn_index=0 if job.turn == "pre" else 1,
                total_turns=2 if job.node_state.node.node_type != "reviewer" else 1,
                tool_name=_function_type(job),
                ttl_ms=ttl_ms,
                mode=context.phase,
                prompt_tokens=job.prompt_tokens,
                trace_file=str(context.trace_file),
                ttl_decision={
                    "history_source": "oracle_target_duration",
                    "target_tool_duration_ms": target_duration_ms,
                    "lifecycle_action": (
                        "keep_gpu" if keep_on_gpu else "offload_cpu"
                        if cpu_connector_enabled else "finish"
                    ),
                },
                cpu_connector_enabled=cpu_connector_enabled,
            )
        )
        if cpu_connector_enabled:
            params["evict_after_store_complete"] = True
    return params


def _metric_from_output(
    context: PhaseContext,
    job: ReadyJob,
    output: Any,
    params: dict[str, Any] | None,
    batch_wall_ms: float,
) -> tuple[RequestMetric, str, list[int], list[dict[str, Any]]]:
    prompt_tokens = len(output.prompt_token_ids or [])
    cached_tokens = int(output.num_cached_tokens or 0)
    request_metrics = output.metrics
    ttft_ms = (
        request_metrics.first_token_latency * 1000
        if request_metrics is not None and request_metrics.first_token_latency
        else None
    )
    generated_token_ids = [
        token_id for item in output.outputs for token_id in item.token_ids
    ]
    output_tokens = len(generated_token_ids)
    generated = "".join(item.text for item in output.outputs)
    return (
        RequestMetric(
            phase=context.phase,
            node_id=f"{job.node_state.node.node_id}:{job.turn}",
            agent_id=job.node_state.node.agent_id,
            deps=job.node_state.node.deps,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            computed_prompt_tokens=max(0, prompt_tokens - cached_tokens),
            e2e_latency_ms=round(batch_wall_ms, 3),
            ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
            output_tokens=output_tokens,
            native_trace_id=(params or {}).get("offload_trace_id"),
        ),
        generated,
        generated_token_ids,
        _token_logprob_audit(output),
    )


def _token_logprob_audit(output: Any) -> list[dict[str, Any]]:
    audit: list[dict[str, Any]] = []
    position = 0
    for item in output.outputs:
        token_ids = list(item.token_ids)
        per_token = getattr(item, "logprobs", None) or []
        for offset, token_id in enumerate(token_ids):
            candidates = per_token[offset] if offset < len(per_token) else None
            ranked: list[tuple[int, float, int | None]] = []
            if candidates:
                for candidate_id, candidate in candidates.items():
                    ranked.append(
                        (
                            int(candidate_id),
                            float(candidate.logprob),
                            getattr(candidate, "rank", None),
                        )
                    )
                ranked.sort(key=lambda candidate: candidate[1], reverse=True)
            chosen = next(
                (candidate for candidate in ranked if candidate[0] == token_id),
                None,
            )
            runner_up = next(
                (candidate for candidate in ranked if candidate[0] != token_id),
                None,
            )
            chosen_logprob = chosen[1] if chosen is not None else None
            runner_up_logprob = runner_up[1] if runner_up is not None else None
            margin = (
                chosen_logprob - runner_up_logprob
                if chosen_logprob is not None and runner_up_logprob is not None
                else None
            )
            audit.append(
                {
                    "position": position,
                    "chosen_token_id": int(token_id),
                    "chosen_logprob": chosen_logprob,
                    "chosen_rank": chosen[2] if chosen is not None else None,
                    "runner_up_token_id": runner_up[0]
                    if runner_up is not None
                    else None,
                    "runner_up_logprob": runner_up_logprob,
                    "margin": margin,
                }
            )
            position += 1
    return audit


def _start_tool_call(
    context: PhaseContext,
    job: ReadyJob,
    generated_text: str,
    waiting: tuple[WaitingRequest, ...],
    preview: TimeSchedulerDecision,
    tool_pool: ThreadPoolExecutor,
) -> None:
    node_state = job.node_state
    node_state.pre_prompt = job.prompt
    node_state.pre_token_ids = job.prompt_token_ids
    node_state.pre_output = generated_text
    node_state.status = "tool_wait"
    node_state.tool_started_ms = context.now_ms()
    call_id = f"wf{job.slot.workflow_index}:{node_state.node.node_id}"
    node_state.call_id = call_id
    actual_duration = context.tool_durations_ms[
        (job.slot.workflow_index, node_state.node.node_id)
    ]
    if context.phase in TIME_PHASES:
        record, actions = context.time_scheduler.call_start(
            call_id=call_id,
            function_type=_function_type(job),
            agent_id=node_state.node.agent_id,
            num_blocks=math.ceil(job.prompt_tokens / context.args.block_size),
            now_ms=context.now_ms(),
            throughput_tokens_per_ms=context.args.throughput_tokens_per_ms,
            waiting_requests=waiting,
            developer_hint_ms=context.args.tool_mean_ms,
            predicted_duration_override_ms=(
                actual_duration
                if context.phase in ORACLE_TIME_PHASES
                else None
            ),
        )
        node_state.offload_decision = record.decision
        if record.decision.should_offload:
            allocated = context.cpu_buffer.allocate(record.num_blocks)
            if allocated is not None:
                node_state.cpu_blocks = allocated
            for action in actions:
                context.time_scheduler.complete_action(
                    action,
                    success=allocated is not None,
                )
                context.transfer_events.append(
                    {
                        "time_ms": round(context.now_ms(), 3),
                        **asdict(action),
                        "logical_cpu_buffer_allocated": allocated is not None,
                        "native_store_triggered_by_request_finish": True,
                    }
                )
    else:
        node_state.offload_decision = preview
    context.active_calls[call_id] = (job.slot, node_state)
    node_state.tool_future = tool_pool.submit(
        _run_tool,
        call_id,
        _function_type(job),
        actual_duration,
    )


def _poll_predictive_actions(context: PhaseContext) -> None:
    if context.phase not in TIME_PHASES:
        return
    for action in context.time_scheduler.poll(context.now_ms()):
        _execute_prefetch_action(context, action)


def _collect_finished_tools(context: PhaseContext) -> None:
    for call_id, (slot, node_state) in list(context.active_calls.items()):
        future = node_state.tool_future
        if future is None or not future.done():
            continue
        result = future.result()
        context.tool_events.append(result)
        node_state.tool_result = str(result["result"])
        actions = (
            context.time_scheduler.call_finish(call_id, now_ms=context.now_ms())
            if context.phase in TIME_PHASES
            else ()
        )
        for action in actions:
            _execute_prefetch_action(context, action)
        node_state.status = "ready_post"
        node_state.ready_since_ms = context.now_ms()
        context.active_calls.pop(call_id, None)


def _execute_prefetch_action(
    context: PhaseContext,
    action: TokencakeAction,
) -> None:
    pair = context.active_calls.get(action.call_id)
    if pair is None:
        return
    _slot, node_state = pair
    if action.kind == TokencakeActionKind.RESERVE_GPU and not _reservation_allowed(
        context,
        node_state,
    ):
        context.time_scheduler.complete_action(action, success=False)
        context.transfer_events.append(
            {
                "time_ms": round(context.now_ms(), 3),
                **asdict(action),
                "completed": False,
                "reason_detail": "space_scheduler_reserved_pool_denied",
            }
        )
        return
    record = context.time_scheduler.calls[action.call_id]
    total_reserved, agent_reserved = _effective_space_reservation(
        context,
        node_state.node.agent_id,
        context.latest_space_plan,
    )
    prefetch_params = {
        "max_offload_tokens": 0,
        "offload_trace_file": str(context.trace_file),
        "offload_trace_id": (
            f"{context.phase}:{action.call_id}:{action.kind.value}:"
            f"{action.target_blocks}:{time.time_ns()}"
        ),
        "offload_tier_namespace": context.phase,
        "tokencake_enabled": context.phase in SPACE_RESERVATION_PHASES,
        "tokencake_critical": _is_critical(context, node_state.node.agent_id),
        "tokencake_total_reserved_blocks": total_reserved,
        "tokencake_agent_reserved_blocks": agent_reserved,
    }
    result = context.vllm_adapter.prefetch_to_blocks(
        prompt_token_ids=node_state.pre_token_ids,
        target_blocks=action.target_blocks,
        kv_transfer_params=prefetch_params,
        request_namespace=action.call_id,
    )
    required_tokens = min(
        len(node_state.pre_token_ids),
        action.target_blocks * context.args.block_size,
    )
    success = result.completed or (
        result.local_gpu_hit_tokens + result.loaded_tokens >= required_tokens
    )
    context.time_scheduler.complete_action(action, success=success)
    context.prefetch_metrics.append(
        _prefetch_metric(context, node_state.node, result, prefetch_params)
    )
    context.transfer_events.append(
        {
            "time_ms": round(context.now_ms(), 3),
            **asdict(action),
            "completed": success,
            "prefetch": asdict(result),
            "predicted_function_ms": record.decision.predicted_function_ms,
        }
    )
    if action.kind == TokencakeActionKind.PREFETCH_H2D and success:
        _release_cpu_buffer(context, node_state)


def _prefetch_metric(
    context: PhaseContext,
    node: DAGNode,
    result: TokencakePrefetchResult,
    params: dict[str, Any],
) -> RequestMetric:
    return RequestMetric(
        phase=f"{context.phase}:scheduler_prefetch",
        node_id=node.node_id,
        agent_id=node.agent_id,
        deps=node.deps,
        prompt_tokens=result.prompt_tokens,
        cached_tokens=result.local_gpu_hit_tokens,
        computed_prompt_tokens=0,
        e2e_latency_ms=round(result.wall_ms, 3),
        ttft_ms=None,
        output_tokens=0,
        native_trace_id=params["offload_trace_id"],
        prefetch_mode="tokencake_predictive_upload",
        scheduler_prefetch_started=result.started,
        scheduler_prefetch_completed=result.completed,
        scheduler_prefetch_reason=result.reason,
        scheduler_prefetch_loaded_tokens=result.loaded_tokens,
    )


def _reservation_allowed(
    context: PhaseContext,
    node_state: NodeRunState,
) -> bool:
    plan = context.latest_space_plan
    if plan is None or context.phase != "tokencake_full":
        return True
    return node_state.node.agent_id in plan.critical_agents


def _is_critical(context: PhaseContext, agent_id: str) -> bool:
    plan = context.latest_space_plan
    return plan is not None and agent_id in plan.critical_agents


def _release_cpu_buffer(context: PhaseContext, node_state: NodeRunState) -> None:
    if node_state.cpu_blocks:
        context.cpu_buffer.release(node_state.cpu_blocks)
        node_state.cpu_blocks = ()


def _complete_node_turn(
    context: PhaseContext,
    job: ReadyJob,
    generated_text: str,
) -> None:
    node_state = job.node_state
    node_state.status = "done"
    job.slot.outputs_by_node[node_state.node.node_id] = generated_text
    _release_cpu_buffer(context, node_state)
    if all(item.status == "done" for item in job.slot.nodes.values()):
        job.slot.completed_ms = context.now_ms()


def _run_tool(call_id: str, function_type: str, duration_ms: float) -> dict[str, Any]:
    started = time.perf_counter()
    time.sleep(max(0.0, duration_ms) / 1000.0)
    wall_ms = (time.perf_counter() - started) * 1000.0
    return {
        "call_id": call_id,
        "function_type": function_type,
        "target_ms": round(duration_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "result": f"{function_type} completed in {duration_ms:.1f} ms",
    }


def _function_type(job: ReadyJob) -> str:
    return f"{job.node_state.node.node_type}:{job.node_state.node.agent_id}"


def _actual_tool_duration_ms(context: PhaseContext, job: ReadyJob) -> float:
    return context.tool_durations_ms[
        (job.slot.workflow_index, job.node_state.node.node_id)
    ]


def _job_id(job: ReadyJob) -> str:
    return f"wf{job.slot.workflow_index}:{job.node_state.node.node_id}:{job.turn}"


def _node_depth(workflow: Any, node_id: str) -> int:
    by_id = {node.node_id: node for node in workflow.nodes}
    memo: dict[str, int] = {}

    def visit(current: str) -> int:
        if current in memo:
            return memo[current]
        deps = by_id[current].deps
        memo[current] = 1 if not deps else 1 + max(visit(dep) for dep in deps)
        return memo[current]

    return visit(node_id)


def _node_out_degree(workflow: Any, node_id: str) -> int:
    return sum(node_id in node.deps for node in workflow.nodes)


def _lognormal_ms(rng: random.Random, mean_ms: float, cv: float) -> float:
    if mean_ms <= 0:
        return 0.0
    if cv <= 0:
        return mean_ms
    sigma_squared = math.log1p(cv * cv)
    return rng.lognormvariate(
        math.log(mean_ms) - sigma_squared / 2.0,
        math.sqrt(sigma_squared),
    )


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _all_workflows_complete(workflows: list[WorkflowRunState]) -> bool:
    return all(slot.completed_ms is not None for slot in workflows)


def _pending_debug(workflows: list[WorkflowRunState]) -> dict[int, dict[str, str]]:
    return {
        slot.workflow_index: {
            node_id: node_state.status for node_id, node_state in slot.nodes.items()
        }
        for slot in workflows
        if slot.completed_ms is None
    }


def _build_guardrail(
    phases: list[dict[str, Any]],
    *,
    output_margin_tolerance: float = 0.0,
    allow_zero_time_offload: bool = False,
) -> dict[str, Any]:
    failures: list[str] = []
    by_name = {phase["name"]: phase for phase in phases}
    for phase in phases:
        incomplete = [
            item["workflow_index"]
            for item in phase["workflow_results"]
            if item["completed_ms"] is None
        ]
        if incomplete:
            failures.append(f"{phase['name']}:incomplete_workflows={incomplete}")
    for name in TIME_PHASES & set(by_name):
        summary = by_name[name]["summary"]
        time_summary = summary["tokencake_time"]
        native = summary["native_trace"]
        if time_summary["offloaded_calls"] <= 0:
            if name not in ORACLE_TIME_PHASES and not allow_zero_time_offload:
                failures.append(f"{name}:no_offloaded_calls")
            continue
        if summary["tokencake_transfer_events"] <= 0:
            failures.append(f"{name}:no_transfer_events")
        if native["native_store_scheduled_keys"] <= 0:
            failures.append(f"{name}:no_native_store")
        if native["native_load_completed_keys"] <= 0:
            failures.append(f"{name}:no_native_load")
    for name in SPACE_PLAN_PHASES & set(by_name):
        summary = by_name[name]["summary"]
        if summary["tokencake_space_updates"] <= 0:
            failures.append(f"{name}:no_space_updates")
        if summary["native_trace"]["traced_requests"] <= 0:
            failures.append(f"{name}:no_native_space_metadata")
    for name in ORACLE_TTL_PHASES & set(by_name):
        ttl_retention = by_name[name]["summary"].get("ttl_retention", {})
        time_summary = by_name[name]["summary"]["tokencake_time"]
        kept_calls = int(time_summary["calls"]) - int(
            time_summary["offloaded_calls"]
        )
        if (
            name == "oracle_keep" or kept_calls > 0
        ) and int(ttl_retention.get("registered_blocks", 0)) <= 0:
            failures.append(f"{name}:no_ttl_registration")
    baseline = by_name.get("baseline_vllm")
    output_match: dict[str, bool] = {}
    digest_match: dict[str, bool] = {}
    shape_match: dict[str, bool] = {}
    numerical_match: dict[str, bool] = {}
    numerical_audits: dict[str, dict[str, Any]] = {}
    if baseline is not None:
        reference_nodes = {
            item["workflow_index"]: item["output_node_ids"]
            for item in baseline["workflow_results"]
        }
        reference_digests = {
            item["workflow_index"]: item["output_digests"]
            for item in baseline["workflow_results"]
        }
        for phase in phases:
            phase_name = phase["name"]
            output_match[phase["name"]] = all(
                item["output_node_ids"] == reference_nodes.get(item["workflow_index"])
                for item in phase["workflow_results"]
            )
            digest_match[phase_name] = all(
                item["output_digests"] == reference_digests.get(item["workflow_index"])
                for item in phase["workflow_results"]
            )
            shape_match[phase_name] = _workflow_output_shapes_match(
                baseline["workflow_results"],
                phase["workflow_results"],
            )
            numerical_audit = _build_margin_output_audit(
                baseline["workflow_results"],
                phase["workflow_results"],
                tolerance=output_margin_tolerance,
            )
            numerical_audits[phase_name] = numerical_audit
            numerical_match[phase_name] = numerical_audit["valid"]
            if not output_match[phase_name]:
                failures.append(f"{phase_name}:output_node_set_mismatch")
            if not shape_match[phase_name]:
                failures.append(f"{phase_name}:output_workload_shape_mismatch")
            if not digest_match[phase_name] and not numerical_match[phase_name]:
                failures.append(f"{phase_name}:output_not_numerically_equivalent")
    return {
        "valid": not failures,
        "failures": failures,
        "output_margin_tolerance": output_margin_tolerance,
        "allow_zero_time_offload": allow_zero_time_offload,
        "phase_output_node_sets_match": output_match,
        "phase_output_workload_shapes_match": shape_match,
        "phase_output_digests_match": digest_match,
        "phase_output_numerical_equivalence": numerical_match,
        "numerical_equivalence_audits": numerical_audits,
    }


def _workflow_output_shapes_match(
    reference: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
) -> bool:
    reference_by_workflow = {
        item["workflow_index"]: {
            turn: len(tokens)
            for turn, tokens in item["generated_token_ids_by_turn"].items()
        }
        for item in reference
    }
    candidate_by_workflow = {
        item["workflow_index"]: {
            turn: len(tokens)
            for turn, tokens in item["generated_token_ids_by_turn"].items()
        }
        for item in candidate
    }
    return candidate_by_workflow == reference_by_workflow


def _build_margin_output_audit(
    reference: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    reference_by_workflow = {
        item["workflow_index"]: item for item in reference
    }
    mismatches: list[dict[str, Any]] = []
    valid = True
    for candidate_item in candidate:
        workflow_index = candidate_item["workflow_index"]
        reference_item = reference_by_workflow.get(workflow_index)
        if reference_item is None:
            valid = False
            continue
        reference_turns = reference_item["generated_token_ids_by_turn"]
        candidate_turns = candidate_item["generated_token_ids_by_turn"]
        reference_audits = reference_item.get("generated_token_logprobs_by_turn", {})
        candidate_audits = candidate_item.get("generated_token_logprobs_by_turn", {})
        tolerated_pre_nodes: set[str] = set()
        ordered_turns = sorted(
            set(reference_turns) | set(candidate_turns),
            key=lambda turn: (not turn.endswith(":pre"), turn),
        )
        for turn in ordered_turns:
            reference_tokens = reference_turns.get(turn)
            candidate_tokens = candidate_turns.get(turn)
            if reference_tokens == candidate_tokens:
                continue
            first_diff = _first_token_difference(reference_tokens, candidate_tokens)
            node_id, _, lifecycle = turn.rpartition(":")
            causal_pre = lifecycle == "post" and node_id in tolerated_pre_nodes
            reference_margin = _margin_at(reference_audits.get(turn), first_diff)
            candidate_margin = _margin_at(candidate_audits.get(turn), first_diff)
            near_tie = any(
                margin is not None and margin <= tolerance
                for margin in (reference_margin, candidate_margin)
            )
            accepted = causal_pre or near_tie
            if lifecycle == "pre" and accepted:
                tolerated_pre_nodes.add(node_id)
            valid = valid and accepted
            mismatches.append(
                {
                    "workflow_index": workflow_index,
                    "turn": turn,
                    "first_diff_position": first_diff,
                    "reference_token_id": _token_at(reference_tokens, first_diff),
                    "candidate_token_id": _token_at(candidate_tokens, first_diff),
                    "reference_margin": reference_margin,
                    "candidate_margin": candidate_margin,
                    "accepted": accepted,
                    "reason": (
                        "caused_by_tolerated_pre_turn"
                        if causal_pre
                        else "top2_margin_within_tolerance"
                        if near_tie
                        else "margin_exceeds_tolerance_or_missing"
                    ),
                }
            )
    return {
        "valid": valid,
        "tolerance": tolerance,
        "mismatches": mismatches,
    }


def _first_token_difference(
    reference: list[int] | None,
    candidate: list[int] | None,
) -> int:
    reference = reference or []
    candidate = candidate or []
    for index, (reference_token, candidate_token) in enumerate(
        zip(reference, candidate)
    ):
        if reference_token != candidate_token:
            return index
    return min(len(reference), len(candidate))


def _margin_at(audit: list[dict[str, Any]] | None, position: int) -> float | None:
    if not audit or position >= len(audit):
        return None
    margin = audit[position].get("margin")
    return float(margin) if margin is not None else None


def _token_at(tokens: list[int] | None, position: int) -> int | None:
    if tokens is None or position >= len(tokens):
        return None
    return tokens[position]


def _build_tokencake_comparisons(
    phases: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_name = {phase["name"]: phase["summary"] for phase in phases}
    baseline = by_name.get("baseline_vllm")
    if baseline is None:
        return {}
    return {
        f"{name}_vs_baseline": compare(summary, baseline)
        for name, summary in by_name.items()
        if name != "baseline_vllm"
    }


def _mean_or_zero(values: list[float] | list[int]) -> float:
    return round(statistics.fmean(values), 6) if values else 0.0
