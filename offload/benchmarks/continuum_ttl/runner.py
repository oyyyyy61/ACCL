"""Run the Continuum paper-condition replay on a selected vLLM profile."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import platform
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

from offload.benchmarks.continuum_ttl.config import (
    parse_args,
    prefill_profile_token_sizes,
    selected_phases,
    validate_args,
)
from offload.benchmarks.continuum_ttl.models import (
    ProgramTrace,
    ToolHistoryObservation,
)
from offload.benchmarks.continuum_ttl.workloads import (
    build_history_observations,
    build_program_traces,
    estimate_memoryfulness,
)
from offload.benchmarks.measurement.phase_order import build_phase_order
from offload.core.continuum_ttl import (
    ContinuumTTLConfig,
    ContinuumTTLController,
    PrefillCostModel,
    build_continuum_kv_params,
)

ADAPTIVE_PHASES = {"adaptive_ttl", "adaptive_ttl_offload"}
STATIC_PHASES = {"static_ttl", "static_ttl_offload"}
OFFLOAD_PHASES = {
    "program_fcfs_offload",
    "static_ttl_offload",
    "adaptive_ttl_offload",
}
TTL_OFFLOAD_PHASES = (ADAPTIVE_PHASES | STATIC_PHASES) & OFFLOAD_PHASES


async def _final_output(generator):
    final = None
    async for output in generator:
        final = output
    if final is None:
        raise RuntimeError("vLLM request produced no output")
    return final


async def _profile_prefill(
    *,
    engine: Any,
    sampling_params_cls: Any,
    tokenizer: Any,
    traces: tuple[ProgramTrace, ...],
    token_sizes: tuple[int, ...],
    warmup_runs: int,
    repeats: int,
) -> list[dict[str, Any]]:
    samples = []
    sampling = sampling_params_cls(
        max_tokens=1,
        temperature=0.0,
        seed=0,
    )
    for index, target_tokens in enumerate(token_sizes):
        source = traces[index % len(traces)].base_prompt
        prompt = f"Offline prefill profile {index}.\n{source}"
        while len(tokenizer.encode(prompt, add_special_tokens=False)) < target_tokens:
            prompt += "\n" + source
        prompt = _trim_prompt(prompt, tokenizer, target_tokens)
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        wall_samples = []
        cached_samples = []
        for repeat_index in range(warmup_runs + repeats):
            await engine.reset_prefix_cache()
            started = time.perf_counter()
            output = await _final_output(
                engine.generate(
                    prompt,
                    sampling,
                    request_id=(f"continuum-prefill-profile-{index}-{repeat_index}"),
                )
            )
            wall_ms = (time.perf_counter() - started) * 1000.0
            if repeat_index >= warmup_runs:
                wall_samples.append(wall_ms)
                cached_samples.append(int(output.num_cached_tokens or 0))
        wall_ms = statistics.median(wall_samples)
        cached_tokens = max(cached_samples, default=0)
        computed_tokens = max(1, prompt_tokens - cached_tokens)
        samples.append(
            {
                "target_tokens": target_tokens,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "computed_tokens": computed_tokens,
                "wall_ms": round(wall_ms, 6),
                "wall_ms_samples": [round(value, 6) for value in wall_samples],
                "wall_ms_per_computed_token": round(
                    wall_ms / computed_tokens,
                    9,
                ),
            }
        )
    await engine.reset_prefix_cache()
    return samples


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(len(ordered) - 1, lower + 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _native_transfer_summary(trace_file: Path) -> dict[str, Any] | None:
    if not trace_file.exists():
        return None
    totals = Counter()
    starts: dict[tuple[str, str], float] = {}
    spans: dict[str, list[float]] = {"load": [], "store": []}
    with trace_file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            event = json.loads(line)
            event_name = str(event.get("event", ""))
            request_id = str(event.get("request_id", ""))
            event_time = float(event.get("time", 0.0))
            if event_name == "lookup":
                totals["gpu_hit_tokens"] += int(event.get("gpu_hit_tokens", 0) or 0)
                totals["cpu_load_hit_tokens"] += int(
                    event.get("native_load_hit_tokens", 0) or 0
                )
            for transfer in ("load", "store"):
                if event_name == f"{transfer}_scheduled":
                    totals[f"{transfer}_jobs"] += 1
                    totals[f"{transfer}_scheduled_keys"] += int(
                        event.get(f"native_{transfer}_keys", 0) or 0
                    )
                    starts[(transfer, request_id)] = event_time
                elif event_name == f"{transfer}_complete":
                    totals[f"{transfer}_completed_keys"] += int(
                        event.get(f"native_{transfer}_completed_keys", 0) or 0
                    )
                    started = starts.pop((transfer, request_id), None)
                    if started is not None:
                        spans[transfer].append(max(0.0, event_time - started) * 1000.0)
    load_span_total_ms = sum(spans["load"])
    store_span_total_ms = sum(spans["store"])
    return {
        **dict(totals),
        "load_span_ms_total": round(load_span_total_ms, 6),
        "load_span_ms_mean": (
            round(statistics.fmean(spans["load"]), 6) if spans["load"] else None
        ),
        "load_span_ms_p95": (
            round(_percentile(spans["load"], 0.95) or 0.0, 6) if spans["load"] else None
        ),
        "load_span_ms_per_completed_key": (
            round(
                load_span_total_ms / totals["load_completed_keys"],
                9,
            )
            if totals["load_completed_keys"] > 0
            else None
        ),
        "store_span_ms_total": round(store_span_total_ms, 6),
        "store_span_ms_mean": (
            round(statistics.fmean(spans["store"]), 6) if spans["store"] else None
        ),
        "store_span_ms_p95": (
            round(_percentile(spans["store"], 0.95) or 0.0, 6)
            if spans["store"]
            else None
        ),
    }


def _native_reload_cost_model(
    native_transfer: dict[str, Any] | None,
    *,
    block_size: int,
    multiplier: float = 1.0,
) -> tuple[PrefillCostModel | None, dict[str, Any]]:
    """Convert request-path CPU load spans into a token-scaled cost model."""

    completed_keys = int((native_transfer or {}).get("load_completed_keys", 0) or 0)
    total_ms = float((native_transfer or {}).get("load_span_ms_total", 0.0) or 0.0)
    if completed_keys <= 0 or total_ms <= 0.0:
        return None, {
            "available": False,
            "reason": "reference phase completed no native CPU loads",
            "completed_keys": completed_keys,
        }
    measured_ms_per_block = total_ms / completed_keys
    measured_ms_per_token = measured_ms_per_block / max(1, int(block_size))
    ms_per_block = measured_ms_per_block * float(multiplier)
    ms_per_token = measured_ms_per_token * float(multiplier)
    return PrefillCostModel.from_ms_per_token(ms_per_token), {
        "available": True,
        "source_phase": "program_fcfs_offload",
        "completed_keys": completed_keys,
        "load_span_ms_total": round(total_ms, 6),
        "measured_ms_per_block": round(measured_ms_per_block, 9),
        "measured_ms_per_token": round(measured_ms_per_token, 12),
        "cost_multiplier": float(multiplier),
        "ms_per_block": round(ms_per_block, 9),
        "ms_per_token": round(ms_per_token, 12),
        "interpretation": (
            "request-path scheduler-submit to completion wall span; includes "
            "connector queueing and transfer overlap"
        ),
    }


def _trim_prompt(
    prompt: str,
    tokenizer: Any,
    max_tokens: int,
    *,
    preserve_prefix_tokens: int = 0,
) -> str:
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return prompt
    prefix_tokens = min(
        max(0, preserve_prefix_tokens),
        max_tokens // 2,
    )
    if prefix_tokens <= 0:
        return tokenizer.decode(token_ids[:max_tokens])
    tail_tokens = max_tokens - prefix_tokens
    return tokenizer.decode(token_ids[:prefix_tokens] + token_ids[-tail_tokens:])


async def _run_program(
    *,
    trace: ProgramTrace,
    phase: str,
    engine: Any,
    sampling_params_cls: Any,
    tokenizer: Any,
    controller: ContinuumTTLController | None,
    memoryfulness: float,
    natural_prefix_eviction_probability: float,
    ttl_benefit_cost_model: PrefillCostModel,
    ttl_benefit_cost_source: str,
    resolved_static_ttl_ms: float,
    max_prompt_tokens: int,
    output_tokens: int,
    pin_headroom_fraction: float,
    trace_file: Path,
    phase_started: float,
    current_adapter: Any | None = None,
) -> dict[str, Any]:
    await asyncio.sleep(
        max(
            0.0,
            trace.arrival_offset_ms / 1000.0 - (time.perf_counter() - phase_started),
        )
    )
    job_started = time.perf_counter()
    context = trace.base_prompt
    base_prompt_tokens = len(
        tokenizer.encode(trace.base_prompt, add_special_tokens=False)
    )
    requests: list[dict[str, Any]] = []
    for turn_index, (instruction, tool_name, tool_duration_ms) in enumerate(
        zip(
            trace.turn_instructions,
            trace.tool_names,
            trace.tool_durations_ms,
        )
    ):
        prompt = _trim_prompt(
            context
            + f"\n\nTurn {turn_index + 1} task:\n{instruction}"
            + "\n\nRespond with the next action:",
            tokenizer,
            max_prompt_tokens,
            preserve_prefix_tokens=base_prompt_tokens,
        )
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        ttl_ms = 0.0
        ttl_decision: dict[str, Any] | None = None
        last_turn = turn_index + 1 >= trace.total_turns
        if phase in STATIC_PHASES and not last_turn:
            ttl_ms = resolved_static_ttl_ms
            ttl_decision = {
                "history_source": "fixed",
                "static_ttl_mode": "resolved",
            }
        elif phase in ADAPTIVE_PHASES and not last_turn:
            if controller is None:
                ttl_decision = {
                    "history_source": "natural_retention_bypass",
                    "natural_prefix_eviction_probability": round(
                        natural_prefix_eviction_probability,
                        6,
                    ),
                }
            else:
                ttl_ms, ttl_decision = controller.select_ttl_ms(
                    tool_name=tool_name,
                    prefill_reload_ms=ttl_benefit_cost_model.estimate_ms(prompt_tokens),
                    memoryfulness=memoryfulness,
                    natural_prefix_eviction_probability=(
                        natural_prefix_eviction_probability
                    ),
                )
                ttl_decision["resume_cost_source"] = ttl_benefit_cost_source
        extra_args = None
        if phase != "vanilla_vllm":
            if current_adapter is None:
                kv_params = build_continuum_kv_params(
                    program_id=trace.program_id,
                    program_order=trace.program_order,
                    turn_index=turn_index,
                    total_turns=trace.total_turns,
                    tool_name=tool_name,
                    ttl_ms=ttl_ms,
                    mode=phase,
                    pin_headroom_fraction=pin_headroom_fraction,
                    trace_file=str(trace_file),
                    ttl_decision=ttl_decision,
                )
            else:
                kv_params = current_adapter.build_kv_params(
                    program_id=trace.program_id,
                    program_order=trace.program_order,
                    turn_index=turn_index,
                    total_turns=trace.total_turns,
                    tool_name=tool_name,
                    ttl_ms=ttl_ms,
                    mode=phase,
                    prompt_tokens=prompt_tokens,
                    pin_headroom_fraction=pin_headroom_fraction,
                    trace_file=str(trace_file),
                    ttl_decision=ttl_decision,
                    cpu_connector_enabled=phase in OFFLOAD_PHASES,
                )
            extra_args = {
                "kv_transfer_params": kv_params,
            }
        sampling = sampling_params_cls(
            max_tokens=output_tokens,
            temperature=0.0,
            seed=0,
            extra_args=extra_args,
        )
        request_id = f"{phase}:{trace.program_id}:turn-{turn_index}"
        request_started = time.perf_counter()
        output = await _final_output(
            engine.generate(
                prompt,
                sampling,
                request_id=request_id,
                priority=trace.program_order,
            )
        )
        request_wall_ms = (time.perf_counter() - request_started) * 1000.0
        metrics = output.metrics
        metric_queue_wait = getattr(metrics, "time_in_queue", None)
        queue_wait_ms = (
            float(metric_queue_wait) * 1000.0 if metric_queue_wait is not None else None
        )
        first_scheduled = getattr(metrics, "first_scheduled_time", None)
        first_token = getattr(metrics, "first_token_time", None)
        prefill_ms = (
            max(0.0, (first_token - first_scheduled) * 1000.0)
            if first_scheduled is not None and first_token is not None
            else None
        )
        cached_tokens = int(output.num_cached_tokens or 0)
        computed_tokens = max(0, prompt_tokens - cached_tokens)
        continuum_payload = output.kv_transfer_params or {}
        scheduler_queue_wait_ms = continuum_payload.get("continuum_queue_wait_ms")
        if scheduler_queue_wait_ms is not None:
            queue_wait_ms = float(scheduler_queue_wait_ms)
        initial_queue_wait_ms = continuum_payload.get(
            "continuum_initial_queue_wait_ms",
            queue_wait_ms,
        )
        preemption_stall_ms = float(
            continuum_payload.get("continuum_preemption_stall_ms", 0.0)
        )
        preemption_count = int(continuum_payload.get("continuum_preemption_count", 0))
        prior_kv_outcome = continuum_payload.get("continuum_prior_kv_outcome")
        prior_release = continuum_payload.get("continuum_prior_release")
        retained_tokens = (
            int(prior_release.get("retained_tokens", 0))
            if isinstance(prior_release, dict)
            else 0
        )
        recomputed_prior_tokens = (
            min(computed_tokens, retained_tokens)
            if prior_kv_outcome in {"expired", "forced", "pressure", "replaced"}
            else 0
        )
        requests.append(
            {
                "request_id": request_id,
                "turn_index": turn_index,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "computed_tokens": computed_tokens,
                "cache_hit_ratio": round(cached_tokens / prompt_tokens, 6),
                "wall_ms": round(request_wall_ms, 6),
                "queue_wait_ms": (
                    round(queue_wait_ms, 6) if queue_wait_ms is not None else None
                ),
                "initial_queue_wait_ms": (
                    round(float(initial_queue_wait_ms), 6)
                    if initial_queue_wait_ms is not None
                    else None
                ),
                "preemption_stall_ms": round(preemption_stall_ms, 6),
                "preemption_count": preemption_count,
                "scheduler_wait_ms": (
                    round(float(initial_queue_wait_ms) + preemption_stall_ms, 6)
                    if initial_queue_wait_ms is not None
                    else round(preemption_stall_ms, 6)
                ),
                "post_first_schedule_wall_ms": (
                    round(
                        max(
                            0.0,
                            request_wall_ms - float(initial_queue_wait_ms or 0.0),
                        ),
                        6,
                    )
                ),
                "prefill_ms": round(prefill_ms, 6) if prefill_ms is not None else None,
                "tool_name": tool_name,
                "tool_duration_ms": round(tool_duration_ms, 6),
                "ttl_ms": round(ttl_ms, 6),
                "ttl_decision": ttl_decision,
                "continuum_event": continuum_payload.get("continuum_event"),
                "continuum_stats": continuum_payload.get("continuum_stats"),
                "continuum_retention_snapshot": continuum_payload.get(
                    "continuum_retention_snapshot"
                ),
                "prior_kv_outcome": prior_kv_outcome,
                "prior_release": prior_release,
                "recomputed_prior_tokens": recomputed_prior_tokens,
                "prior_kv_evicted": continuum_payload.get("continuum_prior_kv_evicted"),
                "continuation_was_pinned": continuum_payload.get(
                    "continuum_continuation_was_pinned"
                ),
            }
        )
        if (
            controller is not None
            and turn_index > 0
            and continuum_payload.get("continuum_prior_kv_evicted") is True
            and queue_wait_ms is not None
        ):
            controller.observe_evicted_queue_wait(queue_wait_ms)
        if turn_index + 1 < trace.total_turns:
            await asyncio.sleep(tool_duration_ms / 1000.0)
            if controller is not None:
                controller.observe_tool_duration(tool_name, tool_duration_ms)
            context = (
                prompt
                + "\nAssistant action: deterministic replay action."
                + f"\nTool {tool_name} result: completed in {tool_duration_ms:.1f} ms."
            )
    return {
        "program_id": trace.program_id,
        "program_order": trace.program_order,
        "source_index": trace.source_index,
        "arrival_offset_ms": round(trace.arrival_offset_ms, 6),
        "job_completion_ms": round((time.perf_counter() - job_started) * 1000.0, 6),
        "requests": requests,
    }


def _diagnostic_summary(
    requests: list[dict[str, Any]],
    final_stats: dict[str, Any] | None,
) -> dict[str, Any]:
    stats = final_stats or {}
    initial_queue_ms = [
        float(request["initial_queue_wait_ms"])
        for request in requests
        if request.get("initial_queue_wait_ms") is not None
    ]
    preemption_ms = [
        float(request.get("preemption_stall_ms", 0.0)) for request in requests
    ]
    scheduler_wait_ms = [
        float(request.get("scheduler_wait_ms", 0.0)) for request in requests
    ]
    post_schedule_ms = [
        float(request.get("post_first_schedule_wall_ms", 0.0)) for request in requests
    ]
    preempted = [
        request for request in requests if int(request.get("preemption_count", 0))
    ]
    pinned_block_ms = float(stats.get("pinned_block_ms", 0.0))
    reuse_pinned_block_ms = float(stats.get("reuse_pinned_block_ms", 0.0))
    useful_reuse_tokens = sum(
        int(request.get("cached_tokens", 0))
        for request in requests
        if request.get("prior_kv_outcome") == "reused"
    )
    recomputed_by_outcome = {
        outcome: sum(
            int(request.get("recomputed_prior_tokens", 0))
            for request in requests
            if request.get("prior_kv_outcome") == outcome
        )
        for outcome in ("expired", "forced", "pressure", "replaced")
    }
    prefill_ms_by_outcome = {
        outcome: round(
            sum(
                float(request.get("prefill_ms") or 0.0)
                for request in requests
                if request.get("prior_kv_outcome") == outcome
            ),
            6,
        )
        for outcome in ("expired", "forced", "pressure", "replaced")
    }
    return {
        "pin": {
            "pinned_block_ms": round(pinned_block_ms, 6),
            "reuse_pinned_block_ms": round(reuse_pinned_block_ms, 6),
            "wasted_pinned_block_ms": round(
                max(0.0, pinned_block_ms - reuse_pinned_block_ms),
                6,
            ),
            "wasted_pinned_block_ms_fraction": round(
                max(0.0, pinned_block_ms - reuse_pinned_block_ms)
                / max(1e-9, pinned_block_ms),
                6,
            ),
            "useful_reuse_tokens": useful_reuse_tokens,
            "useful_reuse_tokens_per_pinned_block_second": round(
                useful_reuse_tokens / max(1e-9, pinned_block_ms / 1000.0),
                6,
            ),
            "pin_reuse_rate": round(
                int(stats.get("reuse_unpins", 0))
                / max(1, int(stats.get("pin_events", 0))),
                6,
            ),
        },
        "recompute": {
            "tokens_by_release_outcome": recomputed_by_outcome,
            "tokens_after_forced_or_pressure": (
                recomputed_by_outcome["forced"] + recomputed_by_outcome["pressure"]
            ),
            "prefill_ms_by_release_outcome": prefill_ms_by_outcome,
        },
        "queue": {
            "initial_queue_wait_ms_mean": (
                round(statistics.fmean(initial_queue_ms), 6)
                if initial_queue_ms
                else None
            ),
            "initial_queue_wait_ms_p95": (
                round(_percentile(initial_queue_ms, 0.95) or 0.0, 6)
                if initial_queue_ms
                else None
            ),
            "preemption_count": sum(
                int(request.get("preemption_count", 0)) for request in requests
            ),
            "preempted_requests": len(preempted),
            "preemption_stall_ms_total": round(sum(preemption_ms), 6),
            "preemption_stall_ms_mean_preempted": (
                round(
                    statistics.fmean(
                        float(request.get("preemption_stall_ms", 0.0))
                        for request in preempted
                    ),
                    6,
                )
                if preempted
                else 0.0
            ),
            "scheduler_wait_ms_mean": round(
                statistics.fmean(scheduler_wait_ms),
                6,
            ),
            "post_first_schedule_wall_ms_mean": round(
                statistics.fmean(post_schedule_ms),
                6,
            ),
        },
    }


def _summarize_phase(programs: list[dict[str, Any]], wall_ms: float) -> dict[str, Any]:
    requests = [request for program in programs for request in program["requests"]]
    job_ms = [float(program["job_completion_ms"]) for program in programs]
    request_ms = [float(request["wall_ms"]) for request in requests]
    queue_ms = [
        float(request["queue_wait_ms"])
        for request in requests
        if request["queue_wait_ms"] is not None
    ]
    total_prompt = sum(int(request["prompt_tokens"]) for request in requests)
    total_cached = sum(int(request["cached_tokens"]) for request in requests)
    ttl_values = [float(request["ttl_ms"]) for request in requests]
    prior_kv_outcomes = Counter(
        str(request["prior_kv_outcome"])
        for request in requests
        if request.get("prior_kv_outcome") is not None
    )
    final_stats = next(
        (
            request["continuum_stats"]
            for request in reversed(requests)
            if request.get("continuum_stats") is not None
        ),
        None,
    )
    return {
        "programs": len(programs),
        "requests": len(requests),
        "phase_wall_ms": round(wall_ms, 6),
        "jobs_per_second": round(len(programs) / max(1e-9, wall_ms / 1000.0), 6),
        "steps_per_minute": round(len(requests) / max(1e-9, wall_ms / 60000.0), 6),
        "job_completion_ms_mean": round(statistics.fmean(job_ms), 6),
        "job_completion_ms_p50": round(_percentile(job_ms, 0.50) or 0.0, 6),
        "job_completion_ms_p95": round(_percentile(job_ms, 0.95) or 0.0, 6),
        "request_wall_ms_mean": round(statistics.fmean(request_ms), 6),
        "queue_wait_samples": len(queue_ms),
        "queue_wait_ms_mean": (
            round(statistics.fmean(queue_ms), 6) if queue_ms else None
        ),
        "queue_wait_ms_p95": (
            round(_percentile(queue_ms, 0.95) or 0.0, 6) if queue_ms else None
        ),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "total_computed_tokens": total_prompt - total_cached,
        "cache_hit_ratio": round(total_cached / max(1, total_prompt), 6),
        "ttl_ms_mean": round(statistics.fmean(ttl_values), 6),
        "ttl_positive_requests": sum(value > 0 for value in ttl_values),
        "prior_kv_outcomes": dict(sorted(prior_kv_outcomes.items())),
        "continuum_stats": final_stats,
        "diagnostics": _diagnostic_summary(requests, final_stats),
    }


def _continuum_config(args: argparse.Namespace) -> ContinuumTTLConfig:
    return ContinuumTTLConfig(
        history_threshold=args.history_threshold,
        history_window=args.history_window,
        cold_start_tool_ms=args.tool_mean_ms,
        max_ttl_ms=args.max_ttl_ms,
        min_natural_prefix_eviction_probability=(
            getattr(args, "min_natural_prefix_eviction_probability", 0.5)
        ),
    )


def _load_history_state(path_value: str | None) -> dict[str, Any] | None:
    if not path_value:
        return None
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Continuum history file does not exist: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("Continuum history file must contain a JSON object")
    return state


def _seed_controller(
    controller: ContinuumTTLController,
    *,
    history_state: dict[str, Any] | None,
    warmup_observations: tuple[ToolHistoryObservation, ...],
    queue_wait_observations: tuple[float, ...],
) -> dict[str, Any]:
    if history_state is not None:
        controller.load_state(history_state)
    input_summary = controller.history_summary()
    for observation in warmup_observations:
        controller.observe_tool_duration(
            observation.tool_name,
            observation.duration_ms,
        )
    for queue_wait_ms in queue_wait_observations:
        controller.observe_evicted_queue_wait(queue_wait_ms)
    return {
        "input": input_summary,
        "after_warmup": controller.history_summary(),
        "warmup_observations": len(warmup_observations),
        "queue_wait_observations": len(queue_wait_observations),
        "warmup_source_indices": sorted(
            {observation.source_index for observation in warmup_observations}
        ),
    }


def _queue_wait_observations(phase: dict[str, Any]) -> tuple[float, ...]:
    return tuple(
        float(request["queue_wait_ms"])
        for program in phase["program_results"]
        for request in program["requests"]
        if request.get("prior_kv_evicted") is True
        and request.get("queue_wait_ms") is not None
    )


def _natural_prefix_calibration(phase: dict[str, Any]) -> dict[str, Any]:
    retention_fractions = []
    for program in phase["program_results"]:
        requests = program["requests"]
        for previous, continuation in zip(requests, requests[1:]):
            previous_prompt_tokens = max(1, int(previous["prompt_tokens"]))
            cached_tokens = max(0, int(continuation["cached_tokens"]))
            retention_fractions.append(min(1.0, cached_tokens / previous_prompt_tokens))
    retention = statistics.fmean(retention_fractions) if retention_fractions else 0.0
    return {
        "samples": len(retention_fractions),
        "retention_fraction_mean": round(retention, 6),
        "eviction_probability": round(1.0 - retention, 6),
    }


def _write_history_state(
    path_value: str | None,
    state: dict[str, Any],
) -> str | None:
    if not path_value:
        return None
    path = Path(path_value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)
    return str(path)


def _resolve_static_ttl(
    *,
    args: argparse.Namespace,
    prefill_cost_model: PrefillCostModel,
) -> tuple[float, dict[str, Any]]:
    if args.static_ttl_mode == "fixed":
        return max(0.0, args.static_ttl_ms), {
            "mode": "fixed",
            "configured_ttl_ms": max(0.0, args.static_ttl_ms),
        }
    reference_tokens = (
        args.static_ttl_reference_tokens
        if args.static_ttl_reference_tokens > 0
        else args.base_prompt_tokens
    )
    controller = ContinuumTTLController(_continuum_config(args))
    ttl_ms, decision = controller.select_ttl_ms(
        tool_name="__cold_start__",
        prefill_reload_ms=prefill_cost_model.estimate_ms(reference_tokens),
        memoryfulness=1.0,
    )
    return ttl_ms, {
        "mode": "cost_model",
        "reference_tokens": reference_tokens,
        "decision": decision,
    }


async def _run_phase(
    *,
    phase: str,
    args: argparse.Namespace,
    traces: tuple[ProgramTrace, ...],
    tokenizer: Any,
    memoryfulness: float,
    prefill_cost_model: PrefillCostModel | None,
    ttl_benefit_cost_model: PrefillCostModel | None,
    ttl_benefit_cost_source: str,
    history_state: dict[str, Any] | None,
    warmup_observations: tuple[ToolHistoryObservation, ...],
    queue_wait_observations: tuple[float, ...],
    natural_prefix_eviction_probability: float,
    trace_file: Path,
) -> tuple[dict[str, Any], PrefillCostModel]:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    current_adapter = None
    if args.vllm_api_profile == "current":
        from offload.integrations.vllm_current_continuum import (
            CurrentVLLMContinuumAdapter,
        )

        current_adapter = CurrentVLLMContinuumAdapter(block_size=16)

    if trace_file.exists():
        trace_file.unlink()
    continuum_enabled = phase != "vanilla_vllm"
    if phase in OFFLOAD_PHASES and args.vllm_api_profile != "current":
        raise ValueError("native TTL offload phases require current vLLM")
    engine_kwargs: dict[str, Any] = dict(
        model=args.model,
        tokenizer=args.tokenizer,
        trust_remote_code=True,
        dtype=args.dtype,
        load_format=args.load_format,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        num_gpu_blocks_override=args.num_gpu_blocks_override,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=True,
        disable_hybrid_kv_cache_manager=True,
        disable_log_stats=True,
        scheduling_policy="priority" if continuum_enabled else "fcfs",
        scheduler_cls=(
            "offload.integrations.vllm_current_continuum.CurrentVLLMContinuumScheduler"
            if continuum_enabled and args.vllm_api_profile == "current"
            else (
                "offload.integrations.vllm010_continuum.ContinuumScheduler"
                if continuum_enabled
                else "vllm.v1.core.sched.scheduler.Scheduler"
            )
        ),
        enable_log_requests=False,
    )
    if phase in OFFLOAD_PHASES:
        engine_kwargs["kv_offloading_size"] = args.kv_offloading_size
    engine_args = AsyncEngineArgs(**engine_kwargs)
    engine = AsyncLLM.from_engine_args(engine_args)
    adaptive_controller_enabled = (
        phase in ADAPTIVE_PHASES
        and natural_prefix_eviction_probability
        >= args.min_natural_prefix_eviction_probability
    )
    controller = (
        ContinuumTTLController(_continuum_config(args))
        if adaptive_controller_enabled
        else None
    )
    prefill_profile: list[dict[str, Any]] = []
    history_lifecycle: dict[str, Any] | None = None
    history_output_path: str | None = None
    phase_started = 0.0
    kv_cache_snapshot: dict[str, Any] | None = None
    try:
        if prefill_cost_model is None and args.prefill_ms_per_token > 0:
            prefill_cost_model = PrefillCostModel.from_ms_per_token(
                args.prefill_ms_per_token
            )
        if args.prefill_ms_per_token <= 0:
            prefill_profile = await _profile_prefill(
                engine=engine,
                sampling_params_cls=SamplingParams,
                tokenizer=tokenizer,
                traces=traces,
                token_sizes=prefill_profile_token_sizes(
                    args.prefill_profile_tokens,
                    args.max_model_len - args.output_tokens,
                ),
                warmup_runs=args.prefill_profile_warmup_runs,
                repeats=args.prefill_profile_repeats,
            )
            if prefill_cost_model is None:
                prefill_cost_model = PrefillCostModel.from_profile_samples(
                    prefill_profile,
                    fit_mode=args.prefill_profile_fit,
                )
        selected_benefit_cost_model = ttl_benefit_cost_model or prefill_cost_model
        resolved_static_ttl_ms, static_ttl_resolution = _resolve_static_ttl(
            args=args,
            prefill_cost_model=selected_benefit_cost_model,
        )
        if controller is not None:
            history_lifecycle = _seed_controller(
                controller,
                history_state=history_state,
                warmup_observations=warmup_observations,
                queue_wait_observations=queue_wait_observations,
            )
        phase_started = time.perf_counter()
        programs = await asyncio.gather(
            *(
                _run_program(
                    trace=trace,
                    phase=phase,
                    engine=engine,
                    sampling_params_cls=SamplingParams,
                    tokenizer=tokenizer,
                    controller=controller,
                    memoryfulness=memoryfulness,
                    natural_prefix_eviction_probability=(
                        natural_prefix_eviction_probability
                    ),
                    ttl_benefit_cost_model=selected_benefit_cost_model,
                    ttl_benefit_cost_source=ttl_benefit_cost_source,
                    resolved_static_ttl_ms=resolved_static_ttl_ms,
                    max_prompt_tokens=args.max_model_len - args.output_tokens,
                    output_tokens=args.output_tokens,
                    pin_headroom_fraction=args.pin_headroom_fraction,
                    trace_file=trace_file,
                    phase_started=phase_started,
                    current_adapter=current_adapter,
                )
                for trace in traces
            )
        )
        if controller is not None:
            assert history_lifecycle is not None
            history_lifecycle["after_measurement"] = controller.history_summary()
            history_output_path = _write_history_state(
                args.history_output,
                controller.export_state(),
            )
        if args.vllm_api_profile == "current":
            kv_cache_snapshot = await engine.get_kv_cache_snapshot()
    finally:
        engine.shutdown()
        del engine
        gc.collect()
    wall_ms = (time.perf_counter() - phase_started) * 1000.0
    native_transfer = (
        _native_transfer_summary(trace_file) if phase in OFFLOAD_PHASES else None
    )
    return (
        {
            "name": phase,
            "summary": _summarize_phase(programs, wall_ms),
            "program_results": programs,
            "trace_file": str(trace_file),
            "prefill_profile": prefill_profile,
            "prefill_cost_model": prefill_cost_model.to_dict(),
            "ttl_benefit_cost_model": selected_benefit_cost_model.to_dict(),
            "ttl_benefit_cost_source": ttl_benefit_cost_source,
            "resolved_static_ttl_ms": round(resolved_static_ttl_ms, 6),
            "static_ttl_resolution": static_ttl_resolution,
            "history_lifecycle": history_lifecycle,
            "history_output": history_output_path,
            "adaptive_controller_enabled": adaptive_controller_enabled,
            "natural_prefix_eviction_probability": round(
                natural_prefix_eviction_probability,
                6,
            ),
            "kv_cache_snapshot": kv_cache_snapshot,
            "native_transfer": native_transfer,
        },
        prefill_cost_model,
    )


def _comparisons(phases: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {phase["name"]: phase["summary"] for phase in phases}
    baseline = by_name.get("vanilla_vllm")
    comparisons = {}
    if baseline is not None:
        for name, summary in by_name.items():
            if name == "vanilla_vllm":
                continue
            comparisons[f"{name}_vs_vanilla"] = {
                "job_completion_speedup": round(
                    baseline["job_completion_ms_mean"]
                    / max(1e-9, summary["job_completion_ms_mean"]),
                    6,
                ),
                "p95_job_completion_speedup": round(
                    baseline["job_completion_ms_p95"]
                    / max(1e-9, summary["job_completion_ms_p95"]),
                    6,
                ),
                "steps_per_minute_speedup": round(
                    summary["steps_per_minute"]
                    / max(1e-9, baseline["steps_per_minute"]),
                    6,
                ),
                "cache_hit_ratio_delta": round(
                    summary["cache_hit_ratio"] - baseline["cache_hit_ratio"],
                    6,
                ),
                "queue_wait_ms_delta": (
                    round(
                        summary["queue_wait_ms_mean"] - baseline["queue_wait_ms_mean"],
                        6,
                    )
                    if summary["queue_wait_ms_mean"] is not None
                    and baseline["queue_wait_ms_mean"] is not None
                    else None
                ),
            }
    program_fcfs = by_name.get("program_fcfs")
    if program_fcfs is not None:
        for name in (
            "static_ttl",
            "adaptive_ttl",
            "program_fcfs_offload",
            "static_ttl_offload",
            "adaptive_ttl_offload",
        ):
            summary = by_name.get(name)
            if summary is None:
                continue
            comparisons[f"{name}_vs_program_fcfs"] = {
                "job_completion_speedup": round(
                    program_fcfs["job_completion_ms_mean"]
                    / max(1e-9, summary["job_completion_ms_mean"]),
                    6,
                ),
                "p95_job_completion_speedup": round(
                    program_fcfs["job_completion_ms_p95"]
                    / max(1e-9, summary["job_completion_ms_p95"]),
                    6,
                ),
                "steps_per_minute_speedup": round(
                    summary["steps_per_minute"]
                    / max(1e-9, program_fcfs["steps_per_minute"]),
                    6,
                ),
                "cache_hit_ratio_delta": round(
                    summary["cache_hit_ratio"] - program_fcfs["cache_hit_ratio"],
                    6,
                ),
                "queue_wait_ms_delta": (
                    round(
                        summary["queue_wait_ms_mean"]
                        - program_fcfs["queue_wait_ms_mean"],
                        6,
                    )
                    if summary["queue_wait_ms_mean"] is not None
                    and program_fcfs["queue_wait_ms_mean"] is not None
                    else None
                ),
            }
    native_reference = by_name.get("program_fcfs_offload")
    if native_reference is not None:
        for name in ("static_ttl_offload", "adaptive_ttl_offload"):
            summary = by_name.get(name)
            if summary is None:
                continue
            comparisons[f"{name}_vs_program_fcfs_offload"] = {
                "job_completion_speedup": round(
                    native_reference["job_completion_ms_mean"]
                    / max(1e-9, summary["job_completion_ms_mean"]),
                    6,
                ),
                "p95_job_completion_speedup": round(
                    native_reference["job_completion_ms_p95"]
                    / max(1e-9, summary["job_completion_ms_p95"]),
                    6,
                ),
                "steps_per_minute_speedup": round(
                    summary["steps_per_minute"]
                    / max(1e-9, native_reference["steps_per_minute"]),
                    6,
                ),
                "cache_hit_ratio_delta": round(
                    summary["cache_hit_ratio"] - native_reference["cache_hit_ratio"],
                    6,
                ),
            }
    return comparisons


def _environment_summary() -> dict[str, Any]:
    import torch
    import vllm

    gpu_name = None
    gpu_memory_bytes = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu_name = properties.name
        gpu_memory_bytes = int(properties.total_memory)
    vllm_module_file = str(Path(vllm.__file__).resolve())
    vllm_repo = Path(vllm_module_file).parent.parent
    try:
        vllm_git_commit = subprocess.run(
            ["git", "-C", str(vllm_repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        vllm_git_commit = None
    return {
        "python_version": platform.python_version(),
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "gpu_memory_bytes": gpu_memory_bytes,
        "vllm_module_file": vllm_module_file,
        "vllm_git_commit": vllm_git_commit,
    }


def _needs_independent_native_reload_calibration(
    args: argparse.Namespace,
    phases: tuple[str, ...],
) -> bool:
    return (
        getattr(args, "phase_order", "fixed") == "randomized"
        and args.offload_reload_cost_source == "native_reference"
        and bool(set(phases) & TTL_OFFLOAD_PHASES)
    )


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    validate_args(args)
    requested_phases = selected_phases(args.phases)
    phase_order = build_phase_order(
        requested_phases,
        mode=getattr(args, "phase_order", "fixed"),
        workload_seed=args.seed,
        order_seed=getattr(args, "phase_order_seed", 0),
    )
    phases_to_run = phase_order.execution_order
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    traces = build_program_traces(
        data_dir=Path(args.data_dir),
        tokenizer=tokenizer,
        program_count=args.program_count,
        turns=args.turns,
        arrival_rate_jps=args.arrival_rate_jps,
        tool_mean_ms=args.tool_mean_ms,
        tool_cv=args.tool_cv,
        base_prompt_tokens=args.base_prompt_tokens,
        turn_prompt_tokens=args.turn_prompt_tokens,
        seed=args.seed,
        dataset_kind=args.dataset_kind,
    )
    memoryfulness = estimate_memoryfulness(traces)
    history_state = _load_history_state(args.history_input)
    warmup_observations = (
        build_history_observations(
            data_dir=Path(args.data_dir),
            program_count=args.warmup_program_count,
            turns=args.turns,
            tool_mean_ms=args.tool_mean_ms,
            tool_cv=args.tool_cv,
            seed=args.warmup_seed,
            dataset_kind=args.dataset_kind,
            excluded_source_indices={trace.source_index for trace in traces},
        )
        if set(phases_to_run) & ADAPTIVE_PHASES
        else ()
    )
    queue_wait_calibration_traces = (
        build_program_traces(
            data_dir=Path(args.data_dir),
            tokenizer=tokenizer,
            program_count=args.queue_wait_calibration_program_count,
            turns=args.turns,
            arrival_rate_jps=args.arrival_rate_jps,
            tool_mean_ms=args.tool_mean_ms,
            tool_cv=args.tool_cv,
            base_prompt_tokens=args.base_prompt_tokens,
            turn_prompt_tokens=args.turn_prompt_tokens,
            seed=args.queue_wait_calibration_seed,
            dataset_kind=args.dataset_kind,
            excluded_source_indices={trace.source_index for trace in traces},
            allow_record_reuse=True,
            program_id_namespace="calibration-",
        )
        if set(phases_to_run) & ADAPTIVE_PHASES
        and args.queue_wait_calibration_program_count > 0
        else ()
    )
    output_path = Path(args.output).resolve()
    trace_dir = output_path.parent / f"{output_path.stem}_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    phase_results: list[dict[str, Any]] = []
    prefill_cost_model = (
        PrefillCostModel.from_ms_per_token(args.prefill_ms_per_token)
        if args.prefill_ms_per_token > 0
        else None
    )
    queue_wait_values: tuple[float, ...] = ()
    queue_wait_calibration: dict[str, Any] | None = None
    natural_prefix_eviction_probability = 1.0
    native_reload_cost_model: PrefillCostModel | None = None
    native_reload_calibration: dict[str, Any] = {
        "available": False,
        "reason": "program_fcfs_offload has not completed",
    }
    if queue_wait_calibration_traces:
        calibration_phase, prefill_cost_model = await _run_phase(
            phase="program_fcfs",
            args=args,
            traces=queue_wait_calibration_traces,
            tokenizer=tokenizer,
            memoryfulness=estimate_memoryfulness(queue_wait_calibration_traces),
            prefill_cost_model=prefill_cost_model,
            ttl_benefit_cost_model=None,
            ttl_benefit_cost_source="prefill_recompute_profile",
            history_state=None,
            warmup_observations=(),
            queue_wait_observations=(),
            natural_prefix_eviction_probability=1.0,
            trace_file=trace_dir / "queue_wait_calibration.jsonl",
        )
        queue_wait_values = _queue_wait_observations(calibration_phase)
        natural_prefix_calibration = _natural_prefix_calibration(calibration_phase)
        natural_prefix_eviction_probability = float(
            natural_prefix_calibration["eviction_probability"]
        )
        queue_wait_calibration = {
            "programs": len(queue_wait_calibration_traces),
            "requests": len(queue_wait_calibration_traces) * args.turns,
            "source_indices": sorted(
                {trace.source_index for trace in queue_wait_calibration_traces}
            ),
            "queue_wait_samples": len(queue_wait_values),
            "queue_wait_ms_mean": (
                round(statistics.fmean(queue_wait_values), 6)
                if queue_wait_values
                else None
            ),
            "queue_wait_ms_p95": (
                round(_percentile(list(queue_wait_values), 0.95) or 0.0, 6)
                if queue_wait_values
                else None
            ),
            "natural_prefix": natural_prefix_calibration,
            "summary": calibration_phase["summary"],
            "trace_file": calibration_phase["trace_file"],
            "prefill_profile": calibration_phase["prefill_profile"],
        }
    independent_native_reload_calibration = (
        _needs_independent_native_reload_calibration(args, phases_to_run)
    )
    if independent_native_reload_calibration:
        calibration_trace_file = (
            trace_dir / "native_reference_calibration_program_fcfs_offload.jsonl"
        )
        calibration_phase, prefill_cost_model = await _run_phase(
            phase="program_fcfs_offload",
            args=args,
            traces=traces,
            tokenizer=tokenizer,
            memoryfulness=memoryfulness,
            prefill_cost_model=prefill_cost_model,
            ttl_benefit_cost_model=None,
            ttl_benefit_cost_source="prefill_recompute_profile",
            history_state=None,
            warmup_observations=(),
            queue_wait_observations=(),
            natural_prefix_eviction_probability=1.0,
            trace_file=calibration_trace_file,
        )
        native_reload_cost_model, calibration_model = _native_reload_cost_model(
            calibration_phase.get("native_transfer"),
            block_size=16,
            multiplier=args.native_reload_cost_multiplier,
        )
        native_reload_calibration = {
            **calibration_model,
            "calibration_mode": "independent_pre_measurement",
            "phase": "program_fcfs_offload",
            "included_in_phase_results": False,
            "trace_file": calibration_phase["trace_file"],
            "summary": calibration_phase["summary"],
            "native_transfer": calibration_phase.get("native_transfer"),
        }
    for phase_name in phases_to_run:
        ttl_benefit_cost_model = None
        ttl_benefit_cost_source = "prefill_recompute_profile"
        if (
            phase_name in OFFLOAD_PHASES
            and args.offload_reload_cost_source == "native_reference"
        ):
            if native_reload_cost_model is not None:
                ttl_benefit_cost_model = native_reload_cost_model
                ttl_benefit_cost_source = "native_request_path_reference"
            elif phase_name != "program_fcfs_offload":
                ttl_benefit_cost_source = "prefill_fallback_no_native_reference"
        phase, prefill_cost_model = await _run_phase(
            phase=phase_name,
            args=args,
            traces=traces,
            tokenizer=tokenizer,
            memoryfulness=memoryfulness,
            prefill_cost_model=prefill_cost_model,
            ttl_benefit_cost_model=ttl_benefit_cost_model,
            ttl_benefit_cost_source=ttl_benefit_cost_source,
            history_state=history_state,
            warmup_observations=warmup_observations,
            queue_wait_observations=queue_wait_values,
            natural_prefix_eviction_probability=(natural_prefix_eviction_probability),
            trace_file=trace_dir / f"{phase_name}.jsonl",
        )
        phase_results.append(phase)
        if (
            phase_name == "program_fcfs_offload"
            and not independent_native_reload_calibration
        ):
            native_reload_cost_model, calibration_model = _native_reload_cost_model(
                phase.get("native_transfer"),
                block_size=16,
                multiplier=args.native_reload_cost_multiplier,
            )
            native_reload_calibration = {
                **calibration_model,
                "calibration_mode": "measured_phase",
                "phase": phase_name,
                "included_in_phase_results": True,
                "trace_file": phase["trace_file"],
            }
    assert prefill_cost_model is not None
    result = {
        "schema_version": "continuum_ttl_reproduction_v3",
        "diagnostics_schema_version": "continuum_diagnostics_v1",
        "ttl_policy_version": "continuum_ttl_v3_natural_retention_bypass",
        "measurement_protocol_version": "continuum_phase_order_v4",
        "paper": "Continuum (arXiv:2511.02230v6)",
        "environment": _environment_summary(),
        "model": args.model,
        "data_dir": str(Path(args.data_dir).resolve()),
        "config": vars(args),
        "phase_order": phase_order.to_dict(),
        "methodology": {
            "arrival_process": "deterministic-seed Poisson replay",
            "program_prompts": (
                "Agentrix SWE-Bench Verified task records"
                if args.dataset_kind == "swebench"
                else "Agentrix AgencyBench records"
            ),
            "tool_names": (
                "staged software-repair tools derived from the SWE-Bench task schema"
                if args.dataset_kind == "swebench"
                else "derived from Agentrix subtask text"
            ),
            "tool_latency": "deterministic-seed lognormal replay with real async sleep",
            "tool_latency_trace_source": (
                "synthetic; Agentrix has no measured tool timing trace"
            ),
            "prefill_profile": (
                "identical per-engine serial no-contention context-length curve "
                "with prefix-cache reset between samples and before measurement"
            ),
            "history_warmup": (
                "calibration-only Agentrix records excluded from measured programs"
            ),
            "queue_wait_calibration": (
                "independent program-FCFS replay over calibration-only Agentrix "
                "records before all measured phases, excluded from measured "
                "phase summaries"
            ),
            "natural_prefix_calibration": (
                "continuation cached-prefix fraction from the independent "
                "program-FCFS replay gates TTL admission"
            ),
            "prefix_caching": True,
            "cpu_kv_offload": bool(set(phases_to_run) & OFFLOAD_PHASES),
            "cpu_kv_offload_pin_memory": (
                os.environ.get(
                    "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "0"
                )
                != "1"
            ),
            "offload_reload_cost": (
                "independent pre-measurement connector-only request-path load "
                "spans for randomized native-reference runs; measured reference "
                "phase spans for fixed-order runs"
            ),
            "native_reload_cost_multiplier": args.native_reload_cost_multiplier,
            "forkattention": False,
            "claim_boundary": (
                "single-GPU mechanism reproduction; absolute values are not "
                "directly comparable with the paper's hardware and workloads"
            ),
        },
        "workload": {
            "dataset_kind": args.dataset_kind,
            "programs": len(traces),
            "turns_per_program": args.turns,
            "requests": len(traces) * args.turns,
            "arrival_rate_jps": args.arrival_rate_jps,
            "memoryfulness": round(memoryfulness, 6),
            "prefill_cost_model": prefill_cost_model.to_dict(),
            "native_reload_cost_model": (
                native_reload_cost_model.to_dict()
                if native_reload_cost_model is not None
                else None
            ),
            "source_indices": [trace.source_index for trace in traces],
            "warmup_programs": (
                args.warmup_program_count if set(phases_to_run) & ADAPTIVE_PHASES else 0
            ),
            "warmup_observations": len(warmup_observations),
            "warmup_source_indices": sorted(
                {observation.source_index for observation in warmup_observations}
            ),
            "queue_wait_calibration_programs": len(queue_wait_calibration_traces),
        },
        "calibration": {
            "queue_wait": queue_wait_calibration,
            "native_reload": native_reload_calibration,
        },
        "phases": phase_results,
        "comparisons": _comparisons(phase_results),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return result


def main() -> None:
    args = parse_args()
    result = asyncio.run(run(args))
    print(
        json.dumps(
            {
                "output": str(Path(args.output).resolve()),
                "workload": result["workload"],
                "summaries": {
                    phase["name"]: phase["summary"] for phase in result["phases"]
                },
                "comparisons": result["comparisons"],
            },
            indent=2,
            sort_keys=True,
        )
    )
