"""Measure whether real workflow concurrency amplifies frozen TTL value."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import time
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1f_physical_ttl_value import (
    _kv_params,
    _make_exact_tokens,
    _timed_generate,
    _ttl_delta,
)
from ml_ttl.e1h_workflow_holdout import HoldoutEvent, _run_search, _targets_for
from ml_ttl.e1o_gated_physical_canary import (
    ARMS,
    _scenario_runtime,
    load_events,
    policy_ttls,
)
from ml_ttl.e1q_immediate_handoff_canary import select_workflows

CONFIG_SCHEMA = "ml_ttl_e1s_concurrency_canary_config_v1"
RESULT_SCHEMA = "ml_ttl_e1s_concurrency_canary_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    overlay = json.loads(path.read_text(encoding="utf-8"))
    if overlay.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1s config schema")
    base_path = Path(overlay["base_canary_config_path"])
    config = json.loads(base_path.read_text(encoding="utf-8"))
    config.update({
        "schema_version": CONFIG_SCHEMA,
        "experiment_id": overlay["experiment_id"],
        "run_id": overlay["run_id"],
        "mode": overlay["mode"],
        "statistics": overlay["statistics"],
        "gates": overlay["gates"],
        "claim_boundary": overlay["claim_boundary"],
        "base_canary_config_path": str(base_path),
    })
    config["engine"] = {**config["engine"], **overlay["engine_overrides"]}
    config["measurement"] = {
        **config["measurement"], **overlay["measurement_overrides"]
    }
    config["inputs"] = dict(config["inputs"])
    config["inputs"]["frozen_files"] = {
        **config["inputs"]["frozen_files"],
        **overlay["additional_frozen_files"],
    }
    if config["mode"] != "multi_workflow_concurrency_canary":
        raise ValueError("E1s mode changed")
    measurement = config["measurement"]
    levels = tuple(int(value) for value in measurement["concurrency_levels"])
    repeats = int(measurement["repeats"])
    workflows = int(measurement["expected_workflows"])
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1s arm vocabulary changed")
    if levels != (1, 2, 4):
        raise ValueError("E1s concurrency levels changed")
    if repeats != 3 or workflows != 6:
        raise ValueError("E1s requires three repeats and six workflows")
    if int(measurement["expected_sessions"]) != repeats * len(levels) * len(ARMS):
        raise ValueError("E1s session count changed")
    expected_runs = int(measurement["expected_sessions"]) * workflows
    if int(measurement["expected_workflow_runs"]) != expected_runs:
        raise ValueError("E1s workflow-run count changed")
    if int(config["engine"]["max_num_seqs"]) != 4:
        raise ValueError("E1s requires max_num_seqs=4")
    if measurement.get("pressure_tokens"):
        raise ValueError("E1s uses real workflows instead of synthetic pressure")
    return config


def e1s_arm_order(concurrency_index: int, repeat_index: int) -> tuple[str, ...]:
    shift = (concurrency_index + repeat_index) % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


def e1s_workflow_order(
    workflows: list[dict[str, Any]], concurrency_index: int, repeat_index: int,
) -> list[dict[str, Any]]:
    shift = (2 * repeat_index + concurrency_index) % len(workflows)
    return workflows[shift:] + workflows[:shift]


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _max_overlap(rows: list[dict[str, Any]]) -> int:
    points: list[tuple[float, int]] = []
    for row in rows:
        points.append((float(row["start_offset_ms"]), 1))
        points.append((float(row["cleanup_offset_ms"]), -1))
    active = maximum = 0
    for _, delta in sorted(points, key=lambda item: (item[0], item[1])):
        active += delta
        maximum = max(maximum, active)
    return maximum


def arrival_claim_accounting_is_bounded(
    sessions: Iterable[dict[str, Any]],
) -> bool:
    """Check claim accounting without treating deadline expiry as a leak."""

    return all(
        0 <= int(agent["arrival_claim_released_blocks"])
        <= int(agent["arrival_claimed_blocks"])
        for session in sessions
        for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
    )


async def collect_gpu_sessions(
    config: dict[str, Any], workflows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the selected Python environment")
    model = config["model"]
    engine_config = config["engine"]
    measurement = config["measurement"]
    grouped = load_events(config)
    scenarios = _scenario_runtime(config)
    executable = shutil.which("rg")
    if executable is None:
        raise RuntimeError("rg executable is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(
        model["tokenizer_path"], trust_remote_code=True
    )
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model["path"], tokenizer=model["tokenizer_path"],
        trust_remote_code=True, dtype=engine_config["dtype"],
        max_model_len=int(engine_config["max_model_len"]),
        max_num_seqs=int(engine_config["max_num_seqs"]),
        max_num_batched_tokens=int(engine_config["max_num_batched_tokens"]),
        gpu_memory_utilization=float(engine_config["gpu_memory_utilization"]),
        num_gpu_blocks_override=int(engine_config["num_gpu_blocks_override"]),
        enforce_eager=True, enable_prefix_caching=True,
        disable_hybrid_kv_cache_manager=True, disable_log_stats=True,
        enable_log_requests=False, generation_config="vllm",
        scheduling_policy="priority",
        scheduler_cls=(
            "offload.integrations.vllm_current_continuum."
            "CurrentVLLMContinuumScheduler"
        ),
        seed=int(measurement["seed"]),
    ))
    adapter = CurrentVLLMContinuumAdapter(
        block_size=int(engine_config["block_size"])
    )
    plain = SamplingParams(
        max_tokens=1, temperature=0.0, seed=int(measurement["seed"])
    )
    suffix = _make_exact_tokens(
        tokenizer, int(measurement["probe_suffix_tokens"]),
        "E1s concurrent-workflow continuation result.",
    )
    prompts: dict[str, list[list[int]]] = {}
    for spec in workflows:
        prompts[spec["workflow_id"]] = [
            _make_exact_tokens(
                tokenizer, int(event.prefix_tokens),
                f"E1s {spec['workflow_id']} agent {agent} {event.query_class}.",
            )
            for agent, event in enumerate(grouped[spec["workflow_id"]])
        ]
    sessions: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str, sampling: Any = plain):
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1s-{label}-{counter:06d}"
        )

    def continuum_sampling(
        *, program_id: str, agent: int, turn: int, prompt_tokens: int,
        ttl_ms: float, arm: str, spec: dict[str, Any],
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id, program_order=agent, turn_index=turn,
            total_turns=2, tool_name="search", ttl_ms=ttl_ms,
            mode=f"e1s_{arm}", prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0, arrival_claim_enabled=True,
            arrival_claim_max_ms=float(measurement["arrival_claim_max_ms"]),
            ttl_decision={
                "source": "e1n_frozen_reliability_gate",
                "policy": arm,
                "model_ttl_ms": ttl_ms,
                "gate_action": spec["gate_action"],
                "harm_probability": spec["harm_probability"],
                "handoff": "per_agent_load_to_immediate_tool",
                "pressure": "overlapping_real_workflows",
            },
        )
        return SamplingParams(
            max_tokens=1, temperature=0.0, seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    async def run_workflow(
        spec: dict[str, Any], arm: str, session_id: str,
        session_started_ns: int,
    ) -> dict[str, Any]:
        events = grouped[spec["workflow_id"]]
        workflow_prompts = prompts[spec["workflow_id"]]
        model_ttls = policy_ttls(spec, arm)
        workflow_started_ns = time.monotonic_ns()
        programs = [
            f"e1s-{session_id}-{spec['workflow_id']}-agent-{agent}"
            for agent in range(3)
        ]
        completion_queue: asyncio.Queue[tuple[int, Any, dict[str, Any], int]] = (
            asyncio.Queue()
        )

        async def load_then_tool(agent: int, event: HoldoutEvent) -> None:
            loaded = await generate(
                workflow_prompts[agent],
                f"load-{session_id}-{spec['workflow_id']}-a{agent}",
                continuum_sampling(
                    program_id=programs[agent], agent=agent, turn=0,
                    prompt_tokens=len(workflow_prompts[agent]),
                    ttl_ms=model_ttls[agent], arm=arm, spec=spec,
                ),
            )
            load_finish_ns = time.monotonic_ns()
            scenario_config, corpus_files = scenarios[spec["scenario_id"]]
            targets = _targets_for(
                corpus_files, event.scope_profile, event.workflow_index,
                agent, scenario_config,
            )
            loop = asyncio.get_running_loop()
            output = await loop.run_in_executor(
                None, _run_search, executable, targets, event.query_pattern,
                int(scenario_config["collection"]["rg_threads"]),
                float(scenario_config["collection"]["timeout_seconds"]),
            )
            await completion_queue.put((agent, loaded, output, load_finish_ns))

        agent_tasks = [
            asyncio.create_task(load_then_tool(agent, event))
            for agent, event in enumerate(events)
        ]
        load_results: list[Any | None] = [None, None, None]
        load_finish_ns: list[int | None] = [None, None, None]
        tool_outputs: list[dict[str, Any] | None] = [None, None, None]
        continuation_tasks: dict[int, asyncio.Task[Any]] = {}
        continuation_submit_ns: dict[int, int] = {}

        def submit_continuation(agent: int) -> None:
            if agent in continuation_tasks:
                return
            continuation_submit_ns[agent] = time.monotonic_ns()
            continuation_tasks[agent] = asyncio.create_task(generate(
                workflow_prompts[agent] + suffix,
                f"continue-{session_id}-{spec['workflow_id']}-a{agent}",
                continuum_sampling(
                    program_id=programs[agent], agent=agent, turn=1,
                    prompt_tokens=len(workflow_prompts[agent]) + len(suffix),
                    ttl_ms=0.0, arm=arm, spec=spec,
                ),
            ))

        topology = str(spec["workflow_type"])
        race_winners = [
            agent for agent, outcome in enumerate(spec["raw_outcomes"])
            if outcome == "reuse"
        ] if topology == "race" else []
        if topology == "race" and len(race_winners) > 1:
            raise RuntimeError("race template has multiple frozen winners")
        workflow_finished_ns: int | None = None
        for _ in range(3):
            agent, loaded, output, finished_ns = await completion_queue.get()
            load_results[agent] = loaded
            load_finish_ns[agent] = finished_ns
            tool_outputs[agent] = output
            if topology == "screen" and output["match_count"] > 0:
                submit_continuation(agent)
            if topology == "race" and race_winners and agent == race_winners[0]:
                if output["match_count"] <= 0:
                    raise RuntimeError("frozen race winner no longer matches")
                submit_continuation(agent)
                await continuation_tasks[agent]
                workflow_finished_ns = time.monotonic_ns()
        await asyncio.gather(*agent_tasks)
        if topology == "join":
            scenario_config, _ = scenarios[spec["scenario_id"]]
            eligible = sum(
                bool(output and output["match_count"] > 0)
                for output in tool_outputs
            )
            if eligible >= int(scenario_config["collection"]["join_quorum"]):
                for agent in range(3):
                    submit_continuation(agent)
        if continuation_tasks:
            await asyncio.gather(*continuation_tasks.values())
        if workflow_finished_ns is None:
            workflow_finished_ns = time.monotonic_ns()
        cleanup_finished_ns = time.monotonic_ns()
        continuation_results = {
            agent: task.result() for agent, task in continuation_tasks.items()
        }
        agent_rows = []
        for agent, event in enumerate(events):
            continuation = continuation_results.get(agent)
            generated = continuation[0] if continuation else None
            telemetry = _kv_params(generated) if generated is not None else {}
            cached = (
                int(generated.num_cached_tokens or 0)
                if generated is not None else None
            )
            prompt_tokens = len(workflow_prompts[agent]) + len(suffix)
            output = tool_outputs[agent]
            loaded = load_results[agent]
            loaded_ns = load_finish_ns[agent]
            if output is None or loaded is None or loaded_ns is None:
                raise RuntimeError("incomplete concurrent workflow telemetry")
            submit_ns = continuation_submit_ns.get(agent)
            agent_rows.append({
                "agent_index": agent,
                "prefix_tokens": len(workflow_prompts[agent]),
                "model_ttl_ms": model_ttls[agent],
                "selected": model_ttls[agent] > 0,
                "tool_match_count": int(output["match_count"]),
                "raw_match_count": int(event.match_count),
                "tool_wall_ms": round(float(output["tool_wall_ms"]), 6),
                "load_to_tool_start_ms": round(
                    (int(output["tool_start_ns"]) - loaded_ns) / 1_000_000.0, 6
                ),
                "load_to_continuation_submit_ms": round(
                    (submit_ns - loaded_ns) / 1_000_000.0, 6
                ) if submit_ns is not None else None,
                "continuation_requested": agent in continuation_results,
                "cached_tokens": cached,
                "computed_tokens": (
                    prompt_tokens - cached if cached is not None else None
                ),
                "ttft_ms": round(continuation[1], 6) if continuation else None,
                "queue_wait_ms": round(float(telemetry.get(
                    "continuum_queue_wait_ms", 0.0
                )), 6) if continuation else None,
                "arrival_claimed_blocks": int(telemetry.get(
                    "continuum_arrival_claimed_blocks", 0
                )),
                "arrival_claim_released_blocks": int(telemetry.get(
                    "continuum_arrival_claim_released_blocks", 0
                )),
                "prior_kv_outcome": telemetry.get("continuum_prior_kv_outcome"),
                "load_retention": _kv_params(loaded[0]).get(
                    "continuum_retention_snapshot"
                ),
            })
        return {
            "workflow_id": spec["workflow_id"],
            "scenario_id": spec["scenario_id"],
            "workflow_type": topology,
            "gate_action": spec["gate_action"],
            "harm_probability": spec["harm_probability"],
            "continuation_agents": sorted(continuation_results),
            "agents": agent_rows,
            "start_offset_ms": round(
                (workflow_started_ns - session_started_ns) / 1_000_000.0, 6
            ),
            "finish_offset_ms": round(
                (workflow_finished_ns - session_started_ns) / 1_000_000.0, 6
            ),
            "cleanup_offset_ms": round(
                (cleanup_finished_ns - session_started_ns) / 1_000_000.0, 6
            ),
            "workflow_wall_ms": round(
                (workflow_finished_ns - workflow_started_ns) / 1_000_000.0, 6
            ),
        }

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1s warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        levels = [int(value) for value in measurement["concurrency_levels"]]
        repeats = int(measurement["repeats"])
        for repeat_index in range(repeats):
            level_order = levels[repeat_index:] + levels[:repeat_index]
            for concurrency in level_order:
                concurrency_index = levels.index(concurrency)
                order = e1s_arm_order(concurrency_index, repeat_index)
                workflow_order = e1s_workflow_order(
                    workflows, concurrency_index, repeat_index
                )
                for arm_order_index, arm in enumerate(order):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-session prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    session_id = f"c{concurrency}-r{repeat_index}-{arm}"
                    session_started_ns = time.monotonic_ns()
                    workflow_rows = []
                    for offset in range(0, len(workflow_order), concurrency):
                        wave = workflow_order[offset:offset + concurrency]
                        workflow_rows.extend(await asyncio.gather(*[
                            run_workflow(
                                spec, arm, session_id, session_started_ns
                            ) for spec in wave
                        ]))
                    session_finished_ns = time.monotonic_ns()
                    after_runtime = await engine.get_kv_cache_snapshot()
                    sessions.append({
                        "session_id": session_id,
                        "arm": arm,
                        "policy": arm,
                        "repeat_index": repeat_index,
                        "concurrency": concurrency,
                        "concurrency_order": level_order,
                        "arm_order": list(order),
                        "arm_order_index": arm_order_index,
                        "workflow_order": [
                            spec["workflow_id"] for spec in workflow_order
                        ],
                        "workflow_rows": workflow_rows,
                        "realized_max_overlap": _max_overlap(workflow_rows),
                        "session_wall_ms": round(
                            (session_finished_ns - session_started_ns)
                            / 1_000_000.0, 6
                        ),
                        "throughput_workflows_per_s": round(
                            len(workflow_rows) * 1_000_000_000.0
                            / (session_finished_ns - session_started_ns), 8
                        ),
                        "ttl_delta_session": _ttl_delta(baseline, after_runtime),
                        "synthetic_pressure_requests": 0,
                    })
        if not await engine.reset_prefix_cache():
            raise RuntimeError("final prefix-cache reset failed")
        final_snapshot = await engine.get_kv_cache_snapshot()
    finally:
        engine.shutdown()
        gc.collect()
    properties = torch.cuda.get_device_properties(0)
    return sessions, {
        "python_version": platform.python_version(),
        "python_executable": os.path.realpath(os.sys.executable),
        "vllm_version": vllm.__version__,
        "vllm_module_file": str(Path(vllm.__file__).resolve()),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_memory_bytes": int(properties.total_memory),
        "final_kv_cache_snapshot": final_snapshot,
    }


def summarize_sessions(
    sessions: Iterable[dict[str, Any]], config: dict[str, Any],
) -> dict[str, Any]:
    rows = list(sessions)
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["concurrency"]), str(row["arm"]))].append(row)
    cells = {}
    for (concurrency, arm), selected in sorted(grouped.items()):
        workflows = [
            workflow for session in selected
            for workflow in session["workflow_rows"]
        ]
        jcts = [float(workflow["workflow_wall_ms"]) for workflow in workflows]
        computed = sum(
            int(agent["computed_tokens"] or 0)
            for workflow in workflows for agent in workflow["agents"]
        )
        cached = sum(
            int(agent["cached_tokens"] or 0)
            for workflow in workflows for agent in workflow["agents"]
        )
        cells[f"c{concurrency}::{arm}"] = {
            "concurrency": concurrency,
            "arm": arm,
            "sessions": len(selected),
            "workflow_runs": len(workflows),
            "session_wall_ms_mean": round(statistics.fmean(
                float(row["session_wall_ms"]) for row in selected
            ), 6),
            "throughput_workflows_per_s_mean": round(statistics.fmean(
                float(row["throughput_workflows_per_s"]) for row in selected
            ), 8),
            "workflow_jct_ms_mean": round(statistics.fmean(jcts), 6),
            "workflow_jct_ms_p95": round(_percentile(jcts, 0.95), 6),
            "computed_continuation_tokens": computed,
            "cached_continuation_tokens": cached,
            "realized_max_overlap_min": min(
                int(row["realized_max_overlap"]) for row in selected
            ),
        }
    comparisons = {}
    for concurrency in config["measurement"]["concurrency_levels"]:
        concurrency = int(concurrency)
        reference = cells[f"c{concurrency}::per_tool_value"]
        for arm in ("gated_conditional", "raw_conditional"):
            candidate = cells[f"c{concurrency}::{arm}"]
            throughput_gain = 100.0 * (
                float(candidate["throughput_workflows_per_s_mean"])
                / float(reference["throughput_workflows_per_s_mean"]) - 1.0
            )
            jct_gain = (
                float(reference["workflow_jct_ms_mean"])
                - float(candidate["workflow_jct_ms_mean"])
            )
            comparisons[f"c{concurrency}::{arm}_vs_per_tool"] = {
                "concurrency": concurrency,
                "candidate": arm,
                "throughput_gain_pct": round(throughput_gain, 6),
                "mean_jct_gain_ms": round(jct_gain, 6),
                "p95_jct_change_pct": round(100.0 * (
                    float(candidate["workflow_jct_ms_p95"])
                    / float(reference["workflow_jct_ms_p95"]) - 1.0
                ), 6),
                "computed_token_difference": (
                    int(candidate["computed_continuation_tokens"])
                    - int(reference["computed_continuation_tokens"])
                ),
            }
    claim_rows = [
        agent for session in rows for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
    ]
    claimed = sum(int(agent["arrival_claimed_blocks"]) for agent in claim_rows)
    released = sum(
        int(agent["arrival_claim_released_blocks"]) for agent in claim_rows
    )
    gated_c1 = comparisons["c1::gated_conditional_vs_per_tool"]
    gated_c4 = comparisons["c4::gated_conditional_vs_per_tool"]
    return {
        "sessions": len(rows),
        "workflow_runs": sum(len(row["workflow_rows"]) for row in rows),
        "cells": cells,
        "comparisons": comparisons,
        "primary_interaction": {
            "metric": "gated throughput gain at c4 minus gated gain at c1",
            "amplification_percentage_points": round(
                float(gated_c4["throughput_gain_pct"])
                - float(gated_c1["throughput_gain_pct"]), 6
            ),
        },
        "arrival_claim_accounting": {
            "claimed_blocks": claimed,
            "released_at_admission_blocks": released,
            "not_released_at_admission_blocks": claimed - released,
            "partial_release_events": sum(
                int(agent["arrival_claim_released_blocks"])
                < int(agent["arrival_claimed_blocks"])
                for agent in claim_rows
            ),
        },
    }


def evaluate_gates(
    summary: dict[str, Any], sessions: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
) -> dict[str, Any]:
    measurement = config["measurement"]
    workflows = set(config["selection"]["workflow_ids"])
    expected_cell_sessions = int(measurement["repeats"])
    cells = summary["cells"]
    load_to_tool = [
        float(agent["load_to_tool_start_ms"])
        for session in sessions for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
    ]
    integrity = {
        "session_count": len(sessions) == int(measurement["expected_sessions"]),
        "workflow_run_count": summary["workflow_runs"]
        == int(measurement["expected_workflow_runs"]),
        "cell_balance": all(
            int(cell["sessions"]) == expected_cell_sessions
            for cell in cells.values()
        ) and len(cells) == len(ARMS) * len(measurement["concurrency_levels"]),
        "workflow_population_complete": all(
            {row["workflow_id"] for row in session["workflow_rows"]} == workflows
            for session in sessions
        ),
        "tool_results_reproduced": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for session in sessions for workflow in session["workflow_rows"]
            for agent in workflow["agents"]
        ),
        "true_concurrency_realized": all(
            int(cell["realized_max_overlap_min"]) >= int(cell["concurrency"])
            for cell in cells.values()
        ),
        "no_synthetic_pressure": all(
            int(session["synthetic_pressure_requests"]) == 0
            for session in sessions
        ),
        "immediate_tool_start": _percentile(load_to_tool, 0.95)
        <= float(config["gates"]["max_p95_load_to_tool_start_ms"]),
        "arrival_claim_accounting_bounded": arrival_claim_accounting_is_bounded(
            sessions
        ),
        "final_protections_cleared": int((
            environment["final_kv_cache_snapshot"].get("ttl_retention") or {}
        ).get("active_protections", -1)) == 0,
    }
    comparison = summary["comparisons"][
        "c4::gated_conditional_vs_per_tool"
    ]
    amplification = float(
        summary["primary_interaction"]["amplification_percentage_points"]
    )
    signal = {
        "c4_throughput_gain": float(comparison["throughput_gain_pct"])
        >= float(config["gates"]["min_c4_throughput_gain_pct"]),
        "positive_concurrency_interaction": amplification
        >= float(config["gates"]["min_amplification_percentage_points"]),
        "computed_token_noninferiority": int(
            comparison["computed_token_difference"]
        ) <= int(config["gates"]["max_computed_token_increase"]),
        "p95_jct_guardrail": float(comparison["p95_jct_change_pct"])
        <= float(config["gates"]["max_p95_jct_increase_pct"]),
    }
    integrity_passed = all(integrity.values())
    signal_passed = all(signal.values())
    if not integrity_passed:
        status = "HOLD_RUNTIME_INTEGRITY"
    elif signal_passed:
        status = "CONCURRENCY_AMPLIFICATION_SIGNAL"
    else:
        status = "NO_CONCURRENCY_AMPLIFICATION_SIGNAL"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "signal_passed": signal_passed,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "performance_results_are_exploratory": True,
        "scope": "six_frozen_workflows_concurrency_1_2_4_single_4090",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1s" / str(config["run_id"])
    hash_checks = {}
    for name, item in config["inputs"]["frozen_files"].items():
        frozen = Path(item["path"])
        hash_checks[f"{name}_exists"] = frozen.is_file()
        hash_checks[f"{name}_hash"] = (
            frozen.is_file() and _sha256(frozen) == item["sha256"]
        )
    workflows = select_workflows(config)
    model_config_path = Path(config["model"]["path"]) / "config.json"
    checks = {
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "selected_workflows": len(workflows) == 6,
        "selected_ids_frozen": [
            row["workflow_id"] for row in workflows
        ] == config["selection"]["workflow_ids"],
        "cpu_offload_disabled": not bool(
            config["measurement"]["cpu_offload_enabled"]
        ),
        **hash_checks,
    }
    geometry = kv_geometry(
        json.loads(model_config_path.read_text()), block_size=16
    ) if model_config_path.is_file() else None
    return {
        "passed": all(checks.values()), "checks": checks,
        "selected_workflows": workflows, "kv_geometry": geometry,
        "environment": environment_probe(),
    }


def execute(
    config_path: Path, output_root: Path, command: str,
    *, source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    workflows = select_workflows(config)
    started = datetime.now(UTC)
    sessions, environment = asyncio.run(
        collect_gpu_sessions(config, workflows)
    )
    summary = summarize_sessions(sessions, config)
    decision = evaluate_gates(summary, sessions, environment, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "selected_workflows": workflows, "summary": summary,
        "decision": decision, "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "sessions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in sessions:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(
        command + "\n", encoding="utf-8"
    )
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
    sources = tuple(dict.fromkeys((
        config_path, Path(config["base_canary_config_path"]),
        *source_paths, *frozen,
    )))
    _write_json(run_dir / "hashes" / "source_manifest.json", {
        str(source): _sha256(source) for source in sources
    })
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = _sha256(artifact)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
