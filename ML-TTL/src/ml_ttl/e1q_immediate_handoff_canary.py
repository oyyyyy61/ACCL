"""Validate per-Agent immediate tool handoff before another physical TTL A/B."""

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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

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


CONFIG_SCHEMA = "ml_ttl_e1q_immediate_handoff_canary_config_v1"
RESULT_SCHEMA = "ml_ttl_e1q_immediate_handoff_canary_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1q config schema")
    required = {
        "experiment_id", "run_id", "mode", "model", "engine", "inputs",
        "measurement", "selection", "gates", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1q config keys: {missing}")
    if config["mode"] != "immediate_handoff_measurement_canary":
        raise ValueError("E1q requires immediate_handoff_measurement_canary mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if (
        int(engine["block_size"]) != 16
        or int(engine["num_gpu_blocks_override"]) != 256
        or int(engine["max_num_seqs"]) != 1
    ):
        raise ValueError("E1q engine geometry changed")
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1q arm vocabulary changed")
    if int(measurement["repeats"]) != 3:
        raise ValueError("E1q requires three arm-order rotations")
    if int(measurement["expected_workflows"]) != 6:
        raise ValueError("E1q requires six diagnostic workflows")
    if int(measurement["expected_trials"]) != 54:
        raise ValueError("E1q requires 54 physical trials")
    workflow_ids = config["selection"]["workflow_ids"]
    if len(workflow_ids) != 6 or len(set(workflow_ids)) != 6:
        raise ValueError("E1q requires six unique frozen workflow ids")
    gates = config["gates"]
    if int(gates["expected_same_action_pairs"]) != 18:
        raise ValueError("E1q requires eighteen same-action controls")
    if not 0.0 < float(gates["min_same_action_token_agreement_fraction"]) <= 1.0:
        raise ValueError("invalid same-action token agreement gate")
    return config


def select_workflows(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = json.loads(
        Path(config["inputs"]["physical_ab_result_path"]).read_text(encoding="utf-8")
    )
    population = {
        str(row["workflow_id"]): dict(row)
        for row in result["selected_workflows"]
    }
    selected = []
    for workflow_id in config["selection"]["workflow_ids"]:
        if workflow_id not in population:
            raise ValueError(f"E1q workflow absent from frozen E1p result: {workflow_id}")
        selected.append(population[workflow_id])
    return selected


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def e1q_arm_order(template_index: int, repeat_index: int) -> tuple[str, ...]:
    shift = (template_index + repeat_index) % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


async def collect_gpu_trials(
    config: dict[str, Any], workflows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    import vllm
    from offload.integrations.vllm_current_continuum import CurrentVLLMContinuumAdapter
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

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
    adapter = CurrentVLLMContinuumAdapter(block_size=int(engine_config["block_size"]))
    plain = SamplingParams(max_tokens=1, temperature=0.0, seed=int(measurement["seed"]))
    suffix = _make_exact_tokens(
        tokenizer, int(measurement["probe_suffix_tokens"]),
        "E1q immediate-handoff continuation result.",
    )
    pressure_prompts = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1q pressure {index}.")
        for index, tokens in enumerate(measurement["pressure_tokens"])
    ]
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str, sampling: Any = plain):
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1q-{label}-{counter:05d}"
        )

    def continuum_sampling(
        *, program_id: str, agent: int, turn: int, prompt_tokens: int,
        ttl_ms: float, arm: str, spec: dict[str, Any],
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id, program_order=agent, turn_index=turn,
            total_turns=2, tool_name="search", ttl_ms=ttl_ms,
            mode=f"e1q_{arm}", prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0, arrival_claim_enabled=True,
            arrival_claim_max_ms=float(measurement["arrival_claim_max_ms"]),
            ttl_decision={
                "source": "e1n_frozen_reliability_gate",
                "policy": arm,
                "model_ttl_ms": ttl_ms,
                "gate_action": spec["gate_action"],
                "harm_probability": spec["harm_probability"],
                "handoff": "per_agent_load_to_immediate_tool",
            },
        )
        return SamplingParams(
            max_tokens=1, temperature=0.0, seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1q warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for repeat_index in range(int(measurement["repeats"])):
            for template_index, spec in enumerate(workflows):
                events = grouped[spec["workflow_id"]]
                prompts = [
                    _make_exact_tokens(
                        tokenizer, int(event.prefix_tokens),
                        f"E1q {spec['workflow_id']} agent {agent} {event.query_class}.",
                    )
                    for agent, event in enumerate(events)
                ]
                order = e1q_arm_order(template_index, repeat_index)
                for order_index, arm in enumerate(order):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-trial prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    trial_started_ns = time.monotonic_ns()
                    model_ttls = policy_ttls(spec, arm)
                    trial_id = f"{spec['workflow_id']}-r{repeat_index}-{arm}"
                    programs = [f"e1q-{trial_id}-agent-{agent}" for agent in range(3)]
                    completion_queue: asyncio.Queue[tuple[int, Any, dict[str, Any], int]] = (
                        asyncio.Queue()
                    )
                    pressure_tasks: list[asyncio.Task[Any]] = []
                    pressure_launcher_task: asyncio.Task[list[Any]] | None = None
                    pressure_started_ns: int | None = None
                    pressure_lock = asyncio.Lock()

                    async def ensure_pressure() -> None:
                        nonlocal pressure_launcher_task, pressure_started_ns
                        async with pressure_lock:
                            if pressure_launcher_task is not None:
                                return
                            pressure_started_ns = time.monotonic_ns()

                            async def launch_paced_pressure() -> list[Any]:
                                interval_s = float(
                                    measurement.get("pressure_interarrival_ms", 0.0)
                                ) / 1000.0
                                for index, prompt in enumerate(pressure_prompts):
                                    pressure_tasks.append(asyncio.create_task(generate(
                                        prompt, f"pressure-{trial_id}-{index}"
                                    )))
                                    if interval_s > 0 and index + 1 < len(pressure_prompts):
                                        await asyncio.sleep(interval_s)
                                return list(await asyncio.gather(*pressure_tasks))

                            pressure_launcher_task = asyncio.create_task(
                                launch_paced_pressure()
                            )

                    async def load_then_tool(agent: int, event: HoldoutEvent) -> None:
                        load_result = await generate(
                            prompts[agent], f"load-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=0,
                                prompt_tokens=len(prompts[agent]),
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
                        tool_future = loop.run_in_executor(
                            None,
                            _run_search, executable, targets, event.query_pattern,
                            int(scenario_config["collection"]["rg_threads"]),
                            float(scenario_config["collection"]["timeout_seconds"]),
                        )
                        await ensure_pressure()
                        output = await tool_future
                        await completion_queue.put(
                            (agent, load_result, output, load_finish_ns)
                        )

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
                            prompts[agent] + suffix, f"continue-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=1,
                                prompt_tokens=len(prompts[agent]) + len(suffix),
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
                        agent, load_result, output, finished_ns = await completion_queue.get()
                        load_results[agent] = load_result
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
                    if pressure_launcher_task is None or pressure_started_ns is None:
                        raise RuntimeError("pressure was not started by first completed load")
                    pressure_results = await pressure_launcher_task
                    pressure_finished_ns = time.monotonic_ns()
                    after_runtime = await engine.get_kv_cache_snapshot()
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
                        prompt_tokens = len(prompts[agent]) + len(suffix)
                        tool_output = tool_outputs[agent]
                        loaded = load_results[agent]
                        loaded_ns = load_finish_ns[agent]
                        if tool_output is None or loaded is None or loaded_ns is None:
                            raise RuntimeError("incomplete per-Agent handoff telemetry")
                        submit_ns = continuation_submit_ns.get(agent)
                        agent_rows.append({
                            "agent_index": agent,
                            "prefix_tokens": len(prompts[agent]),
                            "model_ttl_ms": model_ttls[agent],
                            "selected": model_ttls[agent] > 0,
                            "tool_match_count": int(tool_output["match_count"]),
                            "raw_match_count": int(event.match_count),
                            "tool_wall_ms": round(float(tool_output["tool_wall_ms"]), 6),
                            "load_to_tool_start_ms": round(
                                (int(tool_output["tool_start_ns"]) - loaded_ns) / 1_000_000.0,
                                6,
                            ),
                            "load_to_tool_finish_ms": round(
                                (int(tool_output["tool_finish_ns"]) - loaded_ns) / 1_000_000.0,
                                6,
                            ),
                            "load_to_continuation_submit_ms": round(
                                (submit_ns - loaded_ns) / 1_000_000.0, 6
                            ) if submit_ns is not None else None,
                            "tool_finish_to_continuation_submit_ms": round(
                                (submit_ns - int(tool_output["tool_finish_ns"])) / 1_000_000.0,
                                6,
                            ) if submit_ns is not None else None,
                            "continuation_requested": agent in continuation_results,
                            "cached_tokens": cached,
                            "computed_tokens": (
                                prompt_tokens - cached if cached is not None else None
                            ),
                            "ttft_ms": round(continuation[1], 6) if continuation else None,
                            "wall_ms": round(continuation[2], 6) if continuation else None,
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
                            "prior_release": telemetry.get("continuum_prior_release"),
                            "load_retention": _kv_params(loaded[0]).get(
                                "continuum_retention_snapshot"
                            ),
                        })
                    samples.append({
                        "trial_id": trial_id,
                        "workflow_id": spec["workflow_id"],
                        "scenario_id": spec["scenario_id"],
                        "workflow_index": int(events[0].workflow_index),
                        "workflow_type": topology,
                        "gate_action": spec["gate_action"],
                        "harm_probability": spec["harm_probability"],
                        "arm": arm,
                        "policy": arm,
                        "repeat_index": repeat_index,
                        "arm_order": list(order),
                        "arm_order_index": order_index,
                        "handoff_mode": "per_agent_load_to_immediate_tool",
                        "pressure_interarrival_ms": float(
                            measurement.get("pressure_interarrival_ms", 0.0)
                        ),
                        "continuation_agents": sorted(continuation_results),
                        "agents": agent_rows,
                        "ttl_delta_trial": _ttl_delta(baseline, after_runtime),
                        "ttl_delta_after_runtime": _ttl_delta(baseline, after_runtime),
                        "workflow_wall_ms": round(
                            (workflow_finished_ns - trial_started_ns) / 1_000_000.0, 6
                        ),
                        "pressure_wall_ms": round(
                            (pressure_finished_ns - pressure_started_ns) / 1_000_000.0, 6
                        ),
                        "trial_cleanup_wall_ms": round(
                            (time.monotonic_ns() - trial_started_ns) / 1_000_000.0, 6
                        ),
                        "pressure_requests": len(pressure_results),
                    })
        if not await engine.reset_prefix_cache():
            raise RuntimeError("final prefix-cache reset failed")
        final_snapshot = await engine.get_kv_cache_snapshot()
    finally:
        engine.shutdown()
        del engine
        gc.collect()
    properties = torch.cuda.get_device_properties(0)
    return samples, {
        "python_version": platform.python_version(),
        "python_executable": os.path.realpath(os.sys.executable),
        "vllm_version": vllm.__version__,
        "vllm_module_file": str(Path(vllm.__file__).resolve()),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_memory_bytes": int(properties.total_memory),
        "final_kv_cache_snapshot": final_snapshot,
    }


def _token_signature(row: dict[str, Any]) -> tuple[tuple[int | None, int | None], ...]:
    return tuple(
        (
            int(agent["computed_tokens"]) if agent["computed_tokens"] is not None else None,
            int(agent["cached_tokens"]) if agent["cached_tokens"] is not None else None,
        )
        for agent in row["agents"]
    )


def same_action_controls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lookup = {
        (row["workflow_id"], row["repeat_index"], row["arm"]): row
        for row in rows
    }
    pairs = []
    for workflow_id in sorted({row["workflow_id"] for row in rows}):
        exemplar = next(row for row in rows if row["workflow_id"] == workflow_id)
        control = "per_tool_value" if exemplar["gate_action"] == "fallback" else "raw_conditional"
        for repeat_index in sorted({
            int(row["repeat_index"]) for row in rows if row["workflow_id"] == workflow_id
        }):
            gated = lookup[(workflow_id, repeat_index, "gated_conditional")]
            reference = lookup[(workflow_id, repeat_index, control)]
            gated_signature = _token_signature(gated)
            reference_signature = _token_signature(reference)
            pairs.append({
                "workflow_id": workflow_id,
                "repeat_index": repeat_index,
                "gate_action": exemplar["gate_action"],
                "control_arm": control,
                "token_agreement": gated_signature == reference_signature,
                "gated_token_signature": gated_signature,
                "control_token_signature": reference_signature,
                "jct_difference_ms": (
                    float(gated["workflow_wall_ms"])
                    - float(reference["workflow_wall_ms"])
                ),
            })
    differences = [float(row["jct_difference_ms"]) for row in pairs]
    agreements = sum(bool(row["token_agreement"]) for row in pairs)
    return {
        "pairs": len(pairs),
        "token_agreements": agreements,
        "token_agreement_fraction": round(agreements / len(pairs), 8),
        "mean_jct_difference_ms": round(statistics.fmean(differences), 6),
        "median_jct_difference_ms": round(statistics.median(differences), 6),
        "stdev_jct_difference_ms": round(statistics.stdev(differences), 6),
        "min_jct_difference_ms": round(min(differences), 6),
        "max_jct_difference_ms": round(max(differences), 6),
        "details": pairs,
    }


def summarize_trials(
    rows: Iterable[dict[str, Any]], config: dict[str, Any],
) -> dict[str, Any]:
    samples = list(rows)
    arms = {}
    for arm in ARMS:
        selected = [row for row in samples if row["arm"] == arm]
        continuations = [
            agent for row in selected for agent in row["agents"]
            if agent["continuation_requested"]
        ]
        walls = [float(row["workflow_wall_ms"]) for row in selected]
        arms[arm] = {
            "trials": len(selected),
            "workflow_wall_ms_mean": round(statistics.fmean(walls), 6),
            "workflow_wall_ms_median": round(statistics.median(walls), 6),
            "workflow_wall_ms_p95": round(_percentile(walls, 0.95), 6),
            "computed_continuation_tokens": sum(
                int(agent["computed_tokens"] or 0) for agent in continuations
            ),
            "cached_continuation_tokens": sum(
                int(agent["cached_tokens"] or 0) for agent in continuations
            ),
            "arrival_claimed_blocks": sum(
                int(agent["arrival_claimed_blocks"]) for agent in continuations
            ),
            "arrival_claim_released_blocks": sum(
                int(agent["arrival_claim_released_blocks"]) for agent in continuations
            ),
            "registered_blocks": sum(
                int(row["ttl_delta_trial"]["registered_blocks"]) for row in selected
            ),
        }
    branches: dict[tuple[str, int], set[tuple[int, ...]]] = defaultdict(set)
    for row in samples:
        branches[(row["workflow_id"], row["repeat_index"])].add(
            tuple(row["continuation_agents"])
        )
    handoffs = [
        float(agent["load_to_tool_start_ms"])
        for row in samples for agent in row["agents"]
    ]
    return {
        "trials": len(samples),
        "workflow_templates": len({row["workflow_id"] for row in samples}),
        "tool_match_counts_reproduced": all(
            agent["tool_match_count"] == agent["raw_match_count"]
            for row in samples for agent in row["agents"]
        ),
        "branch_consistent_across_arms": all(
            len(paths) == 1 for paths in branches.values()
        ),
        "handoff": {
            "observations": len(handoffs),
            "load_to_tool_start_ms_mean": round(statistics.fmean(handoffs), 6),
            "load_to_tool_start_ms_median": round(statistics.median(handoffs), 6),
            "load_to_tool_start_ms_p95": round(_percentile(handoffs, 0.95), 6),
            "load_to_tool_start_ms_max": round(max(handoffs), 6),
        },
        "same_action_controls": same_action_controls(samples),
        "arms": arms,
    }


def evaluate_gates(
    summary: dict[str, Any], rows: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> dict[str, Any]:
    specs = {row["workflow_id"]: row for row in workflows}
    action_lookup = {
        (row["workflow_id"], row["repeat_index"], row["arm"]): [
            float(agent["model_ttl_ms"]) for agent in row["agents"]
        ] for row in rows
    }

    def bounded_registration(row: dict[str, Any]) -> bool:
        planned = sum(
            int(agent["prefix_tokens"]) // int(config["engine"]["block_size"])
            for agent in row["agents"] if agent["selected"]
        )
        actual = int(row["ttl_delta_trial"]["registered_blocks"])
        return planned - sum(agent["selected"] for agent in row["agents"]) <= actual <= planned

    repeats = int(config["measurement"]["repeats"])
    expected_per_arm = int(config["measurement"]["expected_trials"]) // len(ARMS)
    integrity = {
        "trial_count": summary["trials"] == int(config["measurement"]["expected_trials"]),
        "arm_balance": all(summary["arms"][arm]["trials"] == expected_per_arm for arm in ARMS),
        "workflow_count": summary["workflow_templates"] == 6,
        "tool_results_reproduced": bool(summary["tool_match_counts_reproduced"]),
        "branch_consistency": bool(summary["branch_consistent_across_arms"]),
        "immediate_handoff_mode": all(
            row["handoff_mode"] == "per_agent_load_to_immediate_tool" for row in rows
        ),
        "arm_position_balance": all(
            {
                next(
                    row for row in rows
                    if row["workflow_id"] == workflow_id
                    and row["repeat_index"] == repeat_index
                )["arm_order"][position]
                for repeat_index in range(repeats)
            } == set(ARMS)
            for workflow_id in specs for position in range(len(ARMS))
        ),
        "frozen_actions": all(
            action_lookup[(workflow_id, repeat_index, arm)] == policy_ttls(spec, arm)
            for workflow_id, spec in specs.items()
            for repeat_index in range(repeats) for arm in ARMS
        ),
        "gate_semantics": all(
            spec["gated_conditional_ttls_ms"] == (
                spec["per_tool_value_ttls_ms"]
                if spec["gate_action"] == "fallback"
                else spec["raw_conditional_ttls_ms"]
            ) for spec in workflows
        ),
        "registration_bounded": all(bounded_registration(row) for row in rows),
        "claim_auditable": (
            sum(int(agent["arrival_claimed_blocks"]) for row in rows for agent in row["agents"]) > 0
            and all(
                int(agent["arrival_claimed_blocks"])
                == int(agent["arrival_claim_released_blocks"])
                for row in rows for agent in row["agents"]
            )
        ),
        "unselected_zero_claim": all(
            int(agent["arrival_claimed_blocks"]) == 0
            for row in rows for agent in row["agents"] if not agent["selected"]
        ),
        "forced_eviction_zero": all(
            int(row["ttl_delta_after_runtime"]["forced_evict_blocks"]) == 0
            for row in rows
        ),
        "final_protections_cleared": int((
            environment["final_kv_cache_snapshot"].get("ttl_retention") or {}
        ).get("active_protections", -1)) == 0,
        "no_cpu_offload": all(
            not bool((agent.get("load_retention") or {}).get("cpu_connector_enabled", False))
            for row in rows for agent in row["agents"]
        ),
    }
    controls = summary["same_action_controls"]
    measurement = {
        "same_action_pair_count": (
            int(controls["pairs"]) == int(config["gates"]["expected_same_action_pairs"])
        ),
        "same_action_token_agreement": (
            float(controls["token_agreement_fraction"])
            >= float(config["gates"]["min_same_action_token_agreement_fraction"])
        ),
        "same_action_mean_jct_bias": (
            abs(float(controls["mean_jct_difference_ms"]))
            <= float(config["gates"]["max_abs_same_action_mean_jct_ms"])
        ),
        "immediate_tool_start_p95": (
            float(summary["handoff"]["load_to_tool_start_ms_p95"])
            <= float(config["gates"]["max_p95_load_to_tool_start_ms"])
        ),
    }
    passed = all(integrity.values()) and all(measurement.values())
    return {
        "passed": passed,
        "integrity_checks": integrity,
        "measurement_checks": measurement,
        "status": (
            "HANDOFF_VALIDATED_FOR_NEW_CONFIRMATORY_AB"
            if passed else "HOLD_AND_DIAGNOSE_HANDOFF_MEASUREMENT"
        ),
        "scope": "e1q_immediate_handoff_measurement_canary",
        "performance_results_are_descriptive": True,
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1q" / str(config["run_id"])
    hash_checks = {}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        hash_checks[f"{name}_exists"] = path.is_file()
        hash_checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    workflows = select_workflows(config)
    model_config_path = Path(config["model"]["path"]) / "config.json"
    checks = {
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "physical_trials_bounded": int(config["measurement"]["expected_trials"]) == 54,
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        "selected_workflows": len(workflows) == 6,
        "selected_ids_frozen": [row["workflow_id"] for row in workflows]
        == config["selection"]["workflow_ids"],
        "same_action_controls_exist": all(
            spec["gated_conditional_ttls_ms"] == (
                spec["per_tool_value_ttls_ms"]
                if spec["gate_action"] == "fallback"
                else spec["raw_conditional_ttls_ms"]
            ) for spec in workflows
        ),
        "selection_within_capacity": all(
            sum(
                int(tokens) // 16
                for tokens, ttl in zip(row["prefix_tokens"], policy_ttls(row, arm), strict=True)
                if ttl > 0
            ) <= int(config["measurement"]["policy_capacity_blocks"])
            for row in workflows for arm in ARMS
        ),
        **hash_checks,
    }
    geometry = (
        kv_geometry(json.loads(model_config_path.read_text()), block_size=16)
        if model_config_path.is_file() else None
    )
    return {
        "passed": all(checks.values()), "checks": checks,
        "selected_workflows": workflows,
        "kv_geometry": geometry, "environment": environment_probe(),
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
    samples, environment = asyncio.run(collect_gpu_trials(config, workflows))
    summary = summarize_trials(samples, config)
    decision = evaluate_gates(summary, samples, environment, config, workflows)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "selected_workflows": workflows,
        "summary": summary, "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    _write_json(run_dir / "config" / "selected_workflows.json", workflows)
    with (run_dir / "raw" / "trials.jsonl").open("w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen = tuple(Path(item["path"]) for item in config["inputs"]["frozen_files"].values())
    sources = tuple(dict.fromkeys((config_path, *source_paths, *frozen)))
    _write_json(
        run_dir / "hashes" / "source_manifest.json",
        {str(path): _sha256(path) for path in sources},
    )
    manifest = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[str(path.relative_to(run_dir))] = _sha256(path)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
