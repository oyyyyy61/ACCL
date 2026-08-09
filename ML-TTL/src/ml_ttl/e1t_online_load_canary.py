"""Prospective open-loop validation of contextual continuation TTL value."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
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
    _scenario_runtime,
    load_events,
    policy_ttls,
)
from ml_ttl.e1s_concurrency_canary import (
    _max_overlap,
    _percentile,
    _sha256,
    _write_json,
    arrival_claim_accounting_is_bounded,
)

CONFIG_SCHEMA = "ml_ttl_e1t_online_load_canary_config_v1"
RESULT_SCHEMA = "ml_ttl_e1t_online_load_canary_result_v1"
ARMS = (
    "unprotected_lru",
    "per_tool_value",
    "raw_conditional",
    "gated_conditional",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _hard_telemetry(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "lease_events": list(snapshot.get("continuum_hard_lease_events", [])),
        "lease_groups": list(snapshot.get("continuum_hard_lease_groups", [])),
        "admission_observations": list(
            snapshot.get("continuum_hard_admission_observations", [])
        ),
        "admission_snapshot": dict(
            snapshot.get("continuum_hard_admission_snapshot", {})
        ),
        "retention_snapshot": dict(
            snapshot.get("continuum_hard_retention_snapshot", {})
        ),
        "scientific_status": dict(snapshot.get("continuum_hard_scientific_status", {})),
    }


def load_config(path: Path) -> dict[str, Any]:
    overlay = json.loads(path.read_text(encoding="utf-8"))
    if overlay.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1t config schema")
    if "base_config_path" in overlay:
        base_path = Path(overlay["base_config_path"])
        config = json.loads(base_path.read_text(encoding="utf-8"))
        config.update(
            {
                "schema_version": CONFIG_SCHEMA,
                "experiment_id": overlay["experiment_id"],
                "run_id": overlay["run_id"],
                "mode": overlay["mode"],
                "statistics": overlay["statistics"],
                "claim_boundary": overlay["claim_boundary"],
                "base_config_path": str(base_path),
            }
        )
        config["measurement"] = {
            **config["measurement"],
            **overlay["measurement_overrides"],
        }
        config["inputs"] = dict(config["inputs"])
        config["inputs"]["frozen_files"] = {
            **config["inputs"]["frozen_files"],
            **overlay["additional_frozen_files"],
        }
    else:
        config = overlay
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "model",
        "engine",
        "inputs",
        "measurement",
        "selection",
        "statistics",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1t config keys: {missing}")
    if config["mode"] != "prospective_open_loop_load_canary":
        raise ValueError("E1t requires prospective_open_loop_load_canary mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if (
        int(engine["block_size"]) != 16
        or int(engine["num_gpu_blocks_override"]) != 256
        or int(engine["max_num_seqs"]) != 4
    ):
        raise ValueError("E1t engine geometry changed")
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1t arm vocabulary changed")
    if int(measurement["repeats"]) not in (3, 8):
        raise ValueError("E1t requires three canary or eight balanced repeats")
    levels = measurement["load_levels"]
    if [row["name"] for row in levels] != ["moderate", "high"]:
        raise ValueError("E1t requires moderate and high load levels")
    if not all(float(row["interarrival_ms"]) > 0 for row in levels):
        raise ValueError("E1t interarrival times must be positive")
    if int(measurement["expected_workflows"]) != 15:
        raise ValueError("E1t requires fifteen prospective workflows")
    expected_sessions = len(ARMS) * len(levels) * int(measurement["repeats"])
    if int(measurement["expected_sessions"]) != expected_sessions:
        raise ValueError("E1t expected session count changed")
    if int(measurement["expected_workflow_runs"]) != (
        expected_sessions * int(measurement["expected_workflows"])
    ):
        raise ValueError("E1t expected workflow-run count changed")
    targets = config["selection"]["strata_targets"]
    if sum(int(row["count"]) for row in targets) != 15:
        raise ValueError("E1t selection must total fifteen workflows")
    return config


def select_workflows(config: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = config["inputs"]
    events = load_events(config)
    decisions = {
        row["workflow_id"]: row for row in _read_jsonl(Path(inputs["decisions_path"]))
    }
    predictions = _read_jsonl(Path(inputs["predictions_path"]))
    excluded = set(config["selection"]["excluded_workflow_ids"])
    threshold = float(config["selection"]["threshold"])
    seed = str(config["selection"]["selection_seed"])
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        workflow_id = str(prediction["workflow_id"])
        if workflow_id in excluded:
            continue
        fallback = float(prediction["harm_probability"]) >= threshold
        if bool(prediction["fallback_to_per_tool"]) != fallback:
            raise ValueError("frozen prediction disagrees with threshold")
        decision = decisions[workflow_id]
        per_tool = [float(value) for value in decision["per_tool_action_ms"]]
        conditional = [float(value) for value in decision["conditional_action_ms"]]
        gate_action = "fallback" if fallback else "retain"
        row = {
            "workflow_id": workflow_id,
            "scenario_id": str(prediction["scenario_id"]),
            "workflow_type": str(prediction["workflow_type"]),
            "gate_action": gate_action,
            "harm_probability": float(prediction["harm_probability"]),
            "per_tool_value_ttls_ms": per_tool,
            "raw_conditional_ttls_ms": conditional,
            "gated_conditional_ttls_ms": per_tool if fallback else conditional,
        }
        groups[(row["workflow_type"], gate_action)].append(row)
    selected = []
    for target in config["selection"]["strata_targets"]:
        key = (str(target["workflow_type"]), str(target["gate_action"]))
        candidates = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['workflow_id']}".encode()
            ).hexdigest(),
        )
        count = int(target["count"])
        if len(candidates) < count:
            raise ValueError(f"insufficient prospective candidates for {key}")
        selected.extend(candidates[:count])
    selected.sort(
        key=lambda row: hashlib.sha256(
            f"order:{seed}:{row['workflow_id']}".encode()
        ).hexdigest()
    )
    for spec in selected:
        workflow_events = events[spec["workflow_id"]]
        if len(workflow_events) != 3:
            raise ValueError("prospective workflow does not have three agents")
        spec.update(
            {
                "workflow_index": int(workflow_events[0].workflow_index),
                "value_profile": str(workflow_events[0].context_profile),
                "team_profile": str(workflow_events[0].team_profile),
                "prefix_tokens": [event.prefix_tokens for event in workflow_events],
                "query_patterns": [event.query_pattern for event in workflow_events],
                "scope_profiles": [event.scope_profile for event in workflow_events],
                "raw_match_counts": [event.match_count for event in workflow_events],
                "raw_outcomes": [event.outcome for event in workflow_events],
            }
        )
    return selected


def arm_order(load_index: int, repeat_index: int) -> tuple[str, ...]:
    shift = (load_index + repeat_index) % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


def workflow_order(
    workflows: list[dict[str, Any]],
    load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    shift = (3 * repeat_index + load_index) % len(workflows)
    return workflows[shift:] + workflows[:shift]


def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
    if arm == "unprotected_lru":
        return [0.0, 0.0, 0.0]
    return policy_ttls(spec, arm)


async def collect_gpu_sessions(
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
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
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model["path"],
            tokenizer=model["tokenizer_path"],
            trust_remote_code=True,
            dtype=engine_config["dtype"],
            max_model_len=int(engine_config["max_model_len"]),
            max_num_seqs=int(engine_config["max_num_seqs"]),
            max_num_batched_tokens=int(engine_config["max_num_batched_tokens"]),
            gpu_memory_utilization=float(engine_config["gpu_memory_utilization"]),
            num_gpu_blocks_override=int(engine_config["num_gpu_blocks_override"]),
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_hybrid_kv_cache_manager=True,
            disable_log_stats=True,
            enable_log_requests=False,
            generation_config="vllm",
            scheduling_policy="priority",
            scheduler_cls=(
                "offload.integrations.vllm_current_continuum."
                "CurrentVLLMContinuumScheduler"
            ),
            seed=int(measurement["seed"]),
        )
    )
    adapter = CurrentVLLMContinuumAdapter(block_size=int(engine_config["block_size"]))
    plain = SamplingParams(max_tokens=1, temperature=0.0, seed=int(measurement["seed"]))
    suffix = _make_exact_tokens(
        tokenizer,
        int(measurement["probe_suffix_tokens"]),
        "E1t prospective open-loop continuation result.",
    )
    prompts = {
        spec["workflow_id"]: [
            _make_exact_tokens(
                tokenizer,
                int(event.prefix_tokens),
                f"E1t {spec['workflow_id']} agent {agent} {event.query_class}.",
            )
            for agent, event in enumerate(grouped[spec["workflow_id"]])
        ]
        for spec in workflows
    }
    sessions: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str, sampling: Any = plain):
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1t-{label}-{counter:07d}"
        )

    def continuum_sampling(
        *,
        program_id: str,
        agent: int,
        turn: int,
        prompt_tokens: int,
        ttl_ms: float,
        arm: str,
        spec: dict[str, Any],
        client_submit_mono_s: float | None = None,
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id,
            program_order=agent,
            turn_index=turn,
            total_turns=2,
            tool_name="search",
            ttl_ms=ttl_ms,
            mode=f"e1t_{arm}",
            prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0,
            arrival_claim_enabled=True,
            arrival_claim_max_ms=float(measurement["arrival_claim_max_ms"]),
            ttl_decision={
                "source": "e1n_frozen_contextual_policy",
                "policy": arm,
                "model_ttl_ms": ttl_ms,
                "gate_action": spec["gate_action"],
                "harm_probability": spec["harm_probability"],
                "workflow_type": spec["workflow_type"],
                "arrival_process": "prospective_open_loop",
            },
            hard_lease_critical_path_weight=(
                1.0 if spec["workflow_type"] == "join" else 0.0
            ),
        )
        if client_submit_mono_s is not None:
            params["continuum_client_submit_mono"] = float(client_submit_mono_s)
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    async def run_workflow(
        spec: dict[str, Any],
        arm: str,
        session_id: str,
        session_started_ns: int,
        scheduled_offset_ms: float,
    ) -> dict[str, Any]:
        workflow_started_ns = time.monotonic_ns()
        events = grouped[spec["workflow_id"]]
        workflow_prompts = prompts[spec["workflow_id"]]
        model_ttls = ttl_values(spec, arm)
        topology = str(spec["workflow_type"])
        programs = [
            f"e1t-{session_id}-{spec['workflow_id']}-agent-{agent}"
            for agent in range(3)
        ]
        source_kv_params: list[dict[str, Any] | None] = [None, None, None]
        completion_queue: asyncio.Queue[tuple[int, Any, dict[str, Any], int]] = (
            asyncio.Queue()
        )
        terminal_state_tasks: list[
            asyncio.Task[dict[str, Any] | None]
        ] = []

        async def load_then_tool(agent: int, event: HoldoutEvent) -> None:
            source_sampling = continuum_sampling(
                program_id=programs[agent],
                agent=agent,
                turn=0,
                prompt_tokens=len(workflow_prompts[agent]),
                ttl_ms=model_ttls[agent],
                arm=arm,
                spec=spec,
            )
            source_kv_params[agent] = dict(
                (source_sampling.extra_args or {}).get("kv_transfer_params") or {}
            )
            loaded = await generate(
                workflow_prompts[agent],
                f"load-{session_id}-{spec['workflow_id']}-a{agent}",
                source_sampling,
            )
            load_finish_ns = time.monotonic_ns()
            critical_state_task: asyncio.Task[dict[str, Any] | None] | None = None
            if topology == "join":
                critical_state_task = asyncio.create_task(
                    publish_lease_state(
                        agent,
                        "critical_pending",
                        load_finish_ns,
                    )
                )
            scenario_config, corpus_files = scenarios[spec["scenario_id"]]
            targets = _targets_for(
                corpus_files,
                event.scope_profile,
                event.workflow_index,
                agent,
                scenario_config,
            )
            loop = asyncio.get_running_loop()
            output = await loop.run_in_executor(
                None,
                _run_search,
                executable,
                targets,
                event.query_pattern,
                int(scenario_config["collection"]["rg_threads"]),
                float(scenario_config["collection"]["timeout_seconds"]),
            )
            if critical_state_task is not None:
                await critical_state_task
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
        continuation_state_results: dict[int, dict[str, Any]] = {}
        continuation_state_ack_ns: dict[int, int] = {}
        continuation_state_history: dict[int, list[dict[str, Any]]] = defaultdict(
            list
        )

        async def publish_lease_state(
            agent: int,
            state: str,
            event_ns: int,
        ) -> dict[str, Any] | None:
            params = source_kv_params[agent]
            if params is None:
                raise RuntimeError("source lease metadata is unavailable")
            if (
                model_ttls[agent] <= 0.0
                or params.get("continuum_hard_admission_policy")
                != "selective_episode_v4"
            ):
                return None
            result = await engine.update_continuation_lease_state(
                str(params["offload_run_id"]),
                str(params["offload_phase"]),
                programs[agent],
                1,
                state,
                event_ns / 1_000_000_000.0,
                1.0
                if state in ("critical_pending", "confirmed_pending")
                else 0.0,
            )
            continuation_state_results[agent] = dict(result)
            ack_ns = time.monotonic_ns()
            continuation_state_ack_ns[agent] = ack_ns
            continuation_state_history[agent].append(
                {
                    "requested_state": state,
                    "event_mono_s": event_ns / 1_000_000_000.0,
                    "ack_mono_s": ack_ns / 1_000_000_000.0,
                    "result": dict(result),
                }
            )
            return result

        def submit_continuation(agent: int) -> None:
            if agent in continuation_tasks:
                return
            continuation_submit_ns[agent] = time.monotonic_ns()
            client_submit_mono_s = continuation_submit_ns[agent] / 1_000_000_000.0

            async def publish_while_generating() -> Any:
                state_task = asyncio.create_task(
                    publish_lease_state(
                        agent,
                        "confirmed_pending",
                        continuation_submit_ns[agent],
                    )
                )
                await asyncio.sleep(0)
                try:
                    return await generate(
                        workflow_prompts[agent] + suffix,
                        f"continue-{session_id}-{spec['workflow_id']}-a{agent}",
                        continuum_sampling(
                            program_id=programs[agent],
                            agent=agent,
                            turn=1,
                            prompt_tokens=len(workflow_prompts[agent]) + len(suffix),
                            ttl_ms=0.0,
                            arm=arm,
                            spec=spec,
                            client_submit_mono_s=client_submit_mono_s,
                        ),
                    )
                finally:
                    await state_task

            continuation_tasks[agent] = asyncio.create_task(
                publish_while_generating()
            )

        race_winners = (
            [
                agent
                for agent, outcome in enumerate(spec["raw_outcomes"])
                if outcome == "reuse"
            ]
            if topology == "race"
            else []
        )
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
            elif topology == "screen":
                terminal_state_tasks.append(
                    asyncio.create_task(
                        publish_lease_state(
                            agent,
                            "terminal_confirmed",
                            time.monotonic_ns(),
                        )
                    )
                )
            if topology == "race" and race_winners and agent == race_winners[0]:
                if output["match_count"] <= 0:
                    raise RuntimeError("frozen race winner no longer matches")
                submit_continuation(agent)
                await continuation_tasks[agent]
                workflow_finished_ns = time.monotonic_ns()
            elif topology == "race":
                terminal_state_tasks.append(
                    asyncio.create_task(
                        publish_lease_state(
                            agent,
                            "terminal_confirmed",
                            time.monotonic_ns(),
                        )
                    )
                )
        await asyncio.gather(*agent_tasks)
        if topology == "join":
            scenario_config, _ = scenarios[spec["scenario_id"]]
            eligible = sum(
                bool(output and output["match_count"] > 0) for output in tool_outputs
            )
            if eligible >= int(scenario_config["collection"]["join_quorum"]):
                for agent in range(3):
                    submit_continuation(agent)
            else:
                terminal_event_ns = time.monotonic_ns()
                terminal_state_tasks.extend(
                    asyncio.create_task(
                        publish_lease_state(
                            agent,
                            "terminal_confirmed",
                            terminal_event_ns,
                        )
                    )
                    for agent in range(3)
                )
        if continuation_tasks:
            await asyncio.gather(*continuation_tasks.values())
        if workflow_finished_ns is None:
            workflow_finished_ns = time.monotonic_ns()
        if terminal_state_tasks:
            await asyncio.gather(*terminal_state_tasks)
        cleanup_finished_ns = time.monotonic_ns()
        continuation_results = {
            agent: task.result() for agent, task in continuation_tasks.items()
        }
        agent_rows = []
        for agent, event in enumerate(events):
            continuation = continuation_results.get(agent)
            generated = continuation[0] if continuation else None
            telemetry = _kv_params(generated) if generated is not None else {}
            cached = int(generated.num_cached_tokens or 0) if generated else None
            prompt_tokens = len(workflow_prompts[agent]) + len(suffix)
            output = tool_outputs[agent]
            loaded = load_results[agent]
            loaded_ns = load_finish_ns[agent]
            if output is None or loaded is None or loaded_ns is None:
                raise RuntimeError("incomplete prospective workflow telemetry")
            load_telemetry = _kv_params(loaded[0])
            submit_ns = continuation_submit_ns.get(agent)
            agent_rows.append(
                {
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
                    )
                    if submit_ns is not None
                    else None,
                    "source_output_visible_mono_s": round(
                        loaded_ns / 1_000_000_000.0, 9
                    ),
                    "continuation_submit_mono_s": round(submit_ns / 1_000_000_000.0, 9)
                    if submit_ns is not None
                    else None,
                    "scheduler_add_request_mono_s": round(
                        float(
                            telemetry.get("continuum_scheduler_add_request_mono", 0.0)
                        ),
                        9,
                    )
                    if continuation
                    else None,
                    "continuation_requested": agent in continuation_results,
                    "continuation_lease_state": continuation_state_results.get(
                        agent
                    ),
                    "continuation_lease_state_history": (
                        continuation_state_history.get(agent, [])
                    ),
                    "continuation_lease_state_ack_ms": round(
                        (
                            continuation_state_ack_ns[agent]
                            - continuation_submit_ns[agent]
                        )
                        / 1_000_000.0,
                        6,
                    )
                    if agent in continuation_state_ack_ns
                    and agent in continuation_submit_ns
                    else None,
                    "cached_tokens": cached,
                    "computed_tokens": (
                        prompt_tokens - cached if cached is not None else None
                    ),
                    "ttft_ms": round(continuation[1], 6) if continuation else None,
                    "queue_wait_ms": round(
                        float(telemetry.get("continuum_queue_wait_ms", 0.0)), 6
                    )
                    if continuation
                    else None,
                    "arrival_claimed_blocks": int(
                        telemetry.get("continuum_arrival_claimed_blocks", 0)
                    ),
                    "arrival_claim_released_blocks": int(
                        telemetry.get("continuum_arrival_claim_released_blocks", 0)
                    ),
                    "prior_kv_outcome": telemetry.get("continuum_prior_kv_outcome"),
                    "hard_prior_arrival_event": telemetry.get(
                        "continuum_hard_prior_arrival_event"
                    ),
                    "load_retention": load_telemetry.get(
                        "continuum_retention_snapshot"
                    ),
                    "load_hard_lease_id": load_telemetry.get("continuum_hard_lease_id"),
                    "load_hard_admission": load_telemetry.get(
                        "continuum_hard_admission_snapshot"
                    ),
                    "continuation_hard_admission": telemetry.get(
                        "continuum_hard_admission_snapshot"
                    ),
                    "hard_scientific_status": (
                        telemetry.get("continuum_hard_scientific_status")
                        if continuation is not None
                        else load_telemetry.get("continuum_hard_scientific_status")
                    ),
                }
            )
        start_offset_ms = (workflow_started_ns - session_started_ns) / 1_000_000.0
        return {
            "workflow_id": spec["workflow_id"],
            "scenario_id": spec["scenario_id"],
            "workflow_type": topology,
            "gate_action": spec["gate_action"],
            "harm_probability": spec["harm_probability"],
            "continuation_agents": sorted(continuation_results),
            "agents": agent_rows,
            "scheduled_offset_ms": round(scheduled_offset_ms, 6),
            "arrival_lag_ms": round(start_offset_ms - scheduled_offset_ms, 6),
            "start_offset_ms": round(start_offset_ms, 6),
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
        await generate(_make_exact_tokens(tokenizer, 64, "E1t warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        levels = measurement["load_levels"]
        for repeat_index in range(int(measurement["repeats"])):
            level_order = levels[repeat_index:] + levels[:repeat_index]
            for level in level_order:
                load_index = next(
                    index
                    for index, row in enumerate(levels)
                    if row["name"] == level["name"]
                )
                order = arm_order(load_index, repeat_index)
                ordered_workflows = workflow_order(workflows, load_index, repeat_index)
                for arm_index, arm in enumerate(order):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-session prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    session_id = f"{level['name']}-r{repeat_index}-{arm}"
                    session_started_ns = time.monotonic_ns()
                    interval_ms = float(level["interarrival_ms"])

                    async def launch(
                        index: int,
                        spec: dict[str, Any],
                        *,
                        arrival_interval_ms: float,
                        started_ns: int,
                        selected_arm: str,
                        selected_session_id: str,
                    ):
                        target_ms = index * arrival_interval_ms
                        target_ns = started_ns + int(target_ms * 1_000_000)
                        delay_s = max(0.0, (target_ns - time.monotonic_ns()) / 1e9)
                        if delay_s:
                            await asyncio.sleep(delay_s)
                        return await run_workflow(
                            spec,
                            selected_arm,
                            selected_session_id,
                            started_ns,
                            target_ms,
                        )

                    workflow_rows = list(
                        await asyncio.wait_for(
                            asyncio.gather(
                                *[
                                    launch(
                                        index,
                                        spec,
                                        arrival_interval_ms=interval_ms,
                                        started_ns=session_started_ns,
                                        selected_arm=arm,
                                        selected_session_id=session_id,
                                    )
                                    for index, spec in enumerate(ordered_workflows)
                                ]
                            ),
                            timeout=float(measurement["session_timeout_s"]),
                        )
                    )
                    session_finished_ns = time.monotonic_ns()
                    after_runtime = await engine.get_kv_cache_snapshot()
                    wall_ms = (session_finished_ns - session_started_ns) / 1_000_000.0
                    last_arrival_ms = (len(workflow_rows) - 1) * interval_ms
                    sessions.append(
                        {
                            "session_id": session_id,
                            "load_level": str(level["name"]),
                            "interarrival_ms": interval_ms,
                            "offered_workflows_per_s": 1000.0 / interval_ms,
                            "arm": arm,
                            "repeat_index": repeat_index,
                            "load_order": [row["name"] for row in level_order],
                            "arm_order": list(order),
                            "arm_order_index": arm_index,
                            "workflow_order": [
                                spec["workflow_id"] for spec in ordered_workflows
                            ],
                            "workflow_rows": workflow_rows,
                            "realized_max_overlap": _max_overlap(workflow_rows),
                            "session_wall_ms": round(wall_ms, 6),
                            "drain_after_last_arrival_ms": round(
                                wall_ms - last_arrival_ms, 6
                            ),
                            "throughput_workflows_per_s": round(
                                len(workflow_rows) * 1000.0 / wall_ms, 8
                            ),
                            "ttl_delta_session": _ttl_delta(baseline, after_runtime),
                            "hard_telemetry_before_session": _hard_telemetry(baseline),
                            "hard_telemetry_after_session": _hard_telemetry(
                                after_runtime
                            ),
                            "synthetic_pressure_requests": 0,
                        }
                    )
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
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_memory_bytes": int(properties.total_memory),
        "final_kv_cache_snapshot": final_snapshot,
    }


def summarize_sessions(
    sessions: Iterable[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    rows = list(sessions)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["load_level"]), str(row["arm"]))].append(row)
    cells = {}
    for (load_level, arm), selected in sorted(grouped.items()):
        workflows = [
            workflow for session in selected for workflow in session["workflow_rows"]
        ]
        agents = [agent for workflow in workflows for agent in workflow["agents"]]
        jcts = [float(workflow["workflow_wall_ms"]) for workflow in workflows]
        queue_waits = [
            float(agent["queue_wait_ms"])
            for agent in agents
            if agent["queue_wait_ms"] is not None
        ]
        cells[f"{load_level}::{arm}"] = {
            "load_level": load_level,
            "arm": arm,
            "sessions": len(selected),
            "workflow_runs": len(workflows),
            "offered_workflows_per_s": float(selected[0]["offered_workflows_per_s"]),
            "throughput_workflows_per_s_mean": round(
                statistics.fmean(
                    float(row["throughput_workflows_per_s"]) for row in selected
                ),
                8,
            ),
            "workflow_jct_ms_mean": round(statistics.fmean(jcts), 6),
            "workflow_jct_ms_p95": round(_percentile(jcts, 0.95), 6),
            "queue_wait_ms_p95": round(_percentile(queue_waits, 0.95), 6),
            "computed_continuation_tokens": sum(
                int(agent["computed_tokens"] or 0) for agent in agents
            ),
            "cached_continuation_tokens": sum(
                int(agent["cached_tokens"] or 0) for agent in agents
            ),
            "arrival_lag_ms_p95": round(
                _percentile(
                    [float(workflow["arrival_lag_ms"]) for workflow in workflows], 0.95
                ),
                6,
            ),
            "drain_after_last_arrival_ms_mean": round(
                statistics.fmean(
                    float(row["drain_after_last_arrival_ms"]) for row in selected
                ),
                6,
            ),
            "realized_max_overlap_min": min(
                int(row["realized_max_overlap"]) for row in selected
            ),
            "realized_max_overlap_max": max(
                int(row["realized_max_overlap"]) for row in selected
            ),
        }
    comparisons = {}
    for level in config["measurement"]["load_levels"]:
        name = str(level["name"])
        per_tool = cells[f"{name}::per_tool_value"]
        for arm in ("unprotected_lru", "raw_conditional", "gated_conditional"):
            candidate = cells[f"{name}::{arm}"]
            comparisons[f"{name}::{arm}_vs_per_tool"] = {
                "load_level": name,
                "candidate": arm,
                "throughput_gain_pct": round(
                    100.0
                    * (
                        float(candidate["throughput_workflows_per_s_mean"])
                        / float(per_tool["throughput_workflows_per_s_mean"])
                        - 1.0
                    ),
                    6,
                ),
                "mean_jct_gain_ms": round(
                    float(per_tool["workflow_jct_ms_mean"])
                    - float(candidate["workflow_jct_ms_mean"]),
                    6,
                ),
                "p95_jct_change_pct": round(
                    100.0
                    * (
                        float(candidate["workflow_jct_ms_p95"])
                        / float(per_tool["workflow_jct_ms_p95"])
                        - 1.0
                    ),
                    6,
                ),
                "computed_token_difference": (
                    int(candidate["computed_continuation_tokens"])
                    - int(per_tool["computed_continuation_tokens"])
                ),
            }
        unprotected = cells[f"{name}::unprotected_lru"]
        comparisons[f"{name}::per_tool_vs_unprotected"] = {
            "load_level": name,
            "candidate": "per_tool_value",
            "throughput_gain_pct": round(
                100.0
                * (
                    float(per_tool["throughput_workflows_per_s_mean"])
                    / float(unprotected["throughput_workflows_per_s_mean"])
                    - 1.0
                ),
                6,
            ),
            "mean_jct_gain_ms": round(
                float(unprotected["workflow_jct_ms_mean"])
                - float(per_tool["workflow_jct_ms_mean"]),
                6,
            ),
            "computed_token_difference": (
                int(per_tool["computed_continuation_tokens"])
                - int(unprotected["computed_continuation_tokens"])
            ),
        }
    claim_agents = [
        agent
        for session in rows
        for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
    ]
    claimed = sum(int(agent["arrival_claimed_blocks"]) for agent in claim_agents)
    released = sum(
        int(agent["arrival_claim_released_blocks"]) for agent in claim_agents
    )
    moderate = comparisons["moderate::raw_conditional_vs_per_tool"]
    high = comparisons["high::raw_conditional_vs_per_tool"]
    return {
        "sessions": len(rows),
        "workflow_runs": sum(len(row["workflow_rows"]) for row in rows),
        "cells": cells,
        "comparisons": comparisons,
        "load_interaction": {
            "metric": "raw high-load gain minus raw moderate-load gain",
            "percentage_points": round(
                float(high["throughput_gain_pct"])
                - float(moderate["throughput_gain_pct"]),
                6,
            ),
        },
        "arrival_claim_accounting": {
            "claimed_blocks": claimed,
            "released_at_admission_blocks": released,
            "not_released_at_admission_blocks": claimed - released,
        },
    }


def evaluate_gates(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    measurement = config["measurement"]
    expected_ids = set(config["selection"]["resolved_workflow_ids"])
    workflows = [
        workflow for session in sessions for workflow in session["workflow_rows"]
    ]
    agents = [agent for workflow in workflows for agent in workflow["agents"]]
    cells = summary["cells"]
    integrity = {
        "session_count": len(sessions) == int(measurement["expected_sessions"]),
        "workflow_run_count": summary["workflow_runs"]
        == int(measurement["expected_workflow_runs"]),
        "cell_balance": len(cells) == 8
        and all(
            int(cell["sessions"]) == int(measurement["repeats"])
            for cell in cells.values()
        ),
        "prospective_population_complete": all(
            {row["workflow_id"] for row in session["workflow_rows"]} == expected_ids
            for session in sessions
        ),
        "prior_physical_workflows_excluded": expected_ids.isdisjoint(
            set(config["selection"]["excluded_workflow_ids"])
        ),
        "tool_results_reproduced": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for agent in agents
        ),
        "open_loop_arrival_lag": _percentile(
            [float(workflow["arrival_lag_ms"]) for workflow in workflows], 0.95
        )
        <= float(config["gates"]["max_p95_arrival_lag_ms"]),
        "real_overlap": all(
            int(cells[f"{level}::per_tool_value"]["realized_max_overlap_min"])
            >= int(config["gates"]["min_overlap_by_load"][level])
            for level in ("moderate", "high")
        ),
        "no_synthetic_pressure": all(
            int(session["synthetic_pressure_requests"]) == 0 for session in sessions
        ),
        "immediate_tool_start": _percentile(
            [float(agent["load_to_tool_start_ms"]) for agent in agents], 0.95
        )
        <= float(config["gates"]["max_p95_load_to_tool_start_ms"]),
        "arrival_claim_accounting_bounded": arrival_claim_accounting_is_bounded(
            sessions
        ),
        "final_protections_cleared": int(
            (environment["final_kv_cache_snapshot"].get("ttl_retention") or {}).get(
                "active_protections", -1
            )
        )
        == 0,
    }
    primary = summary["comparisons"]["high::raw_conditional_vs_per_tool"]
    signal = {
        "raw_high_throughput_gain": float(primary["throughput_gain_pct"])
        >= float(config["gates"]["min_raw_high_throughput_gain_pct"]),
        "raw_high_computed_token_noninferiority": int(
            primary["computed_token_difference"]
        )
        <= int(config["gates"]["max_computed_token_increase"]),
        "raw_high_p95_jct_guardrail": float(primary["p95_jct_change_pct"])
        <= float(config["gates"]["max_p95_jct_increase_pct"]),
    }
    integrity_passed = all(integrity.values())
    signal_passed = all(signal.values())
    if not integrity_passed:
        status = "HOLD_RUNTIME_INTEGRITY"
    elif signal_passed:
        status = "PROSPECTIVE_CONTEXTUAL_TTL_SIGNAL"
    else:
        status = "NO_PROSPECTIVE_CONTEXTUAL_TTL_SIGNAL"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "signal_passed": signal_passed,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "performance_results_are_exploratory": True,
        "scope": "fifteen_new_conflict_workflows_open_loop_single_4090",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1t" / str(config["run_id"])
    hash_checks = {}
    for name, item in config["inputs"]["frozen_files"].items():
        frozen = Path(item["path"])
        hash_checks[f"{name}_exists"] = frozen.is_file()
        hash_checks[f"{name}_hash"] = (
            frozen.is_file() and _sha256(frozen) == item["sha256"]
        )
    workflows = select_workflows(config)
    resolved_ids = [row["workflow_id"] for row in workflows]
    model_config_path = Path(config["model"]["path"]) / "config.json"
    checks = {
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "selected_workflows": len(workflows) == 15,
        "selected_ids_frozen": resolved_ids
        == config["selection"]["resolved_workflow_ids"],
        "excluded_ids_absent": set(resolved_ids).isdisjoint(
            set(config["selection"]["excluded_workflow_ids"])
        ),
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        **hash_checks,
    }
    geometry = (
        kv_geometry(json.loads(model_config_path.read_text()), block_size=16)
        if model_config_path.is_file()
        else None
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "selected_workflows": workflows,
        "kv_geometry": geometry,
        "environment": environment_probe(),
    }


def execute(
    config_path: Path,
    output_root: Path,
    command: str,
    *,
    source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    workflows = select_workflows(config)
    started = datetime.now(UTC)
    sessions, environment = asyncio.run(collect_gpu_sessions(config, workflows))
    summary = summarize_sessions(sessions, config)
    decision = evaluate_gates(summary, sessions, environment, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "mode": config["mode"],
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "selected_workflows": workflows,
        "summary": summary,
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "sessions.jsonl").open("w", encoding="utf-8") as handle:
        for row in sessions:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
    base_config = (
        (Path(config["base_config_path"]),) if "base_config_path" in config else ()
    )
    sources = tuple(
        dict.fromkeys(
            (
                config_path,
                *base_config,
                *source_paths,
                *frozen,
            )
        )
    )
    _write_json(
        run_dir / "hashes" / "source_manifest.json",
        {str(source): _sha256(source) for source in sources},
    )
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = _sha256(artifact)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result
