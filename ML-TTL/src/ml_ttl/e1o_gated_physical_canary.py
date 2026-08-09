"""Run the E1o frozen-gate physical workflow canary on one GPU."""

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
from ml_ttl.e1m_multi_scenario_development import _scenario_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1o_gated_physical_canary_config_v1"
RESULT_SCHEMA = "ml_ttl_e1o_gated_physical_canary_result_v1"
ARMS = ("per_tool_value", "raw_conditional", "gated_conditional")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1o config schema")
    required = {
        "experiment_id", "run_id", "mode", "model", "engine", "inputs",
        "measurement", "selection", "gates", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1o config keys: {missing}")
    if config["mode"] != "frozen_gate_physical_canary":
        raise ValueError("E1o requires frozen_gate_physical_canary mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if int(engine["block_size"]) != 16:
        raise ValueError("E1o is frozen to 16-token blocks")
    if int(engine["num_gpu_blocks_override"]) != 256:
        raise ValueError("E1o is frozen to 256 configured blocks")
    if int(engine["max_num_seqs"]) != 1:
        raise ValueError("E1o requires single-sequence evictable pressure")
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1o arm vocabulary changed")
    if int(measurement["repeats"]) != 1:
        raise ValueError("E1o canary requires one repeat")
    if int(measurement["expected_workflows"]) != 6:
        raise ValueError("E1o canary requires six workflows")
    if int(measurement["expected_trials"]) != 18:
        raise ValueError("E1o canary requires eighteen physical trials")
    targets = config["selection"]["strata_targets"]
    expected = {
        ("join", "fallback"): 1,
        ("join", "retain"): 1,
        ("race", "fallback"): 2,
        ("race", "retain"): 1,
        ("screen", "retain"): 1,
    }
    observed = {
        (str(row["workflow_type"]), str(row["gate_action"])): int(row["count"])
        for row in targets
    }
    if observed != expected:
        raise ValueError("E1o frozen selection strata changed")
    if float(config["selection"].get("threshold", -1.0)) != 0.65:
        raise ValueError("E1o frozen gate threshold changed")
    if float(measurement["arrival_claim_max_ms"]) <= 0:
        raise ValueError("arrival claim bound must be positive")
    return config


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_events(config: dict[str, Any]) -> dict[str, tuple[HoldoutEvent, ...]]:
    grouped: dict[str, list[HoldoutEvent]] = defaultdict(list)
    for row in _read_jsonl(Path(config["inputs"]["events_path"])):
        row.pop("schema_version", None)
        event = HoldoutEvent(**row)
        grouped[event.workflow_id].append(event)
    return {
        workflow_id: tuple(sorted(rows, key=lambda event: event.agent_index))
        for workflow_id, rows in grouped.items()
    }


def select_workflows(config: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = config["inputs"]
    events = load_events(config)
    decisions = {
        row["workflow_id"]: row
        for row in _read_jsonl(Path(inputs["decisions_path"]))
    }
    predictions = _read_jsonl(Path(inputs["predictions_path"]))
    seed = str(config["selection"]["selection_seed"])
    threshold = float(config["selection"]["threshold"])
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    excluded = set(config["selection"].get("excluded_workflow_ids", ()))
    for prediction in predictions:
        expected_fallback = float(prediction["harm_probability"]) >= threshold
        if bool(prediction["fallback_to_per_tool"]) != expected_fallback:
            raise ValueError("frozen prediction disagrees with threshold semantics")
        workflow_id = str(prediction["workflow_id"])
        if workflow_id in excluded:
            continue
        decision = decisions[workflow_id]
        per_tool = [float(value) for value in decision["per_tool_action_ms"]]
        conditional = [float(value) for value in decision["conditional_action_ms"]]
        per_tool_selected = {i for i, value in enumerate(per_tool) if value > 0}
        conditional_selected = {i for i, value in enumerate(conditional) if value > 0}
        if per_tool_selected == conditional_selected:
            continue
        gate_action = "fallback" if prediction["fallback_to_per_tool"] else "retain"
        key = (str(prediction["workflow_type"]), gate_action)
        groups[key].append({
            "workflow_id": workflow_id,
            "scenario_id": str(prediction["scenario_id"]),
            "workflow_type": str(prediction["workflow_type"]),
            "gate_action": gate_action,
            "harm_probability": float(prediction["harm_probability"]),
            "per_tool_value_ttls_ms": per_tool,
            "raw_conditional_ttls_ms": conditional,
            "gated_conditional_ttls_ms": per_tool if gate_action == "fallback" else conditional,
        })
    selected = []
    for target in config["selection"]["strata_targets"]:
        key = (str(target["workflow_type"]), str(target["gate_action"]))
        candidates = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['workflow_id']}".encode("utf-8")
            ).hexdigest(),
        )
        count = int(target["count"])
        if len(candidates) < count:
            raise ValueError(f"insufficient frozen candidates for {key}")
        selected.extend(candidates[:count])
    selected.sort(key=lambda row: hashlib.sha256(
        f"order:{seed}:{row['workflow_id']}".encode("utf-8")
    ).hexdigest())
    for spec in selected:
        workflow_events = events[spec["workflow_id"]]
        if len(workflow_events) != 3:
            raise ValueError(f"workflow {spec['workflow_id']} does not have three agents")
        spec.update({
            "workflow_index": int(workflow_events[0].workflow_index),
            "value_profile": str(workflow_events[0].context_profile),
            "team_profile": str(workflow_events[0].team_profile),
            "prefix_tokens": [event.prefix_tokens for event in workflow_events],
            "query_patterns": [event.query_pattern for event in workflow_events],
            "scope_profiles": [event.scope_profile for event in workflow_events],
            "raw_match_counts": [event.match_count for event in workflow_events],
            "raw_outcomes": [event.outcome for event in workflow_events],
        })
    return selected


def arm_order(template_index: int, repeat_index: int = 0) -> tuple[str, ...]:
    rotations = (
        ARMS,
        ("raw_conditional", "gated_conditional", "per_tool_value"),
        ("gated_conditional", "per_tool_value", "raw_conditional"),
    )
    order = rotations[template_index % len(rotations)]
    return order if repeat_index % 2 == 0 else tuple(reversed(order))


def policy_ttls(spec: dict[str, Any], arm: str) -> list[float]:
    key = {
        "per_tool_value": "per_tool_value_ttls_ms",
        "raw_conditional": "raw_conditional_ttls_ms",
        "gated_conditional": "gated_conditional_ttls_ms",
    }[arm]
    return [float(value) for value in spec[key]]


def _scenario_runtime(config: dict[str, Any]) -> dict[str, tuple[dict[str, Any], tuple[Path, ...]]]:
    collection = json.loads(
        Path(config["inputs"]["collection_config_path"]).read_text(encoding="utf-8")
    )
    base = json.loads(Path(collection["inputs"]["base_config_path"]).read_text(encoding="utf-8"))
    result = {}
    for scenario in collection["scenarios"]:
        scenario_id = str(scenario["scenario_id"])
        scenario_config = _scenario_config(base, scenario)
        corpus_root = Path(scenario_config["corpus"]["root"])
        manifest = json.loads(
            (corpus_root / "CORPUS_MANIFEST.json").read_text(encoding="utf-8")
        )
        result[scenario_id] = (
            scenario_config,
            tuple(corpus_root / row["path"] for row in manifest["files"]),
        )
    return result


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
        "E1o frozen-gate continuation result.",
    )
    pressure_prompts = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1o pressure {index}.")
        for index, tokens in enumerate(measurement["pressure_tokens"])
    ]
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str, sampling: Any = plain):
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1o-{label}-{counter:05d}"
        )

    def continuum_sampling(
        *, program_id: str, agent: int, turn: int, prompt_tokens: int,
        ttl_ms: float, arm: str, spec: dict[str, Any],
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id, program_order=agent, turn_index=turn,
            total_turns=2, tool_name="search", ttl_ms=ttl_ms,
            mode=f"e1o_{arm}", prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0, arrival_claim_enabled=True,
            arrival_claim_max_ms=float(measurement["arrival_claim_max_ms"]),
            ttl_decision={
                "source": "e1n_frozen_reliability_gate",
                "policy": arm,
                "model_ttl_ms": ttl_ms,
                "gate_action": spec["gate_action"],
                "harm_probability": spec["harm_probability"],
            },
        )
        return SamplingParams(
            max_tokens=1, temperature=0.0, seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    async def run_tool(agent: int, event: HoldoutEvent, scenario_id: str):
        scenario_config, corpus_files = scenarios[scenario_id]
        targets = _targets_for(
            corpus_files, event.scope_profile, event.workflow_index, agent,
            scenario_config,
        )
        output = await asyncio.to_thread(
            _run_search, executable, targets, event.query_pattern,
            int(scenario_config["collection"]["rg_threads"]),
            float(scenario_config["collection"]["timeout_seconds"]),
        )
        return agent, output

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1o warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for repeat_index in range(int(measurement["repeats"])):
            for template_index, spec in enumerate(workflows):
                events = grouped[spec["workflow_id"]]
                prompts = [
                    _make_exact_tokens(
                        tokenizer, int(event.prefix_tokens),
                        f"E1o {spec['workflow_id']} agent {agent} {event.query_class}.",
                    )
                    for agent, event in enumerate(events)
                ]
                order = arm_order(template_index, repeat_index)
                for order_index, arm in enumerate(order):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-trial prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    trial_started = time.perf_counter()
                    model_ttls = policy_ttls(spec, arm)
                    trial_id = f"{spec['workflow_id']}-r{repeat_index}-{arm}"
                    programs = [f"e1o-{trial_id}-agent-{agent}" for agent in range(3)]
                    load_results = await asyncio.gather(*(
                        generate(
                            prompts[agent], f"load-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=0,
                                prompt_tokens=len(prompts[agent]),
                                ttl_ms=model_ttls[agent], arm=arm, spec=spec,
                            ),
                        )
                        for agent in range(3)
                    ))
                    after_load = await engine.get_kv_cache_snapshot()
                    tool_tasks = [
                        asyncio.create_task(run_tool(agent, event, spec["scenario_id"]))
                        for agent, event in enumerate(events)
                    ]
                    pressure_started = time.perf_counter()
                    pressure_tasks = [
                        asyncio.create_task(generate(prompt, f"pressure-{trial_id}-{index}"))
                        for index, prompt in enumerate(pressure_prompts)
                    ]
                    tool_outputs: list[dict[str, Any] | None] = [None, None, None]
                    continuation_tasks: dict[int, asyncio.Task[Any]] = {}
    
                    def submit_continuation(agent: int) -> None:
                        if agent in continuation_tasks:
                            return
                        continuation_tasks[agent] = asyncio.create_task(generate(
                            prompts[agent] + suffix, f"continue-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=1,
                                prompt_tokens=len(prompts[agent]) + len(suffix),
                                ttl_ms=0.0, arm=arm, spec=spec,
                            ),
                        ))
    
                    topology = str(spec["workflow_type"])
                    if topology == "race":
                        winners = [
                            agent for agent, outcome in enumerate(spec["raw_outcomes"])
                            if outcome == "reuse"
                        ]
                        if len(winners) > 1:
                            raise RuntimeError("race template has multiple frozen winners")
                        if winners:
                            winner = winners[0]
                            agent, output = await tool_tasks[winner]
                            tool_outputs[agent] = output
                            if output["match_count"] <= 0:
                                raise RuntimeError("frozen race winner no longer matches")
                            submit_continuation(winner)
                            await continuation_tasks[winner]
                        workflow_wall_ms = (time.perf_counter() - trial_started) * 1000.0
                        for agent, output in await asyncio.gather(*tool_tasks):
                            tool_outputs[agent] = output
                    else:
                        for completed in asyncio.as_completed(tool_tasks):
                            agent, output = await completed
                            tool_outputs[agent] = output
                            if topology == "screen" and output["match_count"] > 0:
                                submit_continuation(agent)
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
                        workflow_wall_ms = (time.perf_counter() - trial_started) * 1000.0
    
                    pressure_results = await asyncio.gather(*pressure_tasks)
                    pressure_wall_ms = (time.perf_counter() - pressure_started) * 1000.0
                    after_runtime = await engine.get_kv_cache_snapshot()
                    continuation_results = {
                        agent: task.result() for agent, task in continuation_tasks.items()
                    }
                    agent_rows = []
                    for agent, event in enumerate(events):
                        continuation = continuation_results.get(agent)
                        output = continuation[0] if continuation else None
                        telemetry = _kv_params(output) if output is not None else {}
                        cached = int(output.num_cached_tokens or 0) if output is not None else None
                        prompt_tokens = len(prompts[agent]) + len(suffix)
                        tool_output = tool_outputs[agent]
                        if tool_output is None:
                            raise RuntimeError("missing tool output after cleanup")
                        agent_rows.append({
                            "agent_index": agent,
                            "prefix_tokens": len(prompts[agent]),
                            "model_ttl_ms": model_ttls[agent],
                            "selected": model_ttls[agent] > 0,
                            "tool_match_count": int(tool_output["match_count"]),
                            "raw_match_count": int(event.match_count),
                            "tool_wall_ms": round(float(tool_output["tool_wall_ms"]), 6),
                            "continuation_requested": agent in continuation_results,
                            "cached_tokens": cached,
                            "computed_tokens": prompt_tokens - cached if cached is not None else None,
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
                            "load_retention": _kv_params(load_results[agent][0]).get(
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
                        "continuation_agents": sorted(continuation_results),
                        "agents": agent_rows,
                        "ttl_delta_after_load": _ttl_delta(baseline, after_load),
                        "ttl_delta_after_runtime": _ttl_delta(baseline, after_runtime),
                        "workflow_wall_ms": round(workflow_wall_ms, 6),
                        "pressure_wall_ms": round(pressure_wall_ms, 6),
                        "trial_cleanup_wall_ms": round(
                            (time.perf_counter() - trial_started) * 1000.0, 6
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


def paired_comparison(
    rows: list[dict[str, Any]], left: str, right: str,
) -> dict[str, Any]:
    lookup = {(row["workflow_id"], row["arm"]): row for row in rows}
    pairs = []
    for workflow_id in sorted({row["workflow_id"] for row in rows}):
        left_row = lookup[(workflow_id, left)]
        right_row = lookup[(workflow_id, right)]
        right_wall = float(right_row["workflow_wall_ms"])
        gain = right_wall - float(left_row["workflow_wall_ms"])
        pairs.append({
            "workflow_id": workflow_id,
            "gate_action": left_row["gate_action"],
            "gain_ms": gain,
            "relative_gain_fraction": gain / right_wall,
        })
    return {
        "left": left, "right": right, "paired_units": len(pairs),
        "mean_gain_ms": round(statistics.fmean(row["gain_ms"] for row in pairs), 6),
        "median_gain_ms": round(statistics.median(row["gain_ms"] for row in pairs), 6),
        "wins": sum(row["gain_ms"] > 0 for row in pairs),
        "pairs": pairs,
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
                int(row["ttl_delta_after_load"]["registered_blocks"])
                for row in selected
            ),
        }
    branches: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    for row in samples:
        branches[row["workflow_id"]].add(tuple(row["continuation_agents"]))
    return {
        "trials": len(samples),
        "workflow_templates": len({row["workflow_id"] for row in samples}),
        "tool_match_counts_reproduced": all(
            agent["tool_match_count"] == agent["raw_match_count"]
            for row in samples for agent in row["agents"]
        ),
        "branch_consistent_across_arms": all(len(paths) == 1 for paths in branches.values()),
        "arms": arms,
        "comparisons": {
            "gated_vs_per_tool": paired_comparison(
                samples, "gated_conditional", "per_tool_value"
            ),
            "gated_vs_raw": paired_comparison(
                samples, "gated_conditional", "raw_conditional"
            ),
        },
    }


def evaluate_gates(
    summary: dict[str, Any], rows: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> dict[str, Any]:
    specs = {row["workflow_id"]: row for row in workflows}
    pair_actions = {
        (row["workflow_id"], row["arm"]): [
            float(agent["model_ttl_ms"]) for agent in row["agents"]
        ]
        for row in rows
    }
    strata = defaultdict(int)
    for spec in workflows:
        strata[(spec["workflow_type"], spec["gate_action"])] += 1
    expected_strata = {
        (row["workflow_type"], row["gate_action"]): int(row["count"])
        for row in config["selection"]["strata_targets"]
    }

    def bounded_registration(row: dict[str, Any]) -> bool:
        planned = sum(
            int(agent["prefix_tokens"]) // int(config["engine"]["block_size"])
            for agent in row["agents"] if agent["selected"]
        )
        actual = int(row["ttl_delta_after_load"]["registered_blocks"])
        return planned - sum(agent["selected"] for agent in row["agents"]) <= actual <= planned

    integrity = {
        "trial_count": summary["trials"] == int(config["measurement"]["expected_trials"]),
        "workflow_count": summary["workflow_templates"] == 6,
        "frozen_strata": dict(strata) == expected_strata,
        "tool_results_reproduced": bool(summary["tool_match_counts_reproduced"]),
        "branch_consistency": bool(summary["branch_consistent_across_arms"]),
        "frozen_actions": all(
            pair_actions[(workflow_id, arm)] == policy_ttls(spec, arm)
            for workflow_id, spec in specs.items() for arm in ARMS
        ),
        "gate_semantics": all(
            spec["gated_conditional_ttls_ms"] == (
                spec["per_tool_value_ttls_ms"]
                if spec["gate_action"] == "fallback"
                else spec["raw_conditional_ttls_ms"]
            )
            for spec in workflows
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
    passed = all(integrity.values())
    return {
        "passed": passed,
        "integrity_checks": integrity,
        "status": (
            "READY_FOR_BOUNDED_CONFIRMATORY_PHYSICAL_AB"
            if passed else "HOLD_AND_DIAGNOSE_PHYSICAL_CANARY"
        ),
        "scope": "e1o_frozen_gate_physical_canary",
        "performance_results_are_descriptive": True,
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    inputs = config["inputs"]
    run_dir = project_root / "results" / "e1o" / str(config["run_id"])
    hash_checks = {}
    for name, item in inputs["frozen_files"].items():
        path = Path(item["path"])
        hash_checks[f"{name}_exists"] = path.is_file()
        hash_checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    workflows = select_workflows(config)
    model_config_path = Path(config["model"]["path"]) / "config.json"
    collection = json.loads(Path(inputs["collection_config_path"]).read_text())
    scenario_manifests = [
        Path(row["corpus_root"]) / "CORPUS_MANIFEST.json"
        for row in collection["scenarios"]
    ]
    checks = {
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "physical_trials_bounded": int(config["measurement"]["expected_trials"]) == 18,
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        "selected_workflows": len(workflows) == 6,
        "selection_divergent": all(
            {i for i, value in enumerate(row["per_tool_value_ttls_ms"]) if value > 0}
            != {i for i, value in enumerate(row["raw_conditional_ttls_ms"]) if value > 0}
            for row in workflows
        ),
        "selection_within_capacity": all(
            sum(
                int(tokens) // int(config["engine"]["block_size"])
                for tokens, ttl in zip(
                    row["prefix_tokens"], policy_ttls(row, arm), strict=True
                ) if ttl > 0
            ) <= int(config["measurement"]["policy_capacity_blocks"])
            for row in workflows for arm in ARMS
        ),
        "scenario_manifests_exist": all(path.is_file() for path in scenario_manifests),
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
