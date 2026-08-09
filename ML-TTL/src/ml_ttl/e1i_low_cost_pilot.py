"""Run the E1i-1 physical workflow performance pilot with real model TTLs."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1f_physical_ttl_value import _kv_params, _make_exact_tokens, _timed_generate, _ttl_delta
from ml_ttl.e1h_workflow_holdout import HoldoutEvent, _run_search, _targets_for, load_config as load_e1h_config
from ml_ttl.e1i_physical_workflow_canary import load_e1h_events


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1i_low_cost_pilot_config_v1"
RESULT_SCHEMA = "ml_ttl_e1i_low_cost_pilot_result_v1"
POLICIES = ("lru", "per_tool_value", "conditional_value")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1i-1 config schema")
    required = {
        "experiment_id", "run_id", "mode", "model", "engine", "inputs",
        "measurement", "selection", "workflows", "gates", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1i-1 config keys: {missing}")
    if config["mode"] != "low_cost_physical_performance_pilot":
        raise ValueError("E1i-1 requires low_cost_physical_performance_pilot mode")
    engine = config["engine"]
    measurement = config["measurement"]
    workflows = config["workflows"]
    if int(engine["block_size"]) != 16 or int(engine["num_gpu_blocks_override"]) != 256:
        raise ValueError("E1i-1 is frozen to a 16-token block and 256 configured blocks")
    if int(engine["max_num_seqs"]) < 7:
        raise ValueError("E1i-1 requires concurrent pressure and continuation capacity")
    if tuple(measurement["policies"]) != POLICIES:
        raise ValueError("E1i-1 policy vocabulary changed")
    if int(measurement["repeats"]) != 2:
        raise ValueError("E1i-1 requires two order-reversed repeats")
    if len(workflows) != 9 or len({row["workflow_id"] for row in workflows}) != 9:
        raise ValueError("E1i-1 requires nine unique workflow templates")
    strata = {(row["workflow_type"], row["value_profile"]) for row in workflows}
    expected_strata = {(topology, profile) for topology in ("join", "screen", "race") for profile in ("aligned", "crossed", "uniform")}
    if strata != expected_strata:
        raise ValueError("E1i-1 must cover all nine topology/value strata")
    action_divergence = 0
    selection_divergence = 0
    for row in workflows:
        for key in ("prefix_tokens", "query_patterns", "scope_profiles", "raw_match_counts", "raw_outcomes"):
            if len(row[key]) != 3:
                raise ValueError(f"workflow {row['workflow_id']} has invalid {key}")
        for policy in ("per_tool_value", "conditional_value"):
            ttls = row[f"{policy}_ttls_ms"]
            if len(ttls) != 3 or any(float(value) not in {0.0, 10.0, 20.0, 40.0} for value in ttls):
                raise ValueError("pilot TTL must be an unmodified frozen model action")
            selected_blocks = sum(
                int(tokens) // int(engine["block_size"])
                for tokens, ttl in zip(row["prefix_tokens"], ttls, strict=True)
                if float(ttl) > 0
            )
            if selected_blocks > int(measurement["policy_capacity_blocks"]):
                raise ValueError("frozen selection exceeds policy capacity")
        per_tool = tuple(float(value) for value in row["per_tool_value_ttls_ms"])
        conditional = tuple(float(value) for value in row["conditional_value_ttls_ms"])
        action_divergence += per_tool != conditional
        selection_divergence += {
            i for i, value in enumerate(per_tool) if value > 0
        } != {i for i, value in enumerate(conditional) if value > 0}
    if action_divergence != int(config["selection"]["expected_action_divergent_templates"]):
        raise ValueError("frozen TTL-action divergence changed")
    if selection_divergence != int(config["selection"]["expected_selection_divergent_templates"]):
        raise ValueError("frozen selection divergence changed")
    expected_trials = len(workflows) * len(POLICIES) * int(measurement["repeats"])
    if int(measurement["expected_trials"]) != expected_trials:
        raise ValueError("expected trial count differs from the frozen schedule")
    return config


def policy_order(template_index: int, repeat_index: int) -> tuple[str, ...]:
    rotations = (
        POLICIES,
        ("conditional_value", "per_tool_value", "lru"),
        ("per_tool_value", "lru", "conditional_value"),
    )
    order = rotations[template_index % len(rotations)]
    return order if repeat_index == 0 else tuple(reversed(order))


def _policy_ttls(spec: dict[str, Any], policy: str) -> list[float]:
    if policy == "lru":
        return [0.0, 0.0, 0.0]
    return [float(value) for value in spec[f"{policy}_ttls_ms"]]


def validate_frozen_workflows(
    config: dict[str, Any], grouped: dict[str, tuple[HoldoutEvent, ...]]
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for spec in config["workflows"]:
        events = grouped.get(str(spec["workflow_id"]), ())
        checks[f"{spec['workflow_id']}_exists"] = len(events) == 3
        if len(events) != 3:
            continue
        checks[f"{spec['workflow_id']}_metadata"] = (
            int(events[0].workflow_index) == int(spec["workflow_index"])
            and all(event.workflow_type == spec["workflow_type"] for event in events)
            and all(event.context_profile == spec["value_profile"] for event in events)
            and all(event.team_profile == spec["team_profile"] for event in events)
            and [event.prefix_tokens for event in events] == spec["prefix_tokens"]
            and [event.query_pattern for event in events] == spec["query_patterns"]
            and [event.scope_profile for event in events] == spec["scope_profiles"]
            and [event.match_count for event in events] == spec["raw_match_counts"]
            and [event.outcome for event in events] == spec["raw_outcomes"]
        )
    return checks


async def collect_gpu_trials(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
    e1h_config = load_e1h_config(Path(config["inputs"]["e1h_config_path"]))
    corpus_root = Path(e1h_config["corpus"]["root"])
    corpus_manifest = json.loads((corpus_root / "CORPUS_MANIFEST.json").read_text(encoding="utf-8"))
    corpus_files = tuple(corpus_root / row["path"] for row in corpus_manifest["files"])
    executable = shutil.which(str(e1h_config["collection"]["executable"]))
    if executable is None:
        raise RuntimeError("rg executable is unavailable")
    grouped = load_e1h_events(config)
    tokenizer = AutoTokenizer.from_pretrained(model["tokenizer_path"], trust_remote_code=True)
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model["path"], tokenizer=model["tokenizer_path"], trust_remote_code=True,
            dtype=engine_config["dtype"], max_model_len=int(engine_config["max_model_len"]),
            max_num_seqs=int(engine_config["max_num_seqs"]),
            max_num_batched_tokens=int(engine_config["max_num_batched_tokens"]),
            gpu_memory_utilization=float(engine_config["gpu_memory_utilization"]),
            num_gpu_blocks_override=int(engine_config["num_gpu_blocks_override"]),
            enforce_eager=True, enable_prefix_caching=True,
            disable_hybrid_kv_cache_manager=True, disable_log_stats=True,
            enable_log_requests=False, generation_config="vllm", scheduling_policy="priority",
            scheduler_cls="offload.integrations.vllm_current_continuum.CurrentVLLMContinuumScheduler",
            seed=int(measurement["seed"]),
        )
    )
    adapter = CurrentVLLMContinuumAdapter(block_size=int(engine_config["block_size"]))
    plain_sampling = SamplingParams(max_tokens=1, temperature=0.0, seed=int(measurement["seed"]))
    suffix = _make_exact_tokens(tokenizer, int(measurement["probe_suffix_tokens"]), "E1i-1 continuation result.")
    pressure_prompts = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1i-1 pressure {index}.")
        for index, tokens in enumerate(measurement["pressure_tokens"])
    ]
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str, sampling: Any = plain_sampling):
        nonlocal counter
        counter += 1
        return await _timed_generate(engine, sampling, token_ids, f"e1i1-{label}-{counter:05d}")

    def continuum_sampling(*, program_id: str, agent: int, turn: int, prompt_tokens: int, ttl_ms: float, policy: str) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id, program_order=agent, turn_index=turn, total_turns=2,
            tool_name="search", ttl_ms=ttl_ms, mode=policy, prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0,
            ttl_decision={"source": "e1h_frozen_policy", "policy": policy, "model_ttl_ms": ttl_ms},
        )
        return SamplingParams(
            max_tokens=1, temperature=0.0, seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    async def run_tool(agent: int, event: HoldoutEvent) -> tuple[int, dict[str, Any]]:
        targets = _targets_for(corpus_files, event.scope_profile, event.workflow_index, agent, e1h_config)
        output = await asyncio.to_thread(
            _run_search, executable, targets, event.query_pattern,
            int(e1h_config["collection"]["rg_threads"]),
            float(e1h_config["collection"]["timeout_seconds"]),
        )
        return agent, output

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1i-1 warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for repeat_index in range(int(measurement["repeats"])):
            for template_index, spec in enumerate(config["workflows"]):
                events = grouped[spec["workflow_id"]]
                prompts = [
                    _make_exact_tokens(
                        tokenizer, int(event.prefix_tokens),
                        f"E1i-1 {spec['workflow_id']} agent {agent} {event.query_class}.",
                    )
                    for agent, event in enumerate(events)
                ]
                order = policy_order(template_index, repeat_index)
                for order_index, policy in enumerate(order):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-trial prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    trial_started = time.perf_counter()
                    decision_started = time.perf_counter_ns()
                    model_ttls = _policy_ttls(spec, policy)
                    decision_overhead_us = (time.perf_counter_ns() - decision_started) / 1000.0
                    trial_id = f"{spec['workflow_id']}-r{repeat_index}-{policy}"
                    programs = [f"e1i1-{trial_id}-agent-{agent}" for agent in range(3)]
                    load_results = await asyncio.gather(*(
                        generate(
                            prompts[agent], f"load-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=0,
                                prompt_tokens=len(prompts[agent]), ttl_ms=model_ttls[agent], policy=policy,
                            ),
                        )
                        for agent in range(3)
                    ))
                    after_load = await engine.get_kv_cache_snapshot()

                    tool_tasks = [asyncio.create_task(run_tool(agent, event)) for agent, event in enumerate(events)]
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
                        continuation_tasks[agent] = asyncio.create_task(
                            generate(
                                prompts[agent] + suffix, f"continue-{trial_id}-a{agent}",
                                continuum_sampling(
                                    program_id=programs[agent], agent=agent, turn=1,
                                    prompt_tokens=len(prompts[agent]) + len(suffix), ttl_ms=0.0, policy=policy,
                                ),
                            )
                        )

                    topology = str(spec["workflow_type"])
                    if topology == "race":
                        frozen_winners = [
                            agent for agent, outcome in enumerate(spec["raw_outcomes"])
                            if outcome == "reuse"
                        ]
                        if len(frozen_winners) > 1:
                            raise RuntimeError("race template has multiple frozen winners")
                        winner = frozen_winners[0] if frozen_winners else None
                        if winner is not None:
                            agent, output = await tool_tasks[winner]
                            tool_outputs[agent] = output
                            if output["match_count"] <= 0:
                                raise RuntimeError("frozen race winner no longer matches")
                            submit_continuation(winner)
                            await continuation_tasks[winner]
                            workflow_wall_ms = (time.perf_counter() - trial_started) * 1000.0
                        else:
                            for agent, output in await asyncio.gather(*tool_tasks):
                                tool_outputs[agent] = output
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
                            eligible = sum(bool(output and output["match_count"] > 0) for output in tool_outputs)
                            if eligible >= int(e1h_config["collection"]["join_quorum"]):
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
                        cached_tokens = int(output.num_cached_tokens or 0) if output is not None else None
                        prompt_tokens = len(prompts[agent]) + len(suffix)
                        tool_output = tool_outputs[agent]
                        if tool_output is None:
                            raise RuntimeError("missing tool output after trial cleanup")
                        agent_rows.append({
                            "agent_index": agent,
                            "query_class": event.query_class,
                            "scope_profile": event.scope_profile,
                            "prefix_tokens": len(prompts[agent]),
                            "benefit_ms": event.benefit_ms,
                            "model_ttl_ms": model_ttls[agent],
                            "selected": model_ttls[agent] > 0,
                            "tool_match_count": int(tool_output["match_count"]),
                            "raw_match_count": int(event.match_count),
                            "tool_wall_ms": round(float(tool_output["tool_wall_ms"]), 6),
                            "continuation_requested": agent in continuation_results,
                            "cached_tokens": cached_tokens,
                            "computed_tokens": prompt_tokens - cached_tokens if cached_tokens is not None else None,
                            "ttft_ms": round(continuation[1], 6) if continuation else None,
                            "wall_ms": round(continuation[2], 6) if continuation else None,
                            "queue_wait_ms": round(float(telemetry.get("continuum_queue_wait_ms", 0.0)), 6) if continuation else None,
                            "continuation_was_pinned": bool(telemetry.get("continuum_continuation_was_pinned", False)),
                            "prior_kv_outcome": telemetry.get("continuum_prior_kv_outcome"),
                            "prior_release": telemetry.get("continuum_prior_release"),
                            "load_retention": _kv_params(load_results[agent][0]).get("continuum_retention_snapshot"),
                        })
                    samples.append({
                        "trial_id": trial_id,
                        "workflow_id": spec["workflow_id"],
                        "workflow_index": int(events[0].workflow_index),
                        "workflow_type": topology,
                        "value_profile": spec["value_profile"],
                        "policy": policy,
                        "repeat_index": repeat_index,
                        "policy_order": list(order),
                        "policy_order_index": order_index,
                        "ttl_action_divergent": spec["per_tool_value_ttls_ms"] != spec["conditional_value_ttls_ms"],
                        "continuation_agents": sorted(continuation_results),
                        "agents": agent_rows,
                        "decision_overhead_us": round(decision_overhead_us, 6),
                        "ttl_delta_after_load": _ttl_delta(baseline, after_load),
                        "ttl_delta_after_runtime": _ttl_delta(baseline, after_runtime),
                        "workflow_wall_ms": round(workflow_wall_ms, 6),
                        "pressure_wall_ms": round(pressure_wall_ms, 6),
                        "trial_cleanup_wall_ms": round((time.perf_counter() - trial_started) * 1000.0, 6),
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
        "python_version": platform.python_version(), "python_executable": os.path.realpath(os.sys.executable),
        "vllm_version": vllm.__version__, "vllm_module_file": str(Path(vllm.__file__).resolve()),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu_name": properties.name, "gpu_memory_bytes": int(properties.total_memory),
        "final_kv_cache_snapshot": final_snapshot,
    }


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires values")
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _cluster_bootstrap_gain(
    pair_rows: list[dict[str, Any]], repetitions: int, seed: int
) -> list[float]:
    by_template: dict[str, list[float]] = defaultdict(list)
    for row in pair_rows:
        by_template[row["workflow_id"]].append(float(row["relative_gain_fraction"]))
    templates = sorted(by_template)
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sampled = [templates[rng.randrange(len(templates))] for _ in templates]
        estimates.append(statistics.fmean(
            value for template in sampled for value in by_template[template]
        ))
    return sorted(estimates)


def paired_comparison(
    rows: list[dict[str, Any]], left: str, right: str, config: dict[str, Any]
) -> dict[str, Any]:
    lookup = {(row["workflow_id"], row["repeat_index"], row["policy"]): row for row in rows}
    pairs = []
    for workflow_id in sorted({row["workflow_id"] for row in rows}):
        for repeat_index in range(int(config["measurement"]["repeats"])):
            left_row = lookup[(workflow_id, repeat_index, left)]
            right_row = lookup[(workflow_id, repeat_index, right)]
            right_wall = float(right_row["workflow_wall_ms"])
            pairs.append({
                "workflow_id": workflow_id,
                "repeat_index": repeat_index,
                "gain_ms": right_wall - float(left_row["workflow_wall_ms"]),
                "relative_gain_fraction": (right_wall - float(left_row["workflow_wall_ms"])) / right_wall,
            })
    bootstrap = _cluster_bootstrap_gain(
        pairs, int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"]) + (0 if right == "per_tool_value" else 1),
    )
    return {
        "left": left, "right": right, "paired_units": len(pairs), "template_clusters": len({row['workflow_id'] for row in pairs}),
        "mean_gain_ms": round(statistics.fmean(row["gain_ms"] for row in pairs), 6),
        "median_gain_ms": round(statistics.median(row["gain_ms"] for row in pairs), 6),
        "mean_relative_gain_fraction": round(statistics.fmean(row["relative_gain_fraction"] for row in pairs), 8),
        "relative_gain_90ci_fraction": [round(_percentile(bootstrap, 0.05), 8), round(_percentile(bootstrap, 0.95), 8)],
        "wins": sum(row["gain_ms"] > 0 for row in pairs), "ties": sum(row["gain_ms"] == 0 for row in pairs),
        "pairs": pairs,
    }


def summarize_trials(samples: Iterable[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    rows = list(samples)
    policies = {}
    for policy in POLICIES:
        trials = [row for row in rows if row["policy"] == policy]
        agents = [agent for row in trials for agent in row["agents"]]
        continuations = [agent for agent in agents if agent["continuation_requested"]]
        policies[policy] = {
            "trials": len(trials),
            "workflow_wall_ms_mean": round(statistics.fmean(float(row["workflow_wall_ms"]) for row in trials), 6),
            "workflow_wall_ms_median": round(statistics.median(float(row["workflow_wall_ms"]) for row in trials), 6),
            "workflow_wall_ms_p95": round(_percentile([float(row["workflow_wall_ms"]) for row in trials], 0.95), 6),
            "effective_workflows_per_second": round(1000.0 / statistics.fmean(float(row["workflow_wall_ms"]) for row in trials), 6),
            "continuation_ttft_ms_median": round(statistics.median(float(agent["ttft_ms"]) for agent in continuations), 6) if continuations else None,
            "continuation_queue_wait_ms_median": round(statistics.median(float(agent["queue_wait_ms"]) for agent in continuations), 6) if continuations else None,
            "computed_continuation_tokens": sum(int(agent["computed_tokens"] or 0) for agent in continuations),
            "cached_continuation_tokens": sum(int(agent["cached_tokens"] or 0) for agent in continuations),
            "selected_objects": sum(bool(agent["selected"]) for agent in agents),
            "selected_reuse_objects": sum(bool(agent["selected"] and agent["continuation_requested"]) for agent in agents),
            "selected_reused_objects": sum(bool(agent["selected"] and agent["continuation_requested"] and agent["prior_kv_outcome"] == "reused") for agent in agents),
            "registered_blocks": sum(int(row["ttl_delta_after_load"]["registered_blocks"]) for row in trials),
            "expired_blocks": sum(int(row["ttl_delta_after_runtime"]["expired_blocks"]) for row in trials),
            "forced_evict_blocks": sum(int(row["ttl_delta_after_runtime"]["forced_evict_blocks"]) for row in trials),
            "decision_overhead_us_median": round(statistics.median(float(row["decision_overhead_us"]) for row in trials), 6),
        }
    branch_groups: dict[tuple[str, int], set[tuple[int, ...]]] = defaultdict(set)
    for row in rows:
        branch_groups[(row["workflow_id"], row["repeat_index"])].add(tuple(row["continuation_agents"]))
    comparisons = {
        "conditional_vs_per_tool": paired_comparison(rows, "conditional_value", "per_tool_value", config),
        "conditional_vs_lru": paired_comparison(rows, "conditional_value", "lru", config),
        "per_tool_vs_lru": paired_comparison(rows, "per_tool_value", "lru", config),
    }
    return {
        "trials": len(rows), "workflow_templates": len({row["workflow_id"] for row in rows}),
        "ttl_action_divergent_templates": len({row["workflow_id"] for row in rows if row["ttl_action_divergent"]}),
        "tool_match_counts_reproduced": all(agent["tool_match_count"] == agent["raw_match_count"] for row in rows for agent in row["agents"]),
        "branch_consistent_across_policies": all(len(values) == 1 for values in branch_groups.values()),
        "policies": policies, "comparisons": comparisons,
    }


def evaluate_gates(
    summary: dict[str, Any], samples: Iterable[dict[str, Any]], environment: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    rows = list(samples)
    repeats = int(config["measurement"]["repeats"])
    expected_registered = {}
    for policy in ("per_tool_value", "conditional_value"):
        expected_registered[policy] = repeats * sum(
            int(tokens) // int(config["engine"]["block_size"])
            for spec in config["workflows"]
            for tokens, ttl in zip(spec["prefix_tokens"], spec[f"{policy}_ttls_ms"], strict=True)
            if float(ttl) > 0
        )
    integrity = {
        "trial_count": summary["trials"] == int(config["measurement"]["expected_trials"]),
        "workflow_coverage": summary["workflow_templates"] == 9,
        "action_divergence_coverage": summary["ttl_action_divergent_templates"] == int(config["selection"]["expected_action_divergent_templates"]),
        "tool_results_reproduced": bool(summary["tool_match_counts_reproduced"]),
        "branch_consistency": bool(summary["branch_consistent_across_policies"]),
        "lru_registers_zero": summary["policies"]["lru"]["registered_blocks"] == 0,
        "per_tool_registration_bounded": (
            0 <= expected_registered["per_tool_value"] - summary["policies"]["per_tool_value"]["registered_blocks"]
            <= summary["policies"]["per_tool_value"]["selected_objects"]
        ),
        "conditional_registration_bounded": (
            0 <= expected_registered["conditional_value"] - summary["policies"]["conditional_value"]["registered_blocks"]
            <= summary["policies"]["conditional_value"]["selected_objects"]
        ),
        "final_protections_cleared": int((environment["final_kv_cache_snapshot"].get("ttl_retention") or {}).get("active_protections", -1)) == 0,
        "no_cpu_offload": all(not bool((agent.get("load_retention") or {}).get("cpu_connector_enabled", False)) for row in rows for agent in row["agents"]),
    }
    comparison = summary["comparisons"]["conditional_vs_per_tool"]
    conditional = summary["policies"]["conditional_value"]
    per_tool = summary["policies"]["per_tool_value"]
    performance = {
        "positive_mean_jct_gain": float(comparison["mean_gain_ms"]) > 0.0,
        "optimistic_gain_reaches_one_percent": float(comparison["relative_gain_90ci_fraction"][1]) >= float(config["gates"]["min_optimistic_relative_gain_fraction"]),
        "computed_tokens_noninferior": int(conditional["computed_continuation_tokens"]) <= int(per_tool["computed_continuation_tokens"]),
        "p95_jct_guardrail": float(conditional["workflow_wall_ms_p95"]) <= float(config["gates"]["max_p95_jct_ratio"]) * float(per_tool["workflow_wall_ms_p95"]),
    }
    if not all(integrity.values()):
        status = "HOLD_AND_DIAGNOSE"
    elif all(performance.values()):
        status = "ADVANCE_TO_CONFIRMATORY_PHYSICAL_AB"
    elif (
        summary["comparisons"]["conditional_vs_lru"]["mean_gain_ms"] > 0
        and summary["comparisons"]["per_tool_vs_lru"]["mean_gain_ms"] > 0
    ):
        status = "CONVERGE_TO_VALUE_AWARE_TTL_CONDITIONAL_INCREMENT_UNRESOLVED"
    else:
        status = "STOP_OR_REDESIGN_PHYSICAL_TTL_PATH"
    return {
        "passed": all(integrity.values()) and all(performance.values()),
        "integrity_checks": integrity, "performance_checks": performance,
        "status": status, "scope": "e1i_low_cost_physical_performance_pilot",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    inputs = config["inputs"]
    run_dir = project_root / "results" / "e1i" / str(config["run_id"])
    grouped = load_e1h_events(config) if Path(inputs["e1h_events_path"]).is_file() else {}
    frozen_checks = validate_frozen_workflows(config, grouped) if grouped else {}
    hash_checks = {}
    for name, item in inputs["frozen_files"].items():
        item_path = Path(item["path"])
        hash_checks[f"{name}_exists"] = item_path.is_file()
        hash_checks[f"{name}_hash"] = item_path.is_file() and _sha256(item_path) == item["sha256"]
    model_path = Path(config["model"]["path"])
    model_config_path = model_path / "config.json"
    pressure_blocks = sum(int(value) // int(config["engine"]["block_size"]) for value in config["measurement"]["pressure_tokens"])
    usable_blocks = int(config["engine"]["num_gpu_blocks_override"]) - 1
    checks = {
        "model_path_exists": model_path.is_dir(), "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(), "rg_available": shutil.which("rg") is not None,
        "pressure_exceeds_policy_headroom": pressure_blocks > usable_blocks - int(config["measurement"]["policy_capacity_blocks"]),
        "physical_trials_bounded": int(config["measurement"]["expected_trials"]) == 54,
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        **hash_checks, **frozen_checks,
    }
    geometry = kv_geometry(json.loads(model_config_path.read_text()), block_size=int(config["engine"]["block_size"])) if model_config_path.is_file() else None
    return {
        "passed": all(checks.values()), "checks": checks, "kv_geometry": geometry,
        "capacity": {"configured_blocks": int(config["engine"]["num_gpu_blocks_override"]), "usable_blocks": usable_blocks, "policy_capacity_blocks": int(config["measurement"]["policy_capacity_blocks"]), "pressure_blocks": pressure_blocks},
        "environment": environment_probe(),
    }


def execute(
    config_path: Path, output_root: Path, command: str, *, source_paths: Iterable[Path] = ()
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    model_config = json.loads((Path(config["model"]["path"]) / "config.json").read_text())
    geometry = kv_geometry(model_config, block_size=int(config["engine"]["block_size"]))
    started = datetime.now(UTC)
    samples, environment = asyncio.run(collect_gpu_trials(config))
    summary = summarize_trials(samples, config)
    decision = evaluate_gates(summary, samples, environment, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA, "experiment_id": config["experiment_id"],
        "run_id": config["run_id"], "mode": config["mode"],
        "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "kv_geometry": geometry, "summary": summary, "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "trials.jsonl").open("w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen_paths = tuple(Path(item["path"]) for item in config["inputs"]["frozen_files"].values())
    source_manifest = {str(path): _sha256(path) for path in tuple(dict.fromkeys((config_path, *source_paths, *frozen_paths)))}
    _write_json(run_dir / "hashes" / "source_manifest.json", source_manifest)
    manifest = {}
    for item_path in sorted(run_dir.rglob("*")):
        if item_path.is_file() and item_path.name != "manifest.json":
            manifest[str(item_path.relative_to(run_dir))] = _sha256(item_path)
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
