"""Run the E1j-1 workflow A/B for arrival-to-admission claims."""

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
from ml_ttl.e1f_physical_ttl_value import (
    _kv_params,
    _make_exact_tokens,
    _timed_generate,
    _ttl_delta,
)
from ml_ttl.e1h_workflow_holdout import (
    HoldoutEvent,
    _run_search,
    _targets_for,
    load_config as load_e1h_config,
)
from ml_ttl.e1i_low_cost_pilot import (
    load_config as load_e1i_config,
    validate_frozen_workflows,
)
from ml_ttl.e1i_physical_workflow_canary import load_e1h_events


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1j_workflow_ab_config_v1"
RESULT_SCHEMA = "ml_ttl_e1j_workflow_ab_result_v1"
ARMS = ("current_expiry", "arrival_claim")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1j-1 config schema")
    required = {
        "experiment_id", "run_id", "mode", "model", "engine", "inputs",
        "measurement", "statistics", "gates", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1j-1 config keys: {missing}")
    if config["mode"] != "arrival_claim_workflow_ab":
        raise ValueError("E1j-1 requires arrival_claim_workflow_ab mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if int(engine["block_size"]) != 16 or int(engine["num_gpu_blocks_override"]) != 256:
        raise ValueError("E1j-1 is frozen to 16-token blocks and 256 blocks")
    pressure_mode = str(measurement.get("pressure_mode", "concurrent_hard_pressure"))
    if pressure_mode == "single_sequence_evictable":
        if int(engine["max_num_seqs"]) != 1:
            raise ValueError("evictable-pressure mode requires single-sequence admission")
    elif pressure_mode == "concurrent_hard_pressure":
        if int(engine["max_num_seqs"]) < 7:
            raise ValueError("legacy hard-pressure mode requires concurrent admission")
    else:
        raise ValueError("unsupported E1j-1 pressure mode")
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1j-1 arm vocabulary changed")
    if int(measurement["repeats"]) != 2:
        raise ValueError("E1j-1 requires two order-reversed repeats")
    if int(measurement["expected_trials"]) != 36:
        raise ValueError("E1j-1 requires 36 physical trials")
    if float(measurement["arrival_claim_max_ms"]) <= 0:
        raise ValueError("arrival claim bound must be positive")
    base = load_e1i_config(Path(config["inputs"]["e1i_config_path"]))
    if len(base["workflows"]) != 9:
        raise ValueError("frozen E1i source must contain nine workflows")
    return config


def frozen_e1i_config(config: dict[str, Any]) -> dict[str, Any]:
    return load_e1i_config(Path(config["inputs"]["e1i_config_path"]))


def arm_order(template_index: int, repeat_index: int) -> tuple[str, ...]:
    order = ARMS if template_index % 2 == 0 else tuple(reversed(ARMS))
    return order if repeat_index == 0 else tuple(reversed(order))


async def collect_gpu_trials(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    import vllm
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the selected Python environment")
    base = frozen_e1i_config(config)
    model = config["model"]
    engine_config = config["engine"]
    measurement = config["measurement"]
    e1h_config = load_e1h_config(Path(base["inputs"]["e1h_config_path"]))
    corpus_root = Path(e1h_config["corpus"]["root"])
    corpus_manifest = json.loads(
        (corpus_root / "CORPUS_MANIFEST.json").read_text(encoding="utf-8")
    )
    corpus_files = tuple(corpus_root / row["path"] for row in corpus_manifest["files"])
    executable = shutil.which(str(e1h_config["collection"]["executable"]))
    if executable is None:
        raise RuntimeError("rg executable is unavailable")
    grouped = load_e1h_events(base)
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
        "E1j-1 continuation result.",
    )
    pressure_prompts = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1j-1 pressure {index}.")
        for index, tokens in enumerate(measurement["pressure_tokens"])
    ]
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(
        token_ids: list[int], label: str, sampling: Any = plain
    ) -> tuple[Any, float, float]:
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1j1-{label}-{counter:05d}"
        )

    def continuum_sampling(
        *, program_id: str, agent: int, turn: int, prompt_tokens: int,
        ttl_ms: float, arm: str,
    ) -> Any:
        claim = arm == "arrival_claim"
        params = adapter.build_kv_params(
            program_id=program_id, program_order=agent, turn_index=turn,
            total_turns=2, tool_name="search", ttl_ms=ttl_ms,
            mode=f"e1j_workflow_{arm}", prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0, arrival_claim_enabled=claim,
            arrival_claim_max_ms=float(measurement["arrival_claim_max_ms"]),
            ttl_decision={
                "source": "e1i_frozen_per_tool_value", "arm": arm,
                "model_ttl_ms": ttl_ms,
            },
        )
        return SamplingParams(
            max_tokens=1, temperature=0.0, seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    async def run_tool(
        agent: int, event: HoldoutEvent
    ) -> tuple[int, dict[str, Any]]:
        targets = _targets_for(
            corpus_files, event.scope_profile, event.workflow_index, agent,
            e1h_config,
        )
        output = await asyncio.to_thread(
            _run_search, executable, targets, event.query_pattern,
            int(e1h_config["collection"]["rg_threads"]),
            float(e1h_config["collection"]["timeout_seconds"]),
        )
        return agent, output

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1j-1 warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for repeat_index in range(int(measurement["repeats"])):
            for template_index, spec in enumerate(base["workflows"]):
                events = grouped[spec["workflow_id"]]
                prompts = [
                    _make_exact_tokens(
                        tokenizer, int(event.prefix_tokens),
                        f"E1j-1 {spec['workflow_id']} agent {agent} "
                        f"{event.query_class}.",
                    )
                    for agent, event in enumerate(events)
                ]
                order = arm_order(template_index, repeat_index)
                for order_index, arm in enumerate(order):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-trial prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    trial_started = time.perf_counter()
                    model_ttls = [
                        float(value) for value in spec["per_tool_value_ttls_ms"]
                    ]
                    trial_id = f"{spec['workflow_id']}-r{repeat_index}-{arm}"
                    programs = [
                        f"e1j1-{trial_id}-agent-{agent}" for agent in range(3)
                    ]
                    load_results = await asyncio.gather(*(
                        generate(
                            prompts[agent], f"load-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=0,
                                prompt_tokens=len(prompts[agent]),
                                ttl_ms=model_ttls[agent], arm=arm,
                            ),
                        )
                        for agent in range(3)
                    ))
                    after_load = await engine.get_kv_cache_snapshot()
                    tool_tasks = [
                        asyncio.create_task(run_tool(agent, event))
                        for agent, event in enumerate(events)
                    ]
                    pressure_started = time.perf_counter()
                    pressure_tasks = [
                        asyncio.create_task(
                            generate(prompt, f"pressure-{trial_id}-{index}")
                        )
                        for index, prompt in enumerate(pressure_prompts)
                    ]
                    tool_outputs: list[dict[str, Any] | None] = [None, None, None]
                    continuation_tasks: dict[int, asyncio.Task[Any]] = {}

                    def submit_continuation(agent: int) -> None:
                        if agent in continuation_tasks:
                            return
                        continuation_tasks[agent] = asyncio.create_task(generate(
                            prompts[agent] + suffix,
                            f"continue-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=1,
                                prompt_tokens=len(prompts[agent]) + len(suffix),
                                ttl_ms=0.0, arm=arm,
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
                        winner = winners[0] if winners else None
                        if winner is not None:
                            agent, output = await tool_tasks[winner]
                            tool_outputs[agent] = output
                            if output["match_count"] <= 0:
                                raise RuntimeError("frozen race winner no longer matches")
                            submit_continuation(winner)
                            await continuation_tasks[winner]
                            workflow_wall_ms = (
                                time.perf_counter() - trial_started
                            ) * 1000.0
                        else:
                            for agent, output in await asyncio.gather(*tool_tasks):
                                tool_outputs[agent] = output
                            workflow_wall_ms = (
                                time.perf_counter() - trial_started
                            ) * 1000.0
                        for agent, output in await asyncio.gather(*tool_tasks):
                            tool_outputs[agent] = output
                    else:
                        for completed in asyncio.as_completed(tool_tasks):
                            agent, output = await completed
                            tool_outputs[agent] = output
                            if topology == "screen" and output["match_count"] > 0:
                                submit_continuation(agent)
                        if topology == "join":
                            eligible = sum(
                                bool(output and output["match_count"] > 0)
                                for output in tool_outputs
                            )
                            if eligible >= int(
                                e1h_config["collection"]["join_quorum"]
                            ):
                                for agent in range(3):
                                    submit_continuation(agent)
                        if continuation_tasks:
                            await asyncio.gather(*continuation_tasks.values())
                        workflow_wall_ms = (
                            time.perf_counter() - trial_started
                        ) * 1000.0

                    pressure_results = await asyncio.gather(*pressure_tasks)
                    pressure_wall_ms = (
                        time.perf_counter() - pressure_started
                    ) * 1000.0
                    after_runtime = await engine.get_kv_cache_snapshot()
                    continuation_results = {
                        agent: task.result()
                        for agent, task in continuation_tasks.items()
                    }
                    agent_rows = []
                    for agent, event in enumerate(events):
                        continuation = continuation_results.get(agent)
                        output = continuation[0] if continuation else None
                        telemetry = _kv_params(output) if output is not None else {}
                        cached = (
                            int(output.num_cached_tokens or 0)
                            if output is not None else None
                        )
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
                            "tool_wall_ms": round(
                                float(tool_output["tool_wall_ms"]), 6
                            ),
                            "continuation_requested": agent in continuation_results,
                            "cached_tokens": cached,
                            "computed_tokens": (
                                prompt_tokens - cached if cached is not None else None
                            ),
                            "ttft_ms": (
                                round(continuation[1], 6) if continuation else None
                            ),
                            "wall_ms": (
                                round(continuation[2], 6) if continuation else None
                            ),
                            "queue_wait_ms": (
                                round(float(telemetry.get(
                                    "continuum_queue_wait_ms", 0.0
                                )), 6) if continuation else None
                            ),
                            "arrival_claimed_blocks": int(telemetry.get(
                                "continuum_arrival_claimed_blocks", 0
                            )),
                            "arrival_claim_released_blocks": int(telemetry.get(
                                "continuum_arrival_claim_released_blocks", 0
                            )),
                            "prior_kv_outcome": telemetry.get(
                                "continuum_prior_kv_outcome"
                            ),
                            "prior_release": telemetry.get("continuum_prior_release"),
                            "load_retention": _kv_params(
                                load_results[agent][0]
                            ).get("continuum_retention_snapshot"),
                        })
                    samples.append({
                        "trial_id": trial_id,
                        "workflow_id": spec["workflow_id"],
                        "workflow_index": int(events[0].workflow_index),
                        "workflow_type": topology,
                        "value_profile": spec["value_profile"],
                        "arm": arm,
                        "policy": arm,
                        "repeat_index": repeat_index,
                        "arm_order": list(order),
                        "arm_order_index": order_index,
                        "continuation_agents": sorted(continuation_results),
                        "agents": agent_rows,
                        "ttl_delta_after_load": _ttl_delta(baseline, after_load),
                        "ttl_delta_after_runtime": _ttl_delta(
                            baseline, after_runtime
                        ),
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


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_comparison(
    rows: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    lookup = {
        (row["workflow_id"], row["repeat_index"], row["arm"]): row
        for row in rows
    }
    pairs = []
    for workflow_id in sorted({row["workflow_id"] for row in rows}):
        for repeat_index in range(int(config["measurement"]["repeats"])):
            claim = lookup[(workflow_id, repeat_index, "arrival_claim")]
            current = lookup[(workflow_id, repeat_index, "current_expiry")]
            current_wall = float(current["workflow_wall_ms"])
            gain = current_wall - float(claim["workflow_wall_ms"])
            pairs.append({
                "workflow_id": workflow_id, "repeat_index": repeat_index,
                "gain_ms": gain,
                "relative_gain_fraction": gain / current_wall,
            })
    by_template: dict[str, list[float]] = defaultdict(list)
    for row in pairs:
        by_template[row["workflow_id"]].append(
            float(row["relative_gain_fraction"])
        )
    templates = sorted(by_template)
    rng = random.Random(int(config["statistics"]["bootstrap_seed"]))
    bootstrap = []
    for _ in range(int(config["statistics"]["bootstrap_resamples"])):
        sampled = [templates[rng.randrange(len(templates))] for _ in templates]
        bootstrap.append(statistics.fmean(
            value for template in sampled for value in by_template[template]
        ))
    bootstrap.sort()
    interval = float(config["statistics"]["interval"])
    alpha = (1.0 - interval) / 2.0
    return {
        "paired_units": len(pairs),
        "mean_gain_ms": round(statistics.fmean(
            float(row["gain_ms"]) for row in pairs
        ), 6),
        "mean_relative_gain_fraction": round(statistics.fmean(
            float(row["relative_gain_fraction"]) for row in pairs
        ), 8),
        "relative_gain_90ci_fraction": [
            round(_percentile(bootstrap, alpha), 8),
            round(_percentile(bootstrap, 1.0 - alpha), 8),
        ],
        "pairs": pairs,
    }


def summarize_trials(
    rows: Iterable[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    samples = list(rows)
    arms: dict[str, dict[str, Any]] = {}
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
            "workflow_wall_ms_p95": round(_percentile(walls, 0.95), 6),
            "effective_workflows_per_s": round(1000.0 / statistics.fmean(walls), 8),
            "cached_continuation_tokens": sum(
                int(agent["cached_tokens"]) for agent in continuations
            ),
            "computed_continuation_tokens": sum(
                int(agent["computed_tokens"]) for agent in continuations
            ),
            "queue_wait_ms_median": round(statistics.median(
                float(agent["queue_wait_ms"]) for agent in continuations
            ), 6),
            "arrival_claimed_blocks": sum(
                int(agent["arrival_claimed_blocks"]) for agent in continuations
            ),
            "arrival_claim_released_blocks": sum(
                int(agent["arrival_claim_released_blocks"])
                for agent in continuations
            ),
            "continuations": len(continuations),
        }
    current = arms["current_expiry"]
    claim = arms["arrival_claim"]
    return {
        "trials": len(samples), "arms": arms,
        "comparison": paired_comparison(samples, config),
        "claim_cached_gain_tokens": (
            claim["cached_continuation_tokens"]
            - current["cached_continuation_tokens"]
        ),
        "claim_computed_reduction_tokens": (
            current["computed_continuation_tokens"]
            - claim["computed_continuation_tokens"]
        ),
    }


def evaluate_gates(
    summary: dict[str, Any], rows: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
) -> dict[str, Any]:
    base = frozen_e1i_config(config)
    specs = {row["workflow_id"]: row for row in base["workflows"]}
    current_rows = [row for row in rows if row["arm"] == "current_expiry"]
    claim_rows = [row for row in rows if row["arm"] == "arrival_claim"]
    pair_keys = {
        (row["workflow_id"], row["repeat_index"]) for row in rows
    }
    pair_paths_match = all(
        next(row for row in current_rows if (
            row["workflow_id"], row["repeat_index"]
        ) == key)["continuation_agents"]
        == next(row for row in claim_rows if (
            row["workflow_id"], row["repeat_index"]
        ) == key)["continuation_agents"]
        for key in pair_keys
    ) if len(current_rows) == len(claim_rows) == 18 else False
    all_agents = [agent for row in rows for agent in row["agents"]]
    claim_continuations = [
        agent for row in claim_rows for agent in row["agents"]
        if agent["continuation_requested"]
    ]
    current_continuations = [
        agent for row in current_rows for agent in row["agents"]
        if agent["continuation_requested"]
    ]

    def registration_bounded(row: dict[str, Any]) -> bool:
        planned = sum(
            int(agent["prefix_tokens"]) // int(config["engine"]["block_size"])
            for agent in row["agents"] if agent["selected"]
        )
        selected = sum(bool(agent["selected"]) for agent in row["agents"])
        actual = int(row["ttl_delta_after_load"]["registered_blocks"])
        return planned - selected <= actual <= planned

    integrity = {
        "trial_count": len(rows) == int(config["measurement"]["expected_trials"]),
        "arm_balance": len(current_rows) == len(claim_rows) == 18,
        "pair_count": len(pair_keys) == 18,
        "paired_continuation_paths": pair_paths_match,
        "raw_search_matches": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for agent in all_agents
        ),
        "frozen_per_tool_actions": all(
            [float(agent["model_ttl_ms"]) for agent in row["agents"]]
            == [float(value) for value in specs[row["workflow_id"]][
                "per_tool_value_ttls_ms"
            ]]
            for row in rows
        ),
        "registration_bounded": all(registration_bounded(row) for row in rows),
        "current_zero_claim": all(
            int(agent["arrival_claimed_blocks"]) == 0
            and int(agent["arrival_claim_released_blocks"]) == 0
            for agent in current_continuations
        ),
        "claim_auditable": (
            sum(int(agent["arrival_claimed_blocks"])
                for agent in claim_continuations) > 0
            and all(
                int(agent["arrival_claimed_blocks"])
                == int(agent["arrival_claim_released_blocks"])
                for agent in claim_continuations
            )
        ),
        "unselected_zero_claim": all(
            int(agent["arrival_claimed_blocks"]) == 0
            for agent in claim_continuations if not agent["selected"]
        ),
        "forced_eviction_zero": all(
            int(row["ttl_delta_after_runtime"]["forced_evict_blocks"]) == 0
            for row in rows
        ),
        "final_protections_cleared": int((
            environment["final_kv_cache_snapshot"].get("ttl_retention") or {}
        ).get("active_protections", -1)) == 0,
    }
    comparison = summary["comparison"]
    current = summary["arms"]["current_expiry"]
    claim = summary["arms"]["arrival_claim"]
    performance = {
        "positive_mean_jct_gain": float(comparison["mean_gain_ms"]) > 0.0,
        "jct_ci_lower_positive": float(
            comparison["relative_gain_90ci_fraction"][0]
        ) > 0.0,
        "computed_tokens_reduced": int(
            summary["claim_computed_reduction_tokens"]
        ) > 0,
        "p95_jct_guardrail": float(claim["workflow_wall_ms_p95"]) <= (
            float(config["gates"]["max_p95_jct_ratio"])
            * float(current["workflow_wall_ms_p95"])
        ),
    }
    if not all(integrity.values()):
        status = "HOLD_AND_DIAGNOSE"
    elif all(performance.values()):
        status = "ADVANCE_TO_CONDITIONAL_RELIABILITY_GATE"
    elif (
        performance["positive_mean_jct_gain"]
        and performance["computed_tokens_reduced"]
        and performance["p95_jct_guardrail"]
    ):
        status = "ARRIVAL_CLAIM_SIGNAL_NEEDS_CONFIRMATION"
    elif performance["computed_tokens_reduced"]:
        status = "MECHANISM_SAVES_RECOMPUTE_JCT_UNRESOLVED"
    else:
        status = "STOP_OR_REDESIGN_WORKFLOW_HANDOFF_PATH"
    return {
        "passed": all(integrity.values()) and all(performance.values()),
        "integrity_checks": integrity, "performance_checks": performance,
        "status": status, "scope": "e1j_arrival_claim_workflow_ab",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    base = frozen_e1i_config(config)
    inputs = config["inputs"]
    run_dir = project_root / "results" / "e1j" / str(config["run_id"])
    grouped = load_e1h_events(base)
    hash_checks = {}
    for name, item in inputs["frozen_files"].items():
        path = Path(item["path"])
        hash_checks[f"{name}_exists"] = path.is_file()
        hash_checks[f"{name}_hash"] = (
            path.is_file() and _sha256(path) == item["sha256"]
        )
    model_path = Path(config["model"]["path"])
    model_config_path = model_path / "config.json"
    checks = {
        "model_path_exists": model_path.is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "physical_trials_bounded": int(
            config["measurement"]["expected_trials"]
        ) == 36,
        "cpu_offload_disabled": not bool(
            config["measurement"]["cpu_offload_enabled"]
        ),
        **hash_checks,
        **validate_frozen_workflows(base, grouped),
    }
    geometry = (
        kv_geometry(
            json.loads(model_config_path.read_text()),
            block_size=int(config["engine"]["block_size"]),
        ) if model_config_path.is_file() else None
    )
    return {
        "passed": all(checks.values()), "checks": checks,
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
    started = datetime.now(UTC)
    samples, environment = asyncio.run(collect_gpu_trials(config))
    summary = summarize_trials(samples, config)
    decision = evaluate_gates(summary, samples, environment, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "summary": summary, "decision": decision,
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
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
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
