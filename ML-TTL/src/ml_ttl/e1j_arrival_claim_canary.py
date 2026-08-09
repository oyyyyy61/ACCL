"""Validate bounded arrival-to-admission TTL handoff on current vLLM."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1f_physical_ttl_value import _kv_params, _make_exact_tokens, _timed_generate, _ttl_delta


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1j_arrival_claim_canary_config_v1"
RESULT_SCHEMA = "ml_ttl_e1j_arrival_claim_canary_result_v1"
ARMS = ("current_expiry", "arrival_claim")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1j config schema")
    required = {"experiment_id", "run_id", "mode", "model", "engine", "inputs", "measurement", "scenarios", "gates", "claim_boundary"}
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1j config keys: {missing}")
    if config["mode"] != "arrival_claim_mechanism_canary":
        raise ValueError("E1j requires arrival_claim_mechanism_canary mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if int(engine["block_size"]) != 16 or int(engine["num_gpu_blocks_override"]) != 256:
        raise ValueError("E1j is frozen to 16-token blocks and 256 configured blocks")
    if int(engine["max_num_seqs"]) != 1:
        raise ValueError("E1j requires single-sequence admission")
    if tuple(measurement["arms"]) != ARMS or int(measurement["repeats"]) != 2:
        raise ValueError("E1j requires two arms and two reversed repeats")
    if [row["id"] for row in config["scenarios"]] != ["on_time", "late"]:
        raise ValueError("E1j requires on_time and late scenarios")
    ttl_ms = float(measurement["ttl_ms"])
    raw_pressure_delays = measurement.get("pressure_delays_ms")
    if raw_pressure_delays is None:
        raw_pressure_delays = [measurement["second_pressure_delay_ms"]]
    pressure_delays = [float(value) for value in raw_pressure_delays]
    delays = {row["id"]: float(row["continuation_delay_ms"]) for row in config["scenarios"]}
    if not (
        pressure_delays
        and delays["on_time"] < ttl_ms < pressure_delays[0]
        and pressure_delays == sorted(pressure_delays)
        and pressure_delays[-1] < delays["late"]
    ):
        raise ValueError("E1j timing order must be on_time < TTL < pressure < late")
    if len(measurement["pressure_tokens"]) != len(pressure_delays) + 1:
        raise ValueError("E1j requires one blocker plus one prompt per pressure delay")
    expected = len(ARMS) * len(config["scenarios"]) * int(measurement["repeats"])
    if int(measurement["expected_trials"]) != expected:
        raise ValueError("E1j expected trial count changed")
    prefixes = [int(value) for value in measurement["prefix_tokens"]]
    if prefixes != [512, 2048, 1024] or int(measurement["selected_agent"]) != 1:
        raise ValueError("E1j continuation object changed")
    return config


def arm_order(repeat_index: int) -> tuple[str, ...]:
    return ARMS if repeat_index == 0 else tuple(reversed(ARMS))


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
    tokenizer = AutoTokenizer.from_pretrained(model["tokenizer_path"], trust_remote_code=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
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
    ))
    adapter = CurrentVLLMContinuumAdapter(block_size=int(engine_config["block_size"]))
    plain = SamplingParams(max_tokens=1, temperature=0.0, seed=int(measurement["seed"]))
    prefixes = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1j agent {agent} continuation cache.")
        for agent, tokens in enumerate(measurement["prefix_tokens"])
    ]
    suffix = _make_exact_tokens(tokenizer, int(measurement["suffix_tokens"]), "E1j tool result.")
    pressure_prompts = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1j pressure {index}.")
        for index, tokens in enumerate(measurement["pressure_tokens"])
    ]
    raw_pressure_delays = measurement.get("pressure_delays_ms")
    if raw_pressure_delays is None:
        raw_pressure_delays = [measurement["second_pressure_delay_ms"]]
    pressure_delays = [float(value) for value in raw_pressure_delays]
    selected_agent = int(measurement["selected_agent"])
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(tokens: list[int], label: str, sampling: Any = plain):
        nonlocal counter
        counter += 1
        return await _timed_generate(engine, sampling, tokens, f"e1j-{label}-{counter:04d}")

    def continuum_sampling(*, program_id: str, agent: int, turn: int, ttl_ms: float, prompt_tokens: int, claim: bool):
        params = adapter.build_kv_params(
            program_id=program_id, program_order=agent, turn_index=turn, total_turns=2,
            tool_name="search", ttl_ms=ttl_ms, mode="e1j_arrival_claim",
            prompt_tokens=prompt_tokens, pin_headroom_fraction=0.0,
            arrival_claim_enabled=claim,
            arrival_claim_max_ms=float(measurement["arrival_claim_max_ms"]),
            ttl_decision={"source": "controlled_e1j", "ttl_ms": ttl_ms, "arrival_claim": claim},
        )
        return SamplingParams(max_tokens=1, temperature=0.0, seed=int(measurement["seed"]), extra_args={"kv_transfer_params": params})

    async def delayed_generate(delay_ms: float, tokens: list[int], label: str, sampling: Any = plain):
        await asyncio.sleep(delay_ms / 1000.0)
        return await generate(tokens, label, sampling)

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1j warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for repeat in range(int(measurement["repeats"])):
            for scenario in config["scenarios"]:
                for arm in arm_order(repeat):
                    if not await engine.reset_prefix_cache():
                        raise RuntimeError("per-trial prefix-cache reset failed")
                    baseline = await engine.get_kv_cache_snapshot()
                    claim = arm == "arrival_claim"
                    trial_id = f"{scenario['id']}-r{repeat}-{arm}"
                    programs = [f"e1j-{trial_id}-agent-{agent}" for agent in range(3)]
                    load_results = []
                    for agent in (0, 2, selected_agent):
                        ttl = float(measurement["ttl_ms"]) if agent == selected_agent else 0.0
                        load_results.append(await generate(
                            prefixes[agent], f"load-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent], agent=agent, turn=0,
                                ttl_ms=ttl, prompt_tokens=len(prefixes[agent]), claim=claim,
                            ),
                        ))
                    after_load = await engine.get_kv_cache_snapshot()
                    trial_started = time.perf_counter()
                    pressure_tasks = [
                        asyncio.create_task(
                            generate(pressure_prompts[0], f"blocker-{trial_id}")
                        )
                    ]
                    pressure_tasks.extend(
                        asyncio.create_task(
                            delayed_generate(
                                delay_ms,
                                pressure_prompts[index],
                                f"pressure-{trial_id}-{index}",
                            )
                        )
                        for index, delay_ms in enumerate(
                            pressure_delays, start=1
                        )
                    )
                    continuation_task = asyncio.create_task(delayed_generate(
                        float(scenario["continuation_delay_ms"]),
                        prefixes[selected_agent] + suffix,
                        f"continue-{trial_id}",
                        continuum_sampling(
                            program_id=programs[selected_agent], agent=selected_agent, turn=1,
                            ttl_ms=0.0, prompt_tokens=len(prefixes[selected_agent]) + len(suffix), claim=claim,
                        ),
                    ))
                    continuation = await continuation_task
                    workflow_wall_ms = (time.perf_counter() - trial_started) * 1000.0
                    await asyncio.gather(*pressure_tasks)
                    final = await engine.get_kv_cache_snapshot()
                    output, ttft_ms, continuation_wall_ms = continuation
                    telemetry = _kv_params(output)
                    cached = int(output.num_cached_tokens or 0)
                    samples.append({
                        "trial_id": trial_id, "scenario": scenario["id"], "arm": arm,
                        "repeat_index": repeat, "arm_order": list(arm_order(repeat)),
                        "continuation_delay_ms": float(scenario["continuation_delay_ms"]),
                        "ttl_ms": float(measurement["ttl_ms"]),
                        "cached_tokens": cached,
                        "computed_tokens": len(prefixes[selected_agent]) + len(suffix) - cached,
                        "ttft_ms": round(ttft_ms, 6),
                        "continuation_wall_ms": round(continuation_wall_ms, 6),
                        "workflow_wall_ms": round(workflow_wall_ms, 6),
                        "queue_wait_ms": round(float(telemetry.get("continuum_queue_wait_ms", 0.0)), 6),
                        "arrival_claimed_blocks": int(telemetry.get("continuum_arrival_claimed_blocks", 0)),
                        "arrival_claim_released_blocks": int(telemetry.get("continuum_arrival_claim_released_blocks", 0)),
                        "prior_kv_outcome": telemetry.get("continuum_prior_kv_outcome"),
                        "prior_release": telemetry.get("continuum_prior_release"),
                        "ttl_delta_after_load": _ttl_delta(baseline, after_load),
                        "ttl_delta_after_runtime": _ttl_delta(baseline, final),
                        "load_retention": _kv_params(load_results[-1][0]).get("continuum_retention_snapshot"),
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


def summarize_trials(samples: Iterable[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    rows = list(samples)
    cells = {}
    for scenario in ("on_time", "late"):
        for arm in ARMS:
            selected = [row for row in rows if row["scenario"] == scenario and row["arm"] == arm]
            cells[f"{scenario}/{arm}"] = {
                "trials": len(selected),
                "cached_tokens_median": statistics.median(int(row["cached_tokens"]) for row in selected),
                "computed_tokens_median": statistics.median(int(row["computed_tokens"]) for row in selected),
                "queue_wait_ms_median": round(statistics.median(float(row["queue_wait_ms"]) for row in selected), 6),
                "ttft_ms_median": round(statistics.median(float(row["ttft_ms"]) for row in selected), 6),
                "workflow_wall_ms_median": round(statistics.median(float(row["workflow_wall_ms"]) for row in selected), 6),
                "claimed_blocks": sum(int(row["arrival_claimed_blocks"]) for row in selected),
                "released_blocks": sum(int(row["arrival_claim_released_blocks"]) for row in selected),
            }
    on_current = cells["on_time/current_expiry"]
    on_claim = cells["on_time/arrival_claim"]
    return {
        "trials": len(rows), "cells": cells,
        "on_time_claim_cached_gain_tokens": on_claim["cached_tokens_median"] - on_current["cached_tokens_median"],
        "on_time_claim_computed_reduction_tokens": on_current["computed_tokens_median"] - on_claim["computed_tokens_median"],
        "on_time_claim_jct_gain_ms": round(on_current["workflow_wall_ms_median"] - on_claim["workflow_wall_ms_median"], 6),
    }


def evaluate_gates(summary: dict[str, Any], environment: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    cells = summary["cells"]
    on_claim = cells["on_time/arrival_claim"]
    late_claim = cells["late/arrival_claim"]
    current = [cells["on_time/current_expiry"], cells["late/current_expiry"]]
    checks = {
        "trial_count": summary["trials"] == int(config["measurement"]["expected_trials"]),
        "cell_balance": all(cell["trials"] == int(config["measurement"]["repeats"]) for cell in cells.values()),
        "current_never_claims": all(cell["claimed_blocks"] == 0 and cell["released_blocks"] == 0 for cell in current),
        "on_time_claims_and_releases": on_claim["claimed_blocks"] > 0 and on_claim["released_blocks"] == on_claim["claimed_blocks"],
        "late_arrival_does_not_claim": late_claim["claimed_blocks"] == 0 and late_claim["released_blocks"] == 0,
        "on_time_cached_gain": summary["on_time_claim_cached_gain_tokens"] >= int(config["gates"]["min_cached_gain_tokens"]),
        "on_time_recompute_reduction": summary["on_time_claim_computed_reduction_tokens"] >= int(config["gates"]["min_computed_reduction_tokens"]),
        "queue_crosses_original_ttl": on_claim["queue_wait_ms_median"] > float(config["measurement"]["ttl_ms"]),
        "final_protections_cleared": int((environment["final_kv_cache_snapshot"].get("ttl_retention") or {}).get("active_protections", -1)) == 0,
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "status": "ADVANCE_TO_E1J_WORKFLOW_AB" if all(checks.values()) else "HOLD_AND_DIAGNOSE",
        "scope": "arrival_to_admission_lease_handoff_canary",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1j" / str(config["run_id"])
    model_path = Path(config["model"]["path"])
    model_config_path = model_path / "config.json"
    hashes = {}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        hashes[f"{name}_exists"] = path.is_file()
        hashes[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    checks = {
        "model_path_exists": model_path.is_dir(), "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(), "trials_bounded": int(config["measurement"]["expected_trials"]) == 8,
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]), **hashes,
    }
    geometry = kv_geometry(json.loads(model_config_path.read_text()), block_size=int(config["engine"]["block_size"])) if model_config_path.is_file() else None
    return {"passed": all(checks.values()), "checks": checks, "kv_geometry": geometry, "environment": environment_probe()}


def execute(config_path: Path, output_root: Path, command: str, *, source_paths: Iterable[Path] = ()) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    samples, environment = asyncio.run(collect_gpu_trials(config))
    summary = summarize_trials(samples, config)
    decision = evaluate_gates(summary, environment, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA, "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6), "summary": summary,
        "decision": decision, "claim_boundary": config["claim_boundary"],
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
    frozen = tuple(Path(item["path"]) for item in config["inputs"]["frozen_files"].values())
    _write_json(run_dir / "hashes" / "source_manifest.json", {str(path): _sha256(path) for path in tuple(dict.fromkeys((config_path, *source_paths, *frozen)))})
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
