"""Calibrate open-loop service regimes before adaptive lease development."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import statistics
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1s_concurrency_canary import (
    _percentile,
    _sha256,
    _write_json,
    arrival_claim_accounting_is_bounded,
)
from ml_ttl.e1t_online_load_canary import (
    ARMS,
    collect_gpu_sessions,
    select_workflows,
)

CONFIG_SCHEMA = "ml_ttl_e1u_load_calibration_config_v1"
CONFIG_SCHEMA_V2 = "ml_ttl_e1u_load_calibration_config_v2"
RESULT_SCHEMA = "ml_ttl_e1u_load_calibration_result_v1"
LOAD_NAMES = ("rate_1p0", "rate_1p6", "rate_2p1", "rate_2p5", "rate_3p3")
LOAD_NAMES_V2 = (*LOAD_NAMES, "rate_3p8")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path) -> dict[str, Any]:
    overlay = json.loads(path.read_text(encoding="utf-8"))
    schema = overlay.get("schema_version")
    if schema not in (CONFIG_SCHEMA, CONFIG_SCHEMA_V2):
        raise ValueError("unsupported E1u load-calibration schema")
    parent_path_raw = overlay.get("parent_config_path")
    if parent_path_raw:
        parent_path = Path(parent_path_raw)
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        if parent.get("schema_version") != CONFIG_SCHEMA:
            raise ValueError("E1u load-calibration extension requires a v1 parent")
        overlay = _deep_merge(parent, overlay)
        overlay["parent_config_path"] = str(parent_path)
    base_path = Path(overlay["base_config_path"])
    config = json.loads(base_path.read_text(encoding="utf-8"))
    for key in (
        "schema_version", "experiment_id", "run_id", "mode", "selection",
        "measurement", "statistics", "gates", "claim_boundary",
    ):
        config[key] = overlay[key]
    config["base_config_path"] = str(base_path)
    config["inputs"] = dict(config["inputs"])
    config["inputs"]["frozen_files"] = {
        **config["inputs"]["frozen_files"],
        **overlay.get("additional_frozen_files", {}),
    }
    if config["mode"] != "open_loop_load_calibration":
        raise ValueError("E1u-0 requires open_loop_load_calibration mode")
    engine = config["engine"]
    if (
        int(engine["block_size"]) != 16
        or int(engine["num_gpu_blocks_override"]) != 256
        or int(engine["max_num_seqs"]) != 4
    ):
        raise ValueError("E1u-0 engine geometry changed")
    measurement = config["measurement"]
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1u-0 requires the four frozen diagnostic arms")
    if int(measurement["repeats"]) != 1:
        raise ValueError("E1u-0 is limited to one calibration pass")
    levels = measurement["load_levels"]
    expected_names = LOAD_NAMES if schema == CONFIG_SCHEMA else LOAD_NAMES_V2
    expected = [1.0, 1.6, 2.1, 2.5, 3.3]
    if schema == CONFIG_SCHEMA_V2:
        expected.append(3.8)
    if tuple(row["name"] for row in levels) != expected_names:
        raise ValueError("E1u-0 load grid changed")
    offered = [1000.0 / float(row["interarrival_ms"]) for row in levels]
    if any(abs(left - right) > 1e-6 for left, right in zip(offered, expected)):
        raise ValueError("E1u-0 offered-rate grid changed")
    if int(measurement["expected_workflows"]) != 15:
        raise ValueError("E1u-0 requires fifteen workflows")
    expected_sessions = len(ARMS) * len(levels)
    if int(measurement["expected_sessions"]) != expected_sessions:
        raise ValueError("E1u-0 expected session count changed")
    if int(measurement["expected_workflow_runs"]) != 15 * expected_sessions:
        raise ValueError("E1u-0 expected workflow-run count changed")
    if sum(int(row["count"]) for row in config["selection"]["strata_targets"]) != 15:
        raise ValueError("E1u-0 selection must total fifteen workflows")
    return config


def _cell_summary(selected: list[dict[str, Any]]) -> dict[str, Any]:
    workflows = [
        workflow for session in selected for workflow in session["workflow_rows"]
    ]
    agents = [agent for workflow in workflows for agent in workflow["agents"]]
    continuations = [agent for agent in agents if agent["computed_tokens"] is not None]
    queue_waits = [float(agent["queue_wait_ms"]) for agent in continuations]
    claimed = [
        agent for agent in continuations if int(agent["arrival_claimed_blocks"]) > 0
    ]
    return {
        "sessions": len(selected),
        "workflow_runs": len(workflows),
        "offered_workflows_per_s": float(selected[0]["offered_workflows_per_s"]),
        "throughput_workflows_per_s_mean": round(statistics.fmean(
            float(row["throughput_workflows_per_s"]) for row in selected
        ), 8),
        "workflow_jct_ms_mean": round(statistics.fmean(
            float(row["workflow_wall_ms"]) for row in workflows
        ), 6),
        "workflow_jct_ms_p95": round(_percentile([
            float(row["workflow_wall_ms"]) for row in workflows
        ], 0.95), 6),
        "queue_wait_ms_p95": round(_percentile(queue_waits, 0.95), 6),
        "arrival_lag_ms_p95": round(_percentile([
            float(row["arrival_lag_ms"]) for row in workflows
        ], 0.95), 6),
        "realized_max_overlap": max(
            int(row["realized_max_overlap"]) for row in selected
        ),
        "drain_after_last_arrival_ms_mean": round(statistics.fmean(
            float(row["drain_after_last_arrival_ms"]) for row in selected
        ), 6),
        "computed_continuation_tokens": sum(
            int(agent["computed_tokens"]) for agent in continuations
        ),
        "cached_continuation_tokens": sum(
            int(agent["cached_tokens"]) for agent in continuations
        ),
        "claimed_objects": len(claimed),
        "full_release_objects": sum(
            int(agent["arrival_claimed_blocks"])
            == int(agent["arrival_claim_released_blocks"])
            for agent in claimed
        ),
        "zero_release_objects": sum(
            int(agent["arrival_claim_released_blocks"]) == 0 for agent in claimed
        ),
        "claimed_blocks": sum(
            int(agent["arrival_claimed_blocks"]) for agent in continuations
        ),
        "released_blocks": sum(
            int(agent["arrival_claim_released_blocks"]) for agent in continuations
        ),
    }


def _select_regimes(loads: list[dict[str, Any]]) -> dict[str, Any]:
    capacity = max(float(row["throughput_workflows_per_s_median"]) for row in loads)
    targets = {
        "sub_saturation": 0.5 * capacity,
        "knee": capacity,
        "overload": 1.5 * capacity,
    }
    available = list(loads)
    selected = {}
    for name, target in targets.items():
        choice = min(
            available,
            key=lambda row: abs(math.log(
                float(row["offered_workflows_per_s"]) / target
            )),
        )
        selected[name] = {
            "load_level": choice["load_level"],
            "offered_workflows_per_s": choice["offered_workflows_per_s"],
            "capacity_ratio": round(
                float(choice["offered_workflows_per_s"]) / capacity, 6
            ),
            "queue_wait_ms_p95": choice["queue_wait_ms_p95"],
            "realized_max_overlap": choice["realized_max_overlap"],
        }
        available.remove(choice)
    return {
        "estimated_capacity_workflows_per_s": round(capacity, 8),
        "selection_method": (
            "nearest distinct offered rate to 0.5x, 1.0x, and 1.5x the maximum "
            "median realized throughput"
        ),
        "selected_regimes": selected,
    }


def summarize_sessions(
    sessions: Iterable[dict[str, Any]], config: dict[str, Any],
) -> dict[str, Any]:
    rows = list(sessions)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["load_level"]), str(row["arm"]))].append(row)
    cells = {
        f"{load}::{arm}": {"load_level": load, "arm": arm, **_cell_summary(selected)}
        for (load, arm), selected in sorted(grouped.items())
    }
    loads = []
    for level in config["measurement"]["load_levels"]:
        name = str(level["name"])
        selected = [cells[f"{name}::{arm}"] for arm in ARMS]
        loads.append({
            "load_level": name,
            "offered_workflows_per_s": selected[0]["offered_workflows_per_s"],
            "throughput_workflows_per_s_median": round(statistics.median(
                float(row["throughput_workflows_per_s_mean"]) for row in selected
            ), 8),
            "throughput_workflows_per_s_min": min(
                float(row["throughput_workflows_per_s_mean"]) for row in selected
            ),
            "throughput_workflows_per_s_max": max(
                float(row["throughput_workflows_per_s_mean"]) for row in selected
            ),
            "queue_wait_ms_p95": max(
                float(row["queue_wait_ms_p95"]) for row in selected
            ),
            "workflow_jct_ms_p95": max(
                float(row["workflow_jct_ms_p95"]) for row in selected
            ),
            "realized_max_overlap": max(
                int(row["realized_max_overlap"]) for row in selected
            ),
            "drain_after_last_arrival_ms_max": max(
                float(row["drain_after_last_arrival_ms_mean"]) for row in selected
            ),
        })
    claim_agents = [
        agent for session in rows for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
        if int(agent["arrival_claimed_blocks"]) > 0
    ]
    return {
        "sessions": len(rows),
        "workflow_runs": sum(len(row["workflow_rows"]) for row in rows),
        "cells": cells,
        "loads": loads,
        "regime_calibration": _select_regimes(loads),
        "arrival_claim_lifecycle": {
            "claimed_objects": len(claim_agents),
            "full_release_objects": sum(
                int(row["arrival_claimed_blocks"])
                == int(row["arrival_claim_released_blocks"])
                for row in claim_agents
            ),
            "partial_release_objects": sum(
                0 < int(row["arrival_claim_released_blocks"])
                < int(row["arrival_claimed_blocks"])
                for row in claim_agents
            ),
            "zero_release_objects": sum(
                int(row["arrival_claim_released_blocks"]) == 0
                for row in claim_agents
            ),
        },
    }


def evaluate_gates(
    summary: dict[str, Any], sessions: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
) -> dict[str, Any]:
    measurement = config["measurement"]
    expected_ids = set(config["selection"]["resolved_workflow_ids"])
    workflows = [
        workflow for session in sessions for workflow in session["workflow_rows"]
    ]
    agents = [agent for workflow in workflows for agent in workflow["agents"]]
    selected = summary["regime_calibration"]["selected_regimes"]
    checks = {
        "session_count": len(sessions) == int(measurement["expected_sessions"]),
        "workflow_run_count": summary["workflow_runs"]
        == int(measurement["expected_workflow_runs"]),
        "cell_count": len(summary["cells"])
        == len(measurement["load_levels"]) * len(ARMS),
        "workflow_population_complete": all(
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
        "open_loop_arrival_lag": _percentile([
            float(row["arrival_lag_ms"]) for row in workflows
        ], 0.95) <= float(config["gates"]["max_p95_arrival_lag_ms"]),
        "immediate_tool_start": _percentile([
            float(agent["load_to_tool_start_ms"]) for agent in agents
        ], 0.95) <= float(config["gates"]["max_p95_load_to_tool_start_ms"]),
        "no_synthetic_pressure": all(
            int(session["synthetic_pressure_requests"]) == 0 for session in sessions
        ),
        "arrival_claim_accounting_bounded": arrival_claim_accounting_is_bounded(
            sessions
        ),
        "final_protections_cleared": int((
            environment["final_kv_cache_snapshot"].get("ttl_retention") or {}
        ).get("active_protections", -1)) == 0,
        "sub_saturation_ratio": 0.3 <= float(
            selected["sub_saturation"]["capacity_ratio"]
        ) <= 0.7,
        "knee_ratio": 0.8 <= float(selected["knee"]["capacity_ratio"]) <= 1.2,
        "overload_ratio": float(selected["overload"]["capacity_ratio"]) >= 1.35,
    }
    passed = all(checks.values())
    return {
        "status": "LOAD_CALIBRATION_COMPLETE" if passed else "HOLD_LOAD_CALIBRATION",
        "passed": passed,
        "integrity_and_span_checks": checks,
        "policy_performance_claim_allowed": False,
        "scope": "fresh_development_workflows_single_4090_load_calibration",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1u" / str(config["run_id"])
    hash_checks = {}
    for name, item in config["inputs"]["frozen_files"].items():
        frozen = Path(item["path"])
        hash_checks[f"{name}_exists"] = frozen.is_file()
        hash_checks[f"{name}_hash"] = (
            frozen.is_file() and _sha256(frozen) == item["sha256"]
        )
    workflows = select_workflows(config)
    resolved = [row["workflow_id"] for row in workflows]
    model_config = Path(config["model"]["path"]) / "config.json"
    checks = {
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "model_config_exists": model_config.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "selected_workflows": len(workflows) == 15,
        "selected_ids_frozen": resolved
        == config["selection"]["resolved_workflow_ids"],
        "excluded_ids_absent": set(resolved).isdisjoint(
            set(config["selection"]["excluded_workflow_ids"])
        ),
        "cpu_offload_disabled": not bool(
            config["measurement"]["cpu_offload_enabled"]
        ),
        **hash_checks,
    }
    geometry = kv_geometry(
        json.loads(model_config.read_text()), block_size=16
    ) if model_config.is_file() else None
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "selected_workflows": workflows,
        "kv_geometry": geometry,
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
    with (run_dir / "raw" / "sessions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in sessions:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
    parent = (
        (Path(config["parent_config_path"]),)
        if config.get("parent_config_path") else ()
    )
    sources = tuple(dict.fromkeys((
        config_path, *parent, Path(config["base_config_path"]), *source_paths,
        *frozen,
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
