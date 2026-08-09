"""Evaluate the frozen E1n gate in a bounded confirmatory physical A/B."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import shutil
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1o_gated_physical_canary import (
    ARMS,
    collect_gpu_trials,
    policy_ttls,
    select_workflows,
)


CONFIG_SCHEMA = "ml_ttl_e1p_confirmatory_physical_ab_config_v1"
RESULT_SCHEMA = "ml_ttl_e1p_confirmatory_physical_ab_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1p config schema")
    required = {
        "experiment_id", "run_id", "mode", "model", "engine", "inputs",
        "measurement", "selection", "statistics", "gates", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1p config keys: {missing}")
    if config["mode"] != "confirmatory_frozen_gate_physical_ab":
        raise ValueError("E1p requires confirmatory_frozen_gate_physical_ab mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if (
        int(engine["block_size"]) != 16
        or int(engine["num_gpu_blocks_override"]) != 256
        or int(engine["max_num_seqs"]) != 1
    ):
        raise ValueError("E1p engine geometry changed")
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1p arm vocabulary changed")
    if int(measurement["repeats"]) != 2:
        raise ValueError("E1p requires two order-reversed repeats")
    if int(measurement["expected_workflows"]) != 20:
        raise ValueError("E1p requires twenty workflows")
    if int(measurement["expected_trials"]) != 120:
        raise ValueError("E1p requires 120 physical trials")
    if float(config["selection"].get("threshold", -1.0)) != 0.65:
        raise ValueError("E1p threshold changed")
    expected = {
        ("join", "fallback"): 4,
        ("join", "retain"): 4,
        ("race", "fallback"): 4,
        ("race", "retain"): 4,
        ("screen", "retain"): 4,
    }
    observed = {
        (row["workflow_type"], row["gate_action"]): int(row["count"])
        for row in config["selection"]["strata_targets"]
    }
    if observed != expected:
        raise ValueError("E1p balanced stratum allocation changed")
    if len(set(config["selection"]["excluded_workflow_ids"])) != 6:
        raise ValueError("E1p must exclude all six E1o canary workflows")
    return config


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def paired_comparison(
    rows: list[dict[str, Any]], left: str, right: str,
    config: dict[str, Any], seed_offset: int,
) -> dict[str, Any]:
    lookup = {
        (row["workflow_id"], row["repeat_index"], row["arm"]): row
        for row in rows
    }
    pairs = []
    workflow_ids = sorted({row["workflow_id"] for row in rows})
    repeats = int(config["measurement"]["repeats"])
    for workflow_id in workflow_ids:
        for repeat_index in range(repeats):
            left_row = lookup[(workflow_id, repeat_index, left)]
            right_row = lookup[(workflow_id, repeat_index, right)]
            right_wall = float(right_row["workflow_wall_ms"])
            gain = right_wall - float(left_row["workflow_wall_ms"])
            pairs.append({
                "workflow_id": workflow_id,
                "repeat_index": repeat_index,
                "workflow_type": left_row["workflow_type"],
                "gate_action": left_row["gate_action"],
                "gain_ms": gain,
                "relative_gain_fraction": gain / right_wall,
            })
    by_workflow: dict[str, list[float]] = defaultdict(list)
    for row in pairs:
        by_workflow[row["workflow_id"]].append(float(row["relative_gain_fraction"]))
    rng = random.Random(int(config["statistics"]["bootstrap_seed"]) + seed_offset)
    bootstrap = []
    for _ in range(int(config["statistics"]["bootstrap_resamples"])):
        sampled = [workflow_ids[rng.randrange(len(workflow_ids))] for _ in workflow_ids]
        bootstrap.append(statistics.fmean(
            value for workflow_id in sampled for value in by_workflow[workflow_id]
        ))
    interval = float(config["statistics"]["interval"])
    alpha = (1.0 - interval) / 2.0
    strata = {}
    for key in sorted({(row["workflow_type"], row["gate_action"]) for row in pairs}):
        selected = [
            row for row in pairs
            if (row["workflow_type"], row["gate_action"]) == key
        ]
        strata[f"{key[0]}_{key[1]}"] = {
            "paired_units": len(selected),
            "mean_gain_ms": round(statistics.fmean(row["gain_ms"] for row in selected), 6),
            "wins": sum(row["gain_ms"] > 0 for row in selected),
        }
    return {
        "left": left, "right": right, "paired_units": len(pairs),
        "workflow_clusters": len(workflow_ids),
        "mean_gain_ms": round(statistics.fmean(row["gain_ms"] for row in pairs), 6),
        "median_gain_ms": round(statistics.median(row["gain_ms"] for row in pairs), 6),
        "mean_relative_gain_fraction": round(statistics.fmean(
            row["relative_gain_fraction"] for row in pairs
        ), 8),
        "relative_gain_90ci_fraction": [
            round(_percentile(bootstrap, alpha), 8),
            round(_percentile(bootstrap, 1.0 - alpha), 8),
        ],
        "wins": sum(row["gain_ms"] > 0 for row in pairs),
        "ties": sum(row["gain_ms"] == 0 for row in pairs),
        "strata": strata, "pairs": pairs,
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
            "effective_workflows_per_s": round(1000.0 / statistics.fmean(walls), 8),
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
    branches: dict[tuple[str, int], set[tuple[int, ...]]] = defaultdict(set)
    for row in samples:
        branches[(row["workflow_id"], row["repeat_index"])].add(
            tuple(row["continuation_agents"])
        )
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
        "arms": arms,
        "comparisons": {
            "gated_vs_per_tool": paired_comparison(
                samples, "gated_conditional", "per_tool_value", config, 0
            ),
            "gated_vs_raw": paired_comparison(
                samples, "gated_conditional", "raw_conditional", config, 1
            ),
        },
    }


def evaluate_gates(
    summary: dict[str, Any], rows: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> dict[str, Any]:
    specs = {row["workflow_id"]: row for row in workflows}
    strata = defaultdict(int)
    for spec in workflows:
        strata[(spec["workflow_type"], spec["gate_action"])] += 1
    expected_strata = {
        (row["workflow_type"], row["gate_action"]): int(row["count"])
        for row in config["selection"]["strata_targets"]
    }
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
        actual = int(row["ttl_delta_after_load"]["registered_blocks"])
        return planned - sum(agent["selected"] for agent in row["agents"]) <= actual <= planned

    integrity = {
        "trial_count": summary["trials"] == int(config["measurement"]["expected_trials"]),
        "arm_balance": all(summary["arms"][arm]["trials"] == 40 for arm in ARMS),
        "workflow_count": summary["workflow_templates"] == 20,
        "frozen_strata": dict(strata) == expected_strata,
        "canary_excluded": not (
            set(specs) & set(config["selection"]["excluded_workflow_ids"])
        ),
        "tool_results_reproduced": bool(summary["tool_match_counts_reproduced"]),
        "branch_consistency": bool(summary["branch_consistent_across_arms"]),
        "frozen_actions": all(
            action_lookup[(workflow_id, repeat_index, arm)] == policy_ttls(spec, arm)
            for workflow_id, spec in specs.items()
            for repeat_index in range(2) for arm in ARMS
        ),
        "order_reversed": all(
            next(row for row in rows if row["workflow_id"] == workflow_id
                 and row["repeat_index"] == 1)["arm_order"]
            == list(reversed(next(row for row in rows if row["workflow_id"] == workflow_id
                                  and row["repeat_index"] == 0)["arm_order"]))
            for workflow_id in specs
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
    primary = summary["comparisons"]["gated_vs_per_tool"]
    gated = summary["arms"]["gated_conditional"]
    per_tool = summary["arms"]["per_tool_value"]
    performance = {
        "positive_mean_jct_gain": float(primary["mean_gain_ms"]) > 0.0,
        "jct_ci_lower_positive": float(primary["relative_gain_90ci_fraction"][0]) > 0.0,
        "computed_tokens_noninferior": int(gated["computed_continuation_tokens"]) <= int(
            per_tool["computed_continuation_tokens"]
        ),
        "p95_jct_guardrail": float(gated["workflow_wall_ms_p95"]) <= (
            float(config["gates"]["max_p95_jct_ratio"])
            * float(per_tool["workflow_wall_ms_p95"])
        ),
    }
    if not all(integrity.values()):
        status = "HOLD_AND_DIAGNOSE_PHYSICAL_AB"
    elif all(performance.values()):
        status = "PHYSICAL_AB_PRIMARY_PASS"
    elif (
        performance["positive_mean_jct_gain"]
        and performance["computed_tokens_noninferior"]
        and performance["p95_jct_guardrail"]
    ):
        status = "PHYSICAL_SIGNAL_NEEDS_MORE_REPEATS"
    elif performance["computed_tokens_noninferior"]:
        status = "PHYSICAL_RECOMPUTE_NONINFERIOR_JCT_UNRESOLVED"
    else:
        status = "NO_PHYSICAL_GAIN_IN_FROZEN_POPULATION"
    return {
        "passed": all(integrity.values()) and all(performance.values()),
        "integrity_checks": integrity,
        "performance_checks": performance,
        "status": status,
        "scope": "e1p_balanced_frozen_conflict_physical_ab",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1p" / str(config["run_id"])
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
        "physical_trials_bounded": int(config["measurement"]["expected_trials"]) == 120,
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        "selected_workflows": len(workflows) == 20,
        "canary_excluded": not (
            {row["workflow_id"] for row in workflows}
            & set(config["selection"]["excluded_workflow_ids"])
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
