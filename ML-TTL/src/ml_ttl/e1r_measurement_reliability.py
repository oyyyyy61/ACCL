"""Confirm immediate-handoff measurement reliability with repeated controls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import shutil
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1o_gated_physical_canary import ARMS, policy_ttls
from ml_ttl.e1q_immediate_handoff_canary import (
    collect_gpu_trials,
    select_workflows,
    summarize_trials as summarize_canary_trials,
)


CONFIG_SCHEMA = "ml_ttl_e1r_measurement_reliability_config_v1"
RESULT_SCHEMA = "ml_ttl_e1r_measurement_reliability_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    overlay = json.loads(path.read_text(encoding="utf-8"))
    if overlay.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1r config schema")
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
    config["measurement"] = {
        **config["measurement"], **overlay["measurement_overrides"]
    }
    config["inputs"] = dict(config["inputs"])
    config["inputs"]["frozen_files"] = {
        **config["inputs"]["frozen_files"], **overlay["additional_frozen_files"]
    }
    if config["mode"] not in {
        "immediate_handoff_measurement_reliability",
        "powered_immediate_handoff_measurement_reliability",
    }:
        raise ValueError("E1r mode changed")
    measurement = config["measurement"]
    if tuple(measurement["arms"]) != ARMS:
        raise ValueError("E1r arm vocabulary changed")
    expected_repeats = (
        15 if config["mode"].startswith("powered_") else 12
    )
    if int(measurement["repeats"]) != expected_repeats:
        raise ValueError("E1r repeat count changed")
    if int(measurement["expected_workflows"]) != 6:
        raise ValueError("E1r requires six workflows")
    if int(measurement["expected_trials"]) != expected_repeats * 18:
        raise ValueError("E1r physical trial count changed")
    if float(measurement["pressure_interarrival_ms"]) != 10.0:
        raise ValueError("E1r pressure interarrival changed")
    if int(config["gates"]["expected_same_action_pairs"]) != expected_repeats * 6:
        raise ValueError("E1r same-action pair count changed")
    return config


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _computed_total(signature: list[list[int | None]] | tuple[Any, ...]) -> int:
    return sum(int(pair[0] or 0) for pair in signature)


def control_equivalence(
    details: list[dict[str, Any]], config: dict[str, Any],
) -> dict[str, Any]:
    enriched = []
    for row in details:
        token_difference = (
            _computed_total(row["gated_token_signature"])
            - _computed_total(row["control_token_signature"])
        )
        enriched.append({**row, "computed_token_difference": token_difference})
    jct = [float(row["jct_difference_ms"]) for row in enriched]
    tokens = [float(row["computed_token_difference"]) for row in enriched]
    rng = random.Random(int(config["statistics"]["bootstrap_seed"]))
    jct_bootstrap = []
    token_bootstrap = []
    for _ in range(int(config["statistics"]["bootstrap_resamples"])):
        sampled = [enriched[rng.randrange(len(enriched))] for _ in enriched]
        jct_bootstrap.append(statistics.fmean(
            float(row["jct_difference_ms"]) for row in sampled
        ))
        token_bootstrap.append(statistics.fmean(
            float(row["computed_token_difference"]) for row in sampled
        ))
    interval = float(config["statistics"]["interval"])
    alpha = (1.0 - interval) / 2.0
    return {
        "pairs": len(enriched),
        "token_agreement_fraction": round(
            sum(bool(row["token_agreement"]) for row in enriched) / len(enriched), 8
        ),
        "mean_computed_token_difference": round(statistics.fmean(tokens), 6),
        "computed_token_difference_90ci": [
            round(_percentile(token_bootstrap, alpha), 6),
            round(_percentile(token_bootstrap, 1.0 - alpha), 6),
        ],
        "mean_jct_difference_ms": round(statistics.fmean(jct), 6),
        "jct_difference_90ci_ms": [
            round(_percentile(jct_bootstrap, alpha), 6),
            round(_percentile(jct_bootstrap, 1.0 - alpha), 6),
        ],
        "details": enriched,
    }


def summarize_trials(
    rows: Iterable[dict[str, Any]], config: dict[str, Any],
) -> dict[str, Any]:
    samples = list(rows)
    summary = summarize_canary_trials(samples, config)
    summary["control_equivalence"] = control_equivalence(
        summary["same_action_controls"]["details"], config
    )
    return summary


def evaluate_gates(
    summary: dict[str, Any], rows: list[dict[str, Any]],
    environment: dict[str, Any], config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> dict[str, Any]:
    specs = {row["workflow_id"]: row for row in workflows}
    repeats = int(config["measurement"]["repeats"])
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
        "paced_pressure_frozen": all(
            float(row["pressure_interarrival_ms"]) == 10.0 for row in rows
        ),
        "arm_position_balance": all(
            sum(
                next(
                    row for row in rows
                    if row["workflow_id"] == workflow_id
                    and row["repeat_index"] == repeat_index
                )["arm_order"][position] == arm
                for repeat_index in range(repeats)
            ) == repeats // len(ARMS)
            for workflow_id in specs for position in range(len(ARMS)) for arm in ARMS
        ),
        "frozen_actions": all(
            action_lookup[(workflow_id, repeat_index, arm)] == policy_ttls(spec, arm)
            for workflow_id, spec in specs.items()
            for repeat_index in range(repeats) for arm in ARMS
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
            int(row["ttl_delta_after_runtime"]["forced_evict_blocks"]) == 0 for row in rows
        ),
        "final_protections_cleared": int((
            environment["final_kv_cache_snapshot"].get("ttl_retention") or {}
        ).get("active_protections", -1)) == 0,
        "no_cpu_offload": all(
            not bool((agent.get("load_retention") or {}).get("cpu_connector_enabled", False))
            for row in rows for agent in row["agents"]
        ),
    }
    equivalence = summary["control_equivalence"]
    token_ci = [float(value) for value in equivalence["computed_token_difference_90ci"]]
    jct_ci = [float(value) for value in equivalence["jct_difference_90ci_ms"]]
    gates = config["gates"]
    measurement = {
        "same_action_pair_count": int(equivalence["pairs"]) == int(gates["expected_same_action_pairs"]),
        "token_agreement_floor": float(equivalence["token_agreement_fraction"]) >= float(gates["min_token_agreement_fraction"]),
        "mean_token_bias": abs(float(equivalence["mean_computed_token_difference"])) <= float(gates["max_abs_mean_computed_token_difference"]),
        "token_bias_interval": min(token_ci) >= -float(gates["max_abs_computed_token_ci_bound"]) and max(token_ci) <= float(gates["max_abs_computed_token_ci_bound"]),
        "jct_bias_interval": min(jct_ci) >= -float(gates["max_abs_jct_ci_bound_ms"]) and max(jct_ci) <= float(gates["max_abs_jct_ci_bound_ms"]),
        "immediate_tool_start_p95": float(summary["handoff"]["load_to_tool_start_ms_p95"]) <= float(gates["max_p95_load_to_tool_start_ms"]),
    }
    passed = all(integrity.values()) and all(measurement.values())
    return {
        "passed": passed,
        "integrity_checks": integrity,
        "measurement_checks": measurement,
        "status": "MEASUREMENT_RELIABILITY_CONFIRMED" if passed else "HOLD_MEASUREMENT_RELIABILITY",
        "scope": "six_mechanism_selected_paced_pressure_workflows",
        "performance_results_are_descriptive": True,
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1r" / str(config["run_id"])
    hash_checks = {}
    for name, item in config["inputs"]["frozen_files"].items():
        frozen = Path(item["path"])
        hash_checks[f"{name}_exists"] = frozen.is_file()
        hash_checks[f"{name}_hash"] = frozen.is_file() and _sha256(frozen) == item["sha256"]
    workflows = select_workflows(config)
    model_config_path = Path(config["model"]["path"]) / "config.json"
    checks = {
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "physical_trials_bounded": int(config["measurement"]["expected_trials"]) in {216, 270},
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        "selected_workflows": len(workflows) == 6,
        "selected_ids_frozen": [row["workflow_id"] for row in workflows] == config["selection"]["workflow_ids"],
        **hash_checks,
    }
    geometry = kv_geometry(
        json.loads(model_config_path.read_text()), block_size=16
    ) if model_config_path.is_file() else None
    return {"passed": all(checks.values()), "checks": checks, "selected_workflows": workflows, "kv_geometry": geometry, "environment": environment_probe()}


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
        "schema_version": RESULT_SCHEMA, "experiment_id": config["experiment_id"],
        "run_id": config["run_id"], "mode": config["mode"],
        "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "selected_workflows": workflows, "summary": summary,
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
    sources = tuple(dict.fromkeys((config_path, Path(config["base_canary_config_path"]), *source_paths, *frozen)))
    _write_json(run_dir / "hashes" / "source_manifest.json", {str(source): _sha256(source) for source in sources})
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = _sha256(artifact)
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
