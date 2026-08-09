"""Evaluate the frozen action-reliability gate on scenarios E-L once."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1l_action_reliability import (
    load_config as load_feature_config,
    load_examples,
    predict_probability,
)


CONFIG_SCHEMA = "ml_ttl_e1n_confirmatory_evaluation_config_v1"
RESULT_SCHEMA = "ml_ttl_e1n_confirmatory_evaluation_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1n evaluation config schema")
    expected = {
        "threshold": 0.65, "l2_penalty": 0.001,
        "scenario_count": 8, "min_positive_scenarios": 7,
        "min_harmful_recall": 0.65, "min_beneficial_retention": 0.80,
    }
    for name, value in expected.items():
        if config["frozen_gates"].get(name) != value:
            raise ValueError(f"frozen E1n gate changed: {name}")
    feature_config = load_feature_config(Path(config["inputs"]["feature_config_path"]))
    if feature_config["model"]["thresholds"] != [0.65]:
        raise ValueError("holdout feature view exposes a different threshold")
    return config


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1n" / str(config["run_id"])
    checks = {"run_dir_absent": not run_dir.exists()}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    model_path = Path(config["inputs"]["model_path"])
    model = json.loads(model_path.read_text(encoding="utf-8")) if model_path.is_file() else {}
    checks["model_threshold"] = model.get("threshold") == 0.65
    checks["model_l2"] = model.get("l2_penalty") == 0.001
    checks["model_training_scenarios"] = model.get("training_scenarios") == [
        "scenario_a", "scenario_b", "scenario_c", "scenario_d"
    ]
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(
    examples: list[dict[str, Any]], event_denominator: int,
    model: dict[str, Any], config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    threshold = float(config["frozen_gates"]["threshold"])
    applied = []
    for row in examples:
        probability = predict_probability(model, row)
        fallback = probability >= threshold
        applied.append({
            "workflow_id": row["workflow_id"],
            "scenario_id": row["scenario_id"],
            "workflow_type": row["workflow_type"],
            "harm_probability": probability,
            "fallback_to_per_tool": fallback,
            "fallback_gain_ms": float(row["fallback_gain_ms"]),
            "harmful_conditional": bool(row["harmful_conditional"]),
            "beneficial_conditional": bool(row["beneficial_conditional"]),
        })
    scenarios = sorted({row["scenario_id"] for row in applied})
    expected = [f"scenario_{letter}" for letter in "efghijkl"]
    if scenarios != expected:
        raise ValueError(f"confirmatory scenario set changed: {scenarios}")
    per_scenario = {
        scenario: _summary(
            [row for row in applied if row["scenario_id"] == scenario], 486
        )
        for scenario in scenarios
    }
    overall = _summary(applied, event_denominator)
    cluster_gains = [
        per_scenario[scenario]["fallback_gain_ms_total"] for scenario in scenarios
    ]
    interval = _cluster_bootstrap(
        cluster_gains, 486,
        int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"]),
    )
    positive_scenarios = sum(
        row["fallback_gain_ms_total"] > 0 for row in per_scenario.values()
    )
    gates = {
        "data_integrity": event_denominator == 3888 and len(examples) == 416,
        "positive_overall_gain": overall["fallback_gain_ms_per_event"] > 0,
        "cluster_bootstrap_lower_positive": interval[0] > 0,
        "positive_scenarios": positive_scenarios >= int(
            config["frozen_gates"]["min_positive_scenarios"]
        ),
        "harmful_recall": overall["harmful_recall"] >= float(
            config["frozen_gates"]["min_harmful_recall"]
        ),
        "beneficial_retention": overall["beneficial_retention"] >= float(
            config["frozen_gates"]["min_beneficial_retention"]
        ),
    }
    passed = all(gates.values())
    return {
        "overall": overall,
        "per_scenario": per_scenario,
        "positive_scenarios": positive_scenarios,
        "scenario_cluster_bootstrap_95ci_ms_per_event": interval,
        "gates": gates,
        "passed": passed,
        "status": (
            "ADVANCE_TO_PHYSICAL_4090_AB"
            if passed else "STOP_AND_REDESIGN_RELIABILITY_GATE"
        ),
    }, applied


def execute(
    config_path: Path, output_root: Path, command: str,
    *, source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    feature_config = load_feature_config(Path(config["inputs"]["feature_config_path"]))
    examples, denominator = load_examples(feature_config)
    model = json.loads(Path(config["inputs"]["model_path"]).read_text(encoding="utf-8"))
    decision, applied = evaluate(examples, denominator, model, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "data": {
            "workflows": denominator // 3, "events": denominator,
            "selection_conflicts": len(examples),
            "labels": dict(sorted(Counter(
                "harmful" if row["harmful_conditional"] else (
                    "beneficial" if row["beneficial_conditional"] else "equal"
                ) for row in examples
            ).items())),
        },
        "frozen_policy": {
            "l2_penalty": model["l2_penalty"],
            "threshold": model["threshold"],
            "training_scenarios": model["training_scenarios"],
        },
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "frozen_gate_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in applied:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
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


def _summary(rows: list[dict[str, Any]], event_denominator: int) -> dict[str, Any]:
    fallbacks = [row for row in rows if row["fallback_to_per_tool"]]
    harmful = [row for row in rows if row["harmful_conditional"]]
    beneficial = [row for row in rows if row["beneficial_conditional"]]
    gain = sum(row["fallback_gain_ms"] for row in fallbacks)
    return {
        "selection_conflicts": len(rows), "fallbacks": len(fallbacks),
        "fallback_gain_ms_total": gain,
        "fallback_gain_ms_per_event": gain / event_denominator,
        "harmful_conflicts": len(harmful),
        "harmful_recall": sum(row["fallback_to_per_tool"] for row in harmful) / len(harmful),
        "beneficial_conflicts": len(beneficial),
        "beneficial_retention": sum(
            not row["fallback_to_per_tool"] for row in beneficial
        ) / len(beneficial),
    }


def _cluster_bootstrap(
    cluster_gains: list[float], events_per_cluster: int,
    resamples: int, seed: int,
) -> list[float]:
    rng = random.Random(seed)
    count = len(cluster_gains)
    values = [
        sum(cluster_gains[rng.randrange(count)] for _ in range(count))
        / (count * events_per_cluster)
        for _ in range(resamples)
    ]
    return [_percentile(values, 0.025), _percentile(values, 0.975)]


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
