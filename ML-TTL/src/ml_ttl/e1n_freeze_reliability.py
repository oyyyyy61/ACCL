"""Freeze the A-D action-reliability model before confirmatory collection."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1l_action_reliability import fit_logistic, load_config, load_examples


CONFIG_SCHEMA = "ml_ttl_e1n_reliability_freeze_config_v1"
RESULT_SCHEMA = "ml_ttl_e1n_reliability_freeze_result_v1"


def read_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1n freeze config schema")
    if float(config["model"]["l2_penalty"]) != 0.001:
        raise ValueError("E1n L2 penalty changed")
    if float(config["model"]["threshold"]) != 0.65:
        raise ValueError("E1n threshold changed")
    development = load_config(Path(config["inputs"]["development_feature_config_path"]))
    if development["cross_validation"]["group_key"] != ["scenario_id"]:
        raise ValueError("development feature config is not scenario-grouped")
    return config


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1n" / str(config["run_id"])
    checks = {"run_dir_absent": not run_dir.exists()}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    return {"passed": all(checks.values()), "checks": checks}


def execute(
    config_path: Path, output_root: Path, command: str,
    *, source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = read_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    development_config = load_config(
        Path(config["inputs"]["development_feature_config_path"])
    )
    examples, event_denominator = load_examples(development_config)
    model = fit_logistic(
        examples, float(config["model"]["l2_penalty"]), development_config
    )
    model["threshold"] = float(config["model"]["threshold"])
    model["training_scenarios"] = sorted({row["scenario_id"] for row in examples})
    model["feature_names"] = development_config["model"].get(
        "feature_names", "e1l_action_reliability.NUMERIC_FEATURES+CATEGORIES"
    )
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "training": {
            "workflows": event_denominator // 3,
            "selection_conflicts": len(examples),
            "scenarios": model["training_scenarios"],
            "harmful_conflicts": sum(row["harmful_conditional"] for row in examples),
            "beneficial_conflicts": sum(row["beneficial_conditional"] for row in examples),
        },
        "frozen": {
            "l2_penalty": model["l2_penalty"],
            "threshold": model["threshold"],
            "sample_weighting": model["sample_weighting"],
        },
        "decision": {"passed": True, "status": "FROZEN_BEFORE_CONFIRMATORY_COLLECTION"},
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "model", "summary", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    _write_json(run_dir / "model" / "frozen_gate.json", model)
    _write_json(run_dir / "summary" / "result.json", result)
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
