"""Collect a fresh local-tool development set for action reliability."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1g_feature_value_workflow import WorkflowEvent
from ml_ttl.e1h_workflow_holdout import collect_events, ensure_corpus, frozen_predictions
from ml_ttl.e1k_conditional_reliability import build_workflow_rows


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1l_reliability_stress_config_v1"
RESULT_SCHEMA = "ml_ttl_e1l_reliability_stress_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1l-0 config schema")
    required = {
        "experiment_id", "run_id", "mode", "training", "corpus",
        "collection", "benefit_curve_ms", "model", "utility", "coverage_gates",
        "inputs", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1l-0 config keys: {missing}")
    if config["mode"] != "reliability_stress_development_collection":
        raise ValueError("E1l-0 mode changed")
    if int(config["collection"]["replicates_per_cell"]) != 6:
        raise ValueError("E1l-0 requires six replicates per factorial cell")
    if int(config["utility"]["capacity_blocks"]) != 128:
        raise ValueError("E1l-0 requires the 128-block action budget")
    if Path(config["corpus"]["root"]).name != "reliability_stress_development_v1":
        raise ValueError("E1l-0 corpus root changed")
    if tuple(config["collection"]["workflow_types"]) != ("join", "screen", "race"):
        raise ValueError("E1l-0 workflow vocabulary changed")
    return config


def load_training_events(config: dict[str, Any]) -> tuple[WorkflowEvent, ...]:
    path = Path(config["training"]["events_path"])
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        events.append(WorkflowEvent(**row))
    return tuple(events)


def conflict_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    conflicts = [row for row in rows if row["selection_conflict"]]
    harmful = [
        row for row in conflicts
        if float(row["conditional_utility_ms"]) < float(row["per_tool_utility_ms"])
    ]
    beneficial = [
        row for row in conflicts
        if float(row["conditional_utility_ms"]) > float(row["per_tool_utility_ms"])
    ]
    equal = [
        row for row in conflicts
        if float(row["conditional_utility_ms"]) == float(row["per_tool_utility_ms"])
    ]

    def strata(values: list[dict[str, Any]], field: str) -> dict[str, int]:
        return dict(sorted(Counter(str(row[field]) for row in values).items()))

    return {
        "workflows": len(rows), "selection_conflicts": len(conflicts),
        "harmful_conflicts": len(harmful),
        "beneficial_conflicts": len(beneficial), "equal_conflicts": len(equal),
        "harmful_by_workflow_type": strata(harmful, "workflow_type"),
        "beneficial_by_workflow_type": strata(beneficial, "workflow_type"),
        "harmful_by_value_profile": strata(harmful, "value_profile"),
        "beneficial_by_value_profile": strata(beneficial, "value_profile"),
    }


def evaluate_coverage(summary: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    gates = config["coverage_gates"]
    harmful_types = summary["harmful_by_workflow_type"]
    beneficial_types = summary["beneficial_by_workflow_type"]
    checks = {
        "workflow_count": summary["workflows"] == 162,
        "selection_conflicts": summary["selection_conflicts"] >= int(
            gates["min_selection_conflicts"]
        ),
        "harmful_conflicts": summary["harmful_conflicts"] >= int(
            gates["min_harmful_conflicts"]
        ),
        "beneficial_conflicts": summary["beneficial_conflicts"] >= int(
            gates["min_beneficial_conflicts"]
        ),
        "harmful_topology_coverage": sum(
            int(count) >= int(gates["min_harmful_per_covered_topology"])
            for count in harmful_types.values()
        ) >= int(gates["min_harmful_topologies"]),
        "beneficial_topology_coverage": sum(
            int(count) >= int(gates["min_beneficial_per_covered_topology"])
            for count in beneficial_types.values()
        ) >= int(gates["min_beneficial_topologies"]),
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "status": (
            "ADVANCE_TO_RELIABILITY_MODEL_DEVELOPMENT"
            if all(checks.values()) else "HOLD_FOR_DATA_COVERAGE"
        ),
        "scope": "e1l_reliability_stress_development_coverage",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1l" / str(config["run_id"])
    corpus_root = Path(config["corpus"]["root"])
    corpus_manifest = corpus_root / "CORPUS_MANIFEST.json"
    checks = {
        "run_dir_absent": not run_dir.exists(),
        "corpus_root_new_or_manifested": (
            not corpus_root.exists() or corpus_manifest.is_file()
        ),
        "rg_available": shutil.which(str(config["collection"]["executable"])) is not None,
        "expected_workflows": (
            len(config["collection"]["workflow_types"])
            * len(config["collection"]["team_profiles"])
            * len(config["collection"]["value_profiles"])
            * int(config["collection"]["replicates_per_cell"])
        ) == 162,
    }
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    return {"passed": all(checks.values()), "checks": checks}


def execute(
    config_path: Path, output_root: Path, command: str,
    *, source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    corpus_root, corpus_manifest = ensure_corpus(config)
    events = collect_events(config, corpus_root, corpus_manifest)
    training = load_training_events(config)
    predictions = frozen_predictions(training, events, config)
    rows = build_workflow_rows(events, predictions, config)
    summary = conflict_summary(rows)
    decision = evaluate_coverage(summary, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "dataset": {
            "events": len(events), "workflows": len(rows),
            "outcomes": dict(sorted(Counter(event.outcome for event in events).items())),
        },
        "summary": summary, "decision": decision,
        "corpus": {
            "root": str(corpus_root),
            "manifest_sha256": _sha256(corpus_root / "CORPUS_MANIFEST.json"),
            "files": len(corpus_manifest["files"]),
        },
        "environment": {
            "python_version": platform.python_version(),
            "rg_path": shutil.which(str(config["collection"]["executable"])),
        },
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
    with (run_dir / "raw" / "workflow_decisions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", result["environment"])
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
    generated = (corpus_root / "CORPUS_MANIFEST.json",)
    sources = tuple(dict.fromkeys((config_path, *source_paths, *frozen, *generated)))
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
