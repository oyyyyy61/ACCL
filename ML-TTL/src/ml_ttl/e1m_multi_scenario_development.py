"""Expand action-reliability development across independent local-tool scenarios."""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1h_workflow_holdout import (
    HoldoutEvent,
    collect_events,
    ensure_corpus,
    frozen_predictions,
    load_training_events,
)
from ml_ttl.e1k_conditional_reliability import build_workflow_rows
from ml_ttl.e1l_reliability_stress import conflict_summary, evaluate_coverage


CONFIG_SCHEMA = "ml_ttl_e1m_multi_scenario_config_v1"
RESULT_SCHEMA = "ml_ttl_e1m_multi_scenario_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1m config schema")
    expected_scenarios = int(config.get("expected_scenarios", 4))
    expected_existing = int(config.get("expected_existing_scenarios", 1))
    if len(config.get("scenarios", [])) != expected_scenarios:
        raise ValueError("scenario count differs from frozen expectation")
    identifiers = [str(row["scenario_id"]) for row in config["scenarios"]]
    if len(set(identifiers)) != expected_scenarios:
        raise ValueError("scenario identifiers must be unique")
    if sum(bool(row.get("existing")) for row in config["scenarios"]) != expected_existing:
        raise ValueError("existing scenario count differs from frozen expectation")
    return config


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    namespace = str(config.get("result_namespace", "e1m"))
    run_dir = project_root / "results" / namespace / str(config["run_id"])
    checks = {
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
    }
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    for scenario in config["scenarios"]:
        if scenario.get("existing"):
            continue
        root = Path(scenario["corpus_root"])
        checks[f"{scenario['scenario_id']}_corpus_new_or_manifested"] = (
            not root.exists() or (root / "CORPUS_MANIFEST.json").is_file()
        )
    return {"passed": all(checks.values()), "checks": checks}


def execute(
    config_path: Path, output_root: Path, command: str,
    *, source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    base = json.loads(Path(config["inputs"]["base_config_path"]).read_text())
    training = load_training_events(base)
    started = datetime.now(UTC)
    all_events = []
    all_rows = []
    scenario_results = []
    generated_manifests = []
    for scenario in config["scenarios"]:
        scenario_id = str(scenario["scenario_id"])
        scenario_config = _scenario_config(base, scenario)
        if scenario.get("existing"):
            events = _load_events(Path(scenario["events_path"]))
            corpus_hash = scenario["corpus_manifest_sha256"]
        else:
            corpus_root, corpus_manifest = ensure_corpus(scenario_config)
            events = collect_events(scenario_config, corpus_root, corpus_manifest)
            manifest_path = corpus_root / "CORPUS_MANIFEST.json"
            generated_manifests.append(manifest_path)
            corpus_hash = _sha256(manifest_path)
        events = tuple(_prefix_event(event, scenario_id) for event in events)
        predictions = frozen_predictions(training, events, scenario_config)
        rows = build_workflow_rows(events, predictions, scenario_config)
        summary = conflict_summary(rows)
        decision = evaluate_coverage(summary, scenario_config)
        scenario_results.append({
            "scenario_id": scenario_id,
            "events": len(events), "summary": summary,
            "coverage": decision, "corpus_manifest_sha256": corpus_hash,
        })
        all_events.extend(events)
        all_rows.extend(rows)
    coverage_checks = {
        row["scenario_id"]: bool(row["coverage"]["passed"])
        for row in scenario_results
    }
    integrity_checks = {
        row["scenario_id"]: row["events"] == 486
        and row["summary"]["workflows"] == 162
        for row in scenario_results
    }
    require_coverage = bool(config.get("require_scenario_coverage", True))
    passed = all(integrity_checks.values()) and (
        all(coverage_checks.values()) if require_coverage else True
    )
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "dataset": {
            "scenarios": len(scenario_results), "workflows": len(all_rows),
            "events": len(all_events),
            "selection_conflicts": sum(
                row["summary"]["selection_conflicts"] for row in scenario_results
            ),
            "harmful_conflicts": sum(
                row["summary"]["harmful_conflicts"] for row in scenario_results
            ),
            "beneficial_conflicts": sum(
                row["summary"]["beneficial_conflicts"] for row in scenario_results
            ),
        },
        "scenarios": scenario_results,
        "decision": {
            "passed": passed,
            "integrity_checks": integrity_checks,
            "coverage_checks": coverage_checks,
            "coverage_required": require_coverage,
            "status": (
                "COLLECTION_COMPLETE_FOR_FROZEN_EVALUATION"
                if passed and not require_coverage else (
                    "ADVANCE_TO_SCENARIO_HELD_OUT_RELIABILITY"
                    if passed else "HOLD_FOR_SCENARIO_COVERAGE"
                )
            ),
        },
        "environment": {
            "python_version": platform.python_version(),
            "rg_path": shutil.which("rg"),
        },
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in all_events:
            handle.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
    with (run_dir / "raw" / "workflow_decisions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in all_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", result["decision"])
    _write_json(run_dir / "env" / "environment.json", result["environment"])
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
    sources = tuple(dict.fromkeys(
        (config_path, *source_paths, *frozen, *generated_manifests)
    ))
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


def _scenario_config(base: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    if scenario.get("existing"):
        return result
    result["corpus"]["root"] = scenario["corpus_root"]
    result["corpus"]["seed"] = int(scenario["corpus_seed"])
    result["corpus"]["query_patterns"] = scenario["query_patterns"]
    result["collection"]["order_seed"] = int(scenario["order_seed"])
    result["collection"]["target_seed"] = int(scenario["target_seed"])
    return result


def _load_events(path: Path) -> tuple[HoldoutEvent, ...]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        events.append(HoldoutEvent(**row))
    return tuple(events)


def _prefix_event(event: HoldoutEvent, scenario_id: str) -> HoldoutEvent:
    return replace(
        event,
        workflow_id=f"{scenario_id}::{event.workflow_id}",
        event_id=f"{scenario_id}::{event.event_id}",
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
