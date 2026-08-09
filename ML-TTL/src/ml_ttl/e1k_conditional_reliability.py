"""Select and validate a conservative conditional-policy fallback gate."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1g_feature_value_workflow import (
    WorkflowEvent,
    _fit_predictions,
    load_config as load_e1g_config,
)
from ml_ttl.e1h_workflow_holdout import (
    HoldoutEvent,
    frozen_predictions,
    load_config as load_e1h_config,
    load_training_events,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1k_conditional_reliability_config_v1"
RESULT_SCHEMA = "ml_ttl_e1k_conditional_reliability_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1k config schema")
    required = {
        "experiment_id", "run_id", "mode", "inputs", "model", "utility",
        "gate", "statistics", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1k config keys: {missing}")
    if config["mode"] not in {"development_select", "frozen_holdout"}:
        raise ValueError("unsupported E1k mode")
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    if horizons != (5.0, 10.0, 20.0, 40.0, 80.0, 160.0):
        raise ValueError("E1k TTL horizons changed")
    candidates = config["gate"]["candidate_advantage_thresholds_ms"]
    numeric = [math.inf if value == "inf" else float(value) for value in candidates]
    if numeric != sorted(set(numeric)) or numeric[0] != 0.0 or not math.isinf(numeric[-1]):
        raise ValueError("E1k threshold grid must be sorted from zero to infinity")
    if int(config["utility"]["capacity_blocks"]) != 128:
        raise ValueError("E1k is frozen to the physical 128-block policy budget")
    if config["mode"] == "frozen_holdout":
        selected = config["gate"].get("selected_advantage_threshold_ms")
        if selected is None:
            raise ValueError("holdout requires a frozen selected threshold")
        if selected != "inf" and float(selected) not in numeric:
            raise ValueError("selected threshold is outside the frozen grid")
    return config


def _load_development_events(path: Path) -> tuple[WorkflowEvent, ...]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        events.append(WorkflowEvent(**row))
    return tuple(events)


def _load_holdout_events(path: Path) -> tuple[HoldoutEvent, ...]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        events.append(HoldoutEvent(**row))
    return tuple(events)


def _blocks(event: WorkflowEvent | HoldoutEvent) -> int:
    return int(getattr(event, "cache_blocks", event.prefix_tokens // 16))


def _arrived(event: WorkflowEvent | HoldoutEvent, ttl_ms: float) -> int:
    return int(
        event.outcome == "reuse"
        and event.duration_ms is not None
        and float(event.duration_ms) <= ttl_ms
    )


def _candidate_actions(
    events: tuple[WorkflowEvent | HoldoutEvent, ...], config: dict[str, Any]
) -> Iterable[tuple[float, ...]]:
    candidates = (0.0, *(float(value) for value in config["model"]["horizons_ms"]))
    capacity = int(config["utility"]["capacity_blocks"])
    for action in itertools.product(candidates, repeat=len(events)):
        if sum(
            _blocks(event)
            for event, ttl in zip(events, action, strict=True) if ttl > 0
        ) <= capacity:
            yield action


def _expected_score(
    events: tuple[WorkflowEvent | HoldoutEvent, ...],
    action: tuple[float, ...], probabilities: dict[tuple[str, float], float],
) -> float:
    return sum(
        probabilities[(event.event_id, ttl)] * float(event.benefit_ms)
        - float(event.holding_cost_rate) * ttl
        for event, ttl in zip(events, action, strict=True) if ttl > 0
    )


def _realized_score(
    events: tuple[WorkflowEvent | HoldoutEvent, ...], action: tuple[float, ...]
) -> float:
    return sum(
        float(event.benefit_ms) * _arrived(event, ttl)
        - float(event.holding_cost_rate) * ttl
        for event, ttl in zip(events, action, strict=True)
    )


def _best_action(
    events: tuple[WorkflowEvent | HoldoutEvent, ...],
    probabilities: dict[tuple[str, float], float], config: dict[str, Any],
) -> tuple[tuple[float, ...], float, float]:
    scored = sorted(
        (
            (_expected_score(events, action, probabilities), action)
            for action in _candidate_actions(events, config)
        ),
        key=lambda item: (-item[0], item[1]),
    )
    best_score, best = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else best_score
    return best, best_score, second_score


def _oracle_action(
    events: tuple[WorkflowEvent | HoldoutEvent, ...], config: dict[str, Any]
) -> tuple[float, ...]:
    return min(
        _candidate_actions(events, config),
        key=lambda action: (-_realized_score(events, action), action),
    )


def build_workflow_rows(
    events: tuple[WorkflowEvent | HoldoutEvent, ...],
    predictions: dict[str, dict[tuple[str, float], float]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    workflows: dict[str, list[WorkflowEvent | HoldoutEvent]] = defaultdict(list)
    for event in events:
        workflows[event.workflow_id].append(event)
    rows = []
    for workflow_id, raw in sorted(workflows.items()):
        group = tuple(sorted(raw, key=lambda event: event.agent_index))
        per_tool, _, _ = _best_action(group, predictions["pooled"], config)
        conditional, conditional_score, runner_up = _best_action(
            group, predictions["conditional"], config
        )
        per_tool_conditional_score = _expected_score(
            group, per_tool, predictions["conditional"]
        )
        oracle = _oracle_action(group, config)
        conditional_selected = {
            event.event_id for event, ttl in zip(group, conditional, strict=True)
            if ttl > 0
        }
        per_tool_selected = {
            event.event_id for event, ttl in zip(group, per_tool, strict=True)
            if ttl > 0
        }
        rows.append({
            "workflow_id": workflow_id,
            "workflow_type": group[0].workflow_type,
            "value_profile": group[0].context_profile,
            "conditional_action_ms": list(conditional),
            "per_tool_action_ms": list(per_tool),
            "oracle_action_ms": list(oracle),
            "conditional_selected_event_ids": sorted(conditional_selected),
            "per_tool_selected_event_ids": sorted(per_tool_selected),
            "selection_conflict": conditional_selected != per_tool_selected,
            "conditional_advantage_ms": max(
                0.0, conditional_score - per_tool_conditional_score
            ),
            "conditional_runner_up_margin_ms": max(
                0.0, conditional_score - runner_up
            ),
            "conditional_utility_ms": _realized_score(group, conditional),
            "per_tool_utility_ms": _realized_score(group, per_tool),
            "oracle_utility_ms": _realized_score(group, oracle),
        })
    return rows


def _threshold(value: float | str) -> float:
    return math.inf if value == "inf" else float(value)


def apply_threshold(rows: list[dict[str, Any]], threshold: float | str) -> list[dict[str, Any]]:
    cutoff = _threshold(threshold)
    applied = []
    for source in rows:
        row = dict(source)
        fallback = bool(
            row["selection_conflict"]
            and float(row["conditional_advantage_ms"]) <= cutoff
        )
        row["fallback_to_per_tool"] = fallback
        row["gated_action_ms"] = (
            row["per_tool_action_ms"] if fallback else row["conditional_action_ms"]
        )
        row["gated_utility_ms"] = (
            row["per_tool_utility_ms"] if fallback else row["conditional_utility_ms"]
        )
        applied.append(row)
    return applied


def _policy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    agents = 3
    policies = {}
    for policy, field in (
        ("per_tool_value", "per_tool_utility_ms"),
        ("raw_conditional", "conditional_utility_ms"),
        ("gated_conditional", "gated_utility_ms"),
        ("oracle", "oracle_utility_ms"),
    ):
        mean = statistics.fmean(float(row[field]) for row in rows) / agents
        oracle = statistics.fmean(float(row["oracle_utility_ms"]) for row in rows) / agents
        policies[policy] = {
            "mean_utility_ms_per_event": mean,
            "oracle_regret_ms_per_event": oracle - mean,
        }
    conflicts = [row for row in rows if row["selection_conflict"]]
    harmful = [
        row for row in conflicts
        if float(row["conditional_utility_ms"]) < float(row["per_tool_utility_ms"])
    ]
    beneficial = [
        row for row in conflicts
        if float(row["conditional_utility_ms"]) > float(row["per_tool_utility_ms"])
    ]
    return {
        "policies": policies,
        "workflows": len(rows),
        "selection_conflicts": len(conflicts),
        "fallbacks": sum(bool(row["fallback_to_per_tool"]) for row in rows),
        "harmful_conflicts": len(harmful),
        "harmful_conflicts_avoided": sum(
            bool(row["fallback_to_per_tool"]) for row in harmful
        ),
        "beneficial_conflicts": len(beneficial),
        "beneficial_conflicts_preserved": sum(
            not bool(row["fallback_to_per_tool"]) for row in beneficial
        ),
    }


def select_development_threshold(
    rows: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[float | str, list[dict[str, Any]]]:
    sweep = []
    for value in config["gate"]["candidate_advantage_thresholds_ms"]:
        applied = apply_threshold(rows, value)
        summary = _policy_summary(applied)
        sweep.append({
            "threshold_ms": value,
            "gated_utility_ms_per_event": summary["policies"]["gated_conditional"][
                "mean_utility_ms_per_event"
            ],
            "fallbacks": summary["fallbacks"],
            "harmful_conflicts_avoided": summary["harmful_conflicts_avoided"],
            "beneficial_conflicts_preserved": summary[
                "beneficial_conflicts_preserved"
            ],
        })
    best = max(
        sweep,
        key=lambda row: (
            float(row["gated_utility_ms_per_event"]),
            _threshold(row["threshold_ms"]),
        ),
    )
    return best["threshold_ms"], sweep


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_comparison(
    rows: list[dict[str, Any]], left: str, right: str,
    repetitions: int, seed: int,
) -> dict[str, Any]:
    gains = [(float(row[left]) - float(row[right])) / 3.0 for row in rows]
    rng = random.Random(seed)
    estimates = [
        statistics.fmean(gains[rng.randrange(len(gains))] for _ in gains)
        for _ in range(repetitions)
    ]
    return {
        "workflows": len(rows), "gain_ms_per_event": statistics.fmean(gains),
        "gain_95ci_ms_per_event": [
            _percentile(estimates, 0.025), _percentile(estimates, 0.975)
        ],
        "positive_workflows": sum(value > 0 for value in gains),
        "equal_workflows": sum(value == 0 for value in gains),
        "negative_workflows": sum(value < 0 for value in gains),
    }


def analyze(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if config["mode"] == "development_select":
        e1g_config = load_e1g_config(Path(config["inputs"]["e1g_config_path"]))
        events = _load_development_events(Path(config["inputs"]["events_path"]))
        predictions, folds = _fit_predictions(events, e1g_config)
        base_rows = build_workflow_rows(events, predictions, config)
        selected, sweep = select_development_threshold(base_rows, config)
        rows = apply_threshold(base_rows, selected)
        summary = _policy_summary(rows)
        decision = {
            "passed": len(rows) == 135 and len(folds) == 5,
            "status": "FREEZE_THRESHOLD_FOR_HOLDOUT",
            "selected_advantage_threshold_ms": selected,
            "scope": "e1k_development_reliability_selection",
        }
        extra = {"threshold_sweep": sweep, "cross_fitting": {"folds": folds}}
    else:
        e1h_config = load_e1h_config(Path(config["inputs"]["e1h_config_path"]))
        training = load_training_events(e1h_config)
        events = _load_holdout_events(Path(config["inputs"]["events_path"]))
        predictions = frozen_predictions(training, events, e1h_config)
        base_rows = build_workflow_rows(events, predictions, config)
        selected = config["gate"]["selected_advantage_threshold_ms"]
        rows = apply_threshold(base_rows, selected)
        summary = _policy_summary(rows)
        repetitions = int(config["statistics"]["bootstrap_resamples"])
        seed = int(config["statistics"]["bootstrap_seed"])
        comparisons = {
            "gated_vs_per_tool": _bootstrap_comparison(
                rows, "gated_utility_ms", "per_tool_utility_ms",
                repetitions, seed,
            ),
            "gated_vs_raw_conditional": _bootstrap_comparison(
                rows, "gated_utility_ms", "conditional_utility_ms",
                repetitions, seed + 1,
            ),
            "raw_conditional_vs_per_tool": _bootstrap_comparison(
                rows, "conditional_utility_ms", "per_tool_utility_ms",
                repetitions, seed + 2,
            ),
        }
        harmful_recall = (
            summary["harmful_conflicts_avoided"] / summary["harmful_conflicts"]
            if summary["harmful_conflicts"] else 1.0
        )
        beneficial_retention = (
            summary["beneficial_conflicts_preserved"] / summary["beneficial_conflicts"]
            if summary["beneficial_conflicts"] else 1.0
        )
        known = next(row for row in rows if row["workflow_id"] == "e1h-workflow-0067")
        checks = {
            "workflow_count": len(rows) == 162,
            "frozen_threshold_applied": selected == config["gate"][
                "selected_advantage_threshold_ms"
            ],
            "known_action_error_falls_back": bool(known["fallback_to_per_tool"]),
            "gated_utility_noninferior_to_raw": comparisons[
                "gated_vs_raw_conditional"
            ]["gain_ms_per_event"] >= 0.0,
            "gated_gain_vs_per_tool_positive": comparisons[
                "gated_vs_per_tool"
            ]["gain_ms_per_event"] > 0.0,
            "gated_ci_vs_per_tool_lower_positive": comparisons[
                "gated_vs_per_tool"
            ]["gain_95ci_ms_per_event"][0] > 0.0,
            "harmful_conflict_recall": harmful_recall >= float(
                config["gate"]["min_harmful_conflict_recall"]
            ),
            "beneficial_conflict_retention": beneficial_retention >= float(
                config["gate"]["min_beneficial_conflict_retention"]
            ),
        }
        decision = {
            "passed": all(checks.values()), "checks": checks,
            "status": (
                "ADVANCE_TO_GATED_PHYSICAL_AB" if all(checks.values())
                else "HOLD_OR_REDESIGN_CONDITIONAL_GATE"
            ),
            "selected_advantage_threshold_ms": selected,
            "scope": "e1k_frozen_conditional_reliability_holdout",
        }
        extra = {
            "comparisons": comparisons,
            "harmful_conflict_recall": harmful_recall,
            "beneficial_conflict_retention": beneficial_retention,
            "known_action_error": known,
        }
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "summary": summary, "decision": decision,
        **extra, "claim_boundary": config["claim_boundary"],
    }
    return result, rows


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1k" / str(config["run_id"])
    checks = {"run_dir_absent": not run_dir.exists()}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    expected = 405 if config["mode"] == "development_select" else 486
    event_path = Path(config["inputs"]["events_path"])
    checks["event_count"] = (
        event_path.is_file()
        and sum(1 for line in event_path.read_text(encoding="utf-8").splitlines() if line)
        == expected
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
    started = datetime.now(UTC)
    result, rows = analyze(config)
    finished = datetime.now(UTC)
    result["started_at"] = started.isoformat()
    result["finished_at"] = finished.isoformat()
    result["elapsed_s"] = round((finished - started).total_seconds(), 6)
    for subdir in ("config", "raw", "summary", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "workflows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", result["decision"])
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
