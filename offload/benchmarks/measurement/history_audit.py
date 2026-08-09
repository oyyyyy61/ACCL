"""Read-only audit of the frozen TokenCake and Continuum result history."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

TOKENCAKE_PHASES = (
    "baseline_vllm",
    "tokencake_time",
    "oracle_keep",
    "oracle_prefetch",
    "oracle_lifecycle",
)
CONTINUUM_PHASES = (
    "program_fcfs",
    "program_fcfs_offload",
    "static_ttl_offload",
    "adaptive_ttl_offload",
)
TRACE_FAMILIES = (
    "save_or_store",
    "load",
    "evict",
    "release",
    "prefetch",
    "expiry",
)
_CANONICAL_TRACE_FIELDS = (
    "schema_version",
    "event_id",
    "run_id",
    "phase",
    "request_id",
    "operation_id",
    "action",
    "status",
    "timestamp_ns",
    "block_ids",
    "block_count",
    "byte_count",
)
_STUDENT_T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
    35: 2.030,
    40: 2.021,
    60: 2.000,
    120: 1.980,
}


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0:
        return math.inf
    if degrees_of_freedom in _STUDENT_T_975:
        return _STUDENT_T_975[degrees_of_freedom]
    if degrees_of_freedom > max(_STUDENT_T_975):
        return 1.96
    lower = max(df for df in _STUDENT_T_975 if df < degrees_of_freedom)
    return _STUDENT_T_975[lower]


def _mean_ci(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "stdev": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci95_half_width": None,
        }
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else None
    half_width = None
    if stdev is not None:
        half_width = (
            _student_t_critical_95(len(values) - 1) * stdev / math.sqrt(len(values))
        )
    return {
        "count": len(values),
        "mean": mean,
        "stdev": stdev,
        "ci95_low": mean - half_width if half_width is not None else None,
        "ci95_high": mean + half_width if half_width is not None else None,
        "ci95_half_width": half_width,
    }


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return value


def _load_trials(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"missing result directory: {directory}")
    trials = [(path, _read_object(path)) for path in sorted(directory.glob("*.json"))]
    if not trials:
        raise ValueError(f"no JSON trials found in {directory}")
    return trials


def _phases(path: Path, trial: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    phases = trial.get("phases")
    if not isinstance(phases, list) or not phases:
        raise ValueError(f"{path}: phases must be a non-empty list")
    if not all(isinstance(phase, dict) for phase in phases):
        raise ValueError(f"{path}: every phase must be an object")
    names = [phase.get("name") for phase in phases]
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"{path}: every phase requires a name")
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: phase names must be unique")
    return phases


def _phase_map(path: Path, trial: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(phase["name"]): phase for phase in _phases(path, trial)}


def _positive_metric(
    path: Path,
    phase: Mapping[str, Any],
    metric: str,
) -> float:
    summary = phase.get("summary")
    if not isinstance(summary, dict):
        raise ValueError(f"{path}: phase {phase.get('name')} has no summary")
    value = summary.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: {phase.get('name')}.{metric} is invalid")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{path}: {phase.get('name')}.{metric} must be positive")
    return result


def _seed(path: Path, trial: Mapping[str, Any]) -> str:
    config = trial.get("config")
    if not isinstance(config, dict) or "seed" not in config:
        raise ValueError(f"{path}: config.seed is required")
    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise ValueError(f"{path}: config.seed must be an integer or string")
    return str(seed)


def _phase_order(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
    expected: Sequence[str],
) -> dict[str, Any]:
    orders: Counter[tuple[str, ...]] = Counter()
    invalid_files: list[str] = []
    positions: dict[str, Counter[int]] = {phase: Counter() for phase in expected}
    for path, trial in trials:
        order = tuple(str(phase["name"]) for phase in _phases(path, trial))
        orders[order] += 1
        if len(order) != len(expected) or set(order) != set(expected):
            invalid_files.append(path.name)
            continue
        for position, phase in enumerate(order):
            positions[phase][position] += 1

    expected_per_position = len(trials) / len(expected)
    maximum_position_imbalance = max(
        (
            abs(positions[phase][position] - expected_per_position)
            for phase in expected
            for position in range(len(expected))
        ),
        default=math.inf,
    )
    position_balanced = maximum_position_imbalance <= 1.0
    fixed_order = len(orders) == 1
    return {
        "expected_phases": list(expected),
        "observed_orders": {
            " -> ".join(order): count for order, count in sorted(orders.items())
        },
        "distinct_orders": len(orders),
        "fixed_order": fixed_order,
        "position_counts": {
            phase: {
                str(position): positions[phase][position]
                for position in range(len(expected))
            }
            for phase in expected
        },
        "maximum_position_imbalance": maximum_position_imbalance,
        "position_balanced": position_balanced,
        "invalid_files": invalid_files,
        "gate_passed": not fixed_order and position_balanced and not invalid_files,
    }


def _ratios(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
    *,
    control: str,
    candidate: str,
    metric: str,
) -> tuple[list[float], dict[str, list[float]]]:
    values: list[float] = []
    by_seed: dict[str, list[float]] = defaultdict(list)
    for path, trial in trials:
        phases = _phase_map(path, trial)
        missing = {control, candidate} - phases.keys()
        if missing:
            raise ValueError(f"{path}: missing phases {sorted(missing)}")
        ratio = _positive_metric(path, phases[control], metric) / _positive_metric(
            path, phases[candidate], metric
        )
        values.append(ratio)
        by_seed[_seed(path, trial)].append(ratio)
    return values, by_seed


def _effect(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
    *,
    control: str,
    candidate: str,
    metric: str,
) -> dict[str, Any]:
    ratios, by_seed = _ratios(
        trials,
        control=control,
        candidate=candidate,
        metric=metric,
    )
    seed_means = {
        seed: statistics.fmean(seed_values)
        for seed, seed_values in sorted(by_seed.items())
    }
    return {
        "control": control,
        "candidate": candidate,
        "metric": metric,
        "ratio_direction": "control_over_candidate",
        "historical_trial_level": _mean_ci(ratios),
        "seed_clustered": _mean_ci(list(seed_means.values())),
        "seed_mean_ratios": seed_means,
    }


def _seed_reuse(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
) -> dict[str, Any]:
    counts = Counter(_seed(path, trial) for path, trial in trials)
    reused = {seed: count for seed, count in sorted(counts.items()) if count > 1}
    return {
        "trial_observations": len(trials),
        "unique_workload_seeds": len(counts),
        "trials_per_seed": dict(sorted(counts.items())),
        "reused_seeds": reused,
        "pseudoreplication_if_trials_are_inference_units": bool(reused),
        "historical_trial_level_inference_gate_passed": not reused,
    }


def _token_audit(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
) -> dict[str, Any]:
    effects = {
        candidate: _effect(
            trials,
            control="baseline_vllm",
            candidate=candidate,
            metric="workflow_wall_ms",
        )
        for candidate in TOKENCAKE_PHASES[1:]
    }
    return {
        "trial_count": len(trials),
        "headline_speedups": effects,
        "phase_order": _phase_order(trials, TOKENCAKE_PHASES),
        "seed_reuse": _seed_reuse(trials),
    }


def _continuum_effects(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
) -> dict[str, Any]:
    comparisons = (
        ("program_fcfs", "program_fcfs_offload"),
        ("program_fcfs_offload", "static_ttl_offload"),
        ("program_fcfs_offload", "adaptive_ttl_offload"),
    )
    return {
        f"{candidate}_vs_{control}": _effect(
            trials,
            control=control,
            candidate=candidate,
            metric="job_completion_ms_mean",
        )
        for control, candidate in comparisons
    }


def _control_precision(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
    relative_half_width_target: float,
) -> dict[str, Any]:
    costs: set[float] = set()
    groups: dict[tuple[int, float, str], list[tuple[float, float, str]]] = defaultdict(
        list
    )
    for path, trial in trials:
        config = trial.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"{path}: config must be an object")
        try:
            blocks = int(config["num_gpu_blocks_override"])
            arrival_rate = float(config["arrival_rate_jps"])
            cost = float(config["native_reload_cost_multiplier"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid Continuum matrix coordinates") from exc
        phases = _phase_map(path, trial)
        if "program_fcfs_offload" not in phases:
            raise ValueError(f"{path}: missing program_fcfs_offload")
        value = _positive_metric(
            path,
            phases["program_fcfs_offload"],
            "job_completion_ms_mean",
        )
        seed = _seed(path, trial)
        costs.add(cost)
        groups[(blocks, arrival_rate, seed)].append((cost, value, path.name))

    expected_costs = sorted(costs)
    complete_ranges: list[float] = []
    details: list[dict[str, Any]] = []
    incomplete_groups = 0
    for (blocks, arrival_rate, seed), rows in sorted(groups.items()):
        observed_costs = sorted(cost for cost, _, _ in rows)
        values = [value for _, value, _ in rows]
        complete = observed_costs == expected_costs and len(rows) > 1
        relative_range = None
        if complete:
            relative_range = (max(values) - min(values)) / statistics.fmean(values)
            complete_ranges.append(relative_range)
        else:
            incomplete_groups += 1
        details.append(
            {
                "blocks": blocks,
                "arrival_rate_jps": arrival_rate,
                "seed": seed,
                "observed_cost_multipliers": observed_costs,
                "relative_range": relative_range,
                "complete": complete,
                "files": [filename for _, _, filename in rows],
            }
        )

    range_stats = _mean_ci(complete_ranges)
    half_width = range_stats["ci95_half_width"]
    gate_passed = (
        len(expected_costs) > 1
        and bool(complete_ranges)
        and incomplete_groups == 0
        and half_width is not None
        and float(half_width) <= relative_half_width_target
    )
    return {
        "control": "program_fcfs_offload",
        "metric": "job_completion_ms_mean",
        "group_fields": ["num_gpu_blocks_override", "arrival_rate_jps", "seed"],
        "repeat_axis": "native_reload_cost_multiplier",
        "expected_cost_multipliers": expected_costs,
        "relative_range_definition": "(max - min) / arithmetic_mean",
        "complete_groups": len(complete_ranges),
        "incomplete_groups": incomplete_groups,
        "relative_range": range_stats,
        "maximum_relative_range": max(complete_ranges, default=None),
        "relative_ci95_half_width_target": relative_half_width_target,
        "groups": details,
        "gate_passed": gate_passed,
    }


def _counter(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _mechanism_accounting(
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
) -> dict[str, Any]:
    per_phase: dict[str, dict[str, int]] = {}
    for phase_name in ("static_ttl_offload", "adaptive_ttl_offload"):
        totals = {
            "summary_expired_unpins": 0,
            "summary_forced_unpins": 0,
            "snapshot_expired_blocks": 0,
            "snapshot_forced_evict_blocks": 0,
        }
        for path, trial in trials:
            phase = _phase_map(path, trial).get(phase_name)
            if phase is None:
                raise ValueError(f"{path}: missing {phase_name}")
            summary = phase.get("summary")
            summary_stats = (
                summary.get("continuum_stats", {}) if isinstance(summary, dict) else {}
            )
            snapshot = phase.get("kv_cache_snapshot")
            retention = (
                snapshot.get("ttl_retention", {}) if isinstance(snapshot, dict) else {}
            )
            if not isinstance(summary_stats, dict) or not isinstance(retention, dict):
                raise ValueError(f"{path}: malformed lifecycle counters")
            totals["summary_expired_unpins"] += _counter(
                summary_stats.get("expired_unpins")
            )
            totals["summary_forced_unpins"] += _counter(
                summary_stats.get("forced_unpins")
            )
            totals["snapshot_expired_blocks"] += _counter(
                retention.get("expired_blocks")
            )
            totals["snapshot_forced_evict_blocks"] += _counter(
                retention.get("forced_evict_blocks")
            )
        per_phase[phase_name] = totals

    high_level = sum(
        values["summary_expired_unpins"] + values["summary_forced_unpins"]
        for values in per_phase.values()
    )
    low_level = sum(
        values["snapshot_expired_blocks"] + values["snapshot_forced_evict_blocks"]
        for values in per_phase.values()
    )
    counter_level_mismatch = low_level > 0 and high_level == 0
    return {
        "scope": "Continuum main-matrix TTL phases",
        "per_phase": per_phase,
        "summary_release_outcomes": high_level,
        "snapshot_block_outcomes": low_level,
        "mechanism_triggered_at_snapshot_level": low_level > 0,
        "release_outcome_observed_at_summary_level": high_level > 0,
        "counter_level_mismatch": counter_level_mismatch,
        "gate_passed": low_level > 0 and high_level > 0 and not counter_level_mismatch,
    }


def _resolve_trace(path_value: str, trial_path: Path, root: Path) -> Path:
    trace_path = Path(path_value)
    if trace_path.is_absolute():
        if trace_path.exists():
            return trace_path.resolve()
        try:
            root_index = trace_path.parts.index(root.name)
        except ValueError:
            return trace_path
        relocated = root.joinpath(*trace_path.parts[root_index + 1 :])
        return relocated.resolve() if relocated.exists() else trace_path
    trial_relative = trial_path.parent / trace_path
    if trial_relative.exists():
        return trial_relative.resolve()
    return (root / trace_path).resolve()


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _trace_references(
    trials: Iterable[tuple[Path, Mapping[str, Any]]],
    root: Path,
) -> tuple[int, Counter[Path]]:
    references: Counter[Path] = Counter()
    total = 0
    for trial_path, trial in trials:
        for phase in _phases(trial_path, trial):
            trace_file = phase.get("trace_file")
            if trace_file is None:
                continue
            if not isinstance(trace_file, str) or not trace_file:
                raise ValueError(f"{trial_path}: invalid trace_file")
            total += 1
            references[_resolve_trace(trace_file, trial_path, root)] += 1
    return total, references


def _trace_family(action: str) -> set[str]:
    lowered = action.lower()
    families: set[str] = set()
    if "store" in lowered or lowered == "save" or lowered.startswith("save_"):
        families.add("save_or_store")
    if lowered == "load" or lowered.startswith("load_"):
        families.add("load")
    if "evict" in lowered:
        families.add("evict")
    if "release" in lowered or "unpin" in lowered:
        families.add("release")
    if "prefetch" in lowered or "preload" in lowered:
        families.add("prefetch")
    if "expiry" in lowered or "expire" in lowered:
        families.add("expiry")
    return families


def _transfer_amount(row: Mapping[str, Any], action: str, status: str) -> int:
    if action in {"save", "store"}:
        fields = (
            ("native_store_keys", "native_store_scheduled_keys", "block_count")
            if status == "scheduled"
            else ("native_store_completed_keys", "block_count")
        )
    else:
        fields = (
            ("native_load_keys", "native_load_scheduled_keys", "block_count")
            if status == "scheduled"
            else ("native_load_completed_keys", "block_count")
        )
    for field in fields:
        value = row.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 0


def _action_status(row: Mapping[str, Any]) -> tuple[str, str]:
    action = row.get("action")
    status = row.get("status")
    if isinstance(action, str):
        return action, str(status) if isinstance(status, str) else ""
    event = row.get("event")
    if not isinstance(event, str):
        return "", ""
    if event in {"store_scheduled", "load_scheduled"}:
        return event.removesuffix("_scheduled"), "scheduled"
    if event in {"store_complete", "load_complete"}:
        return event.removesuffix("_complete"), "completed"
    return event, ""


def _audit_traces(
    root: Path,
    trials: Sequence[tuple[Path, Mapping[str, Any]]],
) -> dict[str, Any]:
    reference_count, references = _trace_references(trials, root)
    existing = {path for path in references if path.is_file()}
    missing = sorted(path for path in references if not path.is_file())
    discovered = {path.resolve() for path in root.rglob("*.jsonl")}
    orphaned = sorted(discovered - existing)

    family_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    transfer_totals: dict[str, Counter[str]] = {
        "save_or_store": Counter(),
        "load": Counter(),
    }
    rows_read = 0
    canonical_rows = 0
    malformed_rows = 0
    for trace_path in sorted(existing):
        with trace_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{trace_path}:{line_number}: invalid JSON: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    malformed_rows += 1
                    continue
                rows_read += 1
                if all(field in row for field in _CANONICAL_TRACE_FIELDS):
                    canonical_rows += 1
                if "request_id" in row:
                    field_counts["request_id"] += 1
                if "byte_count" in row:
                    field_counts["byte_count"] += 1
                if "block_count" in row:
                    field_counts["block_count"] += 1
                if "block_ids" in row:
                    field_counts["block_ids"] += 1

                action, status = _action_status(row)
                if action:
                    event_counts[action] += 1
                families = _trace_family(action)
                for family in families:
                    family_counts[family] += 1
                transfer_family = None
                normalized_action = action
                if action in {"save", "store"}:
                    transfer_family = "save_or_store"
                elif action == "load":
                    transfer_family = "load"
                if transfer_family is not None and status in {
                    "scheduled",
                    "completed",
                }:
                    transfer_totals[transfer_family][f"{status}_events"] += 1
                    transfer_totals[transfer_family][f"{status}_blocks"] += (
                        _transfer_amount(row, normalized_action, status)
                    )

    missing_families = [
        family for family in TRACE_FAMILIES if family_counts[family] == 0
    ]
    conservation: dict[str, Any] = {}
    for family, totals in transfer_totals.items():
        observable = totals["scheduled_events"] > 0 and totals["completed_events"] > 0
        conservation[family] = {
            "scheduled_events": totals["scheduled_events"],
            "completed_events": totals["completed_events"],
            "scheduled_blocks_or_keys": totals["scheduled_blocks"],
            "completed_blocks_or_keys": totals["completed_blocks"],
            "observable": observable,
            "conserved": observable
            and totals["scheduled_blocks"] == totals["completed_blocks"],
        }

    field_coverage = {
        field: {"rows": field_counts[field], "present": field_counts[field] > 0}
        for field in ("request_id", "byte_count", "block_count", "block_ids")
    }
    gate_passed = (
        bool(existing)
        and not missing
        and not malformed_rows
        and canonical_rows == rows_read
        and not missing_families
        and all(item["conserved"] for item in conservation.values())
    )
    return {
        "trace_references": reference_count,
        "unique_referenced_paths": len(references),
        "duplicate_references": reference_count - len(references),
        "existing_referenced_paths": len(existing),
        "missing_referenced_paths": [_display_path(path, root) for path in missing],
        "discovered_trace_paths": len(discovered),
        "orphaned_trace_paths": [_display_path(path, root) for path in orphaned],
        "rows_read": rows_read,
        "malformed_rows": malformed_rows,
        "canonical_rows": canonical_rows,
        "canonical_row_fraction": canonical_rows / rows_read if rows_read else None,
        "event_counts": dict(sorted(event_counts.items())),
        "family_counts": {family: family_counts[family] for family in TRACE_FAMILIES},
        "missing_families": missing_families,
        "field_coverage": field_coverage,
        "aggregate_transfer_conservation": conservation,
        "gate_passed": gate_passed,
    }


def _finding(code: str, detail: str) -> dict[str, str]:
    return {"severity": "error", "code": code, "detail": detail}


def audit_history(
    result_root: Path,
    *,
    control_ci_half_width_target: float = 0.05,
) -> dict[str, Any]:
    """Audit a frozen reproduction directory without modifying its contents.

    Args:
        result_root: Directory containing ``tokencake`` and ``continuum``.
        control_ci_half_width_target: Maximum dimensionless 95% CI half-width.

    Returns:
        A JSON-serializable audit report with independent M1 gates.
    """

    if not 0 < control_ci_half_width_target < 1:
        raise ValueError("control_ci_half_width_target must be in (0, 1)")
    root = result_root.expanduser().resolve()
    token_trials = _load_trials(root / "tokencake")
    continuum_trials = _load_trials(root / "continuum")
    continuum_main = [
        trial for trial in continuum_trials if not trial[0].name.startswith("boundary_")
    ]
    continuum_boundary = [
        trial for trial in continuum_trials if trial[0].name.startswith("boundary_")
    ]
    if not continuum_main:
        raise ValueError("Continuum main matrix is empty")

    token = _token_audit(token_trials)
    control = _control_precision(
        continuum_main,
        control_ci_half_width_target,
    )
    mechanism = _mechanism_accounting(continuum_main)
    continuum = {
        "main_trial_count": len(continuum_main),
        "boundary_trial_count": len(continuum_boundary),
        "headline_speedups": _continuum_effects(continuum_main),
        "boundary_headline_speedups": (
            _continuum_effects(continuum_boundary) if continuum_boundary else {}
        ),
        "phase_order": _phase_order(continuum_main, CONTINUUM_PHASES),
        "seed_reuse": _seed_reuse(continuum_main),
        "control_precision": control,
        "mechanism_accounting": mechanism,
    }
    traces = _audit_traces(
        root,
        [*token_trials, *continuum_trials],
    )
    gates = {
        "paired_randomized_or_balanced_order": bool(
            token["phase_order"]["gate_passed"]
            and continuum["phase_order"]["gate_passed"]
        ),
        "trial_level_inference_has_independent_seeds": bool(
            token["seed_reuse"]["historical_trial_level_inference_gate_passed"]
            and continuum["seed_reuse"]["historical_trial_level_inference_gate_passed"]
        ),
        "control_ci_half_width": bool(control["gate_passed"]),
        "mechanism_accounting": bool(mechanism["gate_passed"]),
        "trace_schema_and_conservation": bool(traces["gate_passed"]),
    }
    findings: list[dict[str, str]] = []
    if not gates["paired_randomized_or_balanced_order"]:
        findings.append(
            _finding(
                "fixed_or_unbalanced_phase_order",
                "Measured phases do not have balanced randomized positions.",
            )
        )
    if not gates["trial_level_inference_has_independent_seeds"]:
        findings.append(
            _finding(
                "seed_pseudoreplication",
                "Trial-level confidence intervals reuse workload seeds.",
            )
        )
    if not gates["control_ci_half_width"]:
        findings.append(
            _finding(
                "control_precision_above_target",
                "Repeated-control 95% CI half-width exceeds the frozen target.",
            )
        )
    if not gates["mechanism_accounting"]:
        findings.append(
            _finding(
                "lifecycle_counter_level_mismatch",
                "Snapshot expiry/forced blocks are not reflected in release outcomes.",
            )
        )
    if not gates["trace_schema_and_conservation"]:
        findings.append(
            _finding(
                "trace_schema_incomplete",
                "Referenced traces do not meet canonical lifecycle accounting.",
            )
        )
    gates["passed"] = all(gates.values())
    return {
        "schema_version": "m1_history_audit_v1",
        "source_root": str(root),
        "read_only": True,
        "tokencake": token,
        "continuum": continuum,
        "traces": traces,
        "gates": gates,
        "findings": findings,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the historical audit CLI and emit deterministic JSON."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--control-ci-half-width-target",
        type=float,
        default=0.05,
    )
    args = parser.parse_args(argv)
    report = audit_history(
        args.result_root,
        control_ci_half_width_target=args.control_ci_half_width_target,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite audit: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
