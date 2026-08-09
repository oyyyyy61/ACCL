"""Aggregate the formal P4z three-arm workflow baseline matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_ttl.p4z_workflow_metrics import (
    linear_percentile,
    paired_cluster_bootstrap,
    summarize_workflow_baseline,
)

SCHEMA_VERSION = "ml_ttl_p4z_three_arm_summary_v1"
V4_MATRIX_ID = "p4z_three_arm_c768_b1_b6_v4"
V4_ADAPTER_DIAGNOSTIC_SOURCE_CHANGE = {
    "prior_sha256": "87ddb1846518b16c7b38734cc4b67edede26867f364402a06988284cd4dece8d",
    "current_sha256": (
        "a951ab86ff0412d0199a24fd5669672e8a1c6a25ea59a03654d13a53ebd4dbd9"
    ),
}
ACCL_ARM = "accl_v5_action_c768"
BASELINE_ARMS = ("fixed_observe_c768", "continuum_v6_c768")
FAVORABLE_DIRECTIONS = {
    "failure_inclusive_jct_ms_mean": "lower",
    "failure_inclusive_jct_ms_p95": "lower",
    "throughput_workflows_per_s": "higher",
    "slo_goodput_workflows_per_s": "higher",
    "admission_wait_p95_ms": "lower",
    "continuation_computed_tokens": "lower",
    "all_computed_tokens": "lower",
    "compute_amplification": "lower",
    "actual_victim_count": None,
    "actual_reclaimed_blocks": None,
}
REQUIRED_CELL_FILES = (
    "requests.jsonl",
    "workflows.jsonl",
    "sessions.jsonl",
    "result.json",
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{line_number} must contain a JSON object")
        rows.append(row)
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping")
    return value


def _arm_contract(manifest: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    candidate = _nonempty_string(
        manifest.get("candidate_arm_key", ACCL_ARM), "candidate_arm_key"
    )
    raw_baselines = manifest.get("baseline_arm_keys", BASELINE_ARMS)
    if isinstance(raw_baselines, (str, bytes)) or not isinstance(
        raw_baselines, Sequence
    ):
        raise TypeError("baseline_arm_keys must be a sequence")
    baselines = tuple(
        _nonempty_string(value, f"baseline_arm_keys[{index}]")
        for index, value in enumerate(raw_baselines)
    )
    if len(baselines) != 2 or len(set(baselines)) != 2 or candidate in baselines:
        raise ValueError("matrix requires one candidate and two distinct baselines")
    return candidate, baselines


def _matrix_cells(
    manifest: Mapping[str, Any],
) -> tuple[str, list[str], dict[tuple[str, str], Mapping[str, Any]]]:
    matrix_id = _nonempty_string(manifest.get("matrix_id"), "matrix_id")
    cells_raw = manifest.get("cells")
    if isinstance(cells_raw, (str, bytes)) or not isinstance(cells_raw, Sequence):
        raise TypeError("cells must be a sequence")

    cells: dict[tuple[str, str], Mapping[str, Any]] = {}
    block_arms: dict[str, set[str]] = {}
    for index, value in enumerate(cells_raw):
        cell = _mapping(value, f"cells[{index}]")
        if cell.get("matrix_id") != matrix_id:
            raise ValueError(f"cells[{index}].matrix_id does not match matrix_id")
        block_id = _nonempty_string(
            cell.get("repeat_block_id"), f"cells[{index}].repeat_block_id"
        )
        arm_key = _nonempty_string(cell.get("arm_key"), f"cells[{index}].arm_key")
        key = (block_id, arm_key)
        if key in cells:
            raise ValueError(f"duplicate matrix cell: {key}")
        cells[key] = cell
        block_arms.setdefault(block_id, set()).add(arm_key)

    candidate_arm, baseline_arms = _arm_contract(manifest)
    expected_arms = {candidate_arm, *baseline_arms}
    if not block_arms:
        raise ValueError("matrix must contain at least one repeat block")
    for block_id, arms in block_arms.items():
        if arms != expected_arms:
            raise ValueError(
                f"repeat block {block_id} must contain exactly {sorted(expected_arms)}"
            )
    block_ids = sorted(block_arms)
    planned_count = manifest.get("planned_repeat_count")
    if planned_count is not None and _nonnegative_int(
        planned_count, "planned_repeat_count"
    ) != len(block_ids):
        raise ValueError("planned_repeat_count does not match matrix cells")
    return matrix_id, block_ids, cells


def _validate_identity(
    row: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    field_prefix: str,
    fields: Sequence[str],
) -> None:
    for field in fields:
        if row.get(field) != expected.get(field):
            raise ValueError(
                f"{field_prefix}.{field}={row.get(field)!r} does not match "
                f"matrix cell value {expected.get(field)!r}"
            )


def discover_formal_cells(
    results_root: Path,
    manifest: Mapping[str, Any],
) -> dict[tuple[str, str], Path]:
    """Resolve one completed, formally named artifact directory per matrix cell."""
    matrix_id, block_ids, expected_cells = _matrix_cells(manifest)
    discovered: dict[tuple[str, str], Path] = {}
    for path in sorted(results_root.iterdir()):
        if not path.is_dir():
            continue
        suffix_blocks = [
            block for block in block_ids if path.name.endswith(f"__{block}")
        ]
        if len(suffix_blocks) != 1 or not (path / "result.json").is_file():
            continue
        result = _load_json(path / "result.json")
        if result.get("matrix_id") != matrix_id:
            continue
        key = (suffix_blocks[0], str(result.get("arm_key", "")))
        expected = expected_cells.get(key)
        if expected is None:
            continue
        missing = [name for name in REQUIRED_CELL_FILES if not (path / name).is_file()]
        if missing:
            raise ValueError(f"formal cell {path} is missing {missing}")
        _validate_identity(
            result,
            expected,
            field_prefix=str(path / "result.json"),
            fields=(
                "matrix_id",
                "repeat_block_id",
                "arm_key",
                "mode",
                "order_id",
                "arm_position",
            ),
        )
        if key in discovered:
            raise ValueError(
                f"multiple formal artifact directories resolve to matrix cell {key}"
            )
        discovered[key] = path

    missing_cells = sorted(set(expected_cells) - set(discovered))
    if missing_cells:
        raise ValueError(f"missing formal artifact directories: {missing_cells}")
    return discovered


def _workflow_jct_ms(workflows: Sequence[Mapping[str, Any]]) -> list[float]:
    values = []
    for index, row in enumerate(workflows):
        submit = _finite_number(
            row.get("workflow_submit_mono"),
            f"workflow row {index}.workflow_submit_mono",
        )
        drain = _finite_number(
            row.get("drain_deadline_mono"),
            f"workflow row {index}.drain_deadline_mono",
        )
        terminal_raw = row.get("workflow_terminal_mono")
        terminal = (
            None
            if terminal_raw is None
            else _finite_number(
                terminal_raw, f"workflow row {index}.workflow_terminal_mono"
            )
        )
        successful = (
            row.get("outcome") == "completed"
            and row.get("valid") is True
            and terminal is not None
            and terminal <= drain
        )
        values.append(((terminal if successful else drain) - submit) * 1000.0)
    return values


def _admission_wait_ms(requests: Sequence[Mapping[str, Any]]) -> list[float]:
    values = []
    for index, row in enumerate(requests):
        added_raw = row.get("scheduler_add_request_mono")
        if added_raw is None:
            continue
        added = _finite_number(
            added_raw, f"request row {index}.scheduler_add_request_mono"
        )
        drain = _finite_number(
            row.get("drain_deadline_mono"),
            f"request row {index}.drain_deadline_mono",
        )
        admitted_raw = row.get("first_admission_mono")
        admitted = (
            drain
            if admitted_raw is None
            else _finite_number(
                admitted_raw, f"request row {index}.first_admission_mono"
            )
        )
        values.append((admitted - added) * 1000.0)
    return values


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-7)


def _bootstrap_input(
    block_id: str,
    summary: Mapping[str, Any],
    workflow_jct_ms: list[float],
    admission_wait_ms: list[float],
    actual_victim_count: int,
) -> dict[str, Any]:
    workflows = _mapping(summary["workflows"], "summary.workflows")
    requests = _mapping(summary["requests"], "summary.requests")
    sessions = _mapping(summary["sessions"], "summary.sessions")
    return {
        "repeat_block_id": block_id,
        "workflow_jct_ms": workflow_jct_ms,
        "valid_completed": workflows["valid_completed"],
        "slo_good": sessions["slo_good_workflows"],
        "observation_wall_s": sessions["observation_wall_s"],
        "admission_wait_ms": admission_wait_ms,
        "continuation_computed_tokens": requests["continuation_computed_prompt_tokens"],
        "all_computed_tokens": requests["computed_prompt_tokens"],
        "token_telemetry_complete": requests["token_telemetry_complete"],
        "effective_prompt_tokens": workflows["effective_prompt_tokens"],
        "effective_prompt_token_telemetry_complete": workflows[
            "effective_prompt_token_telemetry_complete"
        ],
        "actual_victim_count": actual_victim_count,
    }


def _point_metrics(
    summary: Mapping[str, Any],
    *,
    actual_victim_count: int,
    actual_reclaimed_blocks: int,
    victim_unit: str,
) -> dict[str, Any]:
    requests = _mapping(summary["requests"], "summary.requests")
    workflows = _mapping(summary["workflows"], "summary.workflows")
    sessions = _mapping(summary["sessions"], "summary.sessions")
    return {
        "workflows": {
            key: workflows[key]
            for key in (
                "submitted",
                "valid_completed",
                "invalid_completed",
                "deadline_missed",
                "completed",
                "failed",
                "truncated",
                "cancelled",
                "timed_out",
                "failure_inclusive_jct_ms_mean",
                "failure_inclusive_jct_ms_p95",
            )
        },
        "throughput_workflows_per_s": sessions["throughput_workflows_per_s"],
        "slo": {
            "jct_ms": sessions["slo_jct_ms"],
            "good_workflows": sessions["slo_good_workflows"],
            "goodput_workflows_per_s": sessions["slo_goodput_workflows_per_s"],
        },
        "observation_wall_s": sessions["observation_wall_s"],
        "admission_wait_ms": {
            "all": requests["admission_wait_all"],
            "kv_blocked": requests["admission_wait_kv_blocked"],
            "uncensored": requests["admission_wait_uncensored"],
            "telemetry_missing_count": requests["admission_telemetry_missing_count"],
        },
        "recomputation": {
            "computed_prompt_tokens_observed": requests["computed_prompt_tokens"],
            "continuation_computed_prompt_tokens_observed": requests[
                "continuation_computed_prompt_tokens"
            ],
            "token_telemetry_complete": requests["token_telemetry_complete"],
            "token_telemetry_missing_count": requests["token_telemetry_missing_count"],
            "compute_amplification": summary["compute_amplification"],
        },
        "victim_accounting": {
            "unit": victim_unit,
            "actual_victim_count": actual_victim_count,
            "actual_reclaimed_blocks": actual_reclaimed_blocks,
        },
    }


def _namespace_request_ids(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    namespaced = []
    for index, row in enumerate(rows):
        session_id = _nonempty_string(
            row.get("session_id"), f"request row {index}.session_id"
        )
        request_id = _nonempty_string(
            row.get("request_id"), f"request row {index}.request_id"
        )
        namespaced.append({**row, "request_id": f"{session_id}::{request_id}"})
    return namespaced


def _legacy_physical_overlap_adjudication(
    path: Path,
    expected: Mapping[str, Any],
    decision: Mapping[str, Any],
    victim: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Adjudicate cross-action physical overlap outside the primary victim unit."""
    if victim.get("passed") is True:
        return None
    arm_key = expected.get("arm_key")
    if arm_key not in {
        "continuum_v6_c768",
        ACCL_ARM,
        "accl_v5_adaptive_headroom_c768",
    }:
        raise ValueError(f"{path} has invalid victim accounting")
    victim_checks = _mapping(victim.get("checks"), f"{path} victim checks")
    decision_checks = _mapping(decision.get("checks"), f"{path} decision checks")
    required_victim_checks = {
        "action_ids_unique": True,
        "owner_victim_generations_unique": True,
        "physical_generations_unique": False,
        "reclaimed_blocks_one_value_per_action": True,
        "row_shapes_valid": True,
    }
    required_decision_checks = {
        "request_rows_auditable": True,
        "scientific_status_clean": True,
        "workflow_rows_failure_inclusive": True,
    }
    required_decision_checks.update(
        {
            "continuum_v6_owner_victims_conserved": True,
            "continuum_v6_physical_generations_conserved": True,
            "continuum_v6_reclaimed_blocks_conserved": True,
        }
        if arm_key == "continuum_v6_c768"
        else {
            "hard_action_rows_match_counters": True,
            "hard_action_rows_match_observations": True,
            "hard_applied_observations_valid": True,
        }
    )
    if any(
        victim_checks.get(key) is not value
        for key, value in required_victim_checks.items()
    ) or any(
        decision_checks.get(key) is not value
        for key, value in required_decision_checks.items()
    ):
        raise ValueError(f"{path} has non-adjudicable victim accounting")

    action_path = path / "actions.jsonl"
    if not action_path.is_file():
        raise ValueError(f"{path} needs actions.jsonl for diagnostic adjudication")
    actions = _load_jsonl(action_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row_index, row in enumerate(actions):
        action_id = _nonempty_string(
            row.get("action_id"), f"{action_path}:{row_index + 1}.action_id"
        )
        grouped.setdefault(action_id, []).append(row)
    declared_action_ids_raw = victim.get("action_ids")
    if isinstance(declared_action_ids_raw, (str, bytes)) or not isinstance(
        declared_action_ids_raw, Sequence
    ):
        raise TypeError(f"{path} victim action_ids must be a sequence")
    declared_action_ids = {
        _nonempty_string(value, f"{path} victim action_id")
        for value in declared_action_ids_raw
    }
    if set(grouped) != declared_action_ids:
        raise ValueError(f"{path} action rows do not match victim action IDs")

    all_owners: set[str] = set()
    physical_actions: dict[tuple[int, int, int | None], set[str]] = {}
    reclaimed_total = 0
    per_action: list[dict[str, Any]] = []
    for action_id in sorted(grouped):
        rows = grouped[action_id]
        owners_per_row: set[tuple[str, ...]] = set()
        reclaimed_values: set[int] = set()
        reported_physical_counts: set[int] = set()
        triples: list[tuple[int, int, int | None]] = []
        for row_index, row in enumerate(rows):
            owners_raw = row.get("owner_victim_generation_ids")
            if isinstance(owners_raw, (str, bytes)) or not isinstance(
                owners_raw, Sequence
            ):
                raise TypeError(
                    f"{path} action {action_id} owner IDs must be a sequence"
                )
            owners = tuple(
                _nonempty_string(value, f"{path} action {action_id} owner ID")
                for value in owners_raw
            )
            owner_count = _nonnegative_int(
                row.get("owner_victim_generation_count"),
                f"{path} action {action_id} owner count",
            )
            if owner_count != len(owners) or len(set(owners)) != len(owners):
                raise ValueError(f"{path} action {action_id} owner IDs disagree")
            owners_per_row.add(owners)
            reclaimed_values.add(
                _nonnegative_int(
                    row.get("actual_reclaimed_blocks"),
                    f"{path} action {action_id} reclaimed blocks",
                )
            )
            reported_physical_counts.add(
                _nonnegative_int(
                    row.get("physical_generation_victim_count"),
                    f"{path} action {action_id} physical count",
                )
            )
            has_singular = "physical_generation_victim" in row
            has_plural = "physical_generation_victims" in row
            if has_singular == has_plural:
                raise ValueError(
                    f"{path} action {action_id} must use exactly one physical "
                    "victim schema"
                )
            if has_singular:
                singular = row.get("physical_generation_victim")
                physical_rows: Sequence[object] = [] if singular is None else [singular]
            else:
                plural = row.get("physical_generation_victims")
                if isinstance(plural, (str, bytes)) or not isinstance(plural, Sequence):
                    raise TypeError(
                        f"{path} action {action_id} physical victims must be a sequence"
                    )
                physical_rows = plural
            for physical_index, physical_raw in enumerate(physical_rows):
                physical = _mapping(
                    physical_raw,
                    f"{path} action {action_id} physical row "
                    f"{row_index}:{physical_index}",
                )
                logical_raw = physical.get("logical_block_id")
                logical_block_id = (
                    None
                    if logical_raw is None
                    else _nonnegative_int(
                        logical_raw,
                        f"{path} action {action_id} logical_block_id",
                    )
                )
                triples.append(
                    (
                        _nonnegative_int(
                            physical.get("physical_slot"),
                            f"{path} action {action_id} physical_slot",
                        ),
                        _nonnegative_int(
                            physical.get("allocation_generation"),
                            f"{path} action {action_id} allocation_generation",
                        ),
                        logical_block_id,
                    )
                )
        if (
            len(owners_per_row) != 1
            or len(reclaimed_values) != 1
            or reported_physical_counts != {len(triples)}
            or len(triples) != len(set(triples))
        ):
            raise ValueError(f"{path} action {action_id} is not internally conserved")
        owners = next(iter(owners_per_row))
        all_owners.update(owners)
        reclaimed = next(iter(reclaimed_values))
        reclaimed_total += reclaimed
        for triple in triples:
            physical_actions.setdefault(triple, set()).add(action_id)
        per_action.append(
            {
                "action_id": action_id,
                "owner_victim_generation_ids": list(owners),
                "actual_reclaimed_blocks": reclaimed,
                "physical_generation_count": len(triples),
                "physical_generations_unique_within_action": True,
            }
        )

    cross_action_overlaps = {
        triple: action_ids
        for triple, action_ids in physical_actions.items()
        if len(action_ids) > 1
    }
    cross_action_overlap_count = sum(
        len(action_ids) - 1 for action_ids in cross_action_overlaps.values()
    )
    optional_conservation_checks = {
        "action_count": len(grouped),
        "physical_generation_victim_count": len(physical_actions),
        "physical_protection_generation_edge_count": sum(
            row["physical_generation_count"] for row in per_action
        ),
    }
    for field, observed in optional_conservation_checks.items():
        if (
            field in victim
            and _nonnegative_int(victim.get(field), f"{path} {field}") != observed
        ):
            raise ValueError(f"{path} {field} is not conserved")
    if "actual_victim_generation_ids" in victim:
        declared_owners_raw = victim.get("actual_victim_generation_ids")
        if isinstance(declared_owners_raw, (str, bytes)) or not isinstance(
            declared_owners_raw, Sequence
        ):
            raise TypeError(f"{path} actual victim generation IDs must be a sequence")
        declared_owners = {
            _nonempty_string(value, f"{path} actual victim generation ID")
            for value in declared_owners_raw
        }
        if declared_owners != all_owners:
            raise ValueError(f"{path} actual victim generation IDs are not conserved")
    if (
        not cross_action_overlaps
        or len(all_owners)
        != _nonnegative_int(victim.get("actual_victim_count"), f"{path} victims")
        or reclaimed_total
        != _nonnegative_int(
            victim.get("actual_reclaimed_blocks"), f"{path} reclaimed blocks"
        )
    ):
        raise ValueError(f"{path} physical overlap does not explain the diagnostic")
    return {
        "repeat_block_id": expected["repeat_block_id"],
        "arm_key": expected["arm_key"],
        "artifact_directory": path.name,
        "included": True,
        "legacy_failed_check": "physical_generations_unique_global_across_actions",
        "cause": "cross_owner_physical_generation_overlap",
        "cross_action_overlap_count": cross_action_overlap_count,
        "distinct_overlapping_physical_generation_count": len(cross_action_overlaps),
        "owner_victim_generations_conserved": True,
        "action_reclaimed_blocks_conserved": True,
        "per_action": per_action,
        "inclusion_basis": (
            "primary retained-owner victim generations and action-attributed "
            "reclaimed blocks are conserved; the failed global physical "
            "uniqueness diagnostic is outside the common victim unit"
        ),
    }


def _bounded_terminal_missing_adjudication(
    path: Path,
    expected: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Adjudicate the five known v4 ACCL idempotent terminal misses."""
    if expected.get("matrix_id") != V4_MATRIX_ID or expected.get("arm_key") != ACCL_ARM:
        raise ValueError(f"{path} is outside the bounded terminal-missing scope")

    state_path = path / "state_events.jsonl"
    snapshot_path = path / "scheduler_snapshot.json"
    action_path = path / "actions.jsonl"
    if not all(
        candidate.is_file() for candidate in (state_path, snapshot_path, action_path)
    ):
        raise ValueError(f"{path} lacks terminal-missing lineage artifacts")

    missing_events: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    for row_index, event in enumerate(_load_jsonl(state_path)):
        event_result = event.get("result")
        if (
            isinstance(event_result, Mapping)
            and event_result.get("status") == "missing"
        ):
            missing_events.append((row_index, event, event_result))
    if not missing_events:
        raise ValueError(f"{path} has no missing state event to adjudicate")

    snapshot = _load_json(snapshot_path)
    lease_events_raw = snapshot.get("continuum_hard_lease_events")
    if isinstance(lease_events_raw, (str, bytes)) or not isinstance(
        lease_events_raw, Sequence
    ):
        raise TypeError(f"{snapshot_path} hard lease events must be a sequence")
    lease_events = [
        _mapping(row, f"{snapshot_path} hard lease event {index}")
        for index, row in enumerate(lease_events_raw)
    ]
    actions = _load_jsonl(action_path)

    matched_leases: set[str] = set()
    evidence: list[dict[str, Any]] = []
    for row_index, event, event_result in missing_events:
        field = f"{state_path}:{row_index + 1}"
        _validate_identity(
            event,
            expected,
            field_prefix=field,
            fields=("matrix_id", "repeat_block_id", "arm_key"),
        )
        if (
            event.get("state") != "terminal_confirmed"
            or event_result.get("state") != "terminal_confirmed"
        ):
            raise ValueError(f"{field} is not a terminal-confirmed miss")
        key_raw = event_result.get("retention_key")
        if (
            isinstance(key_raw, (str, bytes))
            or not isinstance(key_raw, Sequence)
            or len(key_raw) != 4
        ):
            raise ValueError(f"{field}.retention_key must have four fields")
        key = (
            _nonempty_string(key_raw[0], f"{field}.retention_key.run_id"),
            _nonempty_string(key_raw[1], f"{field}.retention_key.phase"),
            _nonempty_string(key_raw[2], f"{field}.retention_key.program_id"),
            _nonnegative_int(
                key_raw[3], f"{field}.retention_key.expected_child_turn_index"
            ),
        )
        if key != (
            result.get("run_id"),
            result.get("phase"),
            event.get("program_id"),
            event.get("expected_child_turn_index"),
        ):
            raise ValueError(f"{field} retention key disagrees with event lineage")
        missing_mono = _finite_number(event.get("event_mono"), f"{field}.event_mono")

        acquisition_rows = [
            row
            for row in lease_events
            if row.get("event_type") == "acquired"
            and (
                row.get("run_id"),
                row.get("phase"),
                row.get("workflow_id"),
                row.get("expected_child_turn_index"),
            )
            == key
        ]
        acquisition_groups = {
            (
                _nonempty_string(row.get("lease_id"), f"{field}.lease_id"),
                _nonempty_string(
                    row.get("aggregate_event_id"), f"{field}.acquire_operation_id"
                ),
            )
            for row in acquisition_rows
        }
        if len(acquisition_groups) != 1:
            raise ValueError(f"{field} does not map to one lease acquisition")
        lease_id, acquire_operation_id = next(iter(acquisition_groups))
        if lease_id in matched_leases:
            raise ValueError(f"{path} repeats missing lease {lease_id}")
        matched_leases.add(lease_id)

        terminal_rows = [
            row
            for row in lease_events
            if row.get("lease_id") == lease_id and row.get("event_type") == "terminal"
        ]
        terminal_groups = {
            _nonempty_string(
                row.get("aggregate_event_id"), f"{field}.terminal_aggregate_event_id"
            )
            for row in terminal_rows
        }
        terminal_operations = {
            _nonempty_string(row.get("operation_id"), f"{field}.terminal_operation_id")
            for row in terminal_rows
        }
        acquire_times = {
            _finite_number(row.get("timestamp"), f"{field}.acquire_mono")
            for row in acquisition_rows
        }
        terminal_times = {
            _finite_number(row.get("timestamp"), f"{field}.terminal_mono")
            for row in terminal_rows
        }
        if not (
            len(terminal_groups)
            == len(terminal_operations)
            == len(acquire_times)
            == len(terminal_times)
            == 1
        ):
            raise ValueError(f"{field} lease lacks one unique prior terminal")
        terminal_operation_id = next(iter(terminal_operations))
        acquire_mono = next(iter(acquire_times))
        terminal_mono = next(iter(terminal_times))
        if not acquire_mono < terminal_mono < missing_mono:
            raise ValueError(f"{field} lease lifecycle is not ordered before the miss")
        if any(
            _finite_number(row.get("timestamp"), f"{field}.lease_event_mono")
            >= missing_mono
            for row in lease_events
            if row.get("lease_id") == lease_id
        ):
            raise ValueError(f"{field} lease has an event after the miss")

        matching_actions = []
        for action_index, action in enumerate(actions):
            applied = action.get("applied_revoked_lease_ids")
            if isinstance(applied, (str, bytes)) or not isinstance(applied, Sequence):
                raise TypeError(
                    f"{action_path}:{action_index + 1} applied leases invalid"
                )
            if lease_id in applied:
                matching_actions.append(action)
        if (
            len(matching_actions) != 1
            or matching_actions[0].get("action_release_operation_id")
            != terminal_operation_id
        ):
            raise ValueError(
                f"{field} terminal operation lacks one matching ACCL action"
            )

        evidence.append(
            {
                "retention_key": list(key),
                "lease_id": lease_id,
                "acquire_operation_id": acquire_operation_id,
                "terminal_operation_id": terminal_operation_id,
                "acquire_mono": acquire_mono,
                "terminal_mono": terminal_mono,
                "missing_mono": missing_mono,
                "action_id": matching_actions[0].get("action_id"),
            }
        )

    return {
        "schema_version": "ml_ttl_p4z_terminal_missing_adjudication_v1",
        "repeat_block_id": expected["repeat_block_id"],
        "arm_key": expected["arm_key"],
        "artifact_directory": path.name,
        "included": True,
        "missing_event_count": len(missing_events),
        "lineage": evidence,
    }


def _failure_inclusive_workflow_adjudication(
    path: Path,
    expected: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Include recorded workflow failures while preserving deadline-censored JCT."""
    errors_raw = result.get("errors")
    if isinstance(errors_raw, (str, bytes)) or not isinstance(errors_raw, Sequence):
        raise TypeError(f"{path} errors must be a sequence")
    errors = [
        _mapping(row, f"{path} error {index}") for index, row in enumerate(errors_raw)
    ]
    if not errors or any(
        not isinstance(row.get("exception_type"), str) or "message" not in row
        for row in errors
    ):
        raise ValueError(f"{path} lacks auditable workflow failure records")

    workflow_path = path / "workflows.jsonl"
    workflows = _load_jsonl(workflow_path)
    failed_workflow_ids = {
        _nonempty_string(row.get("workflow_id"), f"{workflow_path} workflow_id")
        for row in workflows
        if row.get("outcome") != "completed" or row.get("valid") is not True
    }
    recorded_workflow_ids = {
        _nonempty_string(row.get("workflow_id"), f"{path} error workflow_id")
        for row in errors
        if row.get("workflow_id") is not None
    }
    if not failed_workflow_ids or not failed_workflow_ids.issubset(
        recorded_workflow_ids
    ):
        raise ValueError(f"{path} workflow failures are not fully recorded")

    snapshots: dict[str, Mapping[str, Any]] = {}
    for name in ("initial_snapshot.json", "post_reset_snapshot.json"):
        snapshot_path = path / name
        snapshot = _load_json(snapshot_path)
        retention = _mapping(
            snapshot.get("continuum_hard_retention_snapshot") or {},
            f"{snapshot_path} retention snapshot",
        )
        clean = _nonnegative_int(
            snapshot.get("used_blocks"), f"{snapshot_path} used_blocks"
        ) == 0 and all(
            _nonnegative_int(retention.get(field, 0), f"{snapshot_path} {field}") == 0
            for field in (
                "active_retention_pointers",
                "active_recovery_pointers",
                "active_leases",
                "terminal_event_reservations",
            )
        )
        if not clean:
            raise ValueError(f"{snapshot_path} is not clean")
        snapshots[name] = snapshot

    return {
        "repeat_block_id": expected["repeat_block_id"],
        "arm_key": expected["arm_key"],
        "artifact_directory": path.name,
        "included": True,
        "failed_workflow_ids": sorted(failed_workflow_ids),
        "recorded_error_count": len(errors),
        "failure_inclusive_jct_rule": "deadline_censored",
        "initial_state_clean": True,
        "post_reset_state_clean": True,
        "inclusion_basis": (
            "the workflow failure is recorded and retained as a deadline-censored "
            "endpoint while policy state is clean before and after the cell"
        ),
    }


def _cell_inclusion_audit(
    path: Path,
    expected: Mapping[str, Any],
    result: Mapping[str, Any],
    decision: Mapping[str, Any],
    legacy_adjudication: Mapping[str, Any] | None,
) -> dict[str, Any]:
    checks = _mapping(decision.get("checks"), f"{path} decision checks")
    core_check_names = (
        "policy_contract_exact",
        "retention_contract_exact",
        "workflow_rows_failure_inclusive",
        "scientific_status_clean",
        "request_rows_auditable",
        "final_clean",
        "runtime_errors_recorded",
    )
    core_checks = {name: checks.get(name) for name in core_check_names}
    failed_core = [
        name
        for name, value in core_checks.items()
        if name != "final_clean" and value is not True
    ]
    if failed_core:
        raise ValueError(f"{path} failed core scientific checks: {failed_core}")
    false_checks = sorted(name for name, value in checks.items() if value is False)

    arm_key = str(expected["arm_key"])
    block_id = str(expected["repeat_block_id"])
    allowed_diagnostic: str | None = None
    terminal_adjudication: dict[str, Any] | None = None
    failure_inclusive_adjudication: dict[str, Any] | None = None
    if not false_checks:
        if (
            decision.get("status") != "BASELINE_CELL_VALID"
            or decision.get("passed") is not True
        ):
            raise ValueError(f"{path} valid checks disagree with decision status")
    elif arm_key == ACCL_ARM and false_checks == [
        "hard_continuation_state_not_missing"
    ]:
        terminal_adjudication = _bounded_terminal_missing_adjudication(
            path, expected, result
        )
        allowed_diagnostic = "idempotent_terminal_update_after_lease_release"
    elif (
        arm_key == "continuum_v6_c768"
        and block_id == "B5"
        and false_checks
        == ["continuum_v6_action_telemetry_exact", "victim_accounting_valid"]
        and legacy_adjudication is not None
    ):
        allowed_diagnostic = "legacy_cross_owner_physical_overlap"
    elif (
        false_checks == ["victim_accounting_valid"] and legacy_adjudication is not None
    ):
        allowed_diagnostic = "cross_action_physical_overlap_outside_primary_victim_unit"
    elif false_checks == ["final_clean"]:
        failure_inclusive_adjudication = _failure_inclusive_workflow_adjudication(
            path, expected, result
        )
        allowed_diagnostic = "recorded_workflow_failure_included_in_endpoints"
    else:
        raise ValueError(f"{path} has unapproved false checks: {false_checks}")

    if allowed_diagnostic is not None and (
        decision.get("status") != "HOLD_P4Z_BASELINE_CELL"
        or decision.get("passed") is not False
    ):
        raise ValueError(f"{path} diagnostic checks disagree with decision status")
    return {
        "repeat_block_id": block_id,
        "arm_key": arm_key,
        "artifact_directory": path.name,
        "decision_status": decision["status"],
        "decision_passed": decision["passed"],
        "identity_validated": True,
        "core_scientific_checks": core_checks,
        "false_checks": false_checks,
        "allowed_diagnostic": allowed_diagnostic,
        "terminal_missing_adjudication": terminal_adjudication,
        "failure_inclusive_adjudication": failure_inclusive_adjudication,
        "included": True,
    }


def _source_scope_transparency(
    current_manifest: Mapping[str, Any],
    current_manifest_path: Path,
    prior_manifest_path: Path | None,
    cell_data: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    current_sha = _sha256(current_manifest_path)
    transparency: dict[str, Any] = {
        "current_manifest": str(current_manifest_path.resolve()),
        "current_manifest_sha256": current_sha,
    }
    if prior_manifest_path is None:
        transparency["prior_manifest"] = None
        return transparency

    prior = _load_json(prior_manifest_path)
    prior_sha = _sha256(prior_manifest_path)
    current_sources = _mapping(
        current_manifest.get("source_hashes"), "current source_hashes"
    )
    prior_sources = _mapping(prior.get("source_hashes"), "prior source_hashes")
    source_differences = []
    for source_path in sorted(set(current_sources) | set(prior_sources)):
        before = prior_sources.get(source_path)
        after = current_sources.get(source_path)
        if before != after:
            source_differences.append(
                {
                    "path": source_path,
                    "prior_sha256": before,
                    "current_sha256": after,
                }
            )
    current_non_source = {
        key: value for key, value in current_manifest.items() if key != "source_hashes"
    }
    prior_non_source = {
        key: value for key, value in prior.items() if key != "source_hashes"
    }
    cell_manifest_shas = {
        key: value.get("embedded_matrix_manifest_sha256")
        for key, value in cell_data.items()
    }
    non_source_equal = current_non_source == prior_non_source
    known_adapter_diagnostic_change = (
        len(source_differences) == 1
        and source_differences[0]["path"].endswith(
            "/offload/integrations/vllm_current_continuum.py"
        )
        and source_differences[0]["prior_sha256"]
        == V4_ADAPTER_DIAGNOSTIC_SOURCE_CHANGE["prior_sha256"]
        and source_differences[0]["current_sha256"]
        == V4_ADAPTER_DIAGNOSTIC_SOURCE_CHANGE["current_sha256"]
    )
    unknown_cell_manifests = [
        {"repeat_block_id": key[0], "arm_key": key[1], "manifest_sha256": sha}
        for key, sha in sorted(cell_manifest_shas.items())
        if sha not in {prior_sha, current_sha}
    ]
    if not non_source_equal:
        raise ValueError("prior and current manifests differ outside source hashes")
    if not known_adapter_diagnostic_change:
        raise ValueError(
            "source change is outside the bounded adapter diagnostic patch"
        )
    if unknown_cell_manifests:
        raise ValueError(f"cells use undeclared manifests: {unknown_cell_manifests}")

    prior_cells = [
        {"repeat_block_id": key[0], "arm_key": key[1]}
        for key, sha in sorted(cell_manifest_shas.items())
        if sha == prior_sha
    ]
    replacement_cells = [
        {"repeat_block_id": key[0], "arm_key": key[1]}
        for key, sha in sorted(cell_manifest_shas.items())
        if sha == current_sha
    ]
    transparency.update(
        {
            "prior_manifest": str(prior_manifest_path.resolve()),
            "prior_manifest_sha256": prior_sha,
            "non_source_manifest_fields_equal": non_source_equal,
            "source_hash_differences": source_differences,
            "source_change_contract": {
                "kind": "bounded_diagnostic_telemetry_only",
                "description": (
                    "records a maximum 512-character first hard-policy failure "
                    "message; scheduler decisions and cache treatment are unchanged"
                ),
            },
            "retained_cells_using_prior_manifest": prior_cells,
            "replacement_cells_using_current_manifest": replacement_cells,
            "unknown_cell_manifests": [],
            "repair_scope": "B2 fixed clean replacement after hard-policy failure",
            "inclusion_decision": (
                "combine the clean B2 fixed replacement with the 17 prior cells; "
                "all non-source manifest fields match and the sole source delta "
                "adds bounded failure telemetry without changing treatment"
            ),
        }
    )
    return transparency


def _paired_reclaimed_blocks_bootstrap(
    accl_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    def index(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[str, int]:
        result: dict[str, int] = {}
        for row_index, row in enumerate(rows):
            block_id = _nonempty_string(
                row.get("repeat_block_id"),
                f"{arm} reclaimed row {row_index}.repeat_block_id",
            )
            if block_id in result:
                raise ValueError(f"duplicate {arm} reclaimed block: {block_id}")
            result[block_id] = _nonnegative_int(
                row.get("actual_reclaimed_blocks"),
                f"{arm} reclaimed row {row_index}.actual_reclaimed_blocks",
            )
        return result

    accl = index(accl_rows, "ACCL")
    baseline = index(baseline_rows, "baseline")
    if set(accl) != set(baseline) or not accl:
        raise ValueError("ACCL and baseline reclaimed block IDs must match")
    block_ids = sorted(accl)
    accl_point = sum(accl.values())
    baseline_point = sum(baseline.values())
    absolute_samples: list[float] = []
    percent_samples: list[float] = []
    bootstrap_baseline_zero = False
    rng = random.Random(seed)
    for _ in range(draws):
        sampled = [block_ids[rng.randrange(len(block_ids))] for _ in block_ids]
        accl_draw = sum(accl[block] for block in sampled)
        baseline_draw = sum(baseline[block] for block in sampled)
        absolute = float(accl_draw - baseline_draw)
        absolute_samples.append(absolute)
        if baseline_draw == 0:
            bootstrap_baseline_zero = True
        else:
            percent_samples.append(100.0 * absolute / baseline_draw)

    absolute_delta = float(accl_point - baseline_point)
    baseline_zero = baseline_point == 0
    return {
        "accl": accl_point,
        "baseline": baseline_point,
        "absolute_delta": absolute_delta,
        "percent_delta": (
            None if baseline_zero else 100.0 * absolute_delta / baseline_point
        ),
        "absolute_delta_95ci": [
            linear_percentile(absolute_samples, 0.025),
            linear_percentile(absolute_samples, 0.975),
        ],
        "percent_delta_95ci": (
            None
            if baseline_zero or bootstrap_baseline_zero
            else [
                linear_percentile(percent_samples, 0.025),
                linear_percentile(percent_samples, 0.975),
            ]
        ),
        "absolute_delta_95ci_undefined_reason": None,
        "percent_delta_undefined_reason": ("baseline_zero" if baseline_zero else None),
        "percent_delta_95ci_undefined_reason": (
            "baseline_zero"
            if baseline_zero
            else "bootstrap_baseline_zero"
            if bootstrap_baseline_zero
            else None
        ),
        "estimator": "sum_over_resampled_matched_repeat_blocks",
    }


def _repeat_metric_values(cell: Mapping[str, Any]) -> dict[str, float | int | None]:
    row = _mapping(cell["bootstrap_input"], "bootstrap_input")
    jct = row["workflow_jct_ms"]
    admission = row["admission_wait_ms"]
    token_complete = row["token_telemetry_complete"] is True
    effective_complete = row["effective_prompt_token_telemetry_complete"] is True
    effective = int(row["effective_prompt_tokens"])
    all_computed = int(row["all_computed_tokens"])
    observation_wall_s = float(row["observation_wall_s"])
    return {
        "failure_inclusive_jct_ms_mean": sum(jct) / len(jct),
        "failure_inclusive_jct_ms_p95": linear_percentile(jct, 0.95),
        "throughput_workflows_per_s": (
            int(row["valid_completed"]) / observation_wall_s
        ),
        "slo_goodput_workflows_per_s": int(row["slo_good"]) / observation_wall_s,
        "admission_wait_p95_ms": (
            linear_percentile(admission, 0.95) if admission else None
        ),
        "continuation_computed_tokens": (
            int(row["continuation_computed_tokens"]) if token_complete else None
        ),
        "all_computed_tokens": all_computed if token_complete else None,
        "compute_amplification": (
            all_computed / effective
            if token_complete and effective_complete and effective
            else None
        ),
        "actual_victim_count": int(row["actual_victim_count"]),
        "actual_reclaimed_blocks": int(cell["actual_reclaimed_blocks"]),
    }


def _favorable_pair_counts(
    accl_cells: Sequence[Mapping[str, Any]],
    baseline_cells: Sequence[Mapping[str, Any]],
    *,
    favorable_directions: Mapping[str, str | None] = FAVORABLE_DIRECTIONS,
) -> dict[str, Any]:
    def index(
        cells: Sequence[Mapping[str, Any]], arm: str
    ) -> dict[str, dict[str, float | int | None]]:
        indexed = {}
        for cell in cells:
            block_id = str(cell["bootstrap_input"]["repeat_block_id"])
            if block_id in indexed:
                raise ValueError(f"duplicate {arm} pair-count block: {block_id}")
            indexed[block_id] = _repeat_metric_values(cell)
        return indexed

    accl = index(accl_cells, "ACCL")
    baseline = index(baseline_cells, "baseline")
    if set(accl) != set(baseline):
        raise ValueError("pair-count block IDs must match")
    block_ids = sorted(accl)
    result = {}
    for metric, direction in favorable_directions.items():
        lower: list[str] = []
        equal: list[str] = []
        higher: list[str] = []
        unavailable: list[str] = []
        for block_id in block_ids:
            accl_value = accl[block_id][metric]
            baseline_value = baseline[block_id][metric]
            if accl_value is None or baseline_value is None:
                unavailable.append(block_id)
            elif math.isclose(
                float(accl_value),
                float(baseline_value),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                equal.append(block_id)
            elif accl_value < baseline_value:
                lower.append(block_id)
            else:
                higher.append(block_id)
        favorable = lower if direction == "lower" else higher
        unfavorable = higher if direction == "lower" else lower
        all_pairs_unavailable = len(unavailable) == len(block_ids)
        result[metric] = {
            "favorable_direction": direction,
            "available_pair_count": len(block_ids) - len(unavailable),
            "unavailable_pair_count": len(unavailable),
            "accl_lower_pair_count": len(lower),
            "equal_pair_count": len(equal),
            "accl_higher_pair_count": len(higher),
            "accl_favorable_pair_count": (
                None if direction is None or all_pairs_unavailable else len(favorable)
            ),
            "accl_unfavorable_pair_count": (
                None if direction is None or all_pairs_unavailable else len(unfavorable)
            ),
            "unavailable_block_ids": unavailable,
        }
    return result


def aggregate_matrix(
    results_root: Path,
    matrix_manifest_path: Path,
    *,
    pre_priority_queue_fix_manifest_path: Path | None = None,
) -> dict[str, Any]:
    manifest = _load_json(matrix_manifest_path)
    matrix_id, block_ids, expected_cells = _matrix_cells(manifest)
    candidate_arm, baseline_arms = _arm_contract(manifest)
    favorable_directions = dict(FAVORABLE_DIRECTIONS)
    if manifest.get("computed_token_success_direction") is None:
        favorable_directions["continuation_computed_tokens"] = None
        favorable_directions["all_computed_tokens"] = None
        favorable_directions["compute_amplification"] = None
    cell_dirs = discover_formal_cells(results_root, manifest)
    slo_jct_ms = _finite_number(manifest.get("slo_jct_ms"), "slo_jct_ms")
    draws = _nonnegative_int(manifest.get("bootstrap_draws"), "bootstrap_draws")
    if draws == 0:
        raise ValueError("bootstrap_draws must be positive")
    seed_raw = manifest.get("bootstrap_seed")
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise TypeError("bootstrap_seed must be an integer")
    seed = seed_raw
    victim_contract = _mapping(manifest.get("victim_accounting"), "victim_accounting")
    victim_unit = _nonempty_string(
        victim_contract.get("primary_actual_victim_count_unit"),
        "victim_accounting.primary_actual_victim_count_unit",
    )

    cell_data: dict[tuple[str, str], dict[str, Any]] = {}
    legacy_adjudications: list[dict[str, Any]] = []
    terminal_missing_adjudications: list[dict[str, Any]] = []
    cell_inclusion_audit: list[dict[str, Any]] = []
    for key, path in sorted(cell_dirs.items()):
        expected = expected_cells[key]
        requests = _load_jsonl(path / "requests.jsonl")
        workflows = _load_jsonl(path / "workflows.jsonl")
        sessions = _load_jsonl(path / "sessions.jsonl")
        for row_kind, rows in (
            ("request", requests),
            ("workflow", workflows),
            ("session", sessions),
        ):
            for row_index, row in enumerate(rows):
                _validate_identity(
                    row,
                    expected,
                    field_prefix=f"{path}/{row_kind} row {row_index}",
                    fields=("matrix_id", "repeat_block_id", "arm_key"),
                )
        summary = summarize_workflow_baseline(
            requests,
            workflows,
            sessions,
            slo_jct_ms=slo_jct_ms,
        )
        result = _load_json(path / "result.json")
        decision = _mapping(result.get("decision"), f"{path}/result.json.decision")
        victim = _mapping(
            decision.get("victim_accounting"),
            f"{path}/result.json.decision.victim_accounting",
        )
        adjudication = _legacy_physical_overlap_adjudication(
            path, expected, decision, victim
        )
        if adjudication is not None:
            legacy_adjudications.append(adjudication)
        inclusion = _cell_inclusion_audit(
            path, expected, result, decision, adjudication
        )
        terminal_adjudication = inclusion["terminal_missing_adjudication"]
        if terminal_adjudication is not None:
            terminal_missing_adjudications.append(terminal_adjudication)
        cell_inclusion_audit.append(inclusion)
        unit_contract = _mapping(
            victim.get("unit_contract"), f"{path} victim unit_contract"
        )
        cell_unit = _nonempty_string(
            unit_contract.get("primary_actual_victim_count_unit"),
            f"{path} primary_actual_victim_count_unit",
        )
        if cell_unit != victim_unit:
            raise ValueError(
                f"{path} victim unit {cell_unit!r} does not match {victim_unit!r}"
            )
        actual_victim_count = _nonnegative_int(
            victim.get("actual_victim_count"), f"{path} actual_victim_count"
        )
        actual_reclaimed_blocks = _nonnegative_int(
            victim.get("actual_reclaimed_blocks"),
            f"{path} actual_reclaimed_blocks",
        )
        workflow_jct_ms = _workflow_jct_ms(workflows)
        admission_wait_ms = _admission_wait_ms(requests)
        workflow_summary = _mapping(summary["workflows"], "summary.workflows")
        request_summary = _mapping(summary["requests"], "summary.requests")
        if not _close(
            sum(workflow_jct_ms) / len(workflow_jct_ms),
            float(workflow_summary["failure_inclusive_jct_ms_mean"]),
        ):
            raise ValueError(f"{path} workflow JCT extraction disagrees with summary")
        summary_admission_p95 = _mapping(
            request_summary["admission_wait_all"], "summary.admission_wait_all"
        )["p95_ms"]
        extracted_admission_p95 = (
            linear_percentile(admission_wait_ms, 0.95) if admission_wait_ms else None
        )
        if (
            (summary_admission_p95 is None and extracted_admission_p95 is not None)
            or (summary_admission_p95 is not None and extracted_admission_p95 is None)
            or (
                summary_admission_p95 is not None
                and extracted_admission_p95 is not None
                and not _close(float(summary_admission_p95), extracted_admission_p95)
            )
        ):
            raise ValueError(f"{path} admission extraction disagrees with summary")
        embedded_matrix_manifest_path = path / "baseline_matrix_manifest.json"
        cell_data[key] = {
            "path": path,
            "requests": requests,
            "workflows": workflows,
            "sessions": sessions,
            "summary": summary,
            "actual_victim_count": actual_victim_count,
            "actual_reclaimed_blocks": actual_reclaimed_blocks,
            "legacy_diagnostic_adjudication": adjudication,
            "terminal_missing_adjudication": terminal_adjudication,
            "cell_inclusion_audit": inclusion,
            "embedded_matrix_manifest_sha256": (
                _sha256(embedded_matrix_manifest_path)
                if embedded_matrix_manifest_path.is_file()
                else None
            ),
            "bootstrap_input": _bootstrap_input(
                key[0],
                summary,
                workflow_jct_ms,
                admission_wait_ms,
                actual_victim_count,
            ),
        }

    arms: dict[str, Any] = {}
    bootstrap_rows: dict[str, list[dict[str, Any]]] = {}
    reclaimed_rows: dict[str, list[dict[str, Any]]] = {}
    for arm_key in (candidate_arm, *baseline_arms):
        ordered = [cell_data[(block_id, arm_key)] for block_id in block_ids]
        pooled_requests = _namespace_request_ids(
            [row for cell in ordered for row in cell["requests"]]
        )
        pooled_workflows = [row for cell in ordered for row in cell["workflows"]]
        pooled_sessions = [row for cell in ordered for row in cell["sessions"]]
        pooled_summary = summarize_workflow_baseline(
            pooled_requests,
            pooled_workflows,
            pooled_sessions,
            slo_jct_ms=slo_jct_ms,
        )
        victim_total = sum(cell["actual_victim_count"] for cell in ordered)
        reclaimed_total = sum(cell["actual_reclaimed_blocks"] for cell in ordered)
        bootstrap_rows[arm_key] = [cell["bootstrap_input"] for cell in ordered]
        reclaimed_rows[arm_key] = [
            {
                "repeat_block_id": block_id,
                "actual_reclaimed_blocks": cell["actual_reclaimed_blocks"],
            }
            for block_id, cell in zip(block_ids, ordered, strict=True)
        ]
        arms[arm_key] = {
            "mode": expected_cells[(block_ids[0], arm_key)]["mode"],
            "artifact_directories": [
                str(cell["path"].relative_to(results_root)) for cell in ordered
            ],
            "pooled_point_metrics": _point_metrics(
                pooled_summary,
                actual_victim_count=victim_total,
                actual_reclaimed_blocks=reclaimed_total,
                victim_unit=victim_unit,
            ),
            "repeat_blocks": [
                {
                    "repeat_block_id": block_id,
                    "artifact_directory": str(cell["path"].relative_to(results_root)),
                    "legacy_diagnostic_adjudication": cell[
                        "legacy_diagnostic_adjudication"
                    ],
                    "terminal_missing_adjudication": cell[
                        "terminal_missing_adjudication"
                    ],
                    "point_metrics": _point_metrics(
                        cell["summary"],
                        actual_victim_count=cell["actual_victim_count"],
                        actual_reclaimed_blocks=cell["actual_reclaimed_blocks"],
                        victim_unit=victim_unit,
                    ),
                }
                for block_id, cell in zip(block_ids, ordered, strict=True)
            ],
        }

    comparisons: dict[str, Any] = {}
    for baseline_arm in baseline_arms:
        paired = paired_cluster_bootstrap(
            bootstrap_rows[candidate_arm],
            bootstrap_rows[baseline_arm],
            draws=draws,
            seed=seed,
        )
        paired["metrics"]["actual_reclaimed_blocks"] = (
            _paired_reclaimed_blocks_bootstrap(
                reclaimed_rows[candidate_arm],
                reclaimed_rows[baseline_arm],
                draws=draws,
                seed=seed,
            )
        )
        paired["metric_estimators"] = {
            "core_metrics_including_actual_victim_count": (
                "ml_ttl.p4z_workflow_metrics.paired_cluster_bootstrap"
            ),
            "actual_reclaimed_blocks": (
                "same-seed matched-repeat synchronous resampling; "
                "sum over resampled blocks"
            ),
        }
        comparisons[f"{candidate_arm}_vs_{baseline_arm}"] = {
            "candidate_arm_key": candidate_arm,
            "baseline_arm_key": baseline_arm,
            "paired_bootstrap": paired,
            "favorable_pair_counts": _favorable_pair_counts(
                [cell_data[(block_id, candidate_arm)] for block_id in block_ids],
                [cell_data[(block_id, baseline_arm)] for block_id in block_ids],
                favorable_directions=favorable_directions,
            ),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "matrix_id": matrix_id,
        "matrix_manifest": str(matrix_manifest_path.resolve()),
        "matrix_manifest_sha256": _sha256(matrix_manifest_path),
        "results_root": str(results_root.resolve()),
        "repeat_block_ids": block_ids,
        "slo_jct_ms": slo_jct_ms,
        "bootstrap": {"draws": draws, "seed": seed},
        "failure_inclusive": True,
        "candidate_arm_key": candidate_arm,
        "baseline_arm_keys": list(baseline_arms),
        "computed_token_success_direction": manifest.get(
            "computed_token_success_direction", "lower"
        ),
        "victim_accounting_unit": victim_unit,
        "cell_inclusion_audit": sorted(
            cell_inclusion_audit,
            key=lambda row: (row["repeat_block_id"], row["arm_key"]),
        ),
        "legacy_diagnostic_adjudication": legacy_adjudications,
        "terminal_missing_adjudication": terminal_missing_adjudications,
        "source_scope_transparency": _source_scope_transparency(
            manifest,
            matrix_manifest_path,
            pre_priority_queue_fix_manifest_path,
            cell_data,
        ),
        "arms": arms,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--matrix-manifest", type=Path, required=True)
    parser.add_argument(
        "--prior-matrix-manifest",
        "--pre-priority-queue-fix-manifest",
        dest="prior_matrix_manifest",
        type=Path,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error("--output already exists; pass --overwrite to replace it")
    payload = aggregate_matrix(
        args.results_root,
        args.matrix_manifest,
        pre_priority_queue_fix_manifest_path=(args.prior_matrix_manifest),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "matrix_id": payload["matrix_id"],
                "repeat_block_count": len(payload["repeat_block_ids"]),
                "comparisons": sorted(payload["comparisons"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
