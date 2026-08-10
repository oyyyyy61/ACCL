"""Summarize a four-arm P4ab branching-pressure matrix."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_ttl.p4aa_prospective_enriched_summary import (
    _aggregate_gpu,
    _aggregate_scheduler,
    _aggregate_stage_times,
    _aggregate_timing,
    _aggregate_tokens,
    _enriched_contrast,
    _gpu_sample_path,
    _observed_stage_timing,
    _observed_timing,
    _token_summary,
)
from ml_ttl.p4z_adaptive_headroom_development_summary import (
    _scheduler_service_summary,
    _workflow_task_map,
    classify_computed_tokens,
    summarize_gpu_samples,
)
from ml_ttl.p4z_baseline_matrix_summary import (
    _admission_wait_ms,
    _bootstrap_input,
    _close,
    _favorable_pair_counts,
    _finite_number,
    _load_json,
    _load_jsonl,
    _mapping,
    _namespace_request_ids,
    _nonempty_string,
    _nonnegative_int,
    _paired_reclaimed_blocks_bootstrap,
    _point_metrics,
    _sha256,
    _validate_identity,
    _workflow_jct_ms,
)
from ml_ttl.p4z_workflow_metrics import (
    linear_percentile,
    paired_cluster_bootstrap,
    summarize_workflow_baseline,
)

SCHEMA_VERSION = "ml_ttl_p4ab_four_arm_summary_v1"
REQUIRED_CELL_FILES = (
    "requests.jsonl",
    "workflows.jsonl",
    "sessions.jsonl",
    "actions.jsonl",
    "result.json",
)
ARM_ROLES = ("aware", "criticality_blind", "fixed", "adaptive_continuum")
FAVORABLE_DIRECTIONS: dict[str, str | None] = {
    "failure_inclusive_jct_ms_mean": "lower",
    "failure_inclusive_jct_ms_p95": "lower",
    "throughput_workflows_per_s": "higher",
    "slo_goodput_workflows_per_s": "higher",
    "admission_wait_p95_ms": "lower",
    "continuation_computed_tokens": None,
    "all_computed_tokens": None,
    "compute_amplification": None,
    "actual_victim_count": None,
    "actual_reclaimed_blocks": None,
}
DESCRIPTIVE_COMPUTE_METRICS = frozenset(
    {"continuation_computed_tokens", "all_computed_tokens", "compute_amplification",}
)
DESCRIPTIVE_CONTRAST_FIELDS = frozenset(
    {
        "critical_computed_prompt_tokens",
        "off_critical_computed_prompt_tokens",
        "all_computed_prompt_tokens",
        "retained_total_block_ms",
        "mean_ttft_ms",
        "weighted_tpot_ms",
        "active_sequence_occupancy_mean",
        "batch_token_occupancy_mean",
        "mean_gpu_utilization_percent",
        "gpu_equivalent_seconds_per_workflow",
    }
)
_MISSING = object()
FINAL_REPORT_NODE = "final_report_generation"
LEGACY_INTERMEDIATE_TRUNCATION_MATRIX_IDS = frozenset(
    {"deepresearchbench_odr_mainline_validation_c512_d2_v1"}
)


def _sequence(value: object, field: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence")
    return value


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    return value


def _optional_nonnegative_int(value: object, field: str) -> int | None:
    if value is _MISSING or value is None:
        return None
    return _nonnegative_int(value, field)


def _optional_integer(value: object, field: str) -> int | None:
    if value is _MISSING or value is None:
        return None
    return _integer(value, field)


def _optional_bool(value: object, field: str) -> bool | None:
    if value is _MISSING or value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a boolean")
    return value


def _optional_finite(value: object, field: str) -> float | None:
    if value is _MISSING or value is None:
        return None
    return _finite_number(value, field)


def _optional_string_list(value: object, field: str) -> list[str] | None:
    if value is _MISSING or value is None:
        return None
    result = [
        _nonempty_string(item, f"{field}[{index}]")
        for index, item in enumerate(_sequence(value, field))
    ]
    return sorted(set(result))


def _all_arm_keys(manifest: Mapping[str, Any]) -> set[str]:
    raw_cells = _sequence(manifest.get("cells"), "cells")
    return {
        _nonempty_string(_mapping(cell, "matrix cell").get("arm_key"), "arm_key")
        for cell in raw_cells
    }


def _infer_one_arm(
    arm_keys: set[str],
    *,
    role: str,
    required_fragments: Sequence[str],
    forbidden_fragments: Sequence[str] = (),
) -> str:
    matches = [
        arm
        for arm in arm_keys
        if all(fragment in arm.lower() for fragment in required_fragments)
        and all(fragment not in arm.lower() for fragment in forbidden_fragments)
    ]
    if len(matches) != 1:
        raise ValueError(f"cannot infer exactly one {role} arm from {sorted(arm_keys)}")
    return matches[0]


def _arm_role_contract(manifest: Mapping[str, Any]) -> dict[str, str]:
    arm_keys = _all_arm_keys(manifest)

    explicit = manifest.get("arm_roles")
    if explicit is not None:
        role_map = _mapping(explicit, "arm_roles")
        roles = {
            _nonempty_string(role, "arm role"): _nonempty_string(
                arm, f"arm_roles.{role}"
            )
            for role, arm in role_map.items()
        }
        if len(roles) < 2 or "aware" not in roles:
            raise ValueError("explicit arm_roles requires aware and comparator roles")
    else:
        if len(arm_keys) != 4:
            raise ValueError("legacy P4ab requires exactly four arm keys")
        candidate_raw = manifest.get("candidate_arm_key")
        aware = (
            _nonempty_string(candidate_raw, "candidate_arm_key")
            if candidate_raw is not None
            else _infer_one_arm(
                arm_keys,
                role="aware",
                required_fragments=("accl",),
                forbidden_fragments=("blind",),
            )
        )
        baselines_raw = manifest.get("baseline_arm_keys")
        baselines = (
            {
                _nonempty_string(value, f"baseline_arm_keys[{index}]")
                for index, value in enumerate(
                    _sequence(baselines_raw, "baseline_arm_keys")
                )
            }
            if baselines_raw is not None
            else arm_keys - {aware}
        )
        if len(baselines) != 3 or aware in baselines:
            raise ValueError("P4ab requires one aware arm and three comparator arms")
        roles = {
            "aware": aware,
            "criticality_blind": _infer_one_arm(
                baselines, role="criticality-blind", required_fragments=("blind",),
            ),
            "fixed": _infer_one_arm(
                baselines, role="fixed", required_fragments=("fixed",)
            ),
            "adaptive_continuum": _infer_one_arm(
                baselines, role="adaptive Continuum", required_fragments=("continuum",),
            ),
        }
    if set(roles.values()) != arm_keys:
        raise ValueError("arm role values must match the manifest arm keys")
    if len(set(roles.values())) != len(roles):
        raise ValueError("arm role values must be unique")
    return roles


def _matrix_cells(
    manifest: Mapping[str, Any],
) -> tuple[
    str, list[str], dict[tuple[str, str], Mapping[str, Any]], dict[str, str],
]:
    matrix_id = _nonempty_string(manifest.get("matrix_id"), "matrix_id")
    raw_cells = _sequence(manifest.get("cells"), "cells")
    expected: dict[tuple[str, str], Mapping[str, Any]] = {}
    block_ids: list[str] = []
    block_arms: dict[str, set[str]] = {}
    for index, raw in enumerate(raw_cells):
        cell = _mapping(raw, f"cells[{index}]")
        if cell.get("matrix_id") != matrix_id:
            raise ValueError(f"cells[{index}].matrix_id does not match matrix_id")
        block_id = _nonempty_string(
            cell.get("repeat_block_id"), f"cells[{index}].repeat_block_id"
        )
        arm_key = _nonempty_string(cell.get("arm_key"), f"cells[{index}].arm_key")
        _nonempty_string(cell.get("mode"), f"cells[{index}].mode")
        _nonempty_string(cell.get("order_id"), f"cells[{index}].order_id")
        position = _nonnegative_int(
            cell.get("arm_position"), f"cells[{index}].arm_position"
        )
        if position not in set(range(1, len(_all_arm_keys(manifest)) + 1)):
            raise ValueError(
                f"cells[{index}].arm_position exceeds the manifest arm count"
            )
        key = (block_id, arm_key)
        if key in expected:
            raise ValueError(f"duplicate matrix cell: {key}")
        expected[key] = cell
        if block_id not in block_arms:
            block_ids.append(block_id)
            block_arms[block_id] = set()
        block_arms[block_id].add(arm_key)

    roles = _arm_role_contract(manifest)
    expected_arms = set(roles.values())
    for block_id, arms in block_arms.items():
        if arms != expected_arms:
            raise ValueError(
                f"repeat block {block_id} must contain exactly {sorted(expected_arms)}"
            )
    planned = manifest.get("planned_repeat_count")
    if planned is not None:
        planned_count = _nonnegative_int(planned, "planned_repeat_count")
        if planned_count == 0 or planned_count != len(block_ids):
            raise ValueError("planned_repeat_count does not match matrix cells")
    return matrix_id, block_ids, expected, roles


def discover_complete_cells(
    results_root: Path, manifest: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], Path], list[dict[str, Any]]]:
    """Resolve one complete artifact directory for every manifest cell."""

    matrix_id, _, expected, _ = _matrix_cells(manifest)
    discovered: dict[tuple[str, str], Path] = {}
    incomplete: list[dict[str, Any]] = []
    if not results_root.is_dir():
        raise FileNotFoundError(f"results root does not exist: {results_root}")
    for path in sorted(results_root.iterdir()):
        result_path = path / "result.json"
        if not path.is_dir() or not result_path.is_file():
            continue
        try:
            result = _load_json(result_path)
        except (json.JSONDecodeError, TypeError):
            incomplete.append(
                {
                    "artifact_directory": str(path.relative_to(results_root)),
                    "reason": "unreadable_result_json",
                }
            )
            continue
        if result.get("matrix_id") != matrix_id:
            continue
        key = (
            str(result.get("repeat_block_id") or ""),
            str(result.get("arm_key") or ""),
        )
        expected_cell = expected.get(key)
        if expected_cell is None:
            incomplete.append(
                {
                    "artifact_directory": str(path.relative_to(results_root)),
                    "reason": "matrix_identity_not_in_manifest",
                    "repeat_block_id": key[0],
                    "arm_key": key[1],
                }
            )
            continue
        missing = [name for name in REQUIRED_CELL_FILES if not (path / name).is_file()]
        if missing:
            incomplete.append(
                {
                    "artifact_directory": str(path.relative_to(results_root)),
                    "reason": "incomplete_artifact",
                    "repeat_block_id": key[0],
                    "arm_key": key[1],
                    "missing_files": missing,
                }
            )
            continue
        _validate_identity(
            result,
            expected_cell,
            field_prefix=str(result_path),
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
            raise ValueError(f"multiple complete artifact directories for cell {key}")
        discovered[key] = path

    missing_cells = sorted(set(expected) - set(discovered))
    if missing_cells:
        attempts = [
            row
            for row in incomplete
            if (row.get("repeat_block_id"), row.get("arm_key")) in missing_cells
        ]
        raise ValueError(
            "missing complete artifact directories: "
            f"{missing_cells}; attempts={attempts}"
        )
    return discovered, incomplete


def _action_sources(row: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    sources: list[tuple[str, Mapping[str, Any]]] = [("flat", row)]
    for name in ("probe", "decision_probe", "admission_probe"):
        value = row.get(name)
        if isinstance(value, Mapping):
            sources.append((name, value))
    observation = row.get("observation")
    if isinstance(observation, Mapping) and isinstance(
        observation.get("probe"), Mapping
    ):
        sources.append(("observation.probe", observation["probe"]))
    return sources


def _action_value(row: Mapping[str, Any], *names: str) -> tuple[object, str | None]:
    for source_name, source in _action_sources(row):
        for name in names:
            if name in source:
                return source[name], source_name
    return _MISSING, None


def _subset_metric(
    value: object, field: str, *, key: str, integer: bool,
) -> int | float | None:
    if value is _MISSING or value is None:
        return None
    subset = _mapping(value, field)
    raw = subset.get(key, _MISSING)
    if integer:
        return _optional_nonnegative_int(raw, f"{field}.{key}")
    return _optional_finite(raw, f"{field}.{key}")


def _action_contrast_row(
    row: Mapping[str, Any], *, row_index: int, arm_role: str
) -> dict[str, Any] | None:
    aware_raw, aware_source = _action_value(
        row, "criticality_aware_shadow_subset_lease_ids"
    )
    blind_raw, blind_source = _action_value(
        row, "criticality_blind_budget_matched_subset_lease_ids"
    )
    budget_raw, budget_source = _action_value(row, "criticality_blind_budget_match")
    deficit_raw, deficit_source = _action_value(row, "criticality_blind_deficit_match")
    contract_raw, contract_source = _action_value(
        row, "criticality_blind_matching_contract"
    )
    candidate_count_raw, candidate_count_source = _action_value(
        row, "criticality_blind_budget_matched_candidate_count"
    )
    contrast_raw, contrast_source = _action_value(
        row, "criticality_blind_victim_contrast"
    )
    if all(
        value is _MISSING
        for value in (aware_raw, blind_raw, budget_raw, deficit_raw, contrast_raw,)
    ):
        return None

    aware_ids = _optional_string_list(aware_raw, "aware shadow lease IDs")
    blind_ids = _optional_string_list(blind_raw, "blind matched lease IDs")
    aware_blocks_raw, aware_blocks_source = _action_value(
        row, "criticality_aware_shadow_reclaimable_blocks"
    )
    blind_blocks_raw, blind_blocks_source = _action_value(
        row, "criticality_blind_budget_matched_reclaimable_blocks"
    )
    selected_raw, selected_source = _action_value(
        row,
        "selected_subset_lease_ids",
        "runtime_selected_lease_ids",
        "revoked_lease_ids",
    )
    lease_delta_raw, lease_delta_source = _action_value(
        row, "criticality_release_lease_count_delta"
    )
    block_delta_raw, block_delta_source = _action_value(
        row, "criticality_release_reclaim_blocks_delta"
    )
    aware_subset_raw, aware_subset_source = _action_value(
        row, "criticality_aware_shadow_subset"
    )
    blind_subset_raw, blind_subset_source = _action_value(
        row, "criticality_blind_selected_subset"
    )
    action_id_raw, _ = _action_value(row, "action_id", "attempt_id")
    action_id = (
        str(action_id_raw)
        if action_id_raw is not _MISSING and str(action_id_raw)
        else f"row-{row_index}"
    )
    aware_blocks = _optional_nonnegative_int(
        aware_blocks_raw, f"action {action_id} aware reclaimable blocks"
    )
    blind_blocks = _optional_nonnegative_int(
        blind_blocks_raw, f"action {action_id} blind reclaimable blocks"
    )
    selected_ids = _optional_string_list(
        selected_raw, f"action {action_id} runtime selected lease IDs"
    )
    reported_lease_delta = _optional_integer(
        lease_delta_raw, f"action {action_id} release lease count delta"
    )
    reported_block_delta = _optional_integer(
        block_delta_raw, f"action {action_id} release block delta"
    )
    derived_lease_delta = (
        len(blind_ids) - len(aware_ids)
        if aware_ids is not None and blind_ids is not None
        else None
    )
    derived_block_delta = (
        blind_blocks - aware_blocks
        if aware_blocks is not None and blind_blocks is not None
        else None
    )
    expected_ids = (
        aware_ids
        if arm_role == "aware"
        else blind_ids
        if arm_role == "criticality_blind"
        else None
    )
    aware_critical = _subset_metric(
        aware_subset_raw,
        f"action {action_id} aware subset",
        key="critical_pending_lease_count",
        integer=True,
    )
    blind_critical = _subset_metric(
        blind_subset_raw,
        f"action {action_id} blind subset",
        key="critical_pending_lease_count",
        integer=True,
    )
    aware_confirmed = _subset_metric(
        aware_subset_raw,
        f"action {action_id} aware subset",
        key="confirmed_pending_lease_count",
        integer=True,
    )
    blind_confirmed = _subset_metric(
        blind_subset_raw,
        f"action {action_id} blind subset",
        key="confirmed_pending_lease_count",
        integer=True,
    )
    aware_weight = _subset_metric(
        aware_subset_raw,
        f"action {action_id} aware subset",
        key="critical_path_weight",
        integer=False,
    )
    blind_weight = _subset_metric(
        blind_subset_raw,
        f"action {action_id} blind subset",
        key="critical_path_weight",
        integer=False,
    )
    field_sources = {
        source
        for source in (
            aware_source,
            blind_source,
            budget_source,
            deficit_source,
            contract_source,
            candidate_count_source,
            contrast_source,
            aware_blocks_source,
            blind_blocks_source,
            selected_source,
            lease_delta_source,
            block_delta_source,
            aware_subset_source,
            blind_subset_source,
        )
        if source is not None
    }
    return {
        "action_id": action_id,
        "field_sources": sorted(field_sources),
        "aware_shadow_lease_ids": aware_ids,
        "blind_budget_matched_lease_ids": blind_ids,
        "runtime_selected_lease_ids": selected_ids,
        "runtime_selection_matches_treatment": (
            set(selected_ids) == set(expected_ids)
            if selected_ids is not None and expected_ids is not None
            else None
        ),
        "reported_budget_match": _optional_bool(
            budget_raw, f"action {action_id} budget match"
        ),
        "reported_deficit_match": _optional_bool(
            deficit_raw, f"action {action_id} deficit match"
        ),
        "matching_contract": (
            None
            if contract_raw is _MISSING or contract_raw is None
            else _nonempty_string(contract_raw, f"action {action_id} contract")
        ),
        "matched_candidate_count": _optional_nonnegative_int(
            candidate_count_raw, f"action {action_id} matched candidate count",
        ),
        "derived_count_and_block_budget_match": (
            len(aware_ids) == len(blind_ids) and aware_blocks == blind_blocks
            if aware_ids is not None
            and blind_ids is not None
            and aware_blocks is not None
            and blind_blocks is not None
            else None
        ),
        "reported_victim_identity_contrast": _optional_bool(
            contrast_raw, f"action {action_id} victim contrast"
        ),
        "derived_victim_identity_contrast": (
            set(aware_ids) != set(blind_ids)
            if aware_ids is not None and blind_ids is not None
            else None
        ),
        "aware_shadow_lease_count": (len(aware_ids) if aware_ids is not None else None),
        "blind_budget_matched_lease_count": (
            len(blind_ids) if blind_ids is not None else None
        ),
        "aware_shadow_reclaimable_blocks": aware_blocks,
        "blind_budget_matched_reclaimable_blocks": blind_blocks,
        "derived_release_lease_count_delta": derived_lease_delta,
        "reported_release_lease_count_delta": reported_lease_delta,
        "reported_lease_delta_matches_derived": (
            reported_lease_delta == derived_lease_delta
            if reported_lease_delta is not None and derived_lease_delta is not None
            else None
        ),
        "derived_release_reclaim_blocks_delta": derived_block_delta,
        "reported_release_reclaim_blocks_delta": reported_block_delta,
        "reported_block_delta_matches_derived": (
            reported_block_delta == derived_block_delta
            if reported_block_delta is not None and derived_block_delta is not None
            else None
        ),
        "aware_critical_pending_lease_count": aware_critical,
        "blind_critical_pending_lease_count": blind_critical,
        "aware_confirmed_pending_lease_count": aware_confirmed,
        "blind_confirmed_pending_lease_count": blind_confirmed,
        "aware_critical_path_weight": aware_weight,
        "blind_critical_path_weight": blind_weight,
    }


def _sum_available(rows: Sequence[Mapping[str, Any]], field: str) -> int | float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) if values else None


def _action_controller_exposure_summary(
    action_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    progress_values: list[bool] = []
    overshoot_values: list[int] = []
    for index, row in enumerate(action_rows):
        progress_raw, _ = _action_value(row, "progress_fallback_applied")
        progress = _optional_bool(
            progress_raw, f"action row {index} progress_fallback_applied"
        )
        if progress is not None:
            progress_values.append(progress)

        overshoot_raw, _ = _action_value(row, "release_overshoot_blocks")
        overshoot = _optional_nonnegative_int(
            overshoot_raw, f"action row {index} release_overshoot_blocks"
        )
        if overshoot is not None:
            overshoot_values.append(overshoot)

    action_count = len(action_rows)
    progress_complete = len(progress_values) == action_count
    overshoot_complete = len(overshoot_values) == action_count
    progress_applied_observed = sum(progress_values)
    overshoot_positive_observed = sum(value > 0 for value in overshoot_values)
    overshoot_observed_total = sum(overshoot_values)
    return {
        "action_row_count": action_count,
        "progress_fallback_telemetry_action_count": len(progress_values),
        "progress_fallback_telemetry_complete": progress_complete,
        "progress_fallback_applied_action_count": (
            progress_applied_observed if progress_complete else None
        ),
        "progress_fallback_applied_observed_action_count": (progress_applied_observed),
        "release_overshoot_telemetry_action_count": len(overshoot_values),
        "release_overshoot_telemetry_complete": overshoot_complete,
        "release_overshoot_positive_action_count": (
            overshoot_positive_observed if overshoot_complete else None
        ),
        "release_overshoot_positive_observed_action_count": (
            overshoot_positive_observed
        ),
        "release_overshoot_blocks_total": (
            overshoot_observed_total if overshoot_complete else None
        ),
        "release_overshoot_blocks_observed_total": overshoot_observed_total,
        "release_overshoot_blocks_mean_per_reported_action": (
            overshoot_observed_total / len(overshoot_values)
            if overshoot_values
            else None
        ),
    }


def _action_contrast_summary(
    action_rows: Sequence[Mapping[str, Any]], *, arm_role: str
) -> dict[str, Any]:
    contrasts = [
        contrast
        for index, row in enumerate(action_rows)
        if (contrast := _action_contrast_row(row, row_index=index, arm_role=arm_role))
        is not None
    ]
    comparable = [
        row
        for row in contrasts
        if row["derived_count_and_block_budget_match"] is not None
    ]
    delta_mismatches = [
        row["action_id"]
        for row in contrasts
        if row["reported_lease_delta_matches_derived"] is False
        or row["reported_block_delta_matches_derived"] is False
    ]
    conserved_rows = [
        row
        for row in comparable
        if (
            row["reported_budget_match"]
            if row["reported_budget_match"] is not None
            else row["derived_count_and_block_budget_match"]
        )
    ]
    conservation = (
        len(conserved_rows) == len(comparable) and not delta_mismatches
        if comparable
        else None
    )
    return {
        "action_row_count": len(action_rows),
        "criticality_contrast_action_count": len(contrasts),
        "nested_probe_compatibility_action_count": sum(
            any(source != "flat" for source in row["field_sources"])
            for row in contrasts
        ),
        "reported_budget_matched_action_count": sum(
            row["reported_budget_match"] is True for row in contrasts
        ),
        "reported_deficit_matched_action_count": sum(
            row["reported_deficit_match"] is True for row in contrasts
        ),
        "matching_contract_counts": dict(
            sorted(
                Counter(
                    row["matching_contract"]
                    for row in contrasts
                    if row["matching_contract"] is not None
                ).items()
            )
        ),
        "multiple_matched_candidate_action_count": sum(
            row["matched_candidate_count"] is not None
            and row["matched_candidate_count"] > 1
            for row in contrasts
        ),
        "derived_count_and_block_budget_matched_action_count": sum(
            row["derived_count_and_block_budget_match"] is True for row in contrasts
        ),
        "victim_identity_contrast_action_count": sum(
            row["reported_victim_identity_contrast"] is True for row in contrasts
        ),
        "derived_victim_identity_contrast_action_count": sum(
            row["derived_victim_identity_contrast"] is True for row in contrasts
        ),
        "runtime_selection_matches_treatment_action_count": sum(
            row["runtime_selection_matches_treatment"] is True for row in contrasts
        ),
        "runtime_selection_mismatch_action_ids": [
            row["action_id"]
            for row in contrasts
            if row["runtime_selection_matches_treatment"] is False
        ],
        "aware_releases_fewer_critical_pending_leases_action_count": sum(
            row["aware_critical_pending_lease_count"]
            < row["blind_critical_pending_lease_count"]
            for row in contrasts
            if row["aware_critical_pending_lease_count"] is not None
            and row["blind_critical_pending_lease_count"] is not None
        ),
        "aware_releases_fewer_confirmed_pending_leases_action_count": sum(
            row["aware_confirmed_pending_lease_count"]
            < row["blind_confirmed_pending_lease_count"]
            for row in contrasts
            if row["aware_confirmed_pending_lease_count"] is not None
            and row["blind_confirmed_pending_lease_count"] is not None
        ),
        "aware_has_lower_critical_path_weight_action_count": sum(
            row["aware_critical_path_weight"] < row["blind_critical_path_weight"]
            for row in contrasts
            if row["aware_critical_path_weight"] is not None
            and row["blind_critical_path_weight"] is not None
        ),
        "critical_path_totals": {
            "aware_confirmed_pending_lease_count": _sum_available(
                contrasts, "aware_confirmed_pending_lease_count"
            ),
            "blind_confirmed_pending_lease_count": _sum_available(
                contrasts, "blind_confirmed_pending_lease_count"
            ),
            "aware_critical_pending_lease_count": _sum_available(
                contrasts, "aware_critical_pending_lease_count"
            ),
            "blind_critical_pending_lease_count": _sum_available(
                contrasts, "blind_critical_pending_lease_count"
            ),
            "aware_critical_path_weight": _sum_available(
                contrasts, "aware_critical_path_weight"
            ),
            "blind_critical_path_weight": _sum_available(
                contrasts, "blind_critical_path_weight"
            ),
        },
        "release_budget_delta_conservation": {
            "comparable_action_count": len(comparable),
            "aware_shadow_lease_count_total": _sum_available(
                comparable, "aware_shadow_lease_count"
            ),
            "blind_budget_matched_lease_count_total": _sum_available(
                comparable, "blind_budget_matched_lease_count"
            ),
            "aware_shadow_reclaimable_blocks_total": _sum_available(
                comparable, "aware_shadow_reclaimable_blocks"
            ),
            "blind_budget_matched_reclaimable_blocks_total": _sum_available(
                comparable, "blind_budget_matched_reclaimable_blocks"
            ),
            "derived_release_lease_count_delta_total": _sum_available(
                comparable, "derived_release_lease_count_delta"
            ),
            "derived_release_reclaim_blocks_delta_total": _sum_available(
                comparable, "derived_release_reclaim_blocks_delta"
            ),
            "recorded_delta_mismatch_action_ids": delta_mismatches,
            "conserved": conservation,
            "unavailable_reason": (
                None if comparable else "no_action_with_both_budget_subsets"
            ),
        },
        "actions": contrasts,
    }


def _derive_victim_accounting(
    action_rows: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for index, row in enumerate(action_rows):
        action_raw, _ = _action_value(row, "action_id", "attempt_id")
        action_id = (
            str(action_raw)
            if action_raw is not _MISSING and str(action_raw)
            else f"row-{index}"
        )
        groups.setdefault(action_id, []).append(row)

    victim_ids: set[str] = set()
    victim_count_without_ids = 0
    reclaimed_total = 0
    for action_id, rows in groups.items():
        action_ids: set[str] = set()
        action_count: int | None = None
        reclaimed: int | None = None
        for row in rows:
            ids_raw, _ = _action_value(
                row,
                "owner_victim_generation_ids",
                "applied_revoked_lease_ids",
                "revoked_lease_ids",
            )
            ids = _optional_string_list(
                ids_raw, f"action {action_id} victim generation IDs"
            )
            if ids is not None:
                action_ids.update(ids)
            count_raw, _ = _action_value(
                row, "owner_victim_generation_count", "applied_revoked_lease_count"
            )
            count = _optional_nonnegative_int(
                count_raw, f"action {action_id} victim count"
            )
            if count is not None:
                action_count = (
                    count if action_count is None else max(action_count, count)
                )
            reclaimed_raw, _ = _action_value(
                row,
                "actual_reclaimed_blocks",
                "action_attributed_reclaimed_blocks",
                "capacity_gain_blocks",
            )
            candidate_reclaimed = _optional_nonnegative_int(
                reclaimed_raw, f"action {action_id} reclaimed blocks"
            )
            if candidate_reclaimed is not None:
                if reclaimed is not None and reclaimed != candidate_reclaimed:
                    raise ValueError(
                        f"action {action_id} reports multiple reclaimed-block totals"
                    )
                reclaimed = candidate_reclaimed
        if action_ids:
            victim_ids.update(action_ids)
        elif action_count is not None:
            victim_count_without_ids += action_count
        if reclaimed is not None:
            reclaimed_total += reclaimed
    return len(victim_ids) + victim_count_without_ids, reclaimed_total


def _victim_accounting(
    result: Mapping[str, Any],
    action_rows: Sequence[Mapping[str, Any]],
    *,
    expected_unit: str,
    path: Path,
) -> tuple[int, int, str]:
    decision = result.get("decision")
    victim = (
        decision.get("victim_accounting") if isinstance(decision, Mapping) else None
    )
    if isinstance(victim, Mapping):
        count = victim.get("actual_victim_count")
        reclaimed = victim.get("actual_reclaimed_blocks")
        if count is not None and reclaimed is not None:
            unit_contract = victim.get("unit_contract")
            if isinstance(unit_contract, Mapping):
                cell_unit = unit_contract.get("primary_actual_victim_count_unit")
                if cell_unit is not None and cell_unit != expected_unit:
                    raise ValueError(
                        f"{path} victim unit {cell_unit!r} does not match "
                        f"{expected_unit!r}"
                    )
            return (
                _nonnegative_int(count, f"{path} actual_victim_count"),
                _nonnegative_int(reclaimed, f"{path} actual_reclaimed_blocks"),
                "result.decision.victim_accounting",
            )
    derived_count, derived_reclaimed = _derive_victim_accounting(action_rows)
    return derived_count, derived_reclaimed, "actions.jsonl_derived"


def _program_path_sets(
    coordinators: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str], set[str]]:
    winners: set[str] = set()
    branches: set[str] = set()
    backbones: set[str] = set()
    for coordinator in coordinators:
        workflow_id = str(coordinator.get("workflow_id") or "")
        winners.update(
            str(value)
            for value in coordinator.get("selected_program_ids") or ()
            if str(value)
        )
        branches.update(
            str(row.get("program_id") or "")
            for row in coordinator.get("branches") or ()
            if isinstance(row, Mapping) and str(row.get("program_id") or "")
        )
        if workflow_id:
            backbones.add(f"{workflow_id}:supervisor")
    return winners, branches, backbones


def _program_path_class(
    program_id: str | None,
    *,
    winners: set[str],
    branches: set[str],
    backbones: set[str],
) -> str:
    if not program_id:
        return "unmapped"
    if program_id in winners:
        return "critical_winner_branch"
    if program_id in branches:
        return "off_critical_branch"
    if program_id in backbones or program_id.endswith(":supervisor"):
        return "critical_backbone_or_fan_in"
    return "setup_or_unclassified"


def _eviction_conditioned_recomputation(
    requests: Sequence[Mapping[str, Any]], coordinators: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    classified = classify_computed_tokens(requests, coordinators)
    path_by_request = {
        str(row.get("request_id") or ""): str(row.get("path_class") or "")
        for row in classified["rows"]
    }
    path_counts: Counter[str] = Counter()
    path_tokens: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    prior_eviction_missing_count = 0
    computed_token_missing_count = 0
    rows = []
    for request in requests:
        if request.get("is_continuation") is not True:
            continue
        prior_raw = request.get("prior_kv_evicted", _MISSING)
        if prior_raw is _MISSING or prior_raw is None:
            prior_eviction_missing_count += 1
            continue
        prior_evicted = _optional_bool(prior_raw, "prior_kv_evicted")
        if prior_evicted is not True:
            continue
        request_id = str(request.get("request_id") or "")
        path_class = path_by_request.get(request_id, "setup_or_unclassified")
        computed_raw = request.get("computed_prompt_tokens")
        if computed_raw is None:
            computed_token_missing_count += 1
            computed = 0
        else:
            computed = _nonnegative_int(
                computed_raw, f"request {request_id} computed_prompt_tokens"
            )
        prior_outcome = str(request.get("prior_kv_outcome") or "unknown")
        path_counts[path_class] += 1
        path_tokens[path_class] += computed
        outcome_counts[prior_outcome] += 1
        rows.append(
            {
                "request_id": request_id,
                "workflow_id": request.get("workflow_id"),
                "program_id": request.get("program_id"),
                "path_class": path_class,
                "prior_kv_outcome": prior_outcome,
                "computed_prompt_tokens": computed,
            }
        )

    critical_classes = {
        "critical_winner_branch",
        "critical_backbone_or_fan_in",
    }
    critical_count = sum(path_counts[name] for name in critical_classes)
    critical_tokens = sum(path_tokens[name] for name in critical_classes)
    missing_count = prior_eviction_missing_count + computed_token_missing_count
    return {
        "definition": (
            "is_continuation is true and prior_kv_evicted is true; computed prompt "
            "tokens are attributed with the frozen realized-DAG path classification"
        ),
        "request_count": len(rows),
        "computed_prompt_tokens": sum(path_tokens.values()),
        "critical_request_count": critical_count,
        "critical_computed_prompt_tokens": critical_tokens,
        "off_critical_request_count": path_counts["off_critical_branch"],
        "off_critical_computed_prompt_tokens": path_tokens["off_critical_branch"],
        "setup_or_unclassified_request_count": path_counts["setup_or_unclassified"],
        "setup_or_unclassified_computed_prompt_tokens": path_tokens[
            "setup_or_unclassified"
        ],
        "prior_outcome_counts": dict(sorted(outcome_counts.items())),
        "path_buckets": {
            name: {
                "request_count": path_counts[name],
                "computed_prompt_tokens": path_tokens[name],
            }
            for name in sorted(set(path_counts) | set(path_tokens))
        },
        "prior_eviction_telemetry_missing_count": prior_eviction_missing_count,
        "computed_token_telemetry_missing_count": computed_token_missing_count,
        "telemetry_missing_count": missing_count,
        "telemetry_complete": missing_count == 0,
        "rows": rows,
    }


def _actual_victim_mapping(
    result: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    coordinators: Sequence[Mapping[str, Any]],
    *,
    actual_victim_count: int,
    actual_reclaimed_blocks: int,
    victim_unit: str,
) -> dict[str, Any]:
    winners, branches, backbones = _program_path_sets(coordinators)
    request_program: dict[str, str] = {}
    for request in requests:
        program_id = str(request.get("program_id") or "")
        if not program_id:
            continue
        for key in (request.get("request_id"), request.get("scheduler_request_id")):
            if key is not None and str(key):
                request_program[str(key)] = program_id

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for index, row in enumerate(actions):
        action_raw, _ = _action_value(row, "action_id", "attempt_id")
        action_id = (
            str(action_raw)
            if action_raw is not _MISSING and str(action_raw)
            else f"row-{index}"
        )
        grouped.setdefault(action_id, []).append(row)

    action_rows = []
    action_victim_ids: set[str] = set()
    victim_programs: dict[str, str] = {}
    for action_id, group in sorted(grouped.items()):
        ids: set[str] = set()
        reclaimed_values: set[int] = set()
        for row in group:
            ids_raw, _ = _action_value(
                row,
                "owner_victim_generation_ids",
                "applied_revoked_lease_ids",
                "revoked_lease_ids",
            )
            parsed_ids = _optional_string_list(
                ids_raw, f"action {action_id} victim generation IDs"
            )
            if parsed_ids is not None:
                ids.update(parsed_ids)
            program_map_raw, _ = _action_value(row, "lease_program_ids")
            if isinstance(program_map_raw, Mapping):
                for victim_id, program_id in program_map_raw.items():
                    if str(victim_id) and str(program_id):
                        victim_programs[str(victim_id)] = str(program_id)
            released_program_raw, _ = _action_value(row, "released_owner_program_id")
            released_request_raw, _ = _action_value(row, "released_owner_request_id")
            released_program = (
                str(released_program_raw)
                if released_program_raw is not _MISSING
                and released_program_raw is not None
                and str(released_program_raw)
                else request_program.get(str(released_request_raw))
                if released_request_raw is not _MISSING
                and released_request_raw is not None
                else None
            )
            if released_program:
                for victim_id in ids:
                    victim_programs.setdefault(victim_id, released_program)
            reclaimed_raw, _ = _action_value(
                row,
                "actual_reclaimed_blocks",
                "action_attributed_reclaimed_blocks",
                "capacity_gain_blocks",
            )
            reclaimed = _optional_nonnegative_int(
                reclaimed_raw, f"action {action_id} reclaimed blocks"
            )
            if reclaimed is not None:
                reclaimed_values.add(reclaimed)
        action_victim_ids.update(ids)
        action_rows.append(
            {
                "action_id": action_id,
                "actual_victim_generation_ids": sorted(ids),
                "actual_reclaimed_blocks": (
                    next(iter(reclaimed_values)) if len(reclaimed_values) == 1 else None
                ),
                "reclaimed_block_value_conflict": len(reclaimed_values) > 1,
            }
        )

    decision = result.get("decision")
    victim = (
        decision.get("victim_accounting") if isinstance(decision, Mapping) else None
    )
    decision_ids: list[str] | None = None
    if isinstance(victim, Mapping) and "actual_victim_generation_ids" in victim:
        decision_ids = _optional_string_list(
            victim.get("actual_victim_generation_ids"),
            "decision actual_victim_generation_ids",
        )
    authoritative_ids = set(decision_ids or action_victim_ids)
    victims = []
    path_counts: Counter[str] = Counter()
    for victim_id in sorted(authoritative_ids):
        program_id = victim_programs.get(victim_id)
        path_class = _program_path_class(
            program_id, winners=winners, branches=branches, backbones=backbones,
        )
        path_counts[path_class] += 1
        victims.append(
            {
                "victim_generation_id": victim_id,
                "program_id": program_id,
                "path_class": path_class,
            }
        )
    return {
        "unit": victim_unit,
        "actual_victim_count": actual_victim_count,
        "actual_reclaimed_blocks": actual_reclaimed_blocks,
        "identity_source": (
            "result.decision.victim_accounting.actual_victim_generation_ids"
            if decision_ids is not None
            else "actions.jsonl.owner_victim_generation_ids"
        ),
        "identified_victim_count": len(authoritative_ids),
        "mapped_program_count": sum(row["program_id"] is not None for row in victims),
        "unmapped_program_count": sum(row["program_id"] is None for row in victims),
        "identity_coverage_fraction": (
            len(authoritative_ids) / actual_victim_count if actual_victim_count else 1.0
        ),
        "decision_action_identity_match": (
            set(decision_ids) == action_victim_ids if decision_ids is not None else None
        ),
        "path_class_counts": dict(sorted(path_counts.items())),
        "victims": victims,
        "actions": action_rows,
    }


def _aggregate_eviction_recomputation(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not rows:
        return None
    count_fields = (
        "request_count",
        "computed_prompt_tokens",
        "critical_request_count",
        "critical_computed_prompt_tokens",
        "off_critical_request_count",
        "off_critical_computed_prompt_tokens",
        "setup_or_unclassified_request_count",
        "setup_or_unclassified_computed_prompt_tokens",
        "prior_eviction_telemetry_missing_count",
        "computed_token_telemetry_missing_count",
        "telemetry_missing_count",
    )
    result = {field: sum(int(row[field]) for row in rows) for field in count_fields}
    outcomes: Counter[str] = Counter()
    buckets: dict[str, Counter[str]] = {}
    for row in rows:
        outcomes.update(
            {
                str(name): int(value)
                for name, value in _mapping(
                    row.get("prior_outcome_counts"), "prior_outcome_counts"
                ).items()
            }
        )
        for name, raw in _mapping(row.get("path_buckets"), "path_buckets").items():
            bucket = buckets.setdefault(str(name), Counter())
            bucket.update(
                {
                    str(field): int(value)
                    for field, value in _mapping(raw, f"path bucket {name}").items()
                }
            )
    result.update(
        {
            "definition": rows[0]["definition"],
            "prior_outcome_counts": dict(sorted(outcomes.items())),
            "path_buckets": {
                name: dict(sorted(bucket.items()))
                for name, bucket in sorted(buckets.items())
            },
            "telemetry_complete": all(
                row.get("telemetry_complete") is True for row in rows
            ),
        }
    )
    return result


def _aggregate_actual_victim_mapping(
    rows: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    path_counts: Counter[str] = Counter()
    victims = []
    actions = []
    for block_id, row in rows:
        path_counts.update(
            {
                str(name): int(value)
                for name, value in _mapping(
                    row.get("path_class_counts"), "path_class_counts"
                ).items()
            }
        )
        victims.extend(
            {"repeat_block_id": block_id, **dict(victim)}
            for victim in row.get("victims") or ()
        )
        actions.extend(
            {"repeat_block_id": block_id, **dict(action)}
            for action in row.get("actions") or ()
        )
    return {
        "unit": rows[0][1]["unit"] if rows else None,
        "actual_victim_count": sum(int(row["actual_victim_count"]) for _, row in rows),
        "actual_reclaimed_blocks": sum(
            int(row["actual_reclaimed_blocks"]) for _, row in rows
        ),
        "identified_victim_count": sum(
            int(row["identified_victim_count"]) for _, row in rows
        ),
        "mapped_program_count": sum(
            int(row["mapped_program_count"]) for _, row in rows
        ),
        "unmapped_program_count": sum(
            int(row["unmapped_program_count"]) for _, row in rows
        ),
        "path_class_counts": dict(sorted(path_counts.items())),
        "victims": victims,
        "actions": actions,
    }


def _descriptive_result(label: str, builder: Any,) -> tuple[Any | None, dict[str, Any]]:
    try:
        value = builder()
    except (KeyError, TypeError, ValueError) as exc:
        return (
            None,
            {"available": False, "unavailable_reason": f"{type(exc).__name__}: {exc}",},
        )
    return value, {"available": True, "unavailable_reason": None, "metric": label}


def _gpu_sample_path_for_cell(gpu_log_root: Path, expected: Mapping[str, Any],) -> Path:
    """Resolve legacy mode-named and newer arm-key-named GPU sample logs."""

    mode_path = _gpu_sample_path(gpu_log_root, expected)
    if mode_path.is_file():
        return mode_path
    arm_key = str(expected.get("arm_key") or "")
    if not arm_key or arm_key == expected.get("mode"):
        return mode_path
    return gpu_log_root / (
        f"{expected['repeat_block_id']}_p{expected['arm_position']}_"
        f"{arm_key}_gpu_samples.csv"
    )


def _descriptive_cell_metrics(
    *,
    results_root: Path,
    path: Path,
    expected: Mapping[str, Any],
    result: Mapping[str, Any],
    requests: Sequence[Mapping[str, Any]],
    workflows: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    actual_victim_count: int,
    actual_reclaimed_blocks: int,
    victim_unit: str,
) -> dict[str, Any]:
    coordinators_raw = result.get("coordinators") or ()
    coordinators = [
        _mapping(row, "coordinator")
        for row in _sequence(coordinators_raw, "coordinators")
    ]
    workflow_tasks, task_coverage = _descriptive_result(
        "workflow_task_map", lambda: _workflow_task_map(workflows)
    )
    tokens, token_coverage = _descriptive_result(
        "computed_tokens_by_path", lambda: _token_summary(requests, coordinators)
    )
    recompute, recompute_coverage = _descriptive_result(
        "eviction_conditioned_recomputation",
        lambda: _eviction_conditioned_recomputation(requests, coordinators),
    )
    timing, timing_coverage = _descriptive_result(
        "request_timing", lambda: _observed_timing(requests, workflow_tasks),
    )
    scheduler, scheduler_coverage = _descriptive_result(
        "scheduler_service", lambda: _scheduler_service_summary(requests)
    )
    tool_path = path / "tool_events.jsonl"
    if tool_path.is_file() and workflow_tasks is not None:
        stage, stage_coverage = _descriptive_result(
            "workflow_stage_times",
            lambda: _observed_stage_timing(
                requests, _load_jsonl(tool_path), workflow_tasks
            ),
        )
    else:
        stage = None
        stage_coverage = {
            "available": False,
            "unavailable_reason": (
                "tool_events.jsonl_missing"
                if not tool_path.is_file()
                else task_coverage["unavailable_reason"]
            ),
        }
    gpu_path = _gpu_sample_path_for_cell(results_root / "server_logs", expected)
    if gpu_path.is_file():
        gpu, gpu_coverage = _descriptive_result(
            "gpu",
            lambda: summarize_gpu_samples(gpu_path, submitted_workflows=len(workflows)),
        )
    else:
        gpu = None
        gpu_coverage = {
            "available": False,
            "unavailable_reason": f"gpu_samples_missing: {gpu_path}",
        }
    victim_mapping = _actual_victim_mapping(
        result,
        actions,
        requests,
        coordinators,
        actual_victim_count=actual_victim_count,
        actual_reclaimed_blocks=actual_reclaimed_blocks,
        victim_unit=victim_unit,
    )
    return {
        "computed_tokens_by_path": tokens,
        "eviction_conditioned_recomputation": recompute,
        "request_timing": timing,
        "scheduler_service": scheduler,
        "gpu": gpu,
        "workflow_stage_times": stage,
        "actual_victim_mapping": victim_mapping,
        "submitted_workflows": len(workflows),
        "metric_coverage": {
            "computed_tokens_by_path": token_coverage,
            "eviction_conditioned_recomputation": recompute_coverage,
            "request_timing": timing_coverage,
            "scheduler_service": scheduler_coverage,
            "gpu": gpu_coverage,
            "workflow_stage_times": stage_coverage,
        },
    }


def _aggregate_descriptive_metrics(
    rows: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    values = [row for _, row in rows]

    def available(name: str) -> list[Mapping[str, Any]]:
        return [row for row in values if row.get(name) is not None]

    token_rows = available("computed_tokens_by_path")
    recompute_rows = available("eviction_conditioned_recomputation")
    timing_rows = available("request_timing")
    scheduler_rows = available("scheduler_service")
    gpu_rows = available("gpu")
    stage_rows = available("workflow_stage_times")
    coverage = {}
    for name in (
        "computed_tokens_by_path",
        "eviction_conditioned_recomputation",
        "request_timing",
        "scheduler_service",
        "gpu",
        "workflow_stage_times",
    ):
        present = sum(row.get(name) is not None for row in values)
        coverage[name] = {
            "cell_count": len(values),
            "available_cell_count": present,
            "missing_cell_count": len(values) - present,
            "complete": present == len(values),
        }
    return {
        "analysis_role": "descriptive_mechanism_and_serving_diagnostic",
        "validity_gate": False,
        "endpoint_inclusion_gate": False,
        "computed_tokens_by_path": (
            _aggregate_tokens(token_rows) if token_rows else None
        ),
        "eviction_conditioned_recomputation": (
            _aggregate_eviction_recomputation(
                [row["eviction_conditioned_recomputation"] for row in recompute_rows]
            )
            if recompute_rows
            else None
        ),
        "request_timing": _aggregate_timing(timing_rows) if timing_rows else None,
        "scheduler_service": (
            _aggregate_scheduler(scheduler_rows) if scheduler_rows else None
        ),
        "gpu": (
            _aggregate_gpu(
                gpu_rows,
                submitted_workflows=sum(
                    int(row["submitted_workflows"]) for row in gpu_rows
                ),
            )
            if gpu_rows
            else None
        ),
        "workflow_stage_times": (
            _aggregate_stage_times(stage_rows) if stage_rows else None
        ),
        "actual_victim_mapping": _aggregate_actual_victim_mapping(
            [(block_id, row["actual_victim_mapping"]) for block_id, row in rows]
        ),
        "metric_coverage": coverage,
    }


def _scalar_descriptive_contrast(
    candidate: float, baseline: float
) -> dict[str, float | int | None]:
    return {
        "candidate": candidate,
        "baseline": baseline,
        "candidate_minus_baseline": candidate - baseline,
        "percent_delta_vs_baseline": (
            100.0 * (candidate - baseline) / baseline if baseline else None
        ),
    }


def _descriptive_point_contrasts(
    candidate: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    complete_enriched = all(
        candidate.get(name) is not None and baseline.get(name) is not None
        for name in (
            "computed_tokens_by_path",
            "request_timing",
            "scheduler_service",
            "gpu",
        )
    )
    if complete_enriched:
        metrics.update(
            {
                name: value
                for name, value in _enriched_contrast(candidate, baseline).items()
                if name in DESCRIPTIVE_CONTRAST_FIELDS
            }
        )
    candidate_recompute = candidate.get("eviction_conditioned_recomputation")
    baseline_recompute = baseline.get("eviction_conditioned_recomputation")
    if isinstance(candidate_recompute, Mapping) and isinstance(
        baseline_recompute, Mapping
    ):
        for name in ("request_count", "computed_prompt_tokens"):
            metrics[
                f"eviction_conditioned_recompute_{name}"
            ] = _scalar_descriptive_contrast(
                int(candidate_recompute[name]), int(baseline_recompute[name])
            )
    return {
        "analysis_role": "descriptive_point_contrast",
        "validity_gate": False,
        "endpoint_inclusion_gate": False,
        "metrics": metrics,
    }


def _exposure_diagnostics(result: Mapping[str, Any]) -> dict[str, Any]:
    decision = result.get("decision")
    checks = decision.get("checks") if isinstance(decision, Mapping) else None
    fields = (
        {
            str(key): value
            for key, value in checks.items()
            if "pressure" in str(key).lower() or "exposure" in str(key).lower()
        }
        if isinstance(checks, Mapping)
        else {}
    )
    return {
        "reported_fields": dict(sorted(fields.items())),
        "used_for_endpoint_inclusion": False,
    }


def _validate_rows(
    rows: Sequence[Mapping[str, Any]],
    expected: Mapping[str, Any],
    *,
    path: Path,
    kind: str,
    optional_identity: bool = False,
) -> None:
    fields = ("matrix_id", "repeat_block_id", "arm_key")
    for index, row in enumerate(rows):
        if optional_identity:
            present = tuple(field for field in fields if field in row)
            if present:
                _validate_identity(
                    row,
                    expected,
                    field_prefix=f"{path}/{kind} row {index}",
                    fields=present,
                )
        else:
            _validate_identity(
                row, expected, field_prefix=f"{path}/{kind} row {index}", fields=fields,
            )


def _legacy_request_node(row: Mapping[str, Any]) -> str | None:
    node = row.get("node")
    if node:
        return str(node)
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("langgraph_node"):
        return str(metadata["langgraph_node"])
    program_id = str(row.get("program_id") or "")
    for candidate in (
        FINAL_REPORT_NODE,
        "compress_research",
        "write_research_brief",
        "supervisor",
        "researcher",
    ):
        if candidate in program_id:
            return candidate
    return None


def _optional_finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _normalize_legacy_intermediate_truncations(
    requests: Sequence[Mapping[str, Any]],
    workflows: Sequence[Mapping[str, Any]],
    sessions: Sequence[Mapping[str, Any]],
    *,
    matrix_id: str,
    repeat_block_id: str,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]
]:
    """Return summary-only copies with the frozen D2 terminal semantics repaired."""

    normalized_requests = [dict(row) for row in requests]
    normalized_workflows = [dict(row) for row in workflows]
    normalized_sessions = [dict(row) for row in sessions]
    enabled = (
        matrix_id in LEGACY_INTERMEDIATE_TRUNCATION_MATRIX_IDS
        and repeat_block_id == "D2"
    )
    audit: dict[str, Any] = {
        "enabled": enabled,
        "matrix_id": matrix_id,
        "repeat_block_id": repeat_block_id,
        "raw_artifacts_modified": False,
        "candidate_workflow_count": 0,
        "normalized_workflow_count": 0,
        "normalized_session_count": 0,
        "request_drain_update_count": 0,
        "workflow_candidates": [],
        "session_adjustments": [],
    }
    if not enabled:
        return (
            normalized_requests,
            normalized_workflows,
            normalized_sessions,
            audit,
        )

    requests_by_workflow: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for request in normalized_requests:
        key = (
            str(request.get("session_id") or ""),
            str(request.get("workflow_id") or ""),
        )
        requests_by_workflow.setdefault(key, []).append(request)

    affected_sessions: set[str] = set()
    for workflow in normalized_workflows:
        if workflow.get("outcome") != "truncated":
            continue
        audit["candidate_workflow_count"] += 1
        session_id = str(workflow.get("session_id") or "")
        workflow_id = str(workflow.get("workflow_id") or "")
        workflow_requests = requests_by_workflow.get((session_id, workflow_id), [])
        truncated_rows = [
            request
            for request in workflow_requests
            if bool(request.get("truncated"))
            or request.get("finish_reason") == "length"
            or request.get("request_outcome") == "truncated"
        ]
        truncated_nodes = [_legacy_request_node(request) for request in truncated_rows]
        final_rows = [
            request
            for request in workflow_requests
            if _legacy_request_node(request) == FINAL_REPORT_NODE
        ]
        submit = _optional_finite_number(workflow.get("workflow_submit_mono"))
        execution_terminal = _optional_finite_number(
            workflow.get("execution_terminal_mono")
        )
        frozen_deadline = _optional_finite_number(
            workflow.get(
                "frozen_drain_deadline_mono", workflow.get("drain_deadline_mono")
            )
        )
        no_request_failure = not any(
            bool(request.get("failure"))
            or bool(request.get("timed_out"))
            or request.get("request_outcome") in {"failed", "timed_out", "cancelled"}
            for request in workflow_requests
        )
        final_report_succeeded = (
            isinstance(workflow.get("final_report"), str)
            and bool(str(workflow.get("final_report") or "").strip())
            and len(final_rows) == 1
            and final_rows[0].get("finish_reason") == "stop"
            and not bool(final_rows[0].get("failure"))
            and not bool(final_rows[0].get("truncated"))
        )
        truncated_nodes_are_intermediate = bool(truncated_rows) and all(
            node is not None and node != FINAL_REPORT_NODE for node in truncated_nodes
        )
        execution_within_deadline = (
            submit is not None
            and execution_terminal is not None
            and frozen_deadline is not None
            and submit <= execution_terminal <= frozen_deadline
        )
        checks = {
            "raw_outcome_truncated": True,
            "no_request_failure_or_timeout": no_request_failure,
            "final_report_generation_succeeded": final_report_succeeded,
            "truncated_requests_present": bool(truncated_rows),
            "all_truncated_nodes_non_final_report": (truncated_nodes_are_intermediate),
            "execution_terminal_within_frozen_deadline": (execution_within_deadline),
        }
        normalized = all(checks.values())
        candidate_audit = {
            "session_id": session_id,
            "workflow_id": workflow_id,
            "task_id": workflow.get("task_id"),
            "normalized": normalized,
            "checks": checks,
            "truncated_request_count": len(truncated_rows),
            "truncated_nodes": sorted(
                {str(node) for node in truncated_nodes if node is not None}
            ),
            "raw_outcome": workflow.get("outcome"),
            "normalized_outcome": "completed"
            if normalized
            else workflow.get("outcome"),
            "raw_workflow_terminal_mono": workflow.get("workflow_terminal_mono"),
            "execution_terminal_mono": execution_terminal,
            "raw_drain_deadline_mono": workflow.get("drain_deadline_mono"),
            "normalized_drain_deadline_mono": (
                execution_terminal
                if normalized
                else workflow.get("drain_deadline_mono")
            ),
        }
        audit["workflow_candidates"].append(candidate_audit)
        if not normalized:
            continue
        workflow.update(
            {
                "outcome": "completed",
                "valid": True,
                "workflow_terminal_mono": execution_terminal,
                "drain_deadline_mono": execution_terminal,
                "truncated_request_count": len(truncated_rows),
                "truncated_request_nodes": candidate_audit["truncated_nodes"],
                "intermediate_truncated_request_count": len(truncated_rows),
                "intermediate_truncated_request_nodes": candidate_audit[
                    "truncated_nodes"
                ],
                "terminal_truncated_request_count": 0,
            }
        )
        affected_sessions.add(session_id)
        audit["normalized_workflow_count"] += 1

    workflows_by_session: dict[str, list[dict[str, Any]]] = {}
    for workflow in normalized_workflows:
        workflows_by_session.setdefault(
            str(workflow.get("session_id") or ""), []
        ).append(workflow)
    for session in normalized_sessions:
        session_id = str(session.get("session_id") or "")
        if session_id not in affected_sessions:
            continue
        old_end = _finite_number(
            session.get("observation_end_mono"), "session.observation_end_mono"
        )
        session_workflows = workflows_by_session.get(session_id, [])
        new_end = max(float(row["drain_deadline_mono"]) for row in session_workflows)
        if new_end > old_end:
            raise ValueError(
                "legacy truncation normalization cannot extend observation end"
            )
        session["observation_end_mono"] = new_end
        request_updates = 0
        for request in normalized_requests:
            if str(request.get("session_id") or "") != session_id:
                continue
            if request.get("drain_deadline_mono") != new_end:
                request_updates += 1
            request["drain_deadline_mono"] = new_end
        audit["request_drain_update_count"] += request_updates
        audit["normalized_session_count"] += 1
        audit["session_adjustments"].append(
            {
                "session_id": session_id,
                "raw_observation_end_mono": old_end,
                "normalized_observation_end_mono": new_end,
                "observation_end_shortened": new_end < old_end,
                "request_drain_update_count": request_updates,
            }
        )
    return (
        normalized_requests,
        normalized_workflows,
        normalized_sessions,
        audit,
    )


def _annotate_paired_metrics(paired: dict[str, Any]) -> None:
    metrics = _mapping(paired.get("metrics"), "paired.metrics")
    for name, raw in metrics.items():
        metric = _mapping(raw, f"paired.metrics.{name}")
        metric["favorable_direction"] = FAVORABLE_DIRECTIONS.get(str(name))
        metric["analysis_role"] = (
            "descriptive_compute_cost"
            if name in DESCRIPTIVE_COMPUTE_METRICS
            else "endpoint"
            if name
            in {
                "failure_inclusive_jct_ms_mean",
                "failure_inclusive_jct_ms_p95",
                "throughput_workflows_per_s",
                "slo_goodput_workflows_per_s",
                "admission_wait_p95_ms",
            }
            else "mechanism_descriptor"
        )


def _uncertainty_interpretation(block_ids: Sequence[str]) -> dict[str, Any]:
    repeat_count = len(block_ids)
    informative = repeat_count >= 2
    return {
        "repeat_block_count": repeat_count,
        "paired_repeat_block_bootstrap_informative": informative,
        "confidence_interval_status": (
            "available_across_repeat_blocks"
            if informative
            else "unavailable_single_repeat"
        ),
        "reporting_rule": (
            "report point estimates only; numeric bootstrap quantiles collapse to "
            "the single repeat and do not measure run-to-run uncertainty"
            if not informative
            else "report paired repeat-block bootstrap intervals"
        ),
    }


def aggregate_matrix(results_root: Path, matrix_manifest_path: Path) -> dict[str, Any]:
    results_root = results_root.resolve()
    matrix_manifest_path = matrix_manifest_path.resolve()
    manifest = _load_json(matrix_manifest_path)
    matrix_id, block_ids, expected_cells, roles = _matrix_cells(manifest)
    raw_role_order = manifest.get("arm_role_order")
    role_order = (
        tuple(
            _nonempty_string(role, f"arm_role_order[{index}]")
            for index, role in enumerate(_sequence(raw_role_order, "arm_role_order"))
        )
        if raw_role_order is not None
        else ("aware", *(role for role in roles if role != "aware"))
    )
    if (
        not role_order
        or role_order[0] != "aware"
        or len(role_order) != len(set(role_order))
        or set(role_order) != set(roles)
    ):
        raise ValueError("arm_role_order must list every role once with aware first")
    cell_dirs, incomplete_attempts = discover_complete_cells(results_root, manifest)
    slo_jct_ms = _finite_number(manifest.get("slo_jct_ms"), "slo_jct_ms")
    draws = _nonnegative_int(manifest.get("bootstrap_draws"), "bootstrap_draws")
    if draws == 0:
        raise ValueError("bootstrap_draws must be positive")
    seed = _integer(manifest.get("bootstrap_seed"), "bootstrap_seed")
    victim_contract = _mapping(manifest.get("victim_accounting"), "victim_accounting")
    victim_unit = _nonempty_string(
        victim_contract.get("primary_actual_victim_count_unit"),
        "victim_accounting.primary_actual_victim_count_unit",
    )
    role_by_arm = {arm: role for role, arm in roles.items()}

    cell_data: dict[tuple[str, str], dict[str, Any]] = {}
    inclusion_audit: list[dict[str, Any]] = []
    normalization_audits: list[dict[str, Any]] = []
    for key, path in sorted(cell_dirs.items()):
        expected = expected_cells[key]
        requests = _load_jsonl(path / "requests.jsonl")
        workflows = _load_jsonl(path / "workflows.jsonl")
        sessions = _load_jsonl(path / "sessions.jsonl")
        actions = _load_jsonl(path / "actions.jsonl")
        _validate_rows(requests, expected, path=path, kind="request")
        _validate_rows(workflows, expected, path=path, kind="workflow")
        _validate_rows(sessions, expected, path=path, kind="session")
        _validate_rows(
            actions, expected, path=path, kind="action", optional_identity=True,
        )
        (
            requests,
            workflows,
            sessions,
            normalization_audit,
        ) = _normalize_legacy_intermediate_truncations(
            requests, workflows, sessions, matrix_id=matrix_id, repeat_block_id=key[0],
        )
        normalization_audits.append(
            {
                "arm_key": key[1],
                "artifact_directory": str(path.relative_to(results_root)),
                **normalization_audit,
            }
        )
        summary = summarize_workflow_baseline(
            requests, workflows, sessions, slo_jct_ms=slo_jct_ms
        )
        result = _load_json(path / "result.json")
        actual_victims, reclaimed_blocks, victim_source = _victim_accounting(
            result, actions, expected_unit=victim_unit, path=path,
        )
        descriptive_metrics = _descriptive_cell_metrics(
            results_root=results_root,
            path=path,
            expected=expected,
            result=result,
            requests=requests,
            workflows=workflows,
            actions=actions,
            actual_victim_count=actual_victims,
            actual_reclaimed_blocks=reclaimed_blocks,
            victim_unit=victim_unit,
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
        extracted_admission_p95 = (
            linear_percentile(admission_wait_ms, 0.95) if admission_wait_ms else None
        )
        reported_admission_p95 = _mapping(
            request_summary["admission_wait_all"], "summary.admission_wait_all"
        )["p95_ms"]
        if (reported_admission_p95 is None) != (extracted_admission_p95 is None) or (
            reported_admission_p95 is not None
            and extracted_admission_p95 is not None
            and not _close(float(reported_admission_p95), extracted_admission_p95)
        ):
            raise ValueError(f"{path} admission extraction disagrees with summary")
        decision = result.get("decision")
        inclusion = {
            "repeat_block_id": key[0],
            "arm_key": key[1],
            "artifact_directory": str(path.relative_to(results_root)),
            "required_artifact_files_complete": True,
            "included": True,
            "inclusion_basis": (
                "manifest_identity_and_complete_failure_inclusive_artifact"
            ),
            "decision_status": (
                decision.get("status") if isinstance(decision, Mapping) else None
            ),
            "decision_passed": (
                decision.get("passed") if isinstance(decision, Mapping) else None
            ),
            "exposure_diagnostics": _exposure_diagnostics(result),
            "legacy_intermediate_truncation_normalized_workflow_count": (
                normalization_audit["normalized_workflow_count"]
            ),
        }
        inclusion_audit.append(inclusion)
        cell_data[key] = {
            "path": path,
            "requests": requests,
            "workflows": workflows,
            "sessions": sessions,
            "actions": actions,
            "summary": summary,
            "actual_victim_count": actual_victims,
            "actual_reclaimed_blocks": reclaimed_blocks,
            "victim_accounting_source": victim_source,
            "action_contrast": _action_contrast_summary(
                actions, arm_role=role_by_arm[key[1]]
            ),
            "descriptive_metrics": descriptive_metrics,
            "bootstrap_input": _bootstrap_input(
                key[0], summary, workflow_jct_ms, admission_wait_ms, actual_victims,
            ),
        }

    arm_summaries: dict[str, Any] = {}
    bootstrap_rows: dict[str, list[dict[str, Any]]] = {}
    reclaimed_rows: dict[str, list[dict[str, Any]]] = {}
    for role in role_order:
        arm_key = roles[role]
        ordered = [cell_data[(block_id, arm_key)] for block_id in block_ids]
        pooled_requests = _namespace_request_ids(
            [row for cell in ordered for row in cell["requests"]]
        )
        pooled_workflows = [row for cell in ordered for row in cell["workflows"]]
        pooled_sessions = [row for cell in ordered for row in cell["sessions"]]
        pooled_summary = summarize_workflow_baseline(
            pooled_requests, pooled_workflows, pooled_sessions, slo_jct_ms=slo_jct_ms,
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
        pooled_actions: list[dict[str, Any]] = []
        for block_id, cell in zip(block_ids, ordered, strict=True):
            for index, row in enumerate(cell["actions"]):
                raw_id, _ = _action_value(row, "action_id", "attempt_id")
                local_id = (
                    str(raw_id)
                    if raw_id is not _MISSING and str(raw_id)
                    else f"row-{index}"
                )
                pooled_actions.append({**row, "action_id": f"{block_id}::{local_id}"})
        pooled_descriptive = _aggregate_descriptive_metrics(
            [
                (block_id, cell["descriptive_metrics"])
                for block_id, cell in zip(block_ids, ordered, strict=True)
            ]
        )
        arm_summaries[arm_key] = {
            "role": role,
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
            "action_level_criticality_contrast": _action_contrast_summary(
                pooled_actions, arm_role=role
            ),
            "action_level_controller_exposure": (
                _action_controller_exposure_summary(pooled_actions)
            ),
            "descriptive_metrics": pooled_descriptive,
            "repeat_blocks": [
                {
                    "repeat_block_id": block_id,
                    "artifact_directory": str(cell["path"].relative_to(results_root)),
                    "victim_accounting_source": cell["victim_accounting_source"],
                    "point_metrics": _point_metrics(
                        cell["summary"],
                        actual_victim_count=cell["actual_victim_count"],
                        actual_reclaimed_blocks=cell["actual_reclaimed_blocks"],
                        victim_unit=victim_unit,
                    ),
                    "action_level_criticality_contrast": cell["action_contrast"],
                    "action_level_controller_exposure": (
                        _action_controller_exposure_summary(cell["actions"])
                    ),
                    "descriptive_metrics": cell["descriptive_metrics"],
                }
                for block_id, cell in zip(block_ids, ordered, strict=True)
            ],
        }

    aware_arm = roles["aware"]
    comparisons: dict[str, Any] = {}
    for role in role_order[1:]:
        comparator = roles[role]
        paired = paired_cluster_bootstrap(
            bootstrap_rows[aware_arm],
            bootstrap_rows[comparator],
            draws=draws,
            seed=seed,
        )
        paired["metrics"][
            "actual_reclaimed_blocks"
        ] = _paired_reclaimed_blocks_bootstrap(
            reclaimed_rows[aware_arm],
            reclaimed_rows[comparator],
            draws=draws,
            seed=seed,
        )
        _annotate_paired_metrics(paired)
        comparisons[f"{aware_arm}_vs_{comparator}"] = {
            "candidate_role": "aware",
            "candidate_arm_key": aware_arm,
            "comparator_role": role,
            "comparator_arm_key": comparator,
            "paired_bootstrap": paired,
            "favorable_pair_counts": _favorable_pair_counts(
                [cell_data[(block_id, aware_arm)] for block_id in block_ids],
                [cell_data[(block_id, comparator)] for block_id in block_ids],
                favorable_directions=FAVORABLE_DIRECTIONS,
            ),
            "descriptive_point_contrasts": _descriptive_point_contrasts(
                arm_summaries[aware_arm]["descriptive_metrics"],
                arm_summaries[comparator]["descriptive_metrics"],
            ),
        }

    treatment_role = str(
        manifest.get("criticality_treatment_role")
        or (
            "criticality_blind"
            if "criticality_blind" in roles
            else "capacity_matched_blind"
            if "capacity_matched_blind" in roles
            else role_order[1]
        )
    )
    if treatment_role not in roles or treatment_role == "aware":
        raise ValueError("criticality_treatment_role must name a comparator arm")
    treatment_arm = roles[treatment_role]
    return {
        "schema_version": str(manifest.get("summary_schema_version") or SCHEMA_VERSION),
        "matrix_id": matrix_id,
        "matrix_manifest": str(matrix_manifest_path),
        "matrix_manifest_sha256": _sha256(matrix_manifest_path),
        "results_root": str(results_root),
        "repeat_block_ids": block_ids,
        "arm_roles": roles,
        "arm_role_order": list(role_order),
        "slo_jct_ms": slo_jct_ms,
        "bootstrap": {"draws": draws, "seed": seed},
        "uncertainty_interpretation": _uncertainty_interpretation(block_ids),
        "failure_inclusive": True,
        "inclusion_policy": {
            "required_files": list(REQUIRED_CELL_FILES),
            "complete_manifest_cells_included": True,
            "decision_passed_used_as_gate": False,
            "exposure_used_as_gate": False,
        },
        "computed_token_interpretation": {
            "directional_success_requirement": None,
            "analysis_role": "descriptive_compute_cost",
            "endpoint_inclusion_gate": False,
        },
        "descriptive_metric_policy": {
            "analysis_role": "mechanism_and_serving_diagnostics",
            "validity_gate": False,
            "endpoint_inclusion_gate": False,
            "missing_telemetry_handling": (
                "report per-metric coverage without excluding an endpoint cell"
            ),
        },
        "legacy_intermediate_truncation_normalization": {
            "policy_id": "d2_summary_only_intermediate_length_v1",
            "eligible_matrix_ids": sorted(LEGACY_INTERMEDIATE_TRUNCATION_MATRIX_IDS),
            "eligible_repeat_block_id": "D2",
            "terminal_node": FINAL_REPORT_NODE,
            "activation_conditions": [
                "raw workflow outcome is truncated",
                "no request failure, timeout, or cancellation",
                "one final_report_generation request finishes with stop and a nonempty final report",
                "at least one truncated request exists and every truncated node is known and non-final",
                "execution terminal is between workflow submit and frozen deadline",
            ],
            "normalization_effect": (
                "restore completed, valid, workflow terminal, workflow drain, session observation end, and request drain in summary memory"
            ),
            "raw_artifacts_modified": False,
            "enabled_cell_count": sum(
                bool(row["enabled"]) for row in normalization_audits
            ),
            "candidate_workflow_count": sum(
                int(row["candidate_workflow_count"]) for row in normalization_audits
            ),
            "normalized_workflow_count": sum(
                int(row["normalized_workflow_count"]) for row in normalization_audits
            ),
            "normalized_session_count": sum(
                int(row["normalized_session_count"]) for row in normalization_audits
            ),
            "request_drain_update_count": sum(
                int(row["request_drain_update_count"]) for row in normalization_audits
            ),
            "cells": normalization_audits,
        },
        "victim_accounting_unit": victim_unit,
        "cell_inclusion_audit": sorted(
            inclusion_audit, key=lambda row: (row["repeat_block_id"], row["arm_key"]),
        ),
        "incomplete_artifact_attempts": incomplete_attempts,
        "arms": arm_summaries,
        "comparisons": comparisons,
        "criticality_treatment_evidence": {
            "aware_arm_key": roles["aware"],
            "treatment_role": treatment_role,
            "criticality_blind_arm_key": treatment_arm,
            "endpoint_comparison_key": (f"{roles['aware']}_vs_{treatment_arm}"),
            "aware_action_contrast": arm_summaries[roles["aware"]][
                "action_level_criticality_contrast"
            ],
            "blind_action_contrast": arm_summaries[treatment_arm][
                "action_level_criticality_contrast"
            ],
            "exposure_is_diagnostic_only": True,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--matrix-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = args.output.resolve()
    summary = aggregate_matrix(args.results_root, args.matrix_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
