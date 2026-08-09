"""Summarize a bounded two-arm capacity-matched criticality canary."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_ttl.p4ab_branching_pressure_summary import (
    REQUIRED_CELL_FILES,
    _aggregate_descriptive_metrics,
    _descriptive_cell_metrics,
    _descriptive_point_contrasts,
    _validate_rows,
    _victim_accounting,
)
from ml_ttl.p4z_baseline_matrix_summary import (
    _load_json,
    _load_jsonl,
    _mapping,
    _nonempty_string,
    _point_metrics,
    _sha256,
    _validate_identity,
)
from ml_ttl.p4z_workflow_metrics import summarize_workflow_baseline

SCHEMA_VERSION = "ml_ttl_p4ac_capacity_matched_canary_summary_v1"
DEVELOPMENT_SCHEMA = "ml_ttl_p4z_development_block_v1"
CAPACITY_ARM_FRAGMENT = "criticality_capacity_matched"


def _number_at(payload: Mapping[str, Any], path: Sequence[str]) -> float:
    value: object = payload
    for key in path:
        value = _mapping(value, ".".join(path)).get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{'.'.join(path)} must be numeric")
    return float(value)


def _point_contrasts(
    aware: Mapping[str, Any], treatment: Mapping[str, Any]
) -> dict[str, Any]:
    metrics = {
        "failure_inclusive_mean_jct_ms": (
            ("workflows", "failure_inclusive_jct_ms_mean"),
            "lower",
        ),
        "failure_inclusive_p95_jct_ms": (
            ("workflows", "failure_inclusive_jct_ms_p95"),
            "lower",
        ),
        "throughput_workflows_per_s": (("throughput_workflows_per_s",), "higher"),
        "slo_goodput_workflows_per_s": (
            ("slo", "goodput_workflows_per_s"),
            "higher",
        ),
        "admission_wait_p95_ms": (("admission_wait_ms", "all", "p95_ms"), "lower"),
        "all_computed_tokens": (
            ("recomputation", "computed_prompt_tokens_observed"),
            None,
        ),
        "continuation_computed_tokens": (
            ("recomputation", "continuation_computed_prompt_tokens_observed"),
            None,
        ),
        "compute_amplification": (
            ("recomputation", "compute_amplification", "ratio"),
            None,
        ),
        "actual_victim_count": (
            ("victim_accounting", "actual_victim_count"),
            None,
        ),
        "actual_reclaimed_blocks": (
            ("victim_accounting", "actual_reclaimed_blocks"),
            None,
        ),
    }
    contrasts: dict[str, Any] = {}
    for name, (path, direction) in metrics.items():
        aware_value = _number_at(aware, path)
        treatment_value = _number_at(treatment, path)
        difference = aware_value - treatment_value
        relative_change = (
            None
            if treatment_value == 0.0
            else 100.0 * difference / abs(treatment_value)
        )
        if direction == "lower":
            favorable_improvement = -relative_change if relative_change is not None else None
        elif direction == "higher":
            favorable_improvement = relative_change
        else:
            favorable_improvement = None
        contrasts[name] = {
            "aware": aware_value,
            "capacity_matched": treatment_value,
            "aware_minus_capacity_matched": difference,
            "aware_relative_change_percent": relative_change,
            "favorable_direction": direction,
            "aware_favorable_improvement_percent": favorable_improvement,
        }
    return contrasts


def _treatment_summary(
    actions: Sequence[Mapping[str, Any]],
    *,
    tolerance_blocks: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        delta = int(action.get("criticality_blind_capacity_block_delta", 0))
        aware_ids = sorted(
            str(value)
            for value in action.get("criticality_aware_shadow_subset_lease_ids") or ()
        )
        selected_ids = sorted(
            str(value) for value in action.get("selected_subset_lease_ids") or ()
        )
        forced = action.get("criticality_blind_forced_alternative") is True
        victim_contrast = action.get("criticality_blind_victim_contrast") is True
        tuple_contrast = (
            action.get("criticality_blind_critical_tuple_contrast") is True
        )
        capacity_match = action.get("criticality_blind_capacity_match") is True
        if not capacity_match or abs(delta) > tolerance_blocks:
            raise ValueError(f"action {index} violates the capacity matching contract")
        if forced and (
            aware_ids == selected_ids or not victim_contrast or not tuple_contrast
        ):
            raise ValueError(f"action {index} has an invalid forced alternative")
        if not forced and aware_ids != selected_ids:
            raise ValueError(f"action {index} changed identity without intervention")
        rows.append(
            {
                "action_id": str(action.get("action_id") or f"row-{index}"),
                "required_reclaim_blocks": int(
                    action.get("required_reclaim_blocks", 0)
                ),
                "candidate_count": int(action.get("candidate_count", 0)),
                "actual_victim_count": int(
                    action.get("owner_victim_generation_count", 0)
                ),
                "aware_reclaimed_blocks": int(
                    action.get("criticality_aware_shadow_reclaimable_blocks", 0)
                ),
                "selected_reclaimed_blocks": int(
                    action.get("actual_reclaimed_blocks", 0)
                ),
                "capacity_block_delta": delta,
                "alternative_candidate_count": int(
                    action.get("criticality_blind_alternative_candidate_count", 0)
                ),
                "forced_alternative": forced,
                "victim_identity_contrast": victim_contrast,
                "critical_tuple_contrast": tuple_contrast,
                "aware_lease_ids": aware_ids,
                "selected_lease_ids": selected_ids,
                "aware_tuple": action.get("criticality_aware_shadow_subset"),
                "selected_tuple": action.get("criticality_blind_selected_subset"),
            }
        )
    forced_count = sum(row["forced_alternative"] for row in rows)
    victim_contrast_count = sum(row["victim_identity_contrast"] for row in rows)
    tuple_contrast_count = sum(row["critical_tuple_contrast"] for row in rows)
    return {
        "action_count": len(rows),
        "capacity_match_count": len(rows),
        "forced_alternative_count": forced_count,
        "victim_identity_contrast_count": victim_contrast_count,
        "critical_tuple_contrast_count": tuple_contrast_count,
        "max_absolute_capacity_block_delta": max(
            (abs(row["capacity_block_delta"]) for row in rows), default=0
        ),
        "tolerance_blocks": tolerance_blocks,
        "treatment_applied": forced_count > 0
        and victim_contrast_count > 0
        and tuple_contrast_count > 0,
        "actions": rows,
    }


def _discover_cells(
    results_root: Path,
    manifest: Mapping[str, Any],
) -> tuple[dict[str, tuple[Mapping[str, Any], Path]], list[dict[str, Any]]]:
    matrix_id = _nonempty_string(manifest.get("matrix_id"), "matrix_id")
    expected = {
        _nonempty_string(cell.get("arm_key"), "cell.arm_key"): cell
        for raw in manifest.get("cells") or ()
        for cell in (_mapping(raw, "cell"),)
    }
    discovered: dict[str, tuple[Mapping[str, Any], Path]] = {}
    incomplete: list[dict[str, Any]] = []
    for path in sorted(results_root.iterdir()):
        if not path.is_dir() or not (path / "result.json").is_file():
            continue
        result = _load_json(path / "result.json")
        if result.get("matrix_id") != matrix_id:
            continue
        arm_key = str(result.get("arm_key") or "")
        cell = expected.get(arm_key)
        if cell is None:
            continue
        missing = [name for name in REQUIRED_CELL_FILES if not (path / name).is_file()]
        if missing:
            incomplete.append(
                {"artifact_directory": path.name, "arm_key": arm_key, "missing": missing}
            )
            continue
        _validate_identity(
            result,
            cell,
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
        if arm_key in discovered:
            raise ValueError(f"multiple complete artifacts for {arm_key}")
        discovered[arm_key] = (cell, path)
    missing_arms = sorted(set(expected) - set(discovered))
    if missing_arms:
        raise ValueError(f"missing complete artifacts for {missing_arms}")
    return discovered, incomplete


def aggregate_canary(results_root: Path, manifest_path: Path) -> dict[str, Any]:
    results_root = results_root.resolve()
    manifest_path = manifest_path.resolve()
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != DEVELOPMENT_SCHEMA:
        raise ValueError("capacity-matched canary requires a development manifest")
    cells = [_mapping(row, "cell") for row in manifest.get("cells") or ()]
    if len(cells) != 2 or int(manifest.get("planned_repeat_count", -1)) != 1:
        raise ValueError("capacity-matched canary requires one matched two-arm block")
    aware_cells = [cell for cell in cells if CAPACITY_ARM_FRAGMENT not in cell["arm_key"]]
    treatment_cells = [
        cell for cell in cells if CAPACITY_ARM_FRAGMENT in cell["arm_key"]
    ]
    if len(aware_cells) != 1 or len(treatment_cells) != 1:
        raise ValueError("cannot identify aware and capacity-matched arms")
    contract = _mapping(
        manifest.get("capacity_matching_contract"), "capacity_matching_contract"
    )
    tolerance = int(contract.get("max_absolute_reclaimed_block_delta", -1))
    if tolerance < 0:
        raise ValueError("capacity matching tolerance must be nonnegative")
    discovered, incomplete = _discover_cells(results_root, manifest)
    victim_contract = _mapping(manifest.get("victim_accounting"), "victim_accounting")
    victim_unit = _nonempty_string(
        victim_contract.get("primary_actual_victim_count_unit"),
        "victim_accounting.primary_actual_victim_count_unit",
    )
    slo_jct_ms = float(manifest["slo_jct_ms"])

    arms: dict[str, Any] = {}
    raw_actions: dict[str, list[Mapping[str, Any]]] = {}
    for role, cell in (("aware", aware_cells[0]), ("capacity_matched", treatment_cells[0])):
        arm_key = str(cell["arm_key"])
        expected, path = discovered[arm_key]
        requests = _load_jsonl(path / "requests.jsonl")
        workflows = _load_jsonl(path / "workflows.jsonl")
        sessions = _load_jsonl(path / "sessions.jsonl")
        actions = _load_jsonl(path / "actions.jsonl")
        _validate_rows(requests, expected, path=path, kind="request")
        _validate_rows(workflows, expected, path=path, kind="workflow")
        _validate_rows(sessions, expected, path=path, kind="session")
        _validate_rows(actions, expected, path=path, kind="action", optional_identity=True)
        result = _load_json(path / "result.json")
        actual_victims, reclaimed_blocks, victim_source = _victim_accounting(
            result,
            actions,
            expected_unit=victim_unit,
            path=path,
        )
        summary = summarize_workflow_baseline(
            requests, workflows, sessions, slo_jct_ms=slo_jct_ms
        )
        descriptive_cell = _descriptive_cell_metrics(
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
        descriptive = _aggregate_descriptive_metrics(
            [(str(cell["repeat_block_id"]), descriptive_cell)]
        )
        arms[role] = {
            "arm_key": arm_key,
            "mode": cell["mode"],
            "artifact_directory": str(path.relative_to(results_root)),
            "decision_status": (result.get("decision") or {}).get("status"),
            "decision_passed": (result.get("decision") or {}).get("passed"),
            "victim_accounting_source": victim_source,
            "point_metrics": _point_metrics(
                summary,
                actual_victim_count=actual_victims,
                actual_reclaimed_blocks=reclaimed_blocks,
                victim_unit=victim_unit,
            ),
            "descriptive_metrics": descriptive,
        }
        raw_actions[role] = actions

    treatment = _treatment_summary(
        raw_actions["capacity_matched"], tolerance_blocks=tolerance
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "matrix_id": manifest["matrix_id"],
        "matrix_manifest": str(manifest_path),
        "matrix_manifest_sha256": _sha256(manifest_path),
        "results_root": str(results_root),
        "study_role": manifest.get("study_role"),
        "failure_inclusive": True,
        "statistical_scope": (
            "single bounded development block; point estimates only; no confidence "
            "interval or paper-level endpoint claim"
        ),
        "capacity_matching_contract": contract,
        "treatment_evidence": treatment,
        "arms": arms,
        "aware_vs_capacity_matched": {
            "point_contrasts": _point_contrasts(
                arms["aware"]["point_metrics"],
                arms["capacity_matched"]["point_metrics"],
            ),
            "descriptive_point_contrasts": _descriptive_point_contrasts(
                arms["aware"]["descriptive_metrics"],
                arms["capacity_matched"]["descriptive_metrics"],
            ),
        },
        "incomplete_artifact_attempts": incomplete,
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
    summary = aggregate_canary(args.results_root, args.matrix_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "sha256": _sha256(output),
                "treatment_applied": summary["treatment_evidence"]["treatment_applied"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
