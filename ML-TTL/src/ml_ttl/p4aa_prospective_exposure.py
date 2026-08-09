"""Offline mainline-exposure audit for one P4aa prospective cell."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "ml_ttl_p4aa_prospective_exposure_v1"
MAINLINE_EXPOSURE_OBSERVED = "MAINLINE_EXPOSURE_OBSERVED"
NO_MAINLINE_EXPOSURE = "NO_MAINLINE_EXPOSURE"
EXPOSURE_AUDIT_INCOMPLETE = "EXPOSURE_AUDIT_INCOMPLETE"
FANOUT_JOIN_PENDING = "fanout_join_pending"
SELECTIVE_RELEASE_REASON = "admission_episode_selective_revocation"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise TypeError(f"{path}:{line_number} must contain a JSON object")
        rows.append(value)
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(value: object, field: str) -> list[Mapping[str, Any]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence")
    rows = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise TypeError(f"{field}[{index}] must be a mapping")
        rows.append(row)
    return rows


def _ids(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return []
    return sorted({str(item) for item in value if str(item)})


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _request_time(row: Mapping[str, Any]) -> float | None:
    for field in ("scheduler_add_request_mono", "submit_mono"):
        value = _finite(row.get(field))
        if value is not None:
            return value
    return None


def _first_admission_time(row: Mapping[str, Any]) -> float | None:
    return _finite(row.get("first_admission_mono"))


def _applied_observations(snapshot: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    applied = []
    for observation in _rows(
        snapshot.get("continuum_hard_admission_observations") or (),
        "continuum_hard_admission_observations",
    ):
        probe = observation.get("probe")
        if not isinstance(probe, Mapping):
            continue
        if probe.get("revocation_applied") is True or _ids(
            probe.get("revoked_lease_ids")
        ):
            applied.append(observation)
    return sorted(
        applied,
        key=lambda row: (
            _finite((row.get("probe") or {}).get("decision_time")) or math.inf,
            str((row.get("probe") or {}).get("attempt_id") or ""),
        ),
    )


def _lease_lineage(
    lease_events: Sequence[Mapping[str, Any]],
    candidate_ids: Sequence[str],
    *,
    run_id: str | None,
    phase: str | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    mapping: dict[str, dict[str, Any]] = {}
    ambiguous: list[str] = []
    for lease_id in candidate_ids:
        lineages = {
            (
                str(event.get("workflow_id") or ""),
                event.get("source_turn_index"),
                event.get("expected_child_turn_index"),
            )
            for event in lease_events
            if event.get("event_type") == "acquired"
            and str(event.get("lease_id") or "") == lease_id
            and (run_id is None or event.get("run_id") == run_id)
            and (phase is None or event.get("phase") == phase)
        }
        valid = {
            (program_id, source_turn, child_turn)
            for program_id, source_turn, child_turn in lineages
            if program_id
            and isinstance(source_turn, int)
            and not isinstance(source_turn, bool)
            and isinstance(child_turn, int)
            and not isinstance(child_turn, bool)
        }
        if len(valid) != 1:
            ambiguous.append(lease_id)
            continue
        program_id, source_turn, child_turn = next(iter(valid))
        mapping[lease_id] = {
            "program_id": program_id,
            "source_turn_index": source_turn,
            "expected_child_turn_index": child_turn,
        }
    return mapping, sorted(ambiguous)


def _release_acknowledgements(
    lease_events: Sequence[Mapping[str, Any]],
    revoked_ids: Sequence[str],
    *,
    decision_time: float,
    run_id: str | None,
    phase: str | None,
) -> dict[str, dict[str, Any]]:
    acknowledgements: dict[str, dict[str, Any]] = {}
    for lease_id in revoked_ids:
        matches = [
            event
            for event in lease_events
            if event.get("event_type") == "terminal"
            and str(event.get("lease_id") or "") == lease_id
            and event.get("reason") == SELECTIVE_RELEASE_REASON
            and event.get("terminal_status") == "cancelled"
            and (run_id is None or event.get("run_id") == run_id)
            and (phase is None or event.get("phase") == phase)
            and (_finite(event.get("timestamp")) or -math.inf) >= decision_time
        ]
        times = sorted(
            {
                timestamp
                for event in matches
                if (timestamp := _finite(event.get("timestamp"))) is not None
            }
        )
        operation_ids = sorted(
            {str(event.get("operation_id") or "") for event in matches} - {""}
        )
        acknowledgements[lease_id] = {
            "acknowledged": bool(times),
            "ack_mono": times[0] if times else None,
            "operation_ids": operation_ids,
            "reason": SELECTIVE_RELEASE_REASON if times else None,
        }
    return acknowledgements


def _topology(
    coordinators: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str], bool]:
    branches: set[str] = set()
    winners: set[str] = set()
    complete = bool(coordinators)
    for coordinator in coordinators:
        coordinator_branches = {
            str(row.get("program_id") or "")
            for row in _rows(coordinator.get("branches") or (), "coordinator.branches")
        } - {""}
        coordinator_winners = set(_ids(coordinator.get("selected_program_ids")))
        branches.update(coordinator_branches)
        winners.update(coordinator_winners)
        complete = complete and bool(coordinator_branches) and bool(coordinator_winners)
        complete = complete and coordinator_winners <= coordinator_branches
    return branches, winners, complete


def _source_wait_class(
    requests: Sequence[Mapping[str, Any]], lineage: Mapping[str, Any]
) -> str | None:
    matches = [
        row
        for row in requests
        if row.get("program_id") == lineage["program_id"]
        and row.get("turn_index") == lineage["source_turn_index"]
    ]
    if len(matches) != 1:
        return None
    return (
        str(
            matches[0].get(
                "produced_dependency_wait_class",
                matches[0].get("dependency_wait_class"),
            )
            or ""
        )
        or None
    )


def _future_children(
    requests: Sequence[Mapping[str, Any]],
    lineage: Mapping[str, Any],
    *,
    decision_time: float,
) -> tuple[list[Mapping[str, Any]], bool]:
    matching = [
        row
        for row in requests
        if row.get("program_id") == lineage["program_id"]
        and row.get("turn_index") == lineage["expected_child_turn_index"]
    ]
    admission_evidence_complete = all("first_admission_mono" in row for row in matching)
    future = [
        row
        for row in matching
        if (timestamp := _first_admission_time(row)) is not None
        and timestamp > decision_time
    ]
    return sorted(
        future, key=lambda row: _first_admission_time(row) or math.inf
    ), admission_evidence_complete


def _dead_union_counterfactual(
    probe: Mapping[str, Any], dead_ids: Sequence[str]
) -> tuple[dict[str, Any] | None, int]:
    target = set(dead_ids)
    matches = [
        row
        for row in _rows(
            probe.get("subset_counterfactuals") or (), "probe.subset_counterfactuals"
        )
        if set(_ids(row.get("lease_ids"))) == target
    ]
    if len(matches) != 1:
        return None, len(matches)
    counterfactual = matches[0].get("counterfactual")
    if not isinstance(counterfactual, Mapping):
        return None, len(matches)
    return dict(counterfactual), len(matches)


def _audit_action(
    observation: Mapping[str, Any],
    *,
    lease_events: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    branches: set[str],
    winners: set[str],
    topology_complete: bool,
    run_id: str | None,
    phase: str | None,
) -> dict[str, Any]:
    probe = observation.get("probe")
    if not isinstance(probe, Mapping):
        raise TypeError("applied observation probe must be a mapping")
    action_id = str(probe.get("attempt_id") or "")
    decision_time = _finite(probe.get("decision_time"))
    candidate_ids = _ids(probe.get("lease_ids"))
    revoked_ids = _ids(probe.get("revoked_lease_ids"))
    lineage, ambiguous_ids = _lease_lineage(
        lease_events,
        candidate_ids,
        run_id=run_id,
        phase=phase,
    )
    pruned = branches - winners
    wait_classes = {
        lease_id: _source_wait_class(requests, value)
        for lease_id, value in lineage.items()
    }
    children: dict[str, list[Mapping[str, Any]]] = {}
    child_admission_evidence_complete = True
    if decision_time is not None:
        for lease_id, value in lineage.items():
            child_rows, admission_evidence_complete = _future_children(
                requests, value, decision_time=decision_time
            )
            children[lease_id] = child_rows
            child_admission_evidence_complete = (
                child_admission_evidence_complete and admission_evidence_complete
            )

    dead_ids = sorted(
        lease_id
        for lease_id, value in lineage.items()
        if value["program_id"] in pruned and not children.get(lease_id)
    )
    live_off_critical_ids = sorted(
        lease_id
        for lease_id, value in lineage.items()
        if value["program_id"] in pruned and bool(children.get(lease_id))
    )
    critical_ids = sorted(
        lease_id
        for lease_id, value in lineage.items()
        if value["program_id"] in winners
        or wait_classes.get(lease_id) == FANOUT_JOIN_PENDING
    )

    dead_counterfactual, dead_counterfactual_count = (
        _dead_union_counterfactual(probe, dead_ids) if dead_ids else (None, 0)
    )
    dead_counterfactual_exact = not dead_ids or dead_counterfactual_count == 1
    dead_only_insufficient = not dead_ids or bool(
        dead_counterfactual is not None
        and dead_counterfactual.get("kv_admission_flip") is False
    )
    acknowledgements = (
        _release_acknowledgements(
            lease_events,
            revoked_ids,
            decision_time=decision_time,
            run_id=run_id,
            phase=phase,
        )
        if decision_time is not None
        else {}
    )

    recompute_evidence: list[dict[str, Any]] = []
    for lease_id in live_off_critical_ids:
        acknowledgement = acknowledgements.get(lease_id) or {}
        ack_mono = _finite(acknowledgement.get("ack_mono"))
        if (
            lease_id not in revoked_ids
            or acknowledgement.get("acknowledged") is not True
        ):
            continue
        for child in children.get(lease_id, []):
            child_mono = _first_admission_time(child)
            computed = child.get("computed_prompt_tokens")
            if (
                child_mono is not None
                and ack_mono is not None
                and child_mono >= ack_mono
                and child.get("prior_kv_evicted") is True
                and isinstance(computed, int)
                and not isinstance(computed, bool)
                and computed > 0
            ):
                recompute_evidence.append(
                    {
                        "lease_id": lease_id,
                        "program_id": lineage[lease_id]["program_id"],
                        "expected_child_turn_index": lineage[lease_id][
                            "expected_child_turn_index"
                        ],
                        "release_ack_mono": ack_mono,
                        "child_request_id": child.get("request_id"),
                        "child_scheduler_add_mono": _request_time(child),
                        "child_first_admission_mono": child_mono,
                        "prior_kv_evicted": True,
                        "computed_prompt_tokens": computed,
                    }
                )
                break

    recomputed_ids = sorted({row["lease_id"] for row in recompute_evidence})
    simultaneous_critical_ids = sorted(set(critical_ids) - set(recomputed_ids))
    protected_critical_ids = sorted(set(critical_ids) - set(revoked_ids))
    released_critical_ids = sorted(set(critical_ids) & set(revoked_ids))
    all_candidates_mapped = bool(candidate_ids) and set(lineage) == set(candidate_ids)
    audit_complete = bool(
        action_id
        and decision_time is not None
        and topology_complete
        and probe.get("subset_enumeration_complete") is True
        and all_candidates_mapped
        and child_admission_evidence_complete
        and (not dead_ids or dead_counterfactual_count == 1)
    )
    checks = {
        "audit_lineage_complete": audit_complete,
        "hindsight_dead_candidate_present": bool(dead_ids),
        "dead_union_counterfactual_exact": dead_counterfactual_exact,
        "dead_candidates_cannot_flip_admission": dead_only_insufficient,
        "released_low_value_live_recompute_observed": bool(recomputed_ids),
        "winner_or_fan_in_candidate_simultaneous": bool(simultaneous_critical_ids),
        "at_least_one_critical_candidate_protected": bool(protected_critical_ids),
    }
    meets_mainline_exposure = audit_complete and all(
        checks[name]
        for name in (
            "dead_union_counterfactual_exact",
            "dead_candidates_cannot_flip_admission",
            "released_low_value_live_recompute_observed",
            "winner_or_fan_in_candidate_simultaneous",
        )
    )
    reasons = []
    if not audit_complete:
        reasons.append("action_lineage_incomplete")
    if dead_ids and dead_counterfactual_count != 1:
        reasons.append("dead_union_counterfactual_not_unique")
    elif not dead_only_insufficient:
        reasons.append("dead_candidates_can_flip_admission")
    if not recomputed_ids:
        reasons.append("no_released_low_value_live_recompute")
    if not simultaneous_critical_ids:
        reasons.append("no_simultaneous_winner_or_fan_in_candidate")

    required_reclaim = probe.get("required_reclaim_blocks")
    return {
        "action_id": action_id,
        "decision_mono": decision_time,
        "actual_outcome": observation.get("actual_outcome"),
        "prediction_consistent": observation.get("prediction_consistent"),
        "candidate_lease_ids": candidate_ids,
        "revoked_lease_ids": revoked_ids,
        "lease_lineage": lineage,
        "ambiguous_or_missing_lineage_lease_ids": ambiguous_ids,
        "candidate_wait_classes": wait_classes,
        "hindsight_dead_lease_ids": dead_ids,
        "low_value_live_lease_ids": live_off_critical_ids,
        "winner_or_fan_in_critical_lease_ids": critical_ids,
        "simultaneous_critical_lease_ids": simultaneous_critical_ids,
        "protected_critical_lease_ids": protected_critical_ids,
        "released_critical_lease_ids": released_critical_ids,
        "required_reclaim_blocks": required_reclaim,
        "dead_union_counterfactual": dead_counterfactual,
        "dead_union_counterfactual_match_count": dead_counterfactual_count,
        "dead_union_marginal_reclaimable_blocks": (
            0
            if not dead_ids
            else dead_counterfactual.get("marginal_reclaimable_blocks")
            if dead_counterfactual is not None
            else None
        ),
        "release_acknowledgements": acknowledgements,
        "low_value_live_recompute_evidence": recompute_evidence,
        "checks": checks,
        "audit_complete": audit_complete,
        "meets_mainline_exposure": meets_mainline_exposure,
        "nonqualifying_reasons": [] if meets_mainline_exposure else reasons,
    }


def audit_exposure(
    snapshot: Mapping[str, Any],
    requests: Sequence[Mapping[str, Any]],
    coordinators: Sequence[Mapping[str, Any]],
    *,
    run_id: str | None = None,
    phase: str | None = None,
) -> dict[str, Any]:
    """Audit all applied actions without changing cell validity or endpoint data."""

    lease_events = _rows(
        snapshot.get("continuum_hard_lease_events") or (),
        "continuum_hard_lease_events",
    )
    branches, winners, topology_complete = _topology(coordinators)
    actions = [
        _audit_action(
            observation,
            lease_events=lease_events,
            requests=requests,
            branches=branches,
            winners=winners,
            topology_complete=topology_complete,
            run_id=run_id,
            phase=phase,
        )
        for observation in _applied_observations(snapshot)
    ]
    qualifying = [row for row in actions if row["meets_mainline_exposure"]]
    incomplete = [row for row in actions if not row["audit_complete"]]
    if qualifying:
        status = MAINLINE_EXPOSURE_OBSERVED
    elif incomplete:
        status = EXPOSURE_AUDIT_INCOMPLETE
    else:
        status = NO_MAINLINE_EXPOSURE
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "offline_diagnostic_only": True,
        "affects_cell_validity": False,
        "scan_scope": "all_applied_hard_admission_actions",
        "lineage_contract": {
            "dead": (
                "eventual pruned branch with no exact expected-child admission after "
                "the action decision; a queued child admitted later remains live; "
                "an empty dead set has zero reclaim and cannot flip admission"
            ),
            "low_value_live_recompute": (
                "eventual pruned branch with an exact child admitted after a selective "
                "release; child reports prior_kv_evicted and positive "
                "computed_prompt_tokens"
            ),
            "critical": "eventual winner branch or fanout_join_pending lease",
            "simultaneous": "all three exposure conditions hold in one action",
        },
        "run_id": run_id,
        "phase": phase,
        "applied_action_count": len(actions),
        "auditable_action_count": sum(row["audit_complete"] for row in actions),
        "qualifying_action_count": len(qualifying),
        "qualifying_action_ids": [row["action_id"] for row in qualifying],
        "actions": actions,
    }


def audit_cell(cell_dir: Path) -> dict[str, Any]:
    result_path = cell_dir / "result.json"
    snapshot_path = cell_dir / "scheduler_snapshot.json"
    requests_path = cell_dir / "requests.jsonl"
    for path in (result_path, snapshot_path, requests_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing cell artifact: {path}")
    result = _load_json(result_path)
    snapshot = _load_json(snapshot_path)
    requests = _load_jsonl(requests_path)
    coordinators = _rows(result.get("coordinators") or (), "result.coordinators")
    audit = audit_exposure(
        snapshot,
        requests,
        coordinators,
        run_id=str(result.get("run_id") or "") or None,
        phase=str(result.get("phase") or "") or None,
    )
    audit.update(
        {
            "cell_dir": str(cell_dir.resolve()),
            "identity": {
                key: result.get(key)
                for key in (
                    "matrix_id",
                    "repeat_block_id",
                    "arm_key",
                    "mode",
                    "run_id",
                    "phase",
                )
            },
            "source_artifacts": {
                path.name: {"path": str(path.resolve()), "sha256": _sha256(path)}
                for path in (result_path, snapshot_path, requests_path)
            },
        }
    )
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    payload = audit_cell(args.cell_dir)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
