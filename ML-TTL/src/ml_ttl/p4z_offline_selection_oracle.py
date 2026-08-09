"""Run the bounded post-outcome selection oracle on repaired P4z v4 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "ml_ttl_p4z_offline_selection_oracle_v1"
ANALYSIS_ID = "p4z_v4_offline_selection_oracle_20260806"
MATRIX_ID = "p4z_three_arm_c768_b1_b6_v4"
ACCL_ARM = "accl_v5_action_c768"
EXPECTED_BLOCK_IDS = tuple(f"B{index}" for index in range(1, 7))
NO_EPISODE_STATUS = "NO_ELIGIBLE_PRESSURE_EPISODE"
ELIGIBLE_STATUS = "ELIGIBLE_SELECTION_EPISODE"

CLAIM_BOUNDARY = (
    "This is a post-outcome offline diagnostic over frozen ACCL artifacts.",
    "The oracle adds no GPU arm and cannot revise the completed P4z v4 estimand.",
    "Counterfactual JCT, recomputation, throughput, and SLO goodput are not "
    "identified by this selection-only analysis.",
)

ORACLE_CONTRACT = {
    "eligible_episode": (
        "an ACCL cell with one applied action and one pressure target"
    ),
    "feasible_subset": "counterfactual.kv_admission_flip is true",
    "posterior_loss_ms": (
        "sum of source prefix_benefit_ms for released candidates whose unique "
        "expected child was observed after the action with prior_kv_outcome=reused"
    ),
    "post_outcome_labels": [
        "winner",
        "fanout_join",
        "pruned_after_reused_child",
        "pruned_no_child",
    ],
    "selection_order": [
        "posterior_loss_ms",
        "reclaimed_overshoot_blocks",
        "lease_count",
        "canonical_lease_id_tuple",
    ],
    "reclaimed_overshoot_blocks": (
        "marginal_reclaimable_blocks minus required_reclaim_blocks"
    ),
    "selection_regret_ms": ("runtime posterior_loss_ms minus oracle posterior_loss_ms"),
    "selection_headroom_ms": "equal to selection_regret_ms",
    "no_episode_handling": (
        f"emit {NO_EPISODE_STATUS} and exclude the block from the episode denominator"
    ),
}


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


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping")
    return value


def _sequence(value: object, field: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    values = tuple(_string(item, f"{field}[]") for item in _sequence(value, field))
    if len(values) != len(set(values)):
        raise ValueError(f"{field} must contain unique values")
    return values


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _finite_nonnegative(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{field} must be finite and non-negative")
    return number


def discover_accl_cells(repaired_view_root: Path) -> dict[str, Path]:
    """Resolve exactly one repaired-view ACCL cell for each v4 repeat block."""

    if not repaired_view_root.is_dir():
        raise FileNotFoundError(f"repaired view does not exist: {repaired_view_root}")
    cells: dict[str, Path] = {}
    for path in sorted(repaired_view_root.iterdir()):
        result_path = path / "result.json"
        if not path.is_dir() or not result_path.is_file():
            continue
        result = _load_json(result_path)
        if result.get("matrix_id") != MATRIX_ID or result.get("arm_key") != ACCL_ARM:
            continue
        block_id = _string(
            result.get("repeat_block_id"), f"{result_path}.repeat_block_id"
        )
        if block_id not in EXPECTED_BLOCK_IDS or not path.name.endswith(
            f"__{block_id}"
        ):
            raise ValueError(f"{path} has an invalid v4 repeat-block identity")
        if block_id in cells:
            raise ValueError(
                f"multiple ACCL artifact directories resolve to {block_id}"
            )
        missing = [
            name
            for name in ("result.json", "scheduler_snapshot.json", "requests.jsonl")
            if not (path / name).is_file()
        ]
        if missing:
            raise ValueError(f"{path} is missing {missing}")
        cells[block_id] = path
    missing_blocks = sorted(set(EXPECTED_BLOCK_IDS) - set(cells))
    if missing_blocks:
        raise ValueError(f"missing repaired-view ACCL blocks: {missing_blocks}")
    return cells


def _coordinator_labels(
    result: Mapping[str, Any], field: str
) -> tuple[set[str], set[str]]:
    coordinators = _sequence(result.get("coordinators"), f"{field}.coordinators")
    winner_program_ids: set[str] = set()
    branch_program_ids: set[str] = set()
    for index, raw in enumerate(coordinators):
        coordinator = _mapping(raw, f"{field}.coordinators[{index}]")
        winners = _string_tuple(
            coordinator.get("selected_program_ids"),
            f"{field}.coordinators[{index}].selected_program_ids",
        )
        branches = _sequence(
            coordinator.get("branches"), f"{field}.coordinators[{index}].branches"
        )
        local_branches = {
            _string(
                _mapping(branch, f"{field}.coordinators[{index}].branches[]").get(
                    "program_id"
                ),
                f"{field}.coordinators[{index}].branches[].program_id",
            )
            for branch in branches
        }
        if not set(winners) <= local_branches:
            raise ValueError(f"{field}.coordinators[{index}] winners are not branches")
        if branch_program_ids & local_branches:
            raise ValueError(f"{field} contains duplicate branch program IDs")
        branch_program_ids.update(local_branches)
        winner_program_ids.update(winners)
    return winner_program_ids, branch_program_ids - winner_program_ids


def _candidate_rows(
    target: Mapping[str, Any],
    result: Mapping[str, Any],
    requests: Sequence[Mapping[str, Any]],
    field: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    decision_time = _finite_nonnegative(
        target.get("decision_time"), f"{field}.decision_time"
    )
    candidate_ids = _string_tuple(
        target.get("candidate_lease_ids"), f"{field}.candidate_lease_ids"
    )
    mapping = _mapping(target.get("lease_program_turn"), f"{field}.lease_program_turn")
    if set(mapping) != set(candidate_ids):
        raise ValueError(f"{field}.lease_program_turn does not exactly map candidates")

    winner_programs, pruned_programs = _coordinator_labels(result, field)
    target_winners = set(
        _string_tuple(target.get("winner_program_ids"), f"{field}.winner_program_ids")
    )
    target_pruned = set(
        _string_tuple(target.get("pruned_program_ids"), f"{field}.pruned_program_ids")
    )
    if target_winners != winner_programs or target_pruned != pruned_programs:
        raise ValueError(f"{field} target labels disagree with coordinator outcomes")

    winner_lease_ids = set(
        _string_tuple(
            target.get("winner_candidate_lease_ids"),
            f"{field}.winner_candidate_lease_ids",
        )
    )
    fanout_lease_ids = set(
        _string_tuple(
            target.get("fanout_join_candidate_lease_ids"),
            f"{field}.fanout_join_candidate_lease_ids",
        )
    )
    if not winner_lease_ids <= set(candidate_ids) or not fanout_lease_ids <= set(
        candidate_ids
    ):
        raise ValueError(f"{field} outcome labels contain non-candidates")
    if winner_lease_ids & fanout_lease_ids:
        raise ValueError(f"{field} winner and fanout labels overlap")

    candidate_rows: list[dict[str, Any]] = []
    candidate_index: dict[str, dict[str, Any]] = {}
    for lease_id in sorted(candidate_ids):
        lineage = _mapping(mapping[lease_id], f"{field}.lease_program_turn[{lease_id}]")
        program_id = _string(
            lineage.get("program_id"),
            f"{field}.lease_program_turn[{lease_id}].program_id",
        )
        source_turn = _nonnegative_int(
            lineage.get("source_turn_index"),
            f"{field}.lease_program_turn[{lease_id}].source_turn_index",
        )
        expected_child_turn = _nonnegative_int(
            lineage.get("expected_child_turn_index"),
            f"{field}.lease_program_turn[{lease_id}].expected_child_turn_index",
        )
        source_rows = [
            row
            for row in requests
            if row.get("program_id") == program_id
            and row.get("turn_index") == source_turn
        ]
        if len(source_rows) != 1:
            raise ValueError(
                f"{field} candidate {lease_id} maps to {len(source_rows)} source rows"
            )
        prefix_benefit_ms = _finite_nonnegative(
            source_rows[0].get("prefix_benefit_ms"),
            f"{field} candidate {lease_id}.prefix_benefit_ms",
        )
        child_rows = [
            row
            for row in requests
            if row.get("program_id") == program_id
            and row.get("turn_index") == expected_child_turn
        ]
        if len(child_rows) > 1:
            raise ValueError(
                f"{field} candidate {lease_id} maps to {len(child_rows)} "
                "expected child rows"
            )
        if lease_id in winner_lease_ids:
            label = "winner"
            if program_id not in winner_programs:
                raise ValueError(
                    f"{field} winner candidate {lease_id} has inconsistent labels"
                )
        elif lease_id in fanout_lease_ids:
            label = "fanout_join"
        else:
            if program_id not in pruned_programs:
                raise ValueError(
                    f"{field} pruned candidate {lease_id} has inconsistent labels"
                )
            label = "pruned_after_reused_child" if child_rows else "pruned_no_child"
        if not child_rows and label != "pruned_no_child":
            raise ValueError(
                f"{field} protected candidate {lease_id} has no expected child"
            )
        child = child_rows[0] if child_rows else None
        child_admission = None
        if child is not None:
            child_admission = _finite_nonnegative(
                child.get("first_admission_mono"),
                f"{field} candidate {lease_id}.expected_child.first_admission_mono",
            )
            cached_prompt_tokens = _nonnegative_int(
                child.get("cached_prompt_tokens"),
                f"{field} candidate {lease_id}.expected_child.cached_prompt_tokens",
            )
            if (
                child.get("prior_kv_outcome") != "reused"
                or child.get("prior_kv_evicted") is not False
                or cached_prompt_tokens == 0
                or child_admission <= decision_time
            ):
                raise ValueError(
                    f"{field} candidate {lease_id} lacks post-action "
                    "realized reuse evidence"
                )
        row = {
            "lease_id": lease_id,
            "program_id": program_id,
            "source_turn_index": source_turn,
            "expected_child_turn_index": expected_child_turn,
            "expected_child_request_id": (
                _string(
                    child.get("scheduler_request_id"),
                    f"{field} candidate {lease_id}.expected_child.scheduler_request_id",
                )
                if child is not None
                else None
            ),
            "expected_child_prior_kv_outcome": (
                child.get("prior_kv_outcome") if child is not None else None
            ),
            "expected_child_prior_kv_evicted": (
                child.get("prior_kv_evicted") if child is not None else None
            ),
            "action_to_child_admission_ms": (
                (child_admission - decision_time) * 1000.0
                if child_admission is not None
                else None
            ),
            "post_outcome_label": label,
            "prefix_benefit_ms": prefix_benefit_ms,
            "protected_by_oracle_loss": child is not None,
        }
        candidate_rows.append(row)
        candidate_index[lease_id] = row
    return candidate_rows, candidate_index


def _target_observation(
    snapshot: Mapping[str, Any],
    target_request_id: str,
    target_attempt_id: str,
    field: str,
) -> Mapping[str, Any]:
    observations = _sequence(
        snapshot.get("continuum_hard_admission_observations"),
        f"{field}.continuum_hard_admission_observations",
    )
    matches = []
    for index, raw in enumerate(observations):
        observation = _mapping(raw, f"{field}.observation[{index}]")
        probe = _mapping(
            observation.get("probe"), f"{field}.observation[{index}].probe"
        )
        if (
            probe.get("request_id") == target_request_id
            and probe.get("attempt_id") == target_attempt_id
        ):
            matches.append(observation)
    if len(matches) != 1:
        raise ValueError(f"{field} target action maps to {len(matches)} observations")
    return matches[0]


def _subset_row(
    raw: Mapping[str, Any],
    candidate_index: Mapping[str, Mapping[str, Any]],
    required_reclaim_blocks: int,
    field: str,
) -> dict[str, Any]:
    lease_ids = tuple(sorted(_string_tuple(raw.get("lease_ids"), f"{field}.lease_ids")))
    if not lease_ids:
        raise ValueError(f"{field}.lease_ids must not be empty")
    if not set(lease_ids) <= set(candidate_index):
        raise ValueError(f"{field} contains a non-candidate lease")
    counterfactual = _mapping(raw.get("counterfactual"), f"{field}.counterfactual")
    reclaimed_blocks = _nonnegative_int(
        counterfactual.get("marginal_reclaimable_blocks"),
        f"{field}.counterfactual.marginal_reclaimable_blocks",
    )
    overshoot = reclaimed_blocks - required_reclaim_blocks
    if overshoot < 0:
        raise ValueError(f"{field} has negative reclaimed-block overshoot")
    selected_candidates = [candidate_index[lease_id] for lease_id in lease_ids]
    loss = math.fsum(
        float(candidate["prefix_benefit_ms"])
        for candidate in selected_candidates
        if candidate["protected_by_oracle_loss"] is True
    )
    return {
        "lease_ids": list(lease_ids),
        "program_ids": sorted(
            _string(candidate["program_id"], f"{field}.program_id")
            for candidate in selected_candidates
        ),
        "post_outcome_labels": [
            _string(candidate["post_outcome_label"], f"{field}.post_outcome_label")
            for candidate in selected_candidates
        ],
        "posterior_loss_ms": loss,
        "marginal_reclaimable_blocks": reclaimed_blocks,
        "required_reclaim_blocks": required_reclaim_blocks,
        "reclaimed_overshoot_blocks": overshoot,
        "lease_count": len(lease_ids),
    }


def _selection_key(row: Mapping[str, Any]) -> tuple[float, int, int, tuple[str, ...]]:
    return (
        float(row["posterior_loss_ms"]),
        int(row["reclaimed_overshoot_blocks"]),
        int(row["lease_count"]),
        tuple(str(value) for value in row["lease_ids"]),
    )


def _no_episode_block(
    block_id: str,
    path: Path,
    repaired_view_root: Path,
    input_hashes: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "repeat_block_id": block_id,
        "status": NO_EPISODE_STATUS,
        "included_in_episode_denominator": False,
        "artifact_directory": str(path.relative_to(repaired_view_root)),
        "artifact_real_directory": str(path.resolve()),
        "input_sha256": dict(input_hashes),
        "reason": "the ACCL cell recorded no applied action and no pressure target",
    }


def analyze_cell(path: Path, repaired_view_root: Path) -> dict[str, Any]:
    result_path = path / "result.json"
    snapshot_path = path / "scheduler_snapshot.json"
    requests_path = path / "requests.jsonl"
    result = _load_json(result_path)
    snapshot = _load_json(snapshot_path)
    requests = _load_jsonl(requests_path)
    block_id = _string(result.get("repeat_block_id"), f"{result_path}.repeat_block_id")
    field = f"{path.name}/{block_id}"
    decision = _mapping(result.get("decision"), f"{field}.decision")
    victim = _mapping(
        decision.get("victim_accounting"), f"{field}.decision.victim_accounting"
    )
    action_count = _nonnegative_int(
        victim.get("action_count"), f"{field}.victim_accounting.action_count"
    )
    actual_victim_count = _nonnegative_int(
        victim.get("actual_victim_count"),
        f"{field}.victim_accounting.actual_victim_count",
    )
    actual_reclaimed_blocks = _nonnegative_int(
        victim.get("actual_reclaimed_blocks"),
        f"{field}.victim_accounting.actual_reclaimed_blocks",
    )
    target_raw = decision.get("target_probe")
    input_hashes = {
        "result.json": _sha256(result_path),
        "scheduler_snapshot.json": _sha256(snapshot_path),
        "requests.jsonl": _sha256(requests_path),
    }
    if target_raw is None:
        if action_count or actual_victim_count or actual_reclaimed_blocks:
            raise ValueError(f"{field} has action accounting without a pressure target")
        return _no_episode_block(block_id, path, repaired_view_root, input_hashes)
    target = _mapping(target_raw, f"{field}.decision.target_probe")
    if action_count != 1 or target.get("revocation_applied") is not True:
        raise ValueError(f"{field} pressure target must map to one applied action")
    target_attempt_id = _string(target.get("attempt_id"), f"{field}.target.attempt_id")
    action_ids = _string_tuple(
        victim.get("action_ids"), f"{field}.victim_accounting.action_ids"
    )
    if action_ids != (target_attempt_id,):
        raise ValueError(
            f"{field} pressure target does not uniquely map to action accounting"
        )

    candidate_rows, candidate_index = _candidate_rows(target, result, requests, field)
    target_request_id = _string(target.get("request_id"), f"{field}.target.request_id")
    observation = _target_observation(
        snapshot, target_request_id, target_attempt_id, field
    )
    probe = _mapping(observation.get("probe"), f"{field}.target_observation.probe")
    if probe.get("subset_enumeration_complete") is not True:
        raise ValueError(f"{field} target subset enumeration is incomplete")
    probe_candidate_ids = set(
        _string_tuple(
            probe.get("lease_ids"), f"{field}.target_observation.probe.lease_ids"
        )
    )
    if probe_candidate_ids != set(candidate_index):
        raise ValueError(
            f"{field} target observation candidate set disagrees with result"
        )

    required_reclaim_blocks = _nonnegative_int(
        target.get("required_reclaim_blocks"), f"{field}.required_reclaim_blocks"
    )
    if probe.get("required_reclaim_blocks") != required_reclaim_blocks:
        raise ValueError(
            f"{field} target and observation reclaim requirements disagree"
        )
    subset_rows: list[dict[str, Any]] = []
    subset_keys: set[tuple[str, ...]] = set()
    for index, raw in enumerate(
        _sequence(
            probe.get("subset_counterfactuals"), f"{field}.subset_counterfactuals"
        )
    ):
        subset = _mapping(raw, f"{field}.subset_counterfactuals[{index}]")
        counterfactual = _mapping(
            subset.get("counterfactual"),
            f"{field}.subset_counterfactuals[{index}].counterfactual",
        )
        if counterfactual.get("kv_admission_flip") is not True:
            continue
        row = _subset_row(
            subset,
            candidate_index,
            required_reclaim_blocks,
            f"{field}.subset_counterfactuals[{index}]",
        )
        subset_key = tuple(row["lease_ids"])
        if subset_key in subset_keys:
            raise ValueError(f"{field} contains duplicate feasible subsets")
        subset_keys.add(subset_key)
        subset_rows.append(row)
    if not subset_rows:
        raise ValueError(f"{field} has no admission-flipping subset")

    runtime_lease_ids = tuple(
        sorted(
            _string_tuple(
                target.get("runtime_selected_lease_ids"),
                f"{field}.runtime_selected_lease_ids",
            )
        )
    )
    runtime_matches = [
        row for row in subset_rows if tuple(row["lease_ids"]) == runtime_lease_ids
    ]
    if len(runtime_matches) != 1:
        raise ValueError(f"{field} runtime selection is not one feasible subset")
    runtime = runtime_matches[0]
    if actual_victim_count != len(runtime_lease_ids):
        raise ValueError(
            f"{field} runtime selection disagrees with actual victim count"
        )
    if actual_reclaimed_blocks != int(runtime["marginal_reclaimable_blocks"]):
        raise ValueError(
            f"{field} runtime selection disagrees with actual reclaimed blocks"
        )
    revoked_ids = tuple(
        sorted(
            _string_tuple(target.get("revoked_lease_ids"), f"{field}.revoked_lease_ids")
        )
    )
    if revoked_ids != runtime_lease_ids:
        raise ValueError(f"{field} runtime selection disagrees with revoked leases")

    oracle = min(subset_rows, key=_selection_key)
    runtime_loss = float(runtime["posterior_loss_ms"])
    oracle_loss = float(oracle["posterior_loss_ms"])
    regret = runtime_loss - oracle_loss
    if regret < -1e-9:
        raise ValueError(f"{field} oracle loss exceeds runtime loss")
    regret = max(0.0, regret)
    oracle_ids = set(str(value) for value in oracle["lease_ids"])
    runtime_ids = set(runtime_lease_ids)
    for row in subset_rows:
        ids = set(str(value) for value in row["lease_ids"])
        row["is_runtime_selection"] = ids == runtime_ids
        row["is_oracle_selection"] = ids == oracle_ids
    subset_rows.sort(key=_selection_key)
    return {
        "repeat_block_id": block_id,
        "status": ELIGIBLE_STATUS,
        "included_in_episode_denominator": True,
        "artifact_directory": str(path.relative_to(repaired_view_root)),
        "artifact_real_directory": str(path.resolve()),
        "input_sha256": input_hashes,
        "target_request_id": target_request_id,
        "required_reclaim_blocks": required_reclaim_blocks,
        "candidate_count": len(candidate_rows),
        "candidates": candidate_rows,
        "feasible_subset_count": len(subset_rows),
        "zero_posterior_loss_feasible_subset_count": sum(
            float(row["posterior_loss_ms"]) == 0.0 for row in subset_rows
        ),
        "runtime_selection": dict(runtime),
        "oracle_selection": dict(oracle),
        "counterfactual_victim_lease_ids": list(oracle["lease_ids"]),
        "counterfactual_victim_program_ids": list(oracle["program_ids"]),
        "oracle_differs_from_runtime": tuple(oracle["lease_ids"]) != runtime_lease_ids,
        "selection_regret_ms": regret,
        "selection_headroom_ms": regret,
        "feasible_subsets": subset_rows,
    }


def _selected_label_counts(
    blocks: Sequence[Mapping[str, Any]], key: str
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for block in blocks:
        if block.get("status") != ELIGIBLE_STATUS:
            continue
        selection = _mapping(block.get(key), f"block.{key}")
        counts.update(str(value) for value in selection.get("post_outcome_labels", ()))
    return {
        label: counts.get(label, 0)
        for label in (
            "winner",
            "fanout_join",
            "pruned_after_reused_child",
            "pruned_no_child",
        )
    }


def _candidate_label_counts(blocks: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for block in blocks:
        if block.get("status") != ELIGIBLE_STATUS:
            continue
        for candidate in _sequence(block.get("candidates"), "block.candidates"):
            row = _mapping(candidate, "block.candidates[]")
            counts.update([str(row["post_outcome_label"])])
    return {
        label: counts.get(label, 0)
        for label in (
            "winner",
            "fanout_join",
            "pruned_after_reused_child",
            "pruned_no_child",
        )
    }


def analyze_oracle(repaired_view_root: Path) -> dict[str, Any]:
    repaired_view_root = repaired_view_root.resolve()
    cells = discover_accl_cells(repaired_view_root)
    blocks = [
        analyze_cell(cells[block_id], repaired_view_root)
        for block_id in EXPECTED_BLOCK_IDS
    ]
    eligible = [block for block in blocks if block["status"] == ELIGIBLE_STATUS]
    no_episode = [block for block in blocks if block["status"] == NO_EPISODE_STATUS]
    runtime_loss = math.fsum(
        float(block["runtime_selection"]["posterior_loss_ms"]) for block in eligible
    )
    oracle_loss = math.fsum(
        float(block["oracle_selection"]["posterior_loss_ms"]) for block in eligible
    )
    regret = math.fsum(float(block["selection_regret_ms"]) for block in eligible)
    candidate_label_counts = _candidate_label_counts(blocks)
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_id": ANALYSIS_ID,
        "created_at": datetime.now(UTC).isoformat(),
        "matrix_id": MATRIX_ID,
        "arm_key": ACCL_ARM,
        "repaired_view_root": str(repaired_view_root),
        "analysis_source": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__)),
        },
        "contract": ORACLE_CONTRACT,
        "claim_boundary": list(CLAIM_BOUNDARY),
        "blocks": blocks,
        "summary": {
            "block_count": len(blocks),
            "eligible_episode_count": len(eligible),
            "no_eligible_episode_count": len(no_episode),
            "no_eligible_repeat_block_ids": [
                str(block["repeat_block_id"]) for block in no_episode
            ],
            "episode_denominator": len(eligible),
            "feasible_subset_count": sum(
                int(block["feasible_subset_count"]) for block in eligible
            ),
            "zero_posterior_loss_feasible_subset_count": sum(
                int(block["zero_posterior_loss_feasible_subset_count"])
                for block in eligible
            ),
            "runtime_selected_victim_count": sum(
                int(block["runtime_selection"]["lease_count"]) for block in eligible
            ),
            "oracle_selected_victim_count": sum(
                int(block["oracle_selection"]["lease_count"]) for block in eligible
            ),
            "candidate_post_outcome_label_counts": candidate_label_counts,
            "post_action_realized_reuse_candidate_count": sum(
                candidate_label_counts[label]
                for label in (
                    "winner",
                    "fanout_join",
                    "pruned_after_reused_child",
                )
            ),
            "runtime_selected_label_counts": _selected_label_counts(
                blocks, "runtime_selection"
            ),
            "oracle_selected_label_counts": _selected_label_counts(
                blocks, "oracle_selection"
            ),
            "runtime_posterior_loss_ms": runtime_loss,
            "oracle_posterior_loss_ms": oracle_loss,
            "selection_regret_ms": regret,
            "selection_headroom_ms": regret,
            "positive_regret_episode_count": sum(
                float(block["selection_regret_ms"]) > 0.0 for block in eligible
            ),
            "zero_regret_episode_count": sum(
                float(block["selection_regret_ms"]) == 0.0 for block in eligible
            ),
            "conclusion": (
                "NO_OBSERVED_SELECTION_REGRET"
                if eligible and regret == 0.0
                else "POSITIVE_OBSERVED_SELECTION_REGRET"
                if eligible
                else "NO_ELIGIBLE_SELECTION_EPISODES"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repaired-view-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error("--output already exists; pass --overwrite to replace it")
    payload = analyze_oracle(args.repaired_view_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _sha256(args.output),
                "summary": payload["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
