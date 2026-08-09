from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml_ttl.p4z_offline_selection_oracle import (
    ACCL_ARM,
    MATRIX_ID,
    NO_EPISODE_STATUS,
    analyze_oracle,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _candidate_request(
    program_id: str,
    turn_index: int,
    benefit: float,
    *,
    child: bool = False,
    request_id: str | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "scheduler_request_id": request_id or f"request-{program_id}-{turn_index}",
        "program_id": program_id,
        "turn_index": turn_index,
        "prefix_benefit_ms": benefit,
    }
    if child:
        row.update(
            {
                "prior_kv_outcome": "reused",
                "prior_kv_evicted": False,
                "cached_prompt_tokens": 64,
                "first_admission_mono": 2.0,
            }
        )
    return row


def _subset(lease_ids: list[str], reclaimed: int, *, flip: bool = True) -> dict:
    return {
        "lease_ids": lease_ids,
        "counterfactual": {
            "kv_admission_flip": flip,
            "marginal_reclaimable_blocks": reclaimed,
        },
    }


def _fixture_root(root: Path) -> Path:
    candidate_specs = {
        "lease-winner": ("program-winner", 10.0),
        "lease-fanout": ("program-supervisor", 30.0),
        "lease-pruned-after": ("program-pruned-after", 5.0),
        "lease-pruned-a": ("program-pruned-a", 20.0),
        "lease-pruned-b": ("program-pruned-b", 21.0),
    }
    for block_index in range(1, 7):
        block_id = f"B{block_index}"
        cell = root / f"fixture_{ACCL_ARM}__{block_id}"
        cell.mkdir()
        victim_accounting: dict[str, object] = {
            "action_count": 0,
            "action_ids": [],
            "actual_victim_count": 0,
            "actual_reclaimed_blocks": 0,
        }
        target = None
        observations: list[dict[str, object]] = []
        requests: list[dict[str, object]] = []
        coordinators: list[dict[str, object]] = []
        if block_id == "B1":
            victim_accounting = {
                "action_count": 1,
                "action_ids": ["attempt-B1"],
                "actual_victim_count": 1,
                "actual_reclaimed_blocks": 6,
            }
            lineage = {
                lease_id: {
                    "program_id": program_id,
                    "source_turn_index": 0,
                    "expected_child_turn_index": 1,
                }
                for lease_id, (program_id, _) in candidate_specs.items()
            }
            target = {
                "attempt_id": "attempt-B1",
                "request_id": "incoming-B1",
                "decision_time": 1.0,
                "candidate_lease_ids": list(candidate_specs),
                "lease_program_turn": lineage,
                "winner_program_ids": ["program-winner"],
                "pruned_program_ids": [
                    "program-pruned-after",
                    "program-pruned-a",
                    "program-pruned-b",
                ],
                "winner_candidate_lease_ids": ["lease-winner"],
                "fanout_join_candidate_lease_ids": ["lease-fanout"],
                "required_reclaim_blocks": 5,
                "revocation_applied": True,
                "runtime_selected_lease_ids": ["lease-pruned-after"],
                "revoked_lease_ids": ["lease-pruned-after"],
            }
            subsets = [
                _subset(["lease-winner"], 6),
                _subset(["lease-fanout"], 6),
                _subset(["lease-pruned-after"], 6),
                _subset(["lease-pruned-a"], 6),
                _subset(["lease-pruned-b"], 6),
                _subset(["lease-pruned-a", "lease-pruned-b"], 6),
                _subset(["lease-pruned-a"], 0, flip=False),
            ]
            observations = [
                {
                    "actual_outcome": "admitted",
                    "probe": {
                        "attempt_id": "attempt-B1",
                        "request_id": "incoming-B1",
                        "lease_ids": list(candidate_specs),
                        "required_reclaim_blocks": 5,
                        "subset_enumeration_complete": True,
                        "subset_counterfactuals": subsets,
                    },
                }
            ]
            for lease_id, (program_id, benefit) in candidate_specs.items():
                requests.append(_candidate_request(program_id, 0, benefit))
                if lease_id in {
                    "lease-winner",
                    "lease-fanout",
                    "lease-pruned-after",
                }:
                    requests.append(
                        _candidate_request(
                            program_id,
                            1,
                            benefit + 1.0,
                            child=True,
                            request_id=(
                                "incoming-B1"
                                if lease_id == "lease-pruned-after"
                                else None
                            ),
                        )
                    )
            coordinators = [
                {
                    "selected_program_ids": ["program-winner"],
                    "branches": [
                        {"program_id": "program-winner"},
                        {"program_id": "program-pruned-after"},
                        {"program_id": "program-pruned-a"},
                        {"program_id": "program-pruned-b"},
                    ],
                }
            ]
        _write_json(
            cell / "result.json",
            {
                "matrix_id": MATRIX_ID,
                "arm_key": ACCL_ARM,
                "repeat_block_id": block_id,
                "coordinators": coordinators,
                "decision": {
                    "victim_accounting": victim_accounting,
                    "target_probe": target,
                },
            },
        )
        _write_json(
            cell / "scheduler_snapshot.json",
            {"continuum_hard_admission_observations": observations},
        )
        _write_jsonl(cell / "requests.jsonl", requests)
    return root


def test_oracle_counts_realized_reuse_and_excludes_no_episode_blocks(
    tmp_path: Path,
) -> None:
    result = analyze_oracle(_fixture_root(tmp_path))

    assert result["summary"]["episode_denominator"] == 1
    assert result["summary"]["no_eligible_episode_count"] == 5
    b1 = result["blocks"][0]
    b5 = result["blocks"][4]
    assert b5["status"] == NO_EPISODE_STATUS
    assert b5["included_in_episode_denominator"] is False
    assert b1["runtime_selection"]["posterior_loss_ms"] == 5.0
    assert b1["runtime_selection"]["post_outcome_labels"] == [
        "pruned_after_reused_child"
    ]
    assert b1["oracle_selection"]["lease_ids"] == ["lease-pruned-a"]
    assert b1["oracle_selection"]["posterior_loss_ms"] == 0.0
    assert b1["selection_regret_ms"] == 5.0
    assert b1["feasible_subset_count"] == 6


def test_oracle_rejects_duplicate_candidate_source_mapping(tmp_path: Path) -> None:
    root = _fixture_root(tmp_path)
    requests_path = root / f"fixture_{ACCL_ARM}__B1" / "requests.jsonl"
    with requests_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_candidate_request("program-winner", 0, 10.0)) + "\n")

    with pytest.raises(ValueError, match="maps to 2 source rows"):
        analyze_oracle(root)
