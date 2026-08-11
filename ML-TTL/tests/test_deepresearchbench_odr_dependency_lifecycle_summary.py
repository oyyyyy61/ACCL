from __future__ import annotations

import json
from pathlib import Path

from ml_ttl import deepresearchbench_odr_dependency_lifecycle_summary as summary


def test_summary_adapter_preserves_semantic_roles(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "arm_roles": {
                    "current": "current-arm",
                    "lifecycle": "lifecycle-arm",
                },
                "arm_role_order": ["current", "lifecycle"],
                "criticality_treatment_role": "lifecycle",
            }
        ),
        encoding="utf-8",
    )
    observed = {}

    def fake_aggregate(_results_root, compatible_path):
        compatible = json.loads(compatible_path.read_text(encoding="utf-8"))
        observed.update(compatible)
        return {
            "matrix_id": "m1",
            "repeat_block_ids": ["M1A", "M1B"],
            "arms": {
                "current-arm": {"role": "current"},
                "lifecycle-arm": {"role": "aware"},
            },
            "comparisons": {
                "lifecycle-arm_vs_current-arm": {
                    "candidate_role": "aware",
                    "comparator_role": "current",
                }
            },
            "criticality_treatment_evidence": {},
        }

    monkeypatch.setattr(summary.base, "aggregate_matrix", fake_aggregate)
    result = summary.aggregate_matrix(tmp_path / "results", manifest_path)

    assert observed["arm_roles"] == {
        "aware": "lifecycle-arm",
        "current": "current-arm",
    }
    assert observed["arm_role_order"] == ["aware", "current"]
    assert result["arm_roles"] == {
        "current": "current-arm",
        "lifecycle": "lifecycle-arm",
    }
    assert result["arms"]["lifecycle-arm"]["role"] == "lifecycle"
    comparison = result["comparisons"]["lifecycle-arm_vs_current-arm"]
    assert comparison["candidate_role"] == "lifecycle"
    assert comparison["comparator_role"] == "current"
    assert result["analysis_role_adapter"]["protocol_or_cell_identity_changed"] is False
