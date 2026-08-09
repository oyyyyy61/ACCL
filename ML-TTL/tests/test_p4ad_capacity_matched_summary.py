from __future__ import annotations

import json
from pathlib import Path

from ml_ttl import p4ad_capacity_matched_summary as p4ad


def _write_manifest(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "workload_profile": "p4ad-heldout-four-way-branching-exposure-v1-c512",
                "branches_per_workflow": 4,
                "top_k": 1,
                "arm_roles": {
                    "aware": "aware-arm",
                    "capacity_matched_blind": "blind-arm",
                },
            }
        ),
        encoding="utf-8",
    )


def test_aggregate_reuses_p4ac_payload_and_adds_p4ad_identity(
    tmp_path: Path, monkeypatch
) -> None:
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(manifest_path)
    results_root = tmp_path / "results"
    results_root.mkdir()
    arms = {
        "aware": {
            "point_metrics": {
                "endpoints": {"failure_inclusive_mean_jct_ms": 10.0},
                "admission_wait_ms": {"p95_ms": 2.0},
                "recomputation": {"computed_tokens": 3},
                "victim_accounting": {"actual_victim_count": 1},
            },
            "descriptive_metrics": {
                "computed_tokens_by_path": {"critical": 2, "off_critical": 1},
                "gpu": {"gpu_seconds_per_workflow": 0.5},
                "workflow_stage_times": {"branch_ms": 4.0},
                "actual_victim_mapping": [{"lease_id": "lease-1"}],
            },
        },
        "capacity_matched": {"point_metrics": {}, "descriptive_metrics": {}},
    }
    p4ac_payload = {
        "schema_version": "ml_ttl_p4ac_capacity_matched_canary_summary_v1",
        "arms": arms,
        "treatment_evidence": {"treatment_applied": True},
        "aware_vs_capacity_matched": {"point_contrasts": {}},
    }
    calls: list[tuple[Path, Path]] = []

    def fake_aggregate(root: Path, manifest: Path):
        calls.append((root, manifest))
        return p4ac_payload

    monkeypatch.setattr(p4ad.p4ac, "aggregate_canary", fake_aggregate)

    summary = p4ad.aggregate_canary(results_root, manifest_path)

    assert calls == [(results_root, manifest_path)]
    assert summary["schema_version"] == p4ad.SCHEMA_VERSION
    assert summary["workload_profile"].startswith("p4ad-heldout")
    assert summary["branches_per_workflow"] == 4
    assert summary["top_k"] == 1
    assert summary["arm_roles"] == {
        "aware": "aware-arm",
        "capacity_matched_blind": "blind-arm",
    }
    assert summary["arms"] is arms
    assert summary["treatment_evidence"] == {"treatment_applied": True}
    assert "aware_vs_capacity_matched" in summary


def test_main_keeps_p4ac_cli_and_writes_enriched_summary(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    results_root = tmp_path / "results"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "nested" / "summary.json"
    expected = {
        "schema_version": p4ad.SCHEMA_VERSION,
        "workload_profile": "profile",
        "branches_per_workflow": 4,
        "top_k": 1,
        "arm_roles": {"aware": "aware", "capacity_matched_blind": "blind"},
        "treatment_evidence": {"treatment_applied": False},
        "arms": {"aware": {"point_metrics": {}, "descriptive_metrics": {}}},
    }
    observed: list[tuple[Path, Path]] = []

    def fake_aggregate(root: Path, manifest: Path):
        observed.append((root, manifest))
        return expected

    monkeypatch.setattr(p4ad, "aggregate_canary", fake_aggregate)

    exit_code = p4ad.main(
        [
            "--results-root",
            str(results_root),
            "--matrix-manifest",
            str(manifest_path),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert observed == [(results_root, manifest_path)]
    assert json.loads(output.read_text(encoding="utf-8")) == expected
    report = json.loads(capsys.readouterr().out)
    assert report["output"] == str(output.resolve())
    assert report["treatment_applied"] is False
    assert len(report["sha256"]) == 64
