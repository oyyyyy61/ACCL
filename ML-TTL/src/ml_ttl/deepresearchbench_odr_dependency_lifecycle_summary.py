"""Summarize M1 while preserving its semantic current/lifecycle role names."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from ml_ttl import p4ab_branching_pressure_summary as base
from ml_ttl import p4v_odr_accl_canary as p4v


def aggregate_matrix(results_root: Path, matrix_manifest: Path) -> dict[str, Any]:
    """Adapt M1 role labels to the generic paired-summary implementation."""

    manifest_path = matrix_manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    roles = dict(manifest.get("arm_roles") or {})
    if set(roles) != {"current", "lifecycle"}:
        raise ValueError("M1 summary requires current and lifecycle arm roles")
    if manifest.get("criticality_treatment_role") != "lifecycle":
        raise ValueError("M1 lifecycle treatment role drifted")

    compatible = {
        **manifest,
        "arm_roles": {
            "aware": roles["lifecycle"],
            "current": roles["current"],
        },
        "arm_role_order": ["aware", "current"],
        "criticality_treatment_role": "current",
    }
    with tempfile.TemporaryDirectory(prefix="m1-lifecycle-summary-") as temp_dir:
        compatible_path = Path(temp_dir) / "matrix_manifest.json"
        compatible_path.write_text(
            json.dumps(compatible, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        summary = base.aggregate_matrix(results_root, compatible_path)

    summary["matrix_manifest"] = str(manifest_path)
    summary["matrix_manifest_sha256"] = base._sha256(manifest_path)
    summary["arm_roles"] = roles
    summary["arm_role_order"] = list(manifest["arm_role_order"])
    for arm_key, arm in summary["arms"].items():
        arm["role"] = "lifecycle" if arm_key == roles["lifecycle"] else "current"
    for comparison in summary["comparisons"].values():
        comparison["candidate_role"] = "lifecycle"
        comparison["comparator_role"] = "current"
    evidence = summary.get("criticality_treatment_evidence")
    if isinstance(evidence, dict):
        evidence["applicable_to_dependency_lifecycle_question"] = False
    summary["analysis_role_adapter"] = {
        "generic_candidate_alias": "aware",
        "semantic_candidate_role": "lifecycle",
        "generic_comparator_alias": "current",
        "semantic_comparator_role": "current",
        "protocol_or_cell_identity_changed": False,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--matrix-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = aggregate_matrix(args.results_root, args.matrix_manifest)
    if args.output.exists():
        parser.error("--output must not already exist")
    p4v._write_json(args.output, summary)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": base._sha256(args.output),
                "matrix_id": summary["matrix_id"],
                "repeat_block_ids": summary["repeat_block_ids"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
