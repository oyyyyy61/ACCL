"""Summarize a P4ad capacity-matched branching development block."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_ttl import p4ac_capacity_matched_summary as p4ac

SCHEMA_VERSION = "ml_ttl_p4ad_capacity_matched_development_summary_v1"


def _manifest_identity(manifest_path: Path) -> dict[str, Any]:
    manifest = p4ac._load_json(manifest_path.resolve())

    workload_profile = manifest.get("workload_profile")
    if not isinstance(workload_profile, str) or not workload_profile.strip():
        raise ValueError("workload_profile must be a non-empty string")

    geometry: dict[str, int] = {}
    for field in ("branches_per_workflow", "top_k"):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field} must be a positive integer")
        geometry[field] = value

    raw_roles = manifest.get("arm_roles")
    if not isinstance(raw_roles, Mapping) or not raw_roles:
        raise ValueError("arm_roles must be a non-empty mapping")
    arm_roles: dict[str, str] = {}
    for role, arm_key in raw_roles.items():
        if not isinstance(role, str) or not role.strip():
            raise ValueError("arm_roles keys must be non-empty strings")
        if not isinstance(arm_key, str) or not arm_key.strip():
            raise ValueError("arm_roles values must be non-empty strings")
        arm_roles[role] = arm_key

    return {
        "workload_profile": workload_profile,
        **geometry,
        "arm_roles": arm_roles,
    }


def aggregate_canary(results_root: Path, manifest_path: Path) -> dict[str, Any]:
    """Reuse the P4ac aggregation and enrich it with P4ad experiment identity."""
    summary = dict(p4ac.aggregate_canary(results_root, manifest_path))
    summary["schema_version"] = SCHEMA_VERSION
    summary.update(_manifest_identity(manifest_path))
    return summary


def _parser():
    return p4ac._parser()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = args.output.resolve()
    summary = aggregate_canary(args.results_root, args.matrix_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "sha256": p4ac._sha256(output),
                "treatment_applied": summary["treatment_evidence"][
                    "treatment_applied"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
