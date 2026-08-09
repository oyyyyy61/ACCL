"""Audit immutable E1c pilot blocks and freeze a blinded main decision."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1c_promotion import write_promotion_audit  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-run",
        action="append",
        type=Path,
        required=True,
        help="Raw pilot run; repeat once per block in block order.",
    )
    parser.add_argument(
        "--result-run",
        action="append",
        type=Path,
        required=True,
        help="Result pilot run paired by position with --raw-run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New immutable promotion JSON path.",
    )
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        required=True,
        help="Frozen pilot selection manifest v2.",
    )
    parser.add_argument(
        "--agent-config",
        type=Path,
        required=True,
        help="Frozen pilot v3 agent YAML.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = write_promotion_audit(
        args.raw_run,
        args.result_run,
        args.output,
        selection_manifest=args.selection_manifest,
        agent_config=args.agent_config,
    )
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    if report["decision"] == "PILOT_STOP":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
