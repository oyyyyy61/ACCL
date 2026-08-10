"""Summarize the P4ae five-arm matrix with the shared P4ab aggregator."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ml_ttl.p4ab_branching_pressure_summary import (
    aggregate_matrix as _aggregate_matrix,
)

SCHEMA_VERSION = "ml_ttl_p4ae_five_arm_summary_v1"


def aggregate_matrix(
    results_root: Path, matrix_manifest_path: Path
) -> dict[str, Any]:
    summary = _aggregate_matrix(results_root, matrix_manifest_path)
    summary["schema_version"] = SCHEMA_VERSION
    return summary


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
