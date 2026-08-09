"""Freeze or independently verify blinded E1c main acquisition configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1c_main_freeze import (  # noqa: E402
    DEFAULT_PREREGISTRATION_PATH,
    DEFAULT_SPEC_PATH,
    create_main_freeze,
    verify_main_freeze,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser(
        "create", help="Create one new immutable main freeze directory."
    )
    create.add_argument("--promotion", type=Path, required=True)
    create.add_argument("--output-dir", type=Path, required=True)
    create.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    create.add_argument(
        "--preregistration",
        type=Path,
        default=DEFAULT_PREREGISTRATION_PATH,
    )

    verify = subparsers.add_parser(
        "verify", help="Rebuild and verify an existing main freeze directory."
    )
    verify.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "create":
        report = create_main_freeze(
            args.promotion,
            args.output_dir,
            spec_path=args.spec,
            preregistration_path=args.preregistration,
        )
    else:
        report = verify_main_freeze(args.output_dir)
    summary = {
        "freeze_id": report["freeze_id"],
        "decision": report["promotion"]["decision"],
        "summary": report["summary"],
        "selection_payload_sha256": report["selection_payload_sha256"],
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
