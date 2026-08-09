"""Audit or remove exact Docker image tags from a completed E1c run."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1c_cleanup import (  # noqa: E402
    CleanupError,
    default_cleanup_ledger_path,
    run_image_cleanup,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-run",
        type=Path,
        required=True,
        help="Completed E1c result-run directory.",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        help="New ops JSONL ledger path outside the result run.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Remove exact manifest tags after the audit passes.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ledger = args.ledger or default_cleanup_ledger_path(
        args.result_run, execute=args.execute
    )
    command = shlex.join([sys.executable, *sys.argv])
    try:
        summary = run_image_cleanup(
            args.result_run,
            ledger,
            execute=args.execute,
            command=command,
        )
    except (CleanupError, FileExistsError) as error:
        print(f"cleanup_failed={error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
