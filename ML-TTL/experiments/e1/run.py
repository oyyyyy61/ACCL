"""Run the E1 SWE-Bench offline predictability gate."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1_predictability import execute_predictability  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=(
            PROJECT_ROOT
            / "experiments"
            / "e1"
            / "configs"
            / "replay_pilot_v2.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "e1",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    command = " ".join(
        shlex.quote(value) for value in (sys.executable, *sys.argv)
    )
    run_dir, result = execute_predictability(
        args.config,
        args.output_root,
        command,
        source_paths=(
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_trace.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_predictability.py",
            PROJECT_ROOT / "tests" / "test_e1_predictability.py",
            PROJECT_ROOT / "docs" / "e1" / "PROTOCOL.md",
            PROJECT_ROOT / "docs" / "e1" / "TRACE_SCHEMA.md",
            args.config,
        ),
    )
    print(f"run_dir={run_dir}")
    print(f"decision={result['gates']['decision']}")


if __name__ == "__main__":
    main()
