"""Run the E0c controlled real-search selective TTL experiment."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e0c_selective_search import execute_experiment  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "e0c" / "configs" / "smoke.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "e0c",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute_experiment(
        args.config,
        args.output_root,
        command,
        source_paths=(
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "e0c_selective_search.py",
            PROJECT_ROOT / "tests" / "test_e0c_selective_search.py",
            PROJECT_ROOT / "docs" / "e0c" / "PROTOCOL.md",
            args.config,
        ),
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()

