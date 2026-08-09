"""Run the E0b feature-clarity sweep and archive all artifacts."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e0b_sweep import execute_sweep  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "e0b" / "configs" / "main.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "e0b",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    command = " ".join(
        shlex.quote(value) for value in (sys.executable, *sys.argv)
    )
    run_dir, result = execute_sweep(
        args.config,
        args.output_root,
        command,
        source_paths=(
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "__init__.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e0b_sweep.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e0a_probe.py",
            PROJECT_ROOT / "tests" / "test_e0b_sweep.py",
            PROJECT_ROOT / "docs" / "e0b" / "PROTOCOL.md",
            args.config,
        ),
    )
    print(f"run_dir={run_dir}")
    print(f"gates_passed={result['gates']['passed']}")


if __name__ == "__main__":
    main()
