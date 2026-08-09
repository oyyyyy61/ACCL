"""Run the development-only E1 measured-pilot futility screen."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1_pilot_futility import execute_futility_screen  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "e1" / "configs" / "pilot_futility_v2.json",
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
    run_dir, result = execute_futility_screen(
        args.config,
        args.output_root,
        command,
        source_paths=(
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_pilot_futility.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_predictability.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_trace.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1c_promotion.py",
            PROJECT_ROOT / "tests" / "test_e1_pilot_futility.py",
            PROJECT_ROOT / "docs" / "e1" / "PILOT_FUTILITY_PROTOCOL.md",
            args.config,
        ),
    )
    print(f"run_dir={run_dir}")
    print(f"decision={result['decision']['status']}")


if __name__ == "__main__":
    main()
