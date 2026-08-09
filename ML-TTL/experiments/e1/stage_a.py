"""Run selective ML-TTL Stage-A on measured E1c bundles."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1_selective_stage_a import execute  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "e1_stage_a")
    args = parser.parse_args()
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(
        args.config,
        args.output_root,
        command,
        source_paths=(
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_action_features.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_selective_stage_a.py",
            PROJECT_ROOT / "tests" / "test_e1_action_features.py",
            PROJECT_ROOT / "tests" / "test_e1_selective_stage_a.py",
            PROJECT_ROOT / "docs" / "e1" / "SELECTIVE_STAGE_A_PROTOCOL.md",
            PROJECT_ROOT / "docs" / "e1" / "SELECTIVE_STAGE_A_FREEZE.md",
        ),
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
