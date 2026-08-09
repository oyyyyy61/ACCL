"""Prepare, preflight, or execute the frozen E1h workflow holdout."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1h_workflow_holdout import (  # noqa: E402
    ensure_corpus,
    execute,
    load_config,
    preflight,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "e1h")
    parser.add_argument("--prepare-corpus", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.prepare_corpus:
        root, manifest = ensure_corpus(config)
        print(f"corpus_root={root}")
        print(f"corpus_files={manifest['file_count']}")
        return
    check = preflight(config, PROJECT_ROOT)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    sources = (
        Path(__file__),
        PROJECT_ROOT / "src" / "ml_ttl" / "e1h_workflow_holdout.py",
        PROJECT_ROOT / "tests" / "test_e1h_workflow_holdout.py",
        PROJECT_ROOT / "docs" / "e1" / "E1H_WORKFLOW_HOLDOUT_PROTOCOL.md",
    )
    run_dir, result = execute(args.config, args.output_root, command, source_paths=sources)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
