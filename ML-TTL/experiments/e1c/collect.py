"""Preflight or execute a bounded single-GPU E1c trace collection."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1c_collection import (  # noqa: E402
    execute_collection,
    load_collection_config,
    preflight_collection,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=(
            PROJECT_ROOT
            / "experiments"
            / "e1c"
            / "configs"
            / "smoke_single_4090.json"
        ),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "e1" / "swebench_real" / "runs",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "e1c",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Launch Docker, vLLM, and mini-swe-agent after preflight.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_collection_config(args.config)
    if not args.execute:
        preflight = preflight_collection(
            config,
            raw_root=args.raw_root,
            results_root=args.results_root,
            config_path=args.config,
        )
        print(json.dumps(preflight, ensure_ascii=True, indent=2))
        print("mode=preflight")
        print(f"passed={str(preflight['passed']).lower()}")
        if not preflight["passed"]:
            raise SystemExit(2)
        return
    command = " ".join(
        shlex.quote(value) for value in (sys.executable, *sys.argv)
    )
    continuum_root = Path(config["paths"]["continuum_root"])
    model_path = Path(config["paths"]["model_path"])
    paths, result = execute_collection(
        args.config,
        args.raw_root,
        args.results_root,
        command,
        source_paths=(
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "e1c_collection.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_trace.py",
            PROJECT_ROOT / "tests" / "test_e1c_collection.py",
            PROJECT_ROOT / "tests" / "test_e1_trace.py",
            PROJECT_ROOT / "docs" / "e1" / "E1C_COLLECTION.md",
            Path(config["paths"]["agent_config_path"]),
            model_path / "config.json",
            model_path / "model.safetensors.index.json",
            continuum_root / "vllm" / "v1" / "core" / "estimate_with_func.py",
            continuum_root / "vllm" / "v1" / "core" / "sched" / "scheduler.py",
            continuum_root
            / "mini-swe-agent"
            / "src"
            / "minisweagent"
            / "run"
            / "extra"
            / "swebench.py",
            continuum_root
            / "mini-swe-agent"
            / "src"
            / "minisweagent"
            / "models"
            / "vllm_model.py",
            continuum_root
            / "mini-swe-agent"
            / "src"
            / "minisweagent"
            / "run"
            / "utils"
            / "save.py",
            args.config,
        ),
    )
    print(f"raw_run={paths.raw_run}")
    print(f"result_run={paths.result_run}")
    print(f"decision={result['decision']}")
    if not str(result["decision"]).endswith("_PASS"):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
