"""Aggregate paired multi-seed Tokencake reproduction results."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from offload.benchmarks.measurement.phase_order import require_phase_set
from offload.benchmarks.tokencake.config import DEFAULT_TOKENCAKE_PHASES

SUMMARY_FIELDS = (
    "workflow_wall_ms",
    "workflows_per_second",
    "workflow_completion_ms_mean",
    "cache_hit_ratio",
    "total_computed_prompt_tokens",
    "native_load_hit_tokens",
    "native_load_completed_keys",
    "native_store_completed_keys",
    "native_scheduler_prefetch_loaded_tokens",
    "prefix_cache_evicted_blocks",
    "critical_path_wait_ms_mean",
    "reserved_block_ms",
    "effective_batch_size_mean",
    "gpu_idle_ms",
    "tokencake_space_deferred_dispatches",
)


def aggregate_results(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise ValueError("at least one Tokencake result is required")
    runs = [_load_valid_result(path) for path in paths]
    reference = runs[0]
    for path, run in zip(paths[1:], runs[1:]):
        for key in ("model", "dataset"):
            if run[key] != reference[key]:
                raise ValueError(f"{path}: {key} differs across runs")
        require_phase_set(
            (phase["name"] for phase in run["phases"]),
            DEFAULT_TOKENCAKE_PHASES,
            label=str(path),
        )

    phase_rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in DEFAULT_TOKENCAKE_PHASES
    }
    for run in runs:
        for phase in run["phases"]:
            phase_rows[phase["name"]].append(phase["summary"])

    phases = {
        name: {
            field: _stats(
                [float(row[field]) for row in rows if row.get(field) is not None]
            )
            for field in SUMMARY_FIELDS
        }
        | {
            "tokencake_time": {
                field: _stats(
                    [
                        float(row["tokencake_time"][field])
                        for row in rows
                        if row["tokencake_time"].get(field) is not None
                    ]
                )
                for field in ("offloaded_calls", "offload_rate", "fallback_prefetches")
            },
            "tokencake_transfer_events": _stats(
                [float(row["tokencake_transfer_events"]) for row in rows]
            ),
            "tokencake_space_updates": _stats(
                [float(row["tokencake_space_updates"]) for row in rows]
            ),
            "gpu_kv_usage_ratio": _stats(
                [
                    float(value)
                    for row in rows
                    for value in row.get("gpu_kv_usage_ratio_samples", [])
                ]
            ),
        }
        for name, rows in phase_rows.items()
    }
    baseline_walls = [row["workflow_wall_ms"] for row in phase_rows["baseline_vllm"]]
    paired_speedups = {
        name: _stats(
            [
                float(baseline_wall) / float(candidate["workflow_wall_ms"])
                for baseline_wall, candidate in zip(baseline_walls, phase_rows[name])
            ]
        )
        for name in DEFAULT_TOKENCAKE_PHASES[1:]
    }
    return {
        "schema_version": "tokencake_reproduction_aggregate_v1",
        "paper": reference["paper"],
        "model": reference["model"],
        "dataset": reference["dataset"],
        "runs": len(runs),
        "seeds": [run["config"]["seed"] for run in runs],
        "source_files": [str(path.resolve()) for path in paths],
        "all_guardrails_valid": True,
        "phases": phases,
        "paired_workflow_wall_speedup_vs_baseline": paired_speedups,
    }


def _load_valid_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("schema_version") != "tokencake_reproduction_v1":
        raise ValueError(f"{path}: unsupported schema")
    if not result.get("guardrail", {}).get("valid", False):
        raise ValueError(f"{path}: guardrail is not valid")
    require_phase_set(
        (phase["name"] for phase in result.get("phases", [])),
        DEFAULT_TOKENCAKE_PHASES,
        label=str(path),
    )
    return result


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "stdev": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 6),
        "stdev": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = aggregate_results(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"AGGREGATE_JSON={args.output.resolve()}")


if __name__ == "__main__":
    main()
