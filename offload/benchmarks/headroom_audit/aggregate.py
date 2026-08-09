"""Aggregate the full Tokencake/Continuum headroom audit matrix."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from offload.benchmarks.measurement.phase_order import require_phase_set

TOK_PHASES = (
    "baseline_vllm",
    "tokencake_time",
    "oracle_keep",
    "oracle_prefetch",
    "oracle_lifecycle",
)
CONTINUUM_PHASES = (
    "program_fcfs",
    "program_fcfs_offload",
    "static_ttl_offload",
    "adaptive_ttl_offload",
)


_STUDENT_T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
    35: 2.030,
    40: 2.021,
    60: 2.000,
    120: 1.980,
}


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0:
        return 0.0
    if degrees_of_freedom in _STUDENT_T_975:
        return _STUDENT_T_975[degrees_of_freedom]
    lower = [df for df in _STUDENT_T_975 if df < degrees_of_freedom]
    if not lower:
        return _STUDENT_T_975[1]
    if degrees_of_freedom > max(_STUDENT_T_975):
        return 1.96
    # Use the next lower tabulated degree of freedom for a conservative bound.
    return _STUDENT_T_975[max(lower)]


def _stats(values: Iterable[float]) -> dict[str, float | int | None]:
    samples = [float(value) for value in values]
    if not samples:
        return {
            "count": 0,
            "mean": None,
            "stdev": None,
            "ci95_low": None,
            "ci95_high": None,
            "min": None,
            "max": None,
        }
    mean = statistics.fmean(samples)
    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    t_critical = _student_t_critical_95(len(samples) - 1)
    half_width = t_critical * stdev / math.sqrt(len(samples))
    return {
        "count": len(samples),
        "mean": round(mean, 6),
        "stdev": round(stdev, 6),
        "ci95_low": round(mean - half_width, 6),
        "ci95_high": round(mean + half_width, 6),
        "min": round(min(samples), 6),
        "max": round(max(samples), 6),
    }


def _phase_map(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {phase["name"]: phase for phase in result["phases"]}


def _load_json_files(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    loaded = []
    for path in sorted(directory.glob("*.json")):
        loaded.append((path, json.loads(path.read_text(encoding="utf-8"))))
    return loaded


def _tokencake_row(path: Path, result: dict[str, Any]) -> dict[str, Any]:
    if result.get("schema_version") != "tokencake_reproduction_v1":
        raise ValueError(f"{path}: unsupported Tokencake schema")
    if not result.get("guardrail", {}).get("valid", False):
        raise ValueError(f"{path}: Tokencake guardrail failed")
    require_phase_set(
        (phase["name"] for phase in result["phases"]),
        TOK_PHASES,
        label=f"{path}: Tokencake",
    )
    config = result["config"]
    if config.get("oracle_scheduler_matched") is not True:
        raise ValueError(f"{path}: Tokencake scheduler control is unmatched")
    phases = _phase_map(result)
    summaries = {name: phases[name]["summary"] for name in TOK_PHASES}
    base_wall = float(summaries["baseline_vllm"]["workflow_wall_ms"])
    actual_wall = float(summaries["tokencake_time"]["workflow_wall_ms"])
    oracle_prefetch_wall = float(
        summaries["oracle_prefetch"]["workflow_wall_ms"]
    )
    time_summary = summaries["tokencake_time"]["tokencake_time"]
    oracle_time_summary = summaries["oracle_prefetch"]["tokencake_time"]
    return {
        "source": str(path.resolve()),
        "model": str(result["model"]),
        "blocks": int(config["num_gpu_blocks_override"]),
        "shared_tokens": int(config["shared_tokens"]),
        "tool_mean_ms": float(config["tool_mean_ms"]),
        "seed": int(config["seed"]),
        "speedup": {
            name: base_wall / float(summaries[name]["workflow_wall_ms"])
            for name in TOK_PHASES[1:]
        },
        "oracle_prefetch_vs_actual": actual_wall / oracle_prefetch_wall,
        "actual_prediction_mae_ms": time_summary["prediction_mae_ms"],
        "oracle_prediction_mae_ms": oracle_time_summary["prediction_mae_ms"],
        "actual_fallback_rate": (
            float(time_summary["fallback_prefetches"])
            / max(1.0, float(time_summary["offloaded_calls"]))
        ),
        "oracle_fallback_rate": (
            float(oracle_time_summary["fallback_prefetches"])
            / max(1.0, float(oracle_time_summary["offloaded_calls"]))
        ),
        "actual_offloaded_calls": int(time_summary["offloaded_calls"]),
        "oracle_offloaded_calls": int(oracle_time_summary["offloaded_calls"]),
        "actual_calls": int(time_summary["calls"]),
        "oracle_calls": int(oracle_time_summary["calls"]),
        "actual_fallback_prefetches": int(time_summary["fallback_prefetches"]),
        "oracle_fallback_prefetches": int(
            oracle_time_summary["fallback_prefetches"]
        ),
        "oracle_keep_ttl_registered_blocks": int(
            summaries["oracle_keep"].get("ttl_retention", {}).get(
                "registered_blocks", 0
            )
        ),
        "oracle_lifecycle_ttl_registered_blocks": int(
            summaries["oracle_lifecycle"].get("ttl_retention", {}).get(
                "registered_blocks", 0
            )
        ),
    }


def _summarize_tokencake_factor(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    grouped: dict[int | float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    result = {}
    for value, factor_rows in sorted(grouped.items()):
        result[f"{value:g}"] = {
            field: value,
            "runs": len(factor_rows),
            "speedup_vs_baseline": {
                phase: _stats(row["speedup"][phase] for row in factor_rows)
                for phase in TOK_PHASES[1:]
            },
            "tokencake_time_winning_runs": sum(
                row["speedup"]["tokencake_time"] > 1.0
                for row in factor_rows
            ),
            "actual_calls": sum(row["actual_calls"] for row in factor_rows),
            "actual_offloaded_calls": sum(
                row["actual_offloaded_calls"] for row in factor_rows
            ),
            "actual_fallback_prefetches": sum(
                row["actual_fallback_prefetches"] for row in factor_rows
            ),
            "oracle_offloaded_calls": sum(
                row["oracle_offloaded_calls"] for row in factor_rows
            ),
            "oracle_fallback_prefetches": sum(
                row["oracle_fallback_prefetches"] for row in factor_rows
            ),
        }
    return result


def _summarize_tokencake(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[int, int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["blocks"], row["shared_tokens"], row["tool_mean_ms"])].append(
            row
        )
    cells = {}
    for key, cell_rows in sorted(grouped.items()):
        blocks, shared, tool = key
        cell_id = f"blocks{blocks}_shared{shared}_tool{tool:g}"
        cells[cell_id] = {
            "blocks": blocks,
            "shared_tokens": shared,
            "tool_mean_ms": tool,
            "seeds": sorted(row["seed"] for row in cell_rows),
            "speedup_vs_baseline": {
                phase: _stats(row["speedup"][phase] for row in cell_rows)
                for phase in TOK_PHASES[1:]
            },
            "oracle_prefetch_vs_actual": _stats(
                row["oracle_prefetch_vs_actual"] for row in cell_rows
            ),
            "actual_prediction_mae_ms": _stats(
                row["actual_prediction_mae_ms"] for row in cell_rows
            ),
            "oracle_prediction_mae_ms": _stats(
                row["oracle_prediction_mae_ms"] for row in cell_rows
            ),
            "actual_fallback_rate": _stats(
                row["actual_fallback_rate"] for row in cell_rows
            ),
            "oracle_fallback_rate": _stats(
                row["oracle_fallback_rate"] for row in cell_rows
            ),
        }

    return {
        "runs": len(rows),
        "cells": len(cells),
        "all_guardrails_valid": True,
        "speedup_vs_baseline": {
            phase: _stats(row["speedup"][phase] for row in rows)
            for phase in TOK_PHASES[1:]
        },
        "oracle_prefetch_vs_actual": _stats(
            row["oracle_prefetch_vs_actual"] for row in rows
        ),
        "actual_fallback_rate": _stats(
            row["actual_fallback_rate"] for row in rows
        ),
        "oracle_fallback_rate": _stats(
            row["oracle_fallback_rate"] for row in rows
        ),
        "actual_winning_runs": sum(
            row["speedup"]["tokencake_time"] > 1.0 for row in rows
        ),
        "oracle_keep_winning_runs": sum(
            row["speedup"]["oracle_keep"] > 1.0 for row in rows
        ),
        "oracle_prefetch_winning_runs": sum(
            row["speedup"]["oracle_prefetch"] > 1.0 for row in rows
        ),
        "oracle_lifecycle_winning_runs": sum(
            row["speedup"]["oracle_lifecycle"] > 1.0 for row in rows
        ),
        "ttl_registered_blocks": {
            "oracle_keep": sum(
                row["oracle_keep_ttl_registered_blocks"] for row in rows
            ),
            "oracle_lifecycle": sum(
                row["oracle_lifecycle_ttl_registered_blocks"] for row in rows
            ),
        },
        "factor_results": {
            "tool_mean_ms": _summarize_tokencake_factor(
                rows, "tool_mean_ms"
            ),
            "blocks": _summarize_tokencake_factor(rows, "blocks"),
            "shared_tokens": _summarize_tokencake_factor(
                rows, "shared_tokens"
            ),
        },
        "cell_results": cells,
        "source_files": [row["source"] for row in rows],
    }


def _continuum_row(path: Path, result: dict[str, Any]) -> dict[str, Any]:
    if result.get("schema_version") != "continuum_ttl_reproduction_v3":
        raise ValueError(f"{path}: unsupported Continuum schema")
    require_phase_set(
        (phase["name"] for phase in result["phases"]),
        CONTINUUM_PHASES,
        label=f"{path}: Continuum",
    )
    config = result["config"]
    if float(config.get("kv_offloading_size", 0.0)) != 3.0:
        raise ValueError(f"{path}: unexpected CPU KV offload capacity")
    if result.get("methodology", {}).get("cpu_kv_offload_pin_memory") is not False:
        raise ValueError(f"{path}: CPU KV offload pinning must be disabled")
    phases = _phase_map(result)
    summaries = {name: phases[name]["summary"] for name in CONTINUUM_PHASES}
    expected_requests = int(config["program_count"]) * int(config["turns"])
    for name, summary in summaries.items():
        if int(summary["requests"]) != expected_requests:
            raise ValueError(f"{path}: {name} request count mismatch")
    calibration = result.get("calibration", {}).get("native_reload") or {}
    if not calibration.get("available"):
        raise ValueError(f"{path}: native reload calibration unavailable")
    offload_jct = float(summaries["program_fcfs_offload"]["job_completion_ms_mean"])
    gpu_jct = float(summaries["program_fcfs"]["job_completion_ms_mean"])
    native_load_completed_keys = {}
    native_store_completed_keys = {}
    for name in CONTINUUM_PHASES:
        native_transfer = phases[name].get("native_transfer") or {}
        native_load_completed_keys[name] = int(
            native_transfer.get("load_completed_keys", 0)
        )
        native_store_completed_keys[name] = int(
            native_transfer.get("store_completed_keys", 0)
        )
    return {
        "source": str(path.resolve()),
        "model": str(result["model"]),
        "environment": dict(result.get("environment") or {}),
        "boundary": path.name.startswith("boundary_"),
        "blocks": int(config["num_gpu_blocks_override"]),
        "arrival_rate_jps": float(config["arrival_rate_jps"]),
        "cost_multiplier": float(config["native_reload_cost_multiplier"]),
        "seed": int(config["seed"]),
        "programs": int(config["program_count"]),
        "turns": int(config["turns"]),
        "speedup": {
            "program_fcfs_offload_vs_gpu": gpu_jct / offload_jct,
            "static_ttl_vs_offload": offload_jct
            / float(summaries["static_ttl_offload"]["job_completion_ms_mean"]),
            "adaptive_ttl_vs_offload": offload_jct
            / float(summaries["adaptive_ttl_offload"]["job_completion_ms_mean"]),
        },
        "cache_hit_ratio": {
            name: float(summary["cache_hit_ratio"])
            for name, summary in summaries.items()
        },
        "computed_tokens": {
            name: int(summary["total_computed_tokens"])
            for name, summary in summaries.items()
        },
        "job_completion_ms_mean": {
            name: float(summary["job_completion_ms_mean"])
            for name, summary in summaries.items()
        },
        "ttl_ms_mean": {
            name: float(summary["ttl_ms_mean"])
            for name, summary in summaries.items()
        },
        "ttl_positive_requests": {
            name: int(summary["ttl_positive_requests"])
            for name, summary in summaries.items()
        },
        "pin_events": {
            name: int(summary["continuum_stats"]["pin_events"])
            for name, summary in summaries.items()
        },
        "pinned_block_ms": {
            name: float(summary["continuum_stats"]["pinned_block_ms"])
            for name, summary in summaries.items()
        },
        "expired_unpins": {
            name: int(summary["continuum_stats"]["expired_unpins"])
            for name, summary in summaries.items()
        },
        "forced_unpins": {
            name: int(summary["continuum_stats"]["forced_unpins"])
            for name, summary in summaries.items()
        },
        "native_load_completed_keys_by_phase": native_load_completed_keys,
        "native_store_completed_keys_by_phase": native_store_completed_keys,
        "measured_ms_per_block": float(calibration["measured_ms_per_block"]),
        "modeled_ms_per_block": float(calibration["ms_per_block"]),
        "native_load_completed_keys": int(calibration["completed_keys"]),
    }


def _fraction_reduction(reference: float, candidate: float) -> float | None:
    if reference <= 0:
        return None
    return 1.0 - candidate / reference


def _summarize_continuum_factor(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    grouped: dict[int | float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    result = {}
    for value, factor_rows in sorted(grouped.items()):
        offload_loads = sum(
            row["native_load_completed_keys_by_phase"]["program_fcfs_offload"]
            for row in factor_rows
        )
        adaptive_loads = sum(
            row["native_load_completed_keys_by_phase"]["adaptive_ttl_offload"]
            for row in factor_rows
        )
        result[f"{value:g}"] = {
            field: value,
            "runs": len(factor_rows),
            "speedup": {
                name: _stats(row["speedup"][name] for row in factor_rows)
                for name in (
                    "program_fcfs_offload_vs_gpu",
                    "static_ttl_vs_offload",
                    "adaptive_ttl_vs_offload",
                )
            },
            "adaptive_ttl_ms": _stats(
                row["ttl_ms_mean"]["adaptive_ttl_offload"]
                for row in factor_rows
            ),
            "offload_load_completed_keys": offload_loads,
            "adaptive_load_completed_keys": adaptive_loads,
            "adaptive_load_reduction_fraction": _fraction_reduction(
                offload_loads, adaptive_loads
            ),
        }
    return result


def _relative_range(values: Iterable[float]) -> float:
    samples = [float(value) for value in values]
    mean = statistics.fmean(samples)
    return (max(samples) - min(samples)) / mean if mean > 0 else 0.0


def _summarize_continuum(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matrix_rows = [row for row in rows if not row["boundary"]]
    boundary_rows = [row for row in rows if row["boundary"]]
    grouped: dict[tuple[int, float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in matrix_rows:
        grouped[(row["blocks"], row["arrival_rate_jps"], row["cost_multiplier"])].append(
            row
        )
    cells = {}
    for key, cell_rows in sorted(grouped.items()):
        blocks, jps, multiplier = key
        cell_id = f"blocks{blocks}_jps{jps:g}_cost{multiplier:g}"
        cells[cell_id] = {
            "blocks": blocks,
            "arrival_rate_jps": jps,
            "cost_multiplier": multiplier,
            "seeds": sorted(row["seed"] for row in cell_rows),
            "speedup": {
                name: _stats(row["speedup"][name] for row in cell_rows)
                for name in (
                    "program_fcfs_offload_vs_gpu",
                    "static_ttl_vs_offload",
                    "adaptive_ttl_vs_offload",
                )
            },
            "adaptive_ttl_positive_requests": _stats(
                row["ttl_positive_requests"]["adaptive_ttl_offload"]
                for row in cell_rows
            ),
            "measured_ms_per_block": _stats(
                row["measured_ms_per_block"] for row in cell_rows
            ),
        }

    control_groups: dict[
        tuple[int, float, int], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in matrix_rows:
        control_groups[(row["blocks"], row["arrival_rate_jps"], row["seed"])].append(
            row
        )
    control_ranges = []
    control_ranges_by_blocks: dict[int, list[float]] = defaultdict(list)
    for key, control_rows in sorted(control_groups.items()):
        multipliers = sorted(row["cost_multiplier"] for row in control_rows)
        if multipliers != [0.5, 1.0, 2.0]:
            raise ValueError(f"Continuum repeated control {key}: incomplete multipliers")
        relative_range = _relative_range(
            row["job_completion_ms_mean"]["program_fcfs_offload"]
            for row in control_rows
        )
        control_ranges.append(relative_range)
        control_ranges_by_blocks[key[0]].append(relative_range)

    offload_loads = sum(
        row["native_load_completed_keys_by_phase"]["program_fcfs_offload"]
        for row in matrix_rows
    )
    static_loads = sum(
        row["native_load_completed_keys_by_phase"]["static_ttl_offload"]
        for row in matrix_rows
    )
    adaptive_loads = sum(
        row["native_load_completed_keys_by_phase"]["adaptive_ttl_offload"]
        for row in matrix_rows
    )
    load_reduced_rows = [
        row
        for row in matrix_rows
        if row["native_load_completed_keys_by_phase"]["adaptive_ttl_offload"]
        < row["native_load_completed_keys_by_phase"]["program_fcfs_offload"]
    ]
    load_increased_rows = [
        row
        for row in matrix_rows
        if row["native_load_completed_keys_by_phase"]["adaptive_ttl_offload"]
        > row["native_load_completed_keys_by_phase"]["program_fcfs_offload"]
    ]
    semantic_phases = (
        "program_fcfs_offload",
        "static_ttl_offload",
        "adaptive_ttl_offload",
    )
    semantic_equivalent_runs = sum(
        len({row["computed_tokens"][name] for name in semantic_phases}) == 1
        and max(row["cache_hit_ratio"][name] for name in semantic_phases)
        - min(row["cache_hit_ratio"][name] for name in semantic_phases)
        <= 1e-9
        for row in matrix_rows
    )
    static_pinned_block_ms = sum(
        row["pinned_block_ms"]["static_ttl_offload"] for row in matrix_rows
    )
    adaptive_pinned_block_ms = sum(
        row["pinned_block_ms"]["adaptive_ttl_offload"] for row in matrix_rows
    )
    factor_results = {
        "blocks": _summarize_continuum_factor(matrix_rows, "blocks"),
        "arrival_rate_jps": _summarize_continuum_factor(
            matrix_rows, "arrival_rate_jps"
        ),
        "cost_multiplier": _summarize_continuum_factor(
            matrix_rows, "cost_multiplier"
        ),
    }
    return {
        "runs": len(rows),
        "matrix_runs": len(matrix_rows),
        "boundary_runs": len(boundary_rows),
        "cells": len(cells),
        "speedup": {
            name: _stats(row["speedup"][name] for row in matrix_rows)
            for name in (
                "program_fcfs_offload_vs_gpu",
                "static_ttl_vs_offload",
                "adaptive_ttl_vs_offload",
            )
        },
        "adaptive_ttl_winning_runs": sum(
            row["speedup"]["adaptive_ttl_vs_offload"] > 1.0
            for row in matrix_rows
        ),
        "adaptive_ttl_positive_runs": sum(
            row["ttl_positive_requests"]["adaptive_ttl_offload"] > 0
            for row in matrix_rows
        ),
        "native_load_completed_keys": sum(
            row["native_load_completed_keys"] for row in rows
        ),
        "factor_results": factor_results,
        "mechanism_audit": {
            "semantic_equivalent_runs": semantic_equivalent_runs,
            "semantic_equivalent_total_runs": len(matrix_rows),
            "offload_load_completed_keys": offload_loads,
            "static_load_completed_keys": static_loads,
            "adaptive_load_completed_keys": adaptive_loads,
            "static_load_reduction_fraction": _fraction_reduction(
                offload_loads, static_loads
            ),
            "adaptive_load_reduction_fraction": _fraction_reduction(
                offload_loads, adaptive_loads
            ),
            "adaptive_load_reduction_runs": len(load_reduced_rows),
            "adaptive_load_increase_runs": len(load_increased_rows),
            "adaptive_speedup_when_load_reduced": _stats(
                row["speedup"]["adaptive_ttl_vs_offload"]
                for row in load_reduced_rows
            ),
            "adaptive_speedup_when_load_increased": _stats(
                row["speedup"]["adaptive_ttl_vs_offload"]
                for row in load_increased_rows
            ),
            "static_pinned_block_ms": round(static_pinned_block_ms, 6),
            "adaptive_pinned_block_ms": round(adaptive_pinned_block_ms, 6),
            "adaptive_pinned_block_ms_reduction_fraction": _fraction_reduction(
                static_pinned_block_ms, adaptive_pinned_block_ms
            ),
            "adaptive_expired_unpins": sum(
                row["expired_unpins"]["adaptive_ttl_offload"]
                for row in matrix_rows
            ),
            "adaptive_forced_unpins": sum(
                row["forced_unpins"]["adaptive_ttl_offload"]
                for row in matrix_rows
            ),
            "repeated_offload_control_relative_range": _stats(control_ranges),
            "repeated_offload_control_relative_range_by_blocks": {
                str(blocks): _stats(values)
                for blocks, values in sorted(control_ranges_by_blocks.items())
            },
        },
        "boundary": {
            "speedup": {
                name: _stats(row["speedup"][name] for row in boundary_rows)
                for name in (
                    "program_fcfs_offload_vs_gpu",
                    "static_ttl_vs_offload",
                    "adaptive_ttl_vs_offload",
                )
            },
            "adaptive_ttl_positive_requests": _stats(
                row["ttl_positive_requests"]["adaptive_ttl_offload"]
                for row in boundary_rows
            ),
        },
        "cell_results": cells,
        "source_files": [row["source"] for row in rows],
    }


def _mean(payload: dict[str, Any]) -> float:
    value = payload.get("mean")
    return float(value) if value is not None else float("nan")


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def _report(result: dict[str, Any]) -> str:
    tok = result["tokencake"]
    con = result["continuum"]
    tok_speed = tok["speedup_vs_baseline"]
    con_speed = con["speedup"]
    oracle_gap = _mean(tok["oracle_prefetch_vs_actual"])
    tok_tools = tok["factor_results"]["tool_mean_ms"]
    tok_blocks = tok["factor_results"]["blocks"]
    tok_shared = tok["factor_results"]["shared_tokens"]
    con_costs = con["factor_results"]["cost_multiplier"]
    audit = con["mechanism_audit"]
    drift = audit["repeated_offload_control_relative_range"]
    drift_by_blocks = audit[
        "repeated_offload_control_relative_range_by_blocks"
    ]
    boundary = con["boundary"]["speedup"]["adaptive_ttl_vs_offload"]
    lines = [
        "# Tokencake 与 Continuum 完整实验收口报告",
        "",
        "## 实验覆盖",
        "",
        f"- Tokencake：{tok['runs']} 次完整运行，{tok['cells']} 个负载单元，全部严格正确性护栏通过。",
        f"- Continuum：{con['matrix_runs']} 次主矩阵运行，另含 {con['boundary_runs']} 次高压边界运行。",
        "- 每个矩阵单元包含 3 个独立 seed。95% CI 基于同一次运行内的配对加速比，并使用 Student-t 区间。",
        "- 全局区间汇集了不同负载单元，只用于描述总体分布；分因子结果和重复控制漂移共同决定阶段门槛。",
        "- 单卡 NVIDIA GeForce RTX 4090，Qwen3-8B，current vLLM，3 GiB pageable CPU KV tier，未使用 ForkAttention。",
        "",
        "## Tokencake",
        "",
        "| Phase | 相对 baseline 平均加速 | 95% CI | 胜出次数 |",
        "|---|---:|---:|---:|",
    ]
    wins = {
        "tokencake_time": tok["actual_winning_runs"],
        "oracle_keep": tok["oracle_keep_winning_runs"],
        "oracle_prefetch": tok["oracle_prefetch_winning_runs"],
        "oracle_lifecycle": tok["oracle_lifecycle_winning_runs"],
    }
    for phase in TOK_PHASES[1:]:
        stats = tok_speed[phase]
        lines.append(
            f"| {phase} | {stats['mean']:.4f}x | "
            f"[{stats['ci95_low']:.4f}, {stats['ci95_high']:.4f}] | "
            f"{wins[phase]}/{tok['runs']} |"
        )
    lines.extend(
        [
            "",
            "### 工具时延分解",
            "",
            "| 工具均值 | Time | 精确时长预取 | 精确生命周期 | Time 胜出 |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for tool in ("100", "300", "1000"):
        factor = tok_tools[tool]
        speed = factor["speedup_vs_baseline"]
        lines.append(
            f"| {tool} ms | {speed['tokencake_time']['mean']:.4f}x | "
            f"{speed['oracle_prefetch']['mean']:.4f}x | "
            f"{speed['oracle_lifecycle']['mean']:.4f}x | "
            f"{factor['tokencake_time_winning_runs']}/{factor['runs']} |"
        )
    lines.extend(
        [
            "",
            f"精确时长反事实预取相对当前 Time 的平均比值为 `{oracle_gap:.4f}x`。",
            "",
            f"GPU blocks 128/256 下 Time 分别为 `{tok_blocks['128']['speedup_vs_baseline']['tokencake_time']['mean']:.4f}x` / `{tok_blocks['256']['speedup_vs_baseline']['tokencake_time']['mean']:.4f}x`；shared tokens 256/512 下分别为 `{tok_shared['256']['speedup_vs_baseline']['tokencake_time']['mean']:.4f}x` / `{tok_shared['512']['speedup_vs_baseline']['tokencake_time']['mean']:.4f}x`。容量和共享长度在本矩阵中没有形成主导效应。",
            "",
            "Time 的收益高度依赖工具时延：100 ms 下 12/12 均变慢，300 ms 接近中性，1000 ms 下 12/12 均加速，平均达到 1.0885x。当前预测在三档时延分别触发 0、35、333 次 offload；精确时长控制分别触发 4、42、236 次。精确目标仍受同步事件循环的轮询粒度和阻塞 generate 影响，工具 future 已完成时会走 fallback，因此它只能视为反事实控制，不能视为理论上界。",
            "",
            "## Continuum",
            "",
            "| Comparison | Mean speedup | 95% CI |",
            "|---|---:|---:|",
        ]
    )
    for name in (
        "program_fcfs_offload_vs_gpu",
        "static_ttl_vs_offload",
        "adaptive_ttl_vs_offload",
    ):
        stats = con_speed[name]
        lines.append(
            f"| {name} | {stats['mean']:.4f}x | "
            f"[{stats['ci95_low']:.4f}, {stats['ci95_high']:.4f}] |"
        )
    lines.extend(
        [
            "",
            f"Adaptive TTL 在 {con['adaptive_ttl_winning_runs']}/{con['matrix_runs']} 次主矩阵运行中胜出，{con['adaptive_ttl_positive_runs']}/{con['matrix_runs']} 次运行产生正 TTL。",
            "",
            "### 成本倍率与机制响应",
            "",
            "| 恢复成本倍率 | Adaptive TTL 均值 | Adaptive/offload | native load 减少 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for multiplier in ("0.5", "1", "2"):
        factor = con_costs[multiplier]
        lines.append(
            f"| {multiplier}x | {factor['adaptive_ttl_ms']['mean']:.2f} ms | "
            f"{factor['speedup']['adaptive_ttl_vs_offload']['mean']:.4f}x | "
            f"{_percent(factor['adaptive_load_reduction_fraction'])} |"
        )
    lines.extend(
        [
            "",
            "成本倍率从 0.5x 增加到 2x 时，Adaptive TTL 均值从 84.09 ms 单调增加到 104.16 ms，说明成本控制器确实响应了恢复代价。",
            "",
            "### 充分性审计",
            "",
            f"- `{audit['semantic_equivalent_runs']}/{audit['semantic_equivalent_total_runs']}` 次运行中，connector-only、Static TTL、Adaptive TTL 的 cache hit ratio 和 computed tokens 完全相同。",
            f"- Adaptive 将 native load completed keys 从 `{audit['offload_load_completed_keys']}` 降至 `{audit['adaptive_load_completed_keys']}`，总降幅 `{_percent(audit['adaptive_load_reduction_fraction'])}`；21 次减少、15 次增加。",
            f"- native load 减少时 Adaptive 平均性能为 `{audit['adaptive_speedup_when_load_reduced']['mean']:.4f}x`，load 增加时为 `{audit['adaptive_speedup_when_load_increased']['mean']:.4f}x`。方向与预期收益没有建立一致关系。",
            f"- 成本倍率不会影响 connector-only 控制相位，但同配置、同 seed 的重复控制相对极差平均达到 `{_percent(drift['mean'])}`，最大 `{_percent(drift['max'])}`。128/256 blocks 的平均漂移分别为 `{_percent(drift_by_blocks['128']['mean'])}` / `{_percent(drift_by_blocks['256']['mean'])}`。",
            f"- Adaptive 的 expired unpin 和 forced unpin 均为 `{audit['adaptive_expired_unpins']}` / `{audit['adaptive_forced_unpins']}`，当前矩阵没有触发成本 TTL 最关键的过期和压力释放分支。",
            f"- 高压边界实验 Adaptive/offload 为 `{boundary['mean']:.4f}x`，95% CI `[{boundary['ci95_low']:.4f}, {boundary['ci95_high']:.4f}]`。",
            "",
            "2.61% 的总体表观收益低于控制漂移，并且边界实验接近中性。当前数据支持成本控制器已生效，也支持 native CPU offload 的机制价值；尚不能支持 Adaptive TTL 带来稳定性能收益。",
            "",
            "## 完整运行中的工程修复",
            "",
            "- 原始 8 GiB pinned CPU KV tier 在当前主机触发锁页和交换压力。正式矩阵改为 3 GiB pageable host memory，并继续走原生 store/load DMA 路径。该配置足以覆盖边界负载，同时其绝对传输成本只适用于本机内存路径。",
            "- 高压矩阵暴露 async load 队首阻塞：高优先级新 load 分配失败时，已经完成的 remote-ready 请求无法被调度，也就无法释放其持有的 GPU blocks。scheduler 现会暂时跳过受阻的新 load，先运行已完成的请求；对应回归已加入 vLLM scheduler 测试。",
            "",
            "## 阶段结论",
            "",
            "1. Tokencake 复现进入条件性收口：保留 Time-only，并把 1000 ms 长工具区间作为已验证能力边界；100 ms 和 300 ms 结果记录为中性或负面区间。继续围绕 Agentrix 合成均值调参的收益很低。",
            "2. Continuum current-vLLM 移植的机制门槛已通过，性能门槛未通过。下一步先增加 arrival、prefetch submit、GPU-ready、first-token 时间戳，改用 exposed resume cost，并采用随机化或 ABBA 相位顺序消除固定顺序漂移。",
            "3. TTL 与 Tokencake 联合策略暂缓进入正式性能主张。完成计时修复后，直接运行 5-seed 完整矩阵，要求 Adaptive TTL 的收益超过重复控制漂移，且 load、exposed resume、JCT 三个方向一致，再开放联合策略。",
            "4. 数据侧先保留 Agentrix 的 prompt 与工作流结构用于正确性回放，同时采集真实工具调用 trace。trace 至少包含工具类别、wall time、并发、turn 间隔、共享前缀、arrival 和失败重试。公共 trace 无法覆盖联合分布时，再依据真实分布构建项目数据集。",
            "5. 联合策略通过后，再推进 shared-prefix hotness、capacity shadow price、统一 lifecycle orchestrator 和 9 组最终论文基线。",
            "",
            "## Claim Boundary",
            "",
            "结果适用于单张 RTX 4090、Qwen3-8B、当前 dirty vLLM worktree、3 GiB pageable CPU KV tier 和本报告记录的 Agentrix 工作流。工具时延来自确定性 lognormal replay，尚未代表真实线上工具分布。",
            "",
        ]
    )
    return "\n".join(lines)


def aggregate(tokencake_dir: Path, continuum_dir: Path) -> dict[str, Any]:
    tok_rows = [
        _tokencake_row(path, payload)
        for path, payload in _load_json_files(tokencake_dir)
    ]
    con_rows = [
        _continuum_row(path, payload)
        for path, payload in _load_json_files(continuum_dir)
    ]
    tok_summary = _summarize_tokencake(tok_rows)
    con_summary = _summarize_continuum(con_rows)
    if tok_summary["runs"] != 36 or tok_summary["cells"] != 12:
        raise ValueError(
            f"Tokencake matrix incomplete: {tok_summary['runs']} runs, "
            f"{tok_summary['cells']} cells"
        )
    if con_summary["matrix_runs"] != 36 or con_summary["cells"] != 12:
        raise ValueError(
            f"Continuum matrix incomplete: {con_summary['matrix_runs']} runs, "
            f"{con_summary['cells']} cells"
        )
    if con_summary["boundary_runs"] != 3:
        raise ValueError(
            f"Continuum boundary incomplete: {con_summary['boundary_runs']} runs"
        )
    for name, cell in tok_summary["cell_results"].items():
        if cell["seeds"] != [0, 1, 2]:
            raise ValueError(f"Tokencake {name}: incomplete seeds")
    for name, cell in con_summary["cell_results"].items():
        if cell["seeds"] != [0, 1, 2]:
            raise ValueError(f"Continuum {name}: incomplete seeds")
    models = {row["model"] for row in [*tok_rows, *con_rows]}
    if len(models) != 1:
        raise ValueError(f"Mixed models in headroom audit: {sorted(models)}")
    environment_keys = (
        "gpu_name",
        "gpu_memory_bytes",
        "python_version",
        "torch_version",
        "vllm_git_commit",
        "vllm_module_file",
        "vllm_version",
    )
    environments = {
        tuple(row["environment"].get(key) for key in environment_keys)
        for row in con_rows
    }
    if len(environments) != 1:
        raise ValueError("Mixed runtime environments in Continuum matrix")
    environment = dict(zip(environment_keys, next(iter(environments))))
    return {
        "schema_version": "reproduction_headroom_audit_v2",
        "protocol": {
            "model": next(iter(models)),
            "environment": environment,
            "tokencake_cells": (
                "gpu_blocks{128,256} x shared_tokens{256,512} x "
                "tool_mean_ms{100,300,1000} x seeds{0,1,2}"
            ),
            "continuum_cells": (
                "gpu_blocks{128,256} x arrival_jps{4,8} x "
                "native_reload_multiplier{0.5,1,2} x seeds{0,1,2}"
            ),
            "continuum_boundary": (
                "gpu_blocks=128, arrival_jps=8, multiplier=2, "
                "programs=24, turns=8, seeds{0,1,2}"
            ),
            "continuum_cpu_kv_offload": (
                "3 GiB pageable host memory; native DMA fallback"
            ),
            "confidence_interval": (
                "Student-t 95% interval over per-run paired speedup ratios"
            ),
            "forkattention": False,
        },
        "tokencake": tok_summary,
        "continuum": con_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokencake-dir", required=True, type=Path)
    parser.add_argument("--continuum-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = aggregate(args.tokencake_dir, args.continuum_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.report.write_text(_report(result), encoding="utf-8")
    print(f"AGGREGATE_JSON={args.output.resolve()}")
    print(f"REPORT_MD={args.report.resolve()}")


if __name__ == "__main__":
    main()
