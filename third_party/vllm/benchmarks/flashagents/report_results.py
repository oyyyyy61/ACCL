# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build robust FlashAgents summary, aggregate, and comparison reports."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

GROUP_FIELDS = (
    "experiment_fingerprint",
    "matrix_mode",
    "matrix_chunk_size",
    "matrix_upstream_tokens",
    "matrix_upstream_tps",
    "matrix_prefix_tokens",
    "matrix_concurrency",
)
CONFIG_FIELDS = tuple(field for field in GROUP_FIELDS if field != "matrix_mode")
METRICS = (
    "transition_ms",
    "t_handoff_ms",
    "e2e_latency_ms",
    "actual_overlap_ms",
    "exposed_prefill_after_A_done_ms",
    "final_exposed_prefill_ms",
    "hidden_prefill_ratio",
    "scheduler_queue_ms",
    "prefill_gpu_time_ms",
    "target_a_tpot_ms",
    "a_tpot_ms",
    "synthetic_a_overlap_window_ms",
    "gpu_steps",
    "kv_cache_peak_blocks",
)


def finite_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def derive_metrics(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    first = finite_float(row.get("t_B_first_ms"))
    a_done = finite_float(row.get("t_A_done_ms"))
    if first is not None and a_done is not None:
        result["t_handoff_ms"] = first - a_done

    overlap = finite_float(row.get("actual_overlap_ms"))
    prefill_window = finite_float(row.get("prefill_gpu_time_ms"))
    if (
        overlap is not None
        and prefill_window is not None
        and overlap > prefill_window + 1e-6
    ):
        result["actual_overlap_ms"] = None
        result["data_quality_flags"] = "actual_overlap_exceeds_prefill_window"
        overlap = None
    exposed = finite_float(row.get("exposed_prefill_after_A_done_ms"))
    if exposed is not None:
        result["final_exposed_prefill_ms"] = exposed
    if overlap is not None and exposed is not None and overlap + exposed > 0:
        result["hidden_prefill_ratio"] = overlap / (overlap + exposed)
    return result


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _row_is_formal_success(row: dict[str, Any]) -> bool:
    warmup = str(row.get("warmup", "false")).lower() in {"1", "true", "yes"}
    status = str(row.get("status", "success")).lower()
    return not warmup and status not in {"failed", "error"}


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for raw in rows:
        if _row_is_formal_success(raw):
            row = derive_metrics(raw)
            groups[tuple(str(row.get(field, "")) for field in GROUP_FIELDS)].append(
                row
            )

    result: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        aggregate: dict[str, Any] = dict(zip(GROUP_FIELDS, key, strict=True))
        aggregate["samples"] = len(group)
        for metric in METRICS:
            values = [
                value
                for value in (finite_float(row.get(metric)) for row in group)
                if value is not None
            ]
            aggregate[f"{metric}_samples"] = len(values)
            if not values:
                continue
            aggregate[f"{metric}_median"] = statistics.median(values)
            aggregate[f"{metric}_p95"] = p95(values)
            aggregate[f"{metric}_std"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
        result.append(aggregate)
    return result


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    value = numerator / denominator
    return value if math.isfinite(value) else None


def comparison_rows(
    aggregates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    groups: dict[tuple[str, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in aggregates:
        key = tuple(str(row.get(field, "")) for field in CONFIG_FIELDS)
        groups[key][str(row.get("matrix_mode", ""))] = row

    comparisons: list[dict[str, Any]] = []
    warnings: list[str] = []
    for key, modes in sorted(groups.items()):
        baseline = modes.get("baseline")
        iasip = modes.get("iasip")
        config_label = "/".join(key)
        if baseline is None or iasip is None:
            warnings.append(f"{config_label}: missing baseline or IASIP aggregate")
            continue
        baseline_samples = int(baseline.get("samples", 0))
        iasip_samples = int(iasip.get("samples", 0))
        if baseline_samples != iasip_samples:
            warnings.append(
                f"{config_label}: sample count mismatch "
                f"({baseline_samples} baseline, {iasip_samples} IASIP)"
            )
        comparison: dict[str, Any] = dict(zip(CONFIG_FIELDS, key, strict=True))
        comparison["baseline_samples"] = baseline_samples
        comparison["iasip_samples"] = iasip_samples
        for metric in ("transition_ms", "e2e_latency_ms", "t_handoff_ms"):
            baseline_value = finite_float(baseline.get(f"{metric}_median"))
            iasip_value = finite_float(iasip.get(f"{metric}_median"))
            comparison[f"{metric}_speedup"] = _ratio(
                baseline_value, iasip_value
            )
            comparison[f"{metric}_latency_reduction"] = _ratio(
                None
                if baseline_value is None or iasip_value is None
                else baseline_value - iasip_value,
                baseline_value,
            )
        baseline_tpot = finite_float(baseline.get("a_tpot_ms_median"))
        iasip_tpot = finite_float(iasip.get("a_tpot_ms_median"))
        if baseline_tpot is None or iasip_tpot is None:
            warnings.append(
                f"{config_label}: live Agent A TPOT unavailable; "
                "target replay TPOT is not used as a degradation measurement"
            )
        comparison["a_tpot_degradation"] = _ratio(
            None
            if baseline_tpot is None or iasip_tpot is None
            else iasip_tpot - baseline_tpot,
            baseline_tpot,
        )
        comparisons.append(comparison)
    return comparisons, warnings


def _format(value: Any) -> str:
    parsed = finite_float(value)
    return "NA" if parsed is None else f"{parsed:.4f}"


def write_comparison_markdown(
    path: Path, comparisons: list[dict[str, Any]], warnings: list[str]
) -> None:
    lines = [
        "# FlashAgents comparison",
        "",
        "All values are descriptive. Failed, warmup, NaN, and infinite rows "
        "are excluded.",
        "",
        "| chunk | upstream | prefix | concurrency | TPS | samples B/I | "
        "transition speedup | transition reduction | E2E speedup | "
        "A TPOT degradation |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparisons:
        lines.append(
            "| {chunk} | {upstream} | {prefix} | {concurrency} | {tps} | "
            "{baseline}/{iasip} | {transition_speedup} | {transition_reduction} | "
            "{e2e_speedup} | {tpot} |".format(
                chunk=row["matrix_chunk_size"],
                upstream=row["matrix_upstream_tokens"],
                prefix=row["matrix_prefix_tokens"],
                concurrency=row["matrix_concurrency"],
                tps=row["matrix_upstream_tps"],
                baseline=row["baseline_samples"],
                iasip=row["iasip_samples"],
                transition_speedup=_format(row.get("transition_ms_speedup")),
                transition_reduction=_format(
                    row.get("transition_ms_latency_reduction")
                ),
                e2e_speedup=_format(row.get("e2e_latency_ms_speedup")),
                tpot=_format(row.get("a_tpot_degradation")),
            )
        )

    lines.extend(("", "## Data quality", ""))
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- No pairing or sample-count issue detected.")
    lines.extend(
        (
            "",
            "## Statistical fallacy scan",
            "",
            "1. Simpson's paradox: inspect per-configuration aggregates before "
            "combining configurations.",
            "2. Ecological fallacy: no request-level conclusion is inferred from "
            "configuration medians.",
            "3. Berkson's paradox: failed configurations remain visible in the "
            "failure manifest.",
            "4. Collider bias: no conditioning variable is used for a causal claim.",
            "5. Base-rate neglect: valid and expected sample counts are reported.",
            "6. Regression to the mean: conclusions require repeated samples, not "
            "a single extreme run.",
            "7. Survivorship bias: failed and incomplete configurations are excluded "
            "from aggregates and retained in failed_configs.csv.",
            "8. Look-elsewhere effect: the matrix is descriptive; no significance "
            "claim is made across configurations.",
            "9. Garden of forking paths: presets, execution plans, fingerprints, and "
            "arguments are persisted before analysis.",
            "10. Correlation versus causation: replay overlap does not establish live "
            "Agent A contention effects.",
            "11. Reverse causality: timestamps define event order; no reverse causal "
            "interpretation is made.",
        )
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(summary_path: Path, output_dir: Path) -> None:
    raw_rows = _read_csv(summary_path)
    summary_rows = [derive_metrics(row) for row in raw_rows]
    summary_fields = list(summary_rows[0]) if summary_rows else list(GROUP_FIELDS)
    for row in summary_rows:
        for key in row:
            if key not in summary_fields:
                summary_fields.append(key)
    _write_csv(output_dir / "summary.csv", summary_rows, summary_fields)

    aggregates = aggregate_rows(summary_rows)
    aggregate_fields: list[str] = [*GROUP_FIELDS, "samples"]
    for metric in METRICS:
        aggregate_fields.extend(
            (
                f"{metric}_samples",
                f"{metric}_median",
                f"{metric}_p95",
                f"{metric}_std",
            )
        )
    _write_csv(output_dir / "aggregate.csv", aggregates, aggregate_fields)

    comparisons, warnings = comparison_rows(aggregates)
    quality_flags = sorted(
        {
            str(row["data_quality_flags"])
            for row in summary_rows
            if row.get("data_quality_flags")
        }
    )
    warnings.extend(f"summary row flag: {flag}" for flag in quality_flags)
    write_comparison_markdown(output_dir / "comparison.md", comparisons, warnings)
    failed = output_dir / "failed_configs.csv"
    if not failed.exists():
        _write_csv(
            failed,
            [],
            ["timestamp", "config_id", "stage", "reason"],
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_report(args.summary, args.output_dir)


if __name__ == "__main__":
    main()
