"""Pre-registered paired statistics with seed-level clustering."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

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
        return math.inf
    if degrees_of_freedom in _STUDENT_T_975:
        return _STUDENT_T_975[degrees_of_freedom]
    if degrees_of_freedom > max(_STUDENT_T_975):
        return 1.96
    lower = max(df for df in _STUDENT_T_975 if df < degrees_of_freedom)
    return _STUDENT_T_975[lower]


def _mean_ci(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "stdev": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci95_half_width": None,
        }
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else None
    if stdev is None:
        low = high = half_width = None
    else:
        half_width = (
            _student_t_critical_95(len(values) - 1) * stdev / math.sqrt(len(values))
        )
        low = mean - half_width
        high = mean + half_width
    return {
        "count": len(values),
        "mean": mean,
        "stdev": stdev,
        "ci95_low": low,
        "ci95_high": high,
        "ci95_half_width": half_width,
    }


def _key(row: Mapping[str, Any], fields: Sequence[str]) -> tuple[Any, ...]:
    try:
        return tuple(row[field] for field in fields)
    except KeyError as exc:
        raise ValueError(f"missing grouping field: {exc.args[0]}") from exc


def _positive_metric(row: Mapping[str, Any], metric: str) -> float:
    try:
        value = float(row[metric])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid metric {metric!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"metric {metric!r} must be finite and positive")
    return value


def paired_effect(
    rows: Iterable[Mapping[str, Any]],
    *,
    control: str,
    candidate: str,
    metric: str,
    lower_is_better: bool,
    pair_fields: Sequence[str] = ("regime_id", "workload_seed", "repeat"),
    cluster_field: str = "workload_seed",
) -> dict[str, Any]:
    """Estimate a paired ratio and cluster inference at the workload-seed level.

    Multiple observations of one phase inside an ABBA block are averaged before
    taking the log ratio. All pair effects sharing a seed are averaged again so
    reuse of the same seed across regimes does not inflate the sample count.
    """

    materialized = list(rows)
    grouped: dict[tuple[Any, ...], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cluster_by_pair: dict[tuple[Any, ...], Any] = {}
    for row in materialized:
        phase = row.get("phase")
        if phase not in {control, candidate}:
            continue
        pair_key = _key(row, pair_fields)
        if cluster_field not in row:
            raise ValueError(f"missing cluster field: {cluster_field}")
        cluster = row[cluster_field]
        previous = cluster_by_pair.setdefault(pair_key, cluster)
        if previous != cluster:
            raise ValueError(f"pair {pair_key!r} spans multiple clusters")
        grouped[pair_key][str(phase)].append(_positive_metric(row, metric))

    pair_logs: list[dict[str, Any]] = []
    for pair_key, values in sorted(grouped.items(), key=lambda item: repr(item[0])):
        if not values[control] or not values[candidate]:
            raise ValueError(f"incomplete pair: {pair_key!r}")
        control_value = statistics.fmean(values[control])
        candidate_value = statistics.fmean(values[candidate])
        ratio = (
            control_value / candidate_value
            if lower_is_better
            else candidate_value / control_value
        )
        pair_logs.append(
            {
                "pair": list(pair_key),
                "cluster": cluster_by_pair[pair_key],
                "control": control_value,
                "candidate": candidate_value,
                "ratio": ratio,
                "log_ratio": math.log(ratio),
            }
        )
    if not pair_logs:
        raise ValueError("no complete pairs")

    by_cluster: dict[Any, list[float]] = defaultdict(list)
    for pair in pair_logs:
        by_cluster[pair["cluster"]].append(pair["log_ratio"])
    cluster_logs = {
        str(cluster): statistics.fmean(values)
        for cluster, values in sorted(
            by_cluster.items(), key=lambda item: repr(item[0])
        )
    }
    log_ci = _mean_ci(list(cluster_logs.values()))
    log_mean = float(log_ci["mean"])
    low = log_ci["ci95_low"]
    high = log_ci["ci95_high"]
    return {
        "schema_version": "paired_effect_v1",
        "metric": metric,
        "control": control,
        "candidate": candidate,
        "lower_is_better": lower_is_better,
        "pair_fields": list(pair_fields),
        "cluster_field": cluster_field,
        "raw_rows": len(materialized),
        "paired_blocks": len(pair_logs),
        "independent_clusters": len(cluster_logs),
        "geometric_mean_ratio": math.exp(log_mean),
        "ci95_ratio_low": math.exp(float(low)) if low is not None else None,
        "ci95_ratio_high": math.exp(float(high)) if high is not None else None,
        "percent_improvement": 100.0 * (math.exp(log_mean) - 1.0),
        "cluster_log_effects": cluster_logs,
        "log_effect": log_ci,
        "pairs": pair_logs,
    }


def control_repeatability(
    rows: Iterable[Mapping[str, Any]],
    *,
    control: str,
    metric: str,
    repeat_fields: Sequence[str] = ("regime_id", "workload_seed", "repeat"),
    cluster_field: str = "workload_seed",
    relative_half_width_target: float = 0.05,
) -> dict[str, Any]:
    """Measure repeated-control drift and evaluate the frozen precision gate."""

    if not 0 < relative_half_width_target < 1:
        raise ValueError("relative_half_width_target must be in (0, 1)")
    grouped: dict[tuple[Any, ...], list[tuple[int, float, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("phase") != control:
            continue
        if cluster_field not in row:
            raise ValueError(f"missing cluster field: {cluster_field}")
        position = row.get("position")
        if not isinstance(position, int):
            raise ValueError("control rows require integer position")
        grouped[_key(row, repeat_fields)].append(
            (position, _positive_metric(row, metric), row[cluster_field])
        )

    drift_rows: list[dict[str, Any]] = []
    for repeat_key, observations in sorted(
        grouped.items(), key=lambda item: repr(item[0])
    ):
        ordered = sorted(observations)
        if len(ordered) < 2:
            continue
        first = ordered[0]
        for later in ordered[1:]:
            if first[2] != later[2]:
                raise ValueError(f"repeat group {repeat_key!r} spans clusters")
            ratio = later[1] / first[1]
            drift_rows.append(
                {
                    "repeat_group": list(repeat_key),
                    "cluster": first[2],
                    "first_position": first[0],
                    "later_position": later[0],
                    "ratio": ratio,
                    "log_ratio": math.log(ratio),
                }
            )
    if not drift_rows:
        raise ValueError(
            "at least two control observations per repeat group are required"
        )

    by_cluster: dict[Any, list[float]] = defaultdict(list)
    for row in drift_rows:
        by_cluster[row["cluster"]].append(row["log_ratio"])
    cluster_logs = [statistics.fmean(values) for values in by_cluster.values()]
    log_ci = _mean_ci(cluster_logs)
    half_width = log_ci["ci95_half_width"]
    relative_half_width = (
        math.expm1(float(half_width)) if half_width is not None else None
    )
    gate_passed = (
        len(cluster_logs) >= 2
        and relative_half_width is not None
        and relative_half_width <= relative_half_width_target
    )
    return {
        "schema_version": "control_repeatability_v1",
        "metric": metric,
        "control": control,
        "repeat_fields": list(repeat_fields),
        "cluster_field": cluster_field,
        "repeat_comparisons": len(drift_rows),
        "independent_clusters": len(cluster_logs),
        "geometric_mean_drift_ratio": math.exp(float(log_ci["mean"])),
        "relative_ci95_half_width": relative_half_width,
        "relative_half_width_target": relative_half_width_target,
        "gate_passed": gate_passed,
        "log_drift": log_ci,
        "comparisons": drift_rows,
    }
