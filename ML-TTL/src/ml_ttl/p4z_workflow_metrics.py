from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

WORKFLOW_OUTCOMES = frozenset(
    {"completed", "failed", "truncated", "cancelled", "timed_out"}
)

_BOOTSTRAP_METRICS = (
    "failure_inclusive_jct_ms_mean",
    "failure_inclusive_jct_ms_p95",
    "throughput_workflows_per_s",
    "slo_goodput_workflows_per_s",
    "admission_wait_p95_ms",
    "continuation_computed_tokens",
    "all_computed_tokens",
    "compute_amplification",
    "actual_victim_count",
)


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a boolean")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _field(row: Mapping[str, object], field: str, row_name: str) -> object:
    if field not in row:
        raise ValueError(f"{row_name} is missing {field}")
    return row[field]


def _string_list(value: object, field: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence of strings")
    result = [_string(item, field) for item in value]
    if len(result) != len(set(result)):
        raise ValueError(f"{field} must not contain duplicates")
    return result


def _materialize_rows(
    rows: Iterable[Mapping[str, object]], row_name: str
) -> list[Mapping[str, object]]:
    result = list(rows)
    if not all(isinstance(row, Mapping) for row in result):
        raise TypeError(f"every {row_name} must be a mapping")
    return result


def linear_percentile(values: Iterable[float], probability: float) -> float:
    """Return the linearly interpolated empirical percentile."""
    p = _finite_number(probability, "probability")
    if not 0.0 <= p <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    ordered = sorted(_finite_number(value, "percentile value") for value in values)
    if not ordered:
        raise ValueError("percentile values must not be empty")
    position = p * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    return {
        "count": len(values),
        "p50_ms": linear_percentile(values, 0.50),
        "p95_ms": linear_percentile(values, 0.95),
    }


def _add_token_breakdown(
    breakdown: dict[str, dict[str, int]],
    key: str,
    *,
    prompt: int,
    cached: int,
    computed: int,
    is_continuation: bool,
) -> None:
    bucket = breakdown.setdefault(
        key,
        {
            "requests": 0,
            "continuation_requests": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "computed_prompt_tokens": 0,
            "continuation_computed_prompt_tokens": 0,
        },
    )
    bucket["requests"] += 1
    bucket["continuation_requests"] += int(is_continuation)
    bucket["prompt_tokens"] += prompt
    bucket["cached_prompt_tokens"] += cached
    bucket["computed_prompt_tokens"] += computed
    if is_continuation:
        bucket["continuation_computed_prompt_tokens"] += computed


def _finish_token_breakdown(
    breakdown: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int | float]]:
    return {
        key: {
            **bucket,
            "computed_prompt_tokens_per_request": (
                bucket["computed_prompt_tokens"] / bucket["requests"]
            ),
        }
        for key, bucket in sorted(breakdown.items())
    }


def summarize_workflow_baseline(
    request_rows: Iterable[Mapping[str, object]],
    workflow_rows: Iterable[Mapping[str, object]],
    session_rows: Iterable[Mapping[str, object]],
    *,
    slo_jct_ms: float,
    acted_pressure_rows: Iterable[Mapping[str, object]] = (),
) -> dict[str, Any]:
    """Aggregate the failure-inclusive P4z workflow baseline metrics.

    Monotonic timestamps are seconds in one clock domain. Returned durations are
    milliseconds.
    """
    requests = _materialize_rows(request_rows, "request row")
    workflows = _materialize_rows(workflow_rows, "workflow row")
    sessions = _materialize_rows(session_rows, "session row")
    pressure_rows = _materialize_rows(acted_pressure_rows, "acted pressure row")
    slo_ms = _finite_number(slo_jct_ms, "slo_jct_ms")
    if slo_ms < 0.0:
        raise ValueError("slo_jct_ms must be non-negative")
    if not workflows:
        raise ValueError("workflow_rows must not be empty")
    if not sessions:
        raise ValueError("session_rows must not be empty")

    session_bounds: dict[str, tuple[float, float]] = {}
    observation_wall_s = 0.0
    for index, row in enumerate(sessions):
        name = f"session row {index}"
        session_id = _string(_field(row, "session_id", name), f"{name}.session_id")
        if session_id in session_bounds:
            raise ValueError(f"duplicate session_id: {session_id}")
        start = _finite_number(
            _field(row, "observation_start_mono", name),
            f"{name}.observation_start_mono",
        )
        end = _finite_number(
            _field(row, "observation_end_mono", name),
            f"{name}.observation_end_mono",
        )
        if end <= start:
            raise ValueError(f"{name} must have positive observation wall time")
        session_bounds[session_id] = (start, end)
        observation_wall_s += end - start

    workflow_keys: set[tuple[str, str]] = set()
    workflow_jct_ms: list[float] = []
    outcome_counts: Counter[str] = Counter()
    valid_completed = 0
    invalid_completed = 0
    deadline_missed = 0
    slo_good = 0
    effective_prompt_tokens = 0
    effective_prompt_token_telemetry_count = 0
    effective_prompt_token_telemetry_missing_count = 0
    for index, row in enumerate(workflows):
        name = f"workflow row {index}"
        session_id = _string(_field(row, "session_id", name), f"{name}.session_id")
        workflow_id = _string(_field(row, "workflow_id", name), f"{name}.workflow_id")
        key = (session_id, workflow_id)
        if key in workflow_keys:
            raise ValueError(f"duplicate workflow key: {key}")
        if session_id not in session_bounds:
            raise ValueError(f"unknown workflow session_id: {session_id}")
        workflow_keys.add(key)
        submit = _finite_number(
            _field(row, "workflow_submit_mono", name),
            f"{name}.workflow_submit_mono",
        )
        drain = _finite_number(
            _field(row, "drain_deadline_mono", name),
            f"{name}.drain_deadline_mono",
        )
        start, end = session_bounds[session_id]
        if not start <= submit <= drain <= end:
            raise ValueError(f"{name} timestamps exceed its session bounds")
        outcome = _string(_field(row, "outcome", name), f"{name}.outcome")
        if outcome not in WORKFLOW_OUTCOMES:
            raise ValueError(f"{name}.outcome is unsupported: {outcome}")
        valid = _bool(_field(row, "valid", name), f"{name}.valid")
        terminal_raw = row.get("workflow_terminal_mono")
        if terminal_raw is None:
            if outcome == "completed" and valid:
                raise ValueError(f"{name} completed without a terminal timestamp")
            terminal = None
        else:
            terminal = _finite_number(terminal_raw, f"{name}.workflow_terminal_mono")
            if not submit <= terminal <= end:
                raise ValueError(f"{name} terminal timestamp is out of bounds")
        successful = (
            outcome == "completed"
            and valid
            and terminal is not None
            and terminal <= drain
        )
        primary_terminal = terminal if successful else drain
        deadline_missed += int(
            outcome == "completed"
            and valid
            and terminal is not None
            and terminal > drain
        )
        jct_ms = (primary_terminal - submit) * 1000.0
        workflow_jct_ms.append(jct_ms)
        outcome_counts[outcome] += 1
        invalid_completed += int(outcome == "completed" and not successful)
        if successful:
            valid_completed += 1
            slo_good += jct_ms <= slo_ms
        effective_raw = row.get("effective_prompt_tokens")
        if effective_raw is None:
            if successful:
                raise ValueError(f"{name} is missing effective_prompt_tokens")
            effective_prompt_token_telemetry_missing_count += 1
        else:
            effective_prompt_tokens += _nonnegative_int(
                effective_raw, f"{name}.effective_prompt_tokens"
            )
            effective_prompt_token_telemetry_count += 1

    request_ids: set[str] = set()
    admission_all_ms: list[float] = []
    admission_uncensored_ms: list[float] = []
    admission_blocked_ms: list[float] = []
    prompt_tokens = 0
    cached_prompt_tokens = 0
    computed_prompt_tokens = 0
    continuation_cached_tokens = 0
    continuation_computed_tokens = 0
    continuation_count = 0
    continuation_token_telemetry_count = 0
    token_telemetry_count = 0
    token_telemetry_missing_count = 0
    prompt_token_telemetry_count = 0
    prompt_token_telemetry_missing_count = 0
    cached_token_telemetry_count = 0
    cached_token_telemetry_missing_count = 0
    pre_scheduler_failure_count = 0
    admission_telemetry_missing_count = 0
    blocked_telemetry_count = 0
    blocked_telemetry_missing_count = 0
    failed_request_count = 0
    truncated_request_count = 0
    timed_out_request_count = 0
    cancelled_request_count = 0
    unsuccessful_request_count = 0
    censored_count = 0
    request_admissions: dict[str, tuple[float, float, float, bool]] = {}
    role_breakdown: dict[str, dict[str, int]] = {}
    wait_class_breakdown: dict[str, dict[str, int]] = {}
    workflow_breakdown: dict[str, dict[str, int]] = {}
    for index, row in enumerate(requests):
        name = f"request row {index}"
        request_id = _string(_field(row, "request_id", name), f"{name}.request_id")
        if request_id in request_ids:
            raise ValueError(f"duplicate request_id: {request_id}")
        request_ids.add(request_id)
        session_id = _string(_field(row, "session_id", name), f"{name}.session_id")
        workflow_id = _string(_field(row, "workflow_id", name), f"{name}.workflow_id")
        if (session_id, workflow_id) not in workflow_keys:
            raise ValueError(f"unknown request workflow: {(session_id, workflow_id)}")
        request_outcome_raw = row.get("request_outcome")
        if request_outcome_raw is None:
            request_outcome = None
        else:
            request_outcome = _string(request_outcome_raw, f"{name}.request_outcome")
            if request_outcome not in WORKFLOW_OUTCOMES:
                raise ValueError(
                    f"{name}.request_outcome is unsupported: {request_outcome}"
                )
        failure = _bool(row.get("failure", False), f"{name}.failure") or (
            request_outcome == "failed"
        )
        truncated = (
            _bool(row.get("truncated", False), f"{name}.truncated")
            or request_outcome == "truncated"
        )
        timed_out = (
            _bool(row.get("timed_out", False), f"{name}.timed_out")
            or request_outcome == "timed_out"
        )
        cancelled = request_outcome == "cancelled"
        unsuccessful = failure or truncated or timed_out or cancelled
        failed_request_count += int(failure)
        truncated_request_count += int(truncated)
        timed_out_request_count += int(timed_out)
        cancelled_request_count += int(cancelled)
        unsuccessful_request_count += int(unsuccessful)
        drain = _finite_number(
            _field(row, "drain_deadline_mono", name),
            f"{name}.drain_deadline_mono",
        )
        start, end = session_bounds[session_id]
        if not start <= drain <= end:
            raise ValueError(f"{name} drain timestamp exceeds its session bounds")
        is_continuation = _bool(
            _field(row, "is_continuation", name), f"{name}.is_continuation"
        )
        continuation_count += int(is_continuation)
        role_raw = row.get("role", row.get("node", "unknown"))
        role = _string(role_raw, f"{name}.role")
        wait_class_raw = row.get(
            "wait_class", row.get("dependency_wait_class", "unknown")
        )
        wait_class = (
            "unknown"
            if wait_class_raw is None
            else _string(wait_class_raw, f"{name}.wait_class")
        )

        wait_ms: float | None = None
        added_raw = row.get("scheduler_add_request_mono")
        if added_raw is None:
            if not unsuccessful:
                raise ValueError(f"{name} is missing scheduler_add_request_mono")
            pre_scheduler_failure_count += 1
            admission_telemetry_missing_count += 1
        else:
            added = _finite_number(
                added_raw,
                f"{name}.scheduler_add_request_mono",
            )
            if not start <= added <= drain:
                raise ValueError(f"{name} timestamps exceed its session bounds")
            first_admission_raw = row.get("first_admission_mono")
            if first_admission_raw is None:
                first_admission = drain
                censored_count += 1
            else:
                first_admission = _finite_number(
                    first_admission_raw, f"{name}.first_admission_mono"
                )
                if not added <= first_admission <= drain:
                    raise ValueError(f"{name} admission timestamp is out of bounds")
            request_admissions[request_id] = (
                added,
                first_admission,
                drain,
                first_admission_raw is None,
            )
            wait_ms = (first_admission - added) * 1000.0
            admission_all_ms.append(wait_ms)
            if first_admission_raw is not None:
                admission_uncensored_ms.append(wait_ms)

        blocked_raw = row.get("kv_blocked_before_admission")
        if blocked_raw is None:
            if not unsuccessful:
                raise ValueError(f"{name} is missing kv_blocked_before_admission")
            blocked = None
            blocked_telemetry_missing_count += 1
        else:
            blocked = _bool(blocked_raw, f"{name}.kv_blocked_before_admission")
            blocked_telemetry_count += 1
        if blocked and wait_ms is not None:
            admission_blocked_ms.append(wait_ms)

        prompt_raw = row.get("prompt_tokens")
        cached_raw = row.get("cached_prompt_tokens")
        if prompt_raw is None:
            if not unsuccessful:
                raise ValueError(f"{name} is missing prompt_tokens")
            prompt = None
            prompt_token_telemetry_missing_count += 1
        else:
            prompt = _nonnegative_int(prompt_raw, f"{name}.prompt_tokens")
            prompt_tokens += prompt
            prompt_token_telemetry_count += 1
        if cached_raw is None:
            if not unsuccessful:
                raise ValueError(f"{name} is missing cached_prompt_tokens")
            cached = None
            cached_token_telemetry_missing_count += 1
        else:
            cached = _nonnegative_int(cached_raw, f"{name}.cached_prompt_tokens")
            cached_prompt_tokens += cached
            cached_token_telemetry_count += 1
            if is_continuation:
                continuation_cached_tokens += cached
        if prompt is None or cached is None:
            token_telemetry_missing_count += 1
            continue
        computed = max(prompt - cached, 0)
        token_telemetry_count += 1
        computed_prompt_tokens += computed
        for breakdown, key in (
            (role_breakdown, role),
            (wait_class_breakdown, wait_class),
            (workflow_breakdown, workflow_id),
        ):
            _add_token_breakdown(
                breakdown,
                key,
                prompt=prompt,
                cached=cached,
                computed=computed,
                is_continuation=is_continuation,
            )
        if is_continuation:
            continuation_token_telemetry_count += 1
            continuation_computed_tokens += computed

    pressure_events: list[dict[str, Any]] = []
    decision_to_admission_ms: list[float] = []
    pre_decision_blocked_ms: list[float] = []
    pressure_ids: set[str] = set()
    for index, row in enumerate(pressure_rows):
        name = f"acted pressure row {index}"
        action_id_field = "action_id" if "action_id" in row else "attempt_id"
        action_id = _string(
            _field(row, action_id_field, name), f"{name}.{action_id_field}"
        )
        if action_id in pressure_ids:
            raise ValueError(f"duplicate acted pressure ID: {action_id}")
        pressure_ids.add(action_id)
        request_id_field = (
            "target_request_id" if "target_request_id" in row else "request_id"
        )
        request_id = _string(
            _field(row, request_id_field, name), f"{name}.{request_id_field}"
        )
        if request_id not in request_admissions:
            raise ValueError(f"{name} references unknown request_id: {request_id}")
        decision_field = "decision_mono" if "decision_mono" in row else "decision_time"
        decision = _finite_number(
            _field(row, decision_field, name), f"{name}.{decision_field}"
        )
        blocked_field = (
            "pre_decision_blocked_ms"
            if "pre_decision_blocked_ms" in row
            else "episode_blocked_ms"
        )
        blocked_ms = _finite_number(
            _field(row, blocked_field, name), f"{name}.{blocked_field}"
        )
        if blocked_ms < 0.0:
            raise ValueError(f"{name}.{blocked_field} must be non-negative")
        added, admission, _, censored = request_admissions[request_id]
        if not added <= decision <= admission:
            raise ValueError(f"{name} decision is outside the request wait interval")
        decision_wait_ms = (admission - decision) * 1000.0
        decision_to_admission_ms.append(decision_wait_ms)
        pre_decision_blocked_ms.append(blocked_ms)
        pressure_events.append(
            {
                "action_id": action_id,
                "request_id": request_id,
                "decision_to_admission_ms": decision_wait_ms,
                "pre_decision_blocked_ms": blocked_ms,
                "censored": censored,
            }
        )

    prompt_token_telemetry_complete = prompt_token_telemetry_missing_count == 0
    cached_token_telemetry_complete = cached_token_telemetry_missing_count == 0
    token_telemetry_complete = token_telemetry_missing_count == 0
    effective_prompt_token_telemetry_complete = (
        effective_prompt_token_telemetry_missing_count == 0
    )
    amplification = (
        computed_prompt_tokens / effective_prompt_tokens
        if effective_prompt_tokens
        and token_telemetry_complete
        and effective_prompt_token_telemetry_complete
        else None
    )
    return {
        "requests": {
            "count": len(requests),
            "continuation_count": continuation_count,
            "failed_count": failed_request_count,
            "truncated_count": truncated_request_count,
            "timed_out_count": timed_out_request_count,
            "cancelled_count": cancelled_request_count,
            "unsuccessful_count": unsuccessful_request_count,
            "admission_denominator_count": len(admission_all_ms),
            "pre_scheduler_failure_count": pre_scheduler_failure_count,
            "admission_telemetry_missing_count": (admission_telemetry_missing_count),
            "blocked_telemetry_count": blocked_telemetry_count,
            "blocked_telemetry_missing_count": blocked_telemetry_missing_count,
            "censored_count": censored_count,
            "admission_wait_all": _distribution(admission_all_ms),
            "admission_wait_kv_blocked": _distribution(admission_blocked_ms),
            "admission_wait_uncensored": _distribution(admission_uncensored_ms),
            "prompt_tokens": prompt_tokens,
            "prompt_token_telemetry_count": prompt_token_telemetry_count,
            "prompt_token_telemetry_missing_count": (
                prompt_token_telemetry_missing_count
            ),
            "prompt_token_telemetry_complete": prompt_token_telemetry_complete,
            "cached_prompt_tokens": cached_prompt_tokens,
            "cached_token_telemetry_count": cached_token_telemetry_count,
            "cached_token_telemetry_missing_count": (
                cached_token_telemetry_missing_count
            ),
            "cached_token_telemetry_complete": cached_token_telemetry_complete,
            "computed_prompt_tokens": computed_prompt_tokens,
            "token_telemetry_count": token_telemetry_count,
            "token_telemetry_missing_count": token_telemetry_missing_count,
            "token_telemetry_complete": token_telemetry_complete,
            "computed_prompt_tokens_per_request": (
                computed_prompt_tokens / token_telemetry_count
                if token_telemetry_count
                else None
            ),
            "continuation_token_telemetry_count": (continuation_token_telemetry_count),
            "continuation_cached_prompt_tokens": continuation_cached_tokens,
            "continuation_computed_prompt_tokens": continuation_computed_tokens,
            "recompute_breakdown": {
                "role": _finish_token_breakdown(role_breakdown),
                "wait_class": _finish_token_breakdown(wait_class_breakdown),
                "workflow": _finish_token_breakdown(workflow_breakdown),
            },
        },
        "workflows": {
            "submitted": len(workflows),
            "valid_completed": valid_completed,
            "invalid_completed": invalid_completed,
            "deadline_missed": deadline_missed,
            "completed": outcome_counts["completed"],
            "failed": outcome_counts["failed"],
            "truncated": outcome_counts["truncated"],
            "cancelled": outcome_counts["cancelled"],
            "timed_out": outcome_counts["timed_out"],
            "outcome_counts": dict(sorted(outcome_counts.items())),
            "failure_inclusive_jct_ms_mean": statistics.fmean(workflow_jct_ms),
            "failure_inclusive_jct_ms_p95": linear_percentile(workflow_jct_ms, 0.95),
            "effective_prompt_tokens": effective_prompt_tokens,
            "effective_prompt_token_telemetry_count": (
                effective_prompt_token_telemetry_count
            ),
            "effective_prompt_token_telemetry_missing_count": (
                effective_prompt_token_telemetry_missing_count
            ),
            "effective_prompt_token_telemetry_complete": (
                effective_prompt_token_telemetry_complete
            ),
        },
        "sessions": {
            "count": len(sessions),
            "observation_wall_s": observation_wall_s,
            "throughput_workflows_per_s": valid_completed / observation_wall_s,
            "slo_jct_ms": slo_ms,
            "slo_good_workflows": slo_good,
            "slo_goodput_workflows_per_s": slo_good / observation_wall_s,
        },
        "acted_pressure": {
            "count": len(pressure_events),
            "censored_count": sum(row["censored"] for row in pressure_events),
            "decision_to_admission_wait": _distribution(decision_to_admission_ms),
            "pre_decision_blocked": _distribution(pre_decision_blocked_ms),
            "events": pressure_events,
        },
        "compute_amplification": {
            "computed_prompt_tokens": computed_prompt_tokens,
            "effective_prompt_tokens": effective_prompt_tokens,
            "ratio": amplification,
            "defined": amplification is not None,
            "token_telemetry_complete": token_telemetry_complete,
            "effective_prompt_token_telemetry_complete": (
                effective_prompt_token_telemetry_complete
            ),
        },
    }


def summarize_actions(
    action_rows: Iterable[Mapping[str, object]],
    *,
    lease_to_program: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize P4z scheduler actions and optional causal-lineage evidence."""
    rows = _materialize_rows(action_rows, "action row")
    if lease_to_program is not None and not isinstance(lease_to_program, Mapping):
        raise TypeError("lease_to_program must be a mapping")
    global_lease_program = {
        _string(lease_id, "lease_to_program key"): _string(
            program_id, "lease_to_program value"
        )
        for lease_id, program_id in (lease_to_program or {}).items()
    }
    action_ids: set[str] = set()
    lease_ids: set[str] = set()
    program_ids: set[str] = set()
    block_generation_ids: set[str] = set()
    mismatches: list[str] = []
    selector_unknown: list[str] = []
    acknowledgement_mismatches: list[str] = []
    acknowledgement_unknown: list[str] = []
    lineage: list[dict[str, Any]] = []
    action_accounting: list[dict[str, Any]] = []
    predicted_reclaim_values: list[int] = []
    actual_reclaim_values: list[int] = []
    acknowledged_lease_ids: set[str] = set()
    applied_evidence_known = 0
    acknowledgement_evidence_known = 0
    action_count = 0

    for index, row in enumerate(rows):
        name = f"action row {index}"
        action_id_field = "action_id" if "action_id" in row else "attempt_id"
        action_id = _string(
            _field(row, action_id_field, name), f"{name}.{action_id_field}"
        )
        if action_id in action_ids:
            raise ValueError(f"duplicate action_id: {action_id}")
        action_ids.add(action_id)
        selected_field = (
            "selected_subset_lease_ids"
            if "selected_subset_lease_ids" in row
            else "selected_lease_generation_ids"
        )
        selected = _string_list(
            _field(row, selected_field, name), f"{name}.{selected_field}"
        )
        victims_raw = row.get("applied_victims", [])
        if isinstance(victims_raw, (str, bytes)) or not isinstance(
            victims_raw, Sequence
        ):
            raise TypeError(f"{name}.applied_victims must be a sequence")
        victim_details: dict[str, Mapping[str, object]] = {}
        for victim in victims_raw:
            if not isinstance(victim, Mapping):
                raise TypeError(f"{name}.applied_victims must contain mappings")
            lease_id = _string(
                _field(victim, "lease_generation_id", name),
                f"{name}.applied_victims.lease_generation_id",
            )
            if lease_id in victim_details:
                raise ValueError(f"duplicate victim detail for lease: {lease_id}")
            victim_details[lease_id] = victim
        if "revoked_lease_ids" in row:
            applied = _string_list(
                row["revoked_lease_ids"], f"{name}.revoked_lease_ids"
            )
            applied_known = True
        elif "applied_revoked_lease_ids" in row:
            applied = _string_list(
                row["applied_revoked_lease_ids"],
                f"{name}.applied_revoked_lease_ids",
            )
            applied_known = True
        elif victim_details:
            applied = list(victim_details)
            applied_known = True
        else:
            applied = []
            applied_known = False
        applied_count_raw = row.get("applied_revoked_lease_count")
        if applied_count_raw is not None:
            applied_count = _nonnegative_int(
                applied_count_raw, f"{name}.applied_revoked_lease_count"
            )
            if not applied_known or applied_count != len(applied):
                raise ValueError(f"{name} applied lease IDs/count disagree")
        applied_evidence_known += int(applied_known)

        predicted_raw = row.get("predicted_marginal_reclaimable_blocks")
        predicted_reclaim = (
            None
            if predicted_raw is None
            else _nonnegative_int(
                predicted_raw,
                f"{name}.predicted_marginal_reclaimable_blocks",
            )
        )
        if predicted_reclaim is not None:
            predicted_reclaim_values.append(predicted_reclaim)
        actual_raw = row.get(
            "revoked_marginal_reclaimable_blocks",
            row.get("actual_reclaimed_blocks"),
        )
        actual_reclaim = (
            None
            if actual_raw is None
            else _nonnegative_int(actual_raw, f"{name}.actual_reclaimed_blocks")
        )
        if actual_reclaim is not None:
            actual_reclaim_values.append(actual_reclaim)

        acknowledged_raw = row.get("release_acknowledged_lease_ids")
        if acknowledged_raw is not None:
            acknowledged = _string_list(
                acknowledged_raw, f"{name}.release_acknowledged_lease_ids"
            )
        elif "release_acknowledgements" in row:
            acknowledgement_rows = row["release_acknowledgements"]
            if not isinstance(acknowledgement_rows, Mapping):
                raise TypeError(f"{name}.release_acknowledgements must be a mapping")
            acknowledged = []
            for lease_id_raw, acknowledgement in acknowledgement_rows.items():
                lease_id = _string(lease_id_raw, f"{name}.release_acknowledgements key")
                if not isinstance(acknowledgement, Mapping):
                    raise TypeError(
                        f"{name}.release_acknowledgements values must be mappings"
                    )
                if _bool(
                    _field(acknowledgement, "acknowledged", name),
                    f"{name}.release_acknowledgements.acknowledged",
                ):
                    acknowledged.append(lease_id)
            if len(acknowledged) != len(set(acknowledged)):
                raise ValueError(f"{name} has duplicate acknowledged lease IDs")
        else:
            acknowledged = None
        acknowledged_count_raw = row.get("release_acknowledged_lease_count")
        if acknowledged_count_raw is not None:
            acknowledged_count = _nonnegative_int(
                acknowledged_count_raw,
                f"{name}.release_acknowledged_lease_count",
            )
            if acknowledged is None or acknowledged_count != len(acknowledged):
                raise ValueError(f"{name} acknowledged lease IDs/count disagree")
        if acknowledged is not None:
            acknowledgement_evidence_known += 1
            acknowledged_lease_ids.update(acknowledged)

        selector_conserved = set(selected) == set(applied) if applied_known else None
        acknowledgement_conserved = (
            set(acknowledged) == set(applied)
            if acknowledged is not None and applied_known
            else None
        )
        if selector_conserved is False:
            mismatches.append(action_id)
        elif selector_conserved is None:
            selector_unknown.append(action_id)
        if acknowledgement_conserved is False:
            acknowledgement_mismatches.append(action_id)
        elif acknowledgement_conserved is None:
            acknowledgement_unknown.append(action_id)
        if (applied_known and applied) or (not applied_known and acknowledged):
            action_count += 1
        action_accounting.append(
            {
                "action_id": action_id,
                "predicted_marginal_reclaimable_blocks": predicted_reclaim,
                "release_acknowledged_lease_ids": acknowledged,
                "release_acknowledged_lease_count": (
                    len(acknowledged) if acknowledged is not None else None
                ),
                "applied_revoked_lease_ids": applied if applied_known else None,
                "applied_revoked_lease_count": (
                    len(applied) if applied_known else None
                ),
                "actual_reclaimed_blocks": actual_reclaim,
                "selector_applied_conserved": selector_conserved,
                "release_acknowledgement_applied_conserved": (
                    acknowledgement_conserved
                ),
            }
        )

        lease_program_raw = row.get("lease_program_ids", {})
        if not isinstance(lease_program_raw, Mapping):
            raise TypeError(f"{name}.lease_program_ids must be a mapping")
        lease_program = global_lease_program | {
            _string(lease_id, f"{name}.lease_program_ids key"): _string(
                program_id, f"{name}.lease_program_ids value"
            )
            for lease_id, program_id in lease_program_raw.items()
        }
        row_program_raw = row.get("program_id")
        row_program = (
            None
            if row_program_raw is None
            else _string(row_program_raw, f"{name}.program_id")
        )

        for lease_id in applied:
            if lease_id in lease_ids:
                raise ValueError(f"duplicate applied lease generation: {lease_id}")
            lease_ids.add(lease_id)
            victim = victim_details.get(lease_id, {})
            victim_program_raw = victim.get("program_id")
            program_id = lease_program.get(lease_id)
            if program_id is None and victim_program_raw is not None:
                program_id = _string(
                    victim_program_raw, f"{name}.{lease_id}.program_id"
                )
            if program_id is None:
                program_id = row_program
            if program_id is None:
                raise ValueError(f"{name} has no program mapping for {lease_id}")
            program_ids.add(program_id)
            reclaimed_raw = victim.get("reclaimed_block_generation_ids")
            reclaimed = (
                []
                if reclaimed_raw is None
                else _string_list(
                    reclaimed_raw,
                    f"{name}.{lease_id}.reclaimed_block_generation_ids",
                )
            )
            block_generation_ids.update(reclaimed)

            lost_raw = victim.get("lost_physical_generation_ids")
            lost = (
                []
                if lost_raw is None
                else _string_list(
                    lost_raw, f"{name}.{lease_id}.lost_physical_generation_ids"
                )
            )
            if not set(lost).issubset(reclaimed):
                raise ValueError(
                    f"{name}.{lease_id} loss generations must be reclaimed generations"
                )
            child_id_raw = victim.get("downstream_child_request_id")
            child_id = (
                None
                if child_id_raw is None
                else _string(
                    child_id_raw,
                    f"{name}.{lease_id}.downstream_child_request_id",
                )
            )
            miss_raw = victim.get("child_cache_miss")
            child_miss = (
                None
                if miss_raw is None
                else _bool(miss_raw, f"{name}.{lease_id}.child_cache_miss")
            )
            attributable = bool(lost) and child_id is not None and child_miss is True
            lineage.append(
                {
                    "action_id": action_id,
                    "lease_generation_id": lease_id,
                    "status": "attributable" if attributable else "unattributed",
                    "lost_physical_generation_ids": lost,
                    "downstream_child_request_id": child_id,
                    "child_cache_miss": child_miss,
                }
            )
    rows_count = len(rows)
    all_applied_known = rows_count > 0 and applied_evidence_known == rows_count
    all_acknowledgements_known = (
        rows_count > 0 and acknowledgement_evidence_known == rows_count
    )
    all_predicted_known = rows_count > 0 and len(predicted_reclaim_values) == rows_count
    all_actual_known = rows_count > 0 and len(actual_reclaim_values) == rows_count
    return {
        "observation_count": len(rows),
        "action_count": action_count,
        "predicted_marginal_reclaimable_blocks": (
            sum(predicted_reclaim_values) if all_predicted_known else None
        ),
        "release_acknowledged_lease_ids": (
            sorted(acknowledged_lease_ids) if all_acknowledgements_known else None
        ),
        "release_acknowledged_lease_count": (
            len(acknowledged_lease_ids) if all_acknowledgements_known else None
        ),
        "applied_revoked_lease_ids": sorted(lease_ids) if all_applied_known else None,
        "applied_revoked_lease_count": len(lease_ids) if all_applied_known else None,
        "distinct_applied_lease_victims": (
            len(lease_ids) if all_applied_known else None
        ),
        "affected_programs": len(program_ids) if all_applied_known else None,
        "actual_reclaimed_blocks": (
            sum(actual_reclaim_values) if all_actual_known else None
        ),
        "observed_reclaimed_physical_block_generations": (
            len(block_generation_ids) if block_generation_ids else None
        ),
        "selector_applied_conserved": (
            not mismatches if rows and not selector_unknown else None
        ),
        "selector_applied_mismatch_action_ids": mismatches,
        "selector_applied_unknown_action_ids": selector_unknown,
        "release_acknowledgement_applied_conserved": (
            not acknowledgement_mismatches
            if rows and not acknowledgement_unknown
            else None
        ),
        "release_acknowledgement_mismatch_action_ids": (acknowledgement_mismatches),
        "release_acknowledgement_unknown_action_ids": acknowledgement_unknown,
        "action_accounting": action_accounting,
        "lineage": lineage,
        "lineage_counts": dict(Counter(row["status"] for row in lineage)),
    }


def paired_repeat_deltas(
    candidate_rows: Iterable[Mapping[str, object]],
    baseline_rows: Iterable[Mapping[str, object]],
    metric_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Return deterministic, matched repeat-level absolute and percent deltas."""
    if not metric_names or len(metric_names) != len(set(metric_names)):
        raise ValueError("metric_names must be non-empty and unique")
    candidate = _repeat_index(candidate_rows, "candidate")
    baseline = _repeat_index(baseline_rows, "baseline")
    if set(candidate) != set(baseline):
        raise ValueError("candidate and baseline repeat blocks must match exactly")
    if not candidate:
        raise ValueError("paired repeat rows must not be empty")

    result = []
    for block_id in sorted(candidate):
        metrics: dict[str, dict[str, float | str | None]] = {}
        for metric in metric_names:
            candidate_value = _finite_number(
                _field(candidate[block_id], metric, f"candidate {block_id}"),
                f"candidate {block_id}.{metric}",
            )
            baseline_value = _finite_number(
                _field(baseline[block_id], metric, f"baseline {block_id}"),
                f"baseline {block_id}.{metric}",
            )
            percent_delta = (
                100.0 * (candidate_value - baseline_value) / baseline_value
                if baseline_value != 0.0
                else None
            )
            metrics[metric] = {
                "candidate": candidate_value,
                "baseline": baseline_value,
                "delta": candidate_value - baseline_value,
                "percent_delta": percent_delta,
                "percent_delta_undefined_reason": (
                    "baseline_zero" if percent_delta is None else None
                ),
            }
        result.append({"repeat_block_id": block_id, "metrics": metrics})
    return result


def paired_cluster_bootstrap(
    accl_rows: Iterable[Mapping[str, object]],
    baseline_rows: Iterable[Mapping[str, object]],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Return matched-repeat percentile bootstrap intervals for pooled metrics.

    Each input row is one repeat block and carries raw failure-inclusive JCT and
    admission-wait sequences plus the counts and coverage flags needed to
    reconstruct pooled rates and token metrics. A draw resamples matched block
    IDs once and applies that same sample to both arms.
    """
    draw_count = _nonnegative_int(draws, "draws")
    if draw_count == 0:
        raise ValueError("draws must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    accl = _bootstrap_repeat_index(accl_rows, "ACCL")
    baseline = _bootstrap_repeat_index(baseline_rows, "baseline")
    if set(accl) != set(baseline):
        raise ValueError("ACCL and baseline repeat blocks must match exactly")
    if not accl:
        raise ValueError("paired bootstrap repeat rows must not be empty")

    block_ids = sorted(accl)
    accl_point = _pooled_bootstrap_metrics([accl[key] for key in block_ids])
    baseline_point = _pooled_bootstrap_metrics([baseline[key] for key in block_ids])
    absolute_samples = {metric: [] for metric in _BOOTSTRAP_METRICS}
    percent_samples = {metric: [] for metric in _BOOTSTRAP_METRICS}
    absolute_complete = {metric: True for metric in _BOOTSTRAP_METRICS}
    percent_complete = {metric: True for metric in _BOOTSTRAP_METRICS}
    bootstrap_baseline_zero = {metric: False for metric in _BOOTSTRAP_METRICS}
    bootstrap_metric_unavailable = {metric: False for metric in _BOOTSTRAP_METRICS}

    rng = random.Random(seed)
    for _ in range(draw_count):
        sampled_ids = [block_ids[rng.randrange(len(block_ids))] for _ in block_ids]
        accl_draw = _pooled_bootstrap_metrics([accl[key] for key in sampled_ids])
        baseline_draw = _pooled_bootstrap_metrics(
            [baseline[key] for key in sampled_ids]
        )
        for metric in _BOOTSTRAP_METRICS:
            accl_value = accl_draw[metric]
            baseline_value = baseline_draw[metric]
            if accl_value is None or baseline_value is None:
                absolute_complete[metric] = False
                percent_complete[metric] = False
                bootstrap_metric_unavailable[metric] = True
                continue
            absolute = float(accl_value) - float(baseline_value)
            absolute_samples[metric].append(absolute)
            if baseline_value == 0:
                percent_complete[metric] = False
                bootstrap_baseline_zero[metric] = True
            else:
                percent_samples[metric].append(100.0 * absolute / float(baseline_value))

    metrics: dict[str, dict[str, Any]] = {}
    for metric in _BOOTSTRAP_METRICS:
        accl_value = accl_point[metric]
        baseline_value = baseline_point[metric]
        point_available = accl_value is not None and baseline_value is not None
        absolute_delta = (
            float(accl_value) - float(baseline_value) if point_available else None
        )
        baseline_zero = point_available and baseline_value == 0
        percent_delta = (
            100.0 * absolute_delta / float(baseline_value)
            if absolute_delta is not None and not baseline_zero
            else None
        )
        absolute_ci = (
            _bootstrap_interval(absolute_samples[metric])
            if point_available and absolute_complete[metric]
            else None
        )
        percent_ci = (
            _bootstrap_interval(percent_samples[metric])
            if point_available and percent_complete[metric]
            else None
        )
        metrics[metric] = {
            "accl": accl_value,
            "baseline": baseline_value,
            "absolute_delta": absolute_delta,
            "percent_delta": percent_delta,
            "absolute_delta_95ci": absolute_ci,
            "percent_delta_95ci": percent_ci,
            "absolute_delta_95ci_undefined_reason": (
                "metric_unavailable"
                if not point_available
                else "bootstrap_metric_unavailable"
                if not absolute_complete[metric]
                else None
            ),
            "percent_delta_undefined_reason": (
                "metric_unavailable"
                if not point_available
                else "baseline_zero"
                if baseline_zero
                else None
            ),
            "percent_delta_95ci_undefined_reason": (
                "metric_unavailable"
                if not point_available
                else "bootstrap_metric_unavailable"
                if bootstrap_metric_unavailable[metric]
                else "baseline_zero"
                if baseline_zero
                else "bootstrap_baseline_zero"
                if bootstrap_baseline_zero[metric]
                else None
            ),
        }

    return {
        "method": "matched_repeat_block_percentile_bootstrap",
        "draws": draw_count,
        "seed": seed,
        "ci_percentiles": [0.025, 0.975],
        "repeat_block_count": len(block_ids),
        "repeat_block_ids": block_ids,
        "metrics": metrics,
    }


def _bootstrap_repeat_index(
    rows: Iterable[Mapping[str, object]], arm: str
) -> dict[str, dict[str, Any]]:
    indexed = _repeat_index(rows, arm)
    result: dict[str, dict[str, Any]] = {}
    for block_id, row in indexed.items():
        name = f"{arm} repeat {block_id}"
        workflow_jct_ms = _nonnegative_number_sequence(
            _field(row, "workflow_jct_ms", name),
            f"{name}.workflow_jct_ms",
            nonempty=True,
        )
        admission_wait_ms = _nonnegative_number_sequence(
            _field(row, "admission_wait_ms", name),
            f"{name}.admission_wait_ms",
            nonempty=False,
        )
        valid_completed = _nonnegative_int(
            _field(row, "valid_completed", name), f"{name}.valid_completed"
        )
        slo_good = _nonnegative_int(_field(row, "slo_good", name), f"{name}.slo_good")
        observation_wall_s = _finite_number(
            _field(row, "observation_wall_s", name),
            f"{name}.observation_wall_s",
        )
        if observation_wall_s <= 0.0:
            raise ValueError(f"{name}.observation_wall_s must be positive")
        if valid_completed > len(workflow_jct_ms):
            raise ValueError(f"{name}.valid_completed exceeds submitted workflow count")
        if slo_good > valid_completed:
            raise ValueError(f"{name}.slo_good exceeds valid_completed")
        continuation_computed_tokens = _nonnegative_int(
            _field(row, "continuation_computed_tokens", name),
            f"{name}.continuation_computed_tokens",
        )
        all_computed_tokens = _nonnegative_int(
            _field(row, "all_computed_tokens", name),
            f"{name}.all_computed_tokens",
        )
        if continuation_computed_tokens > all_computed_tokens:
            raise ValueError(
                f"{name}.continuation_computed_tokens exceeds all_computed_tokens"
            )
        result[block_id] = {
            "workflow_jct_ms": workflow_jct_ms,
            "valid_completed": valid_completed,
            "slo_good": slo_good,
            "observation_wall_s": observation_wall_s,
            "admission_wait_ms": admission_wait_ms,
            "continuation_computed_tokens": continuation_computed_tokens,
            "all_computed_tokens": all_computed_tokens,
            "token_telemetry_complete": _bool(
                _field(row, "token_telemetry_complete", name),
                f"{name}.token_telemetry_complete",
            ),
            "effective_prompt_tokens": _nonnegative_int(
                _field(row, "effective_prompt_tokens", name),
                f"{name}.effective_prompt_tokens",
            ),
            "effective_prompt_token_telemetry_complete": _bool(
                _field(
                    row,
                    "effective_prompt_token_telemetry_complete",
                    name,
                ),
                f"{name}.effective_prompt_token_telemetry_complete",
            ),
            "actual_victim_count": _nonnegative_int(
                _field(row, "actual_victim_count", name),
                f"{name}.actual_victim_count",
            ),
        }
    return result


def _nonnegative_number_sequence(
    value: object, field: str, *, nonempty: bool
) -> list[float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence of numbers")
    result = []
    for index, item in enumerate(value):
        number = _finite_number(item, f"{field}[{index}]")
        if number < 0.0:
            raise ValueError(f"{field} values must be non-negative")
        result.append(number)
    if nonempty and not result:
        raise ValueError(f"{field} must not be empty")
    return result


def _pooled_bootstrap_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, float | int | None]:
    workflow_jct_ms = [value for row in rows for value in row["workflow_jct_ms"]]
    admission_wait_ms = [value for row in rows for value in row["admission_wait_ms"]]
    observation_wall_s = sum(row["observation_wall_s"] for row in rows)
    valid_completed = sum(row["valid_completed"] for row in rows)
    slo_good = sum(row["slo_good"] for row in rows)
    continuation_computed_tokens = sum(
        row["continuation_computed_tokens"] for row in rows
    )
    all_computed_tokens = sum(row["all_computed_tokens"] for row in rows)
    effective_prompt_tokens = sum(row["effective_prompt_tokens"] for row in rows)
    token_telemetry_complete = all(row["token_telemetry_complete"] for row in rows)
    effective_prompt_token_telemetry_complete = all(
        row["effective_prompt_token_telemetry_complete"] for row in rows
    )
    return {
        "failure_inclusive_jct_ms_mean": statistics.fmean(workflow_jct_ms),
        "failure_inclusive_jct_ms_p95": linear_percentile(workflow_jct_ms, 0.95),
        "throughput_workflows_per_s": valid_completed / observation_wall_s,
        "slo_goodput_workflows_per_s": slo_good / observation_wall_s,
        "admission_wait_p95_ms": (
            linear_percentile(admission_wait_ms, 0.95) if admission_wait_ms else None
        ),
        "continuation_computed_tokens": (
            continuation_computed_tokens if token_telemetry_complete else None
        ),
        "all_computed_tokens": (
            all_computed_tokens if token_telemetry_complete else None
        ),
        "compute_amplification": (
            all_computed_tokens / effective_prompt_tokens
            if token_telemetry_complete
            and effective_prompt_token_telemetry_complete
            and effective_prompt_tokens
            else None
        ),
        "actual_victim_count": sum(row["actual_victim_count"] for row in rows),
    }


def _bootstrap_interval(values: Sequence[float]) -> list[float]:
    return [
        linear_percentile(values, 0.025),
        linear_percentile(values, 0.975),
    ]


def _repeat_index(
    rows: Iterable[Mapping[str, object]], arm: str
) -> dict[str, Mapping[str, object]]:
    result: dict[str, Mapping[str, object]] = {}
    for index, row in enumerate(_materialize_rows(rows, f"{arm} repeat row")):
        name = f"{arm} repeat row {index}"
        block_id = _string(
            _field(row, "repeat_block_id", name), f"{name}.repeat_block_id"
        )
        if block_id in result:
            raise ValueError(f"duplicate {arm} repeat_block_id: {block_id}")
        result[block_id] = row
    return result
