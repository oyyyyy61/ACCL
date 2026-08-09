"""SWE-Bench trace extraction and provenance checks for E1."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


EVENT_SCHEMA_VERSION = "ml_ttl_e1_event_v1"
MEASURED_DURATION_ORIGIN = "measured_server_inter_request"
GENERATED_DURATION_ORIGIN = "generated_lognormal_replay"
ALLOWED_OUTCOMES = {"reuse", "terminal", "cancelled", "censored"}
FORBIDDEN_FEATURE_NAMES = {
    "duration_ms",
    "eval_logs",
    "fail_to_pass",
    "generated_patch",
    "gold_patch",
    "next_arrival_time_s",
    "outcome",
    "pass_to_pass",
    "patch",
    "target",
    "test_patch",
}


@dataclass(frozen=True)
class TraceEvent:
    """One TTL decision and its subsequent logical reuse outcome."""

    event_id: str
    dataset: str
    program_id: str
    repo: str
    tool_name: str
    turn_index: int
    decision_time_s: float | None
    next_arrival_time_s: float | None
    duration_ms: float | None
    outcome: str
    duration_origin: str
    source_id: str
    source_order: float
    features: dict[str, str | int | float | bool | None]
    action_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON representation."""
        return {"schema_version": EVENT_SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TraceEvent":
        """Construct and validate an event from canonical JSON."""
        if value.get("schema_version") != EVENT_SCHEMA_VERSION:
            raise ValueError("unsupported E1 event schema")
        event = cls(
            event_id=str(value["event_id"]),
            dataset=str(value["dataset"]),
            program_id=str(value["program_id"]),
            repo=str(value["repo"]),
            tool_name=str(value["tool_name"]),
            turn_index=int(value["turn_index"]),
            decision_time_s=_optional_float(value.get("decision_time_s")),
            next_arrival_time_s=_optional_float(
                value.get("next_arrival_time_s")
            ),
            duration_ms=_optional_float(value.get("duration_ms")),
            outcome=str(value["outcome"]),
            duration_origin=str(value["duration_origin"]),
            source_id=str(value["source_id"]),
            source_order=float(value["source_order"]),
            features=dict(value.get("features", {})),
            action_hash=(
                None
                if value.get("action_hash") is None
                else str(value["action_hash"])
            ),
        )
        validate_event(event)
        return event


@dataclass(frozen=True)
class ExtractionSummary:
    """Integrity counters produced while adapting one trace source."""

    source_id: str
    events: int
    programs: int
    repos: int
    tools: int
    observed_reuse_events: int
    duration_origin: str
    mismatched_programs: int
    skipped_programs: int
    exact_request_id_programs: int
    positional_fallback_programs: int
    unmatched_scheduler_requests: int
    invalid_action_responses: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _RequestInterval:
    """One server request paired across arrival and departure events."""

    request_id: str | None
    arrival_wall_s: float
    departure_wall_s: float
    arrival_monotonic_ns: int | None
    departure_monotonic_ns: int | None


def validate_event(event: TraceEvent) -> None:
    """Validate target provenance and decision-time feature boundaries."""
    if not event.event_id or not event.program_id or not event.tool_name:
        raise ValueError("event_id, program_id, and tool_name are required")
    if not event.dataset.lower().startswith("swe"):
        raise ValueError("E1 only accepts the SWE-Bench dataset family")
    if event.turn_index < 0:
        raise ValueError("turn_index must be non-negative")
    if event.outcome not in ALLOWED_OUTCOMES:
        raise ValueError(f"unsupported event outcome: {event.outcome}")
    if event.outcome == "reuse":
        if event.duration_ms is None or event.duration_ms <= 0.0:
            raise ValueError("reuse events require a positive duration_ms")
    if event.duration_ms is not None and not math.isfinite(event.duration_ms):
        raise ValueError("duration_ms must be finite")
    if (
        event.decision_time_s is not None
        and event.next_arrival_time_s is not None
        and event.next_arrival_time_s <= event.decision_time_s
    ):
        raise ValueError("next arrival must follow the TTL decision")
    feature_names = {name.lower() for name in event.features}
    forbidden = sorted(feature_names & FORBIDDEN_FEATURE_NAMES)
    if forbidden:
        raise ValueError(f"post-outcome or evaluator features found: {forbidden}")
    for name, value in event.features.items():
        if not name or not isinstance(value, (str, int, float, bool, type(None))):
            raise ValueError("features must contain named scalar values")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"feature {name} must be finite")


def load_canonical_events(path: Path) -> tuple[TraceEvent, ...]:
    """Load canonical E1 events from JSON Lines."""
    events: list[TraceEvent] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                events.append(TraceEvent.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid canonical event at {path}:{line_number}: {error}"
                ) from error
    _validate_event_collection(events)
    return tuple(events)


def write_canonical_events(path: Path, events: Iterable[TraceEvent]) -> None:
    """Write sanitized E1 events as deterministic JSON Lines."""
    event_list = list(events)
    _validate_event_collection(event_list)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in event_list:
            handle.write(
                json.dumps(
                    event.to_dict(),
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")


def load_swebench_records(
    path: Path,
) -> tuple[tuple[dict[str, Any], ...], dict[str, dict[str, Any]]]:
    """Load local SWE-Bench records by source order and instance ID."""
    rows: list[dict[str, Any]] = []
    by_instance: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_source_index"] = source_index
            instance_id = str(row["instance_id"])
            if instance_id in by_instance:
                raise ValueError(f"duplicate SWE-Bench instance: {instance_id}")
            rows.append(row)
            by_instance[instance_id] = row
    if not rows:
        raise ValueError(f"empty SWE-Bench metadata: {path}")
    return tuple(rows), by_instance


def extract_continuum_replay_events(
    result_paths: Iterable[Path],
    metadata_path: Path,
    source_id: str,
) -> tuple[tuple[TraceEvent, ...], ExtractionSummary]:
    """Adapt the existing SWE-Bench replay as a synthetic negative control."""
    metadata_rows, _ = load_swebench_records(metadata_path)
    events: list[TraceEvent] = []
    programs: set[str] = set()
    repos: set[str] = set()
    tools: set[str] = set()
    warnings: list[str] = []
    for path in result_paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        if str(result.get("workload", {}).get("dataset_kind")) != "swebench":
            raise ValueError(f"non-SWE-Bench replay source: {path}")
        trace_source = str(
            result.get("methodology", {}).get("tool_latency_trace_source", "")
        ).lower()
        if "synthetic" not in trace_source:
            raise ValueError(
                "Continuum replay provenance did not declare synthetic timing"
            )
        phases = [
            phase
            for phase in result.get("phases", [])
            if phase.get("name") == "program_fcfs"
        ]
        if len(phases) != 1:
            raise ValueError(f"expected one program_fcfs phase in {path}")
        run_tag = path.stem
        for program in phases[0].get("program_results", []):
            source_index = int(program["source_index"])
            if source_index >= len(metadata_rows):
                raise ValueError(f"invalid source index {source_index} in {path}")
            metadata = metadata_rows[source_index]
            program_id = str(metadata["instance_id"])
            repo = str(metadata["repo"])
            requests = list(program.get("requests", []))
            prior_gaps: list[float] = []
            for request in requests[:-1]:
                duration_ms = float(request["tool_duration_ms"])
                turn_index = int(request["turn_index"])
                tool_name = str(request.get("tool_name") or "unknown")
                features = _decision_features(
                    metadata=metadata,
                    turn_index=turn_index,
                    action_text=None,
                    context_chars=None,
                    previous_observation_chars=None,
                    prior_gaps_ms=prior_gaps,
                    prompt_tokens=_optional_int(request.get("prompt_tokens")),
                )
                event = TraceEvent(
                    event_id=(
                        f"{source_id}:{run_tag}:{program_id}:turn-{turn_index}"
                    ),
                    dataset="swebench_verified",
                    program_id=program_id,
                    repo=repo,
                    tool_name=tool_name,
                    turn_index=turn_index,
                    decision_time_s=None,
                    next_arrival_time_s=None,
                    duration_ms=duration_ms,
                    outcome="reuse",
                    duration_origin=GENERATED_DURATION_ORIGIN,
                    source_id=source_id,
                    source_order=_source_order(metadata, source_index),
                    features=features,
                    action_hash=None,
                )
                validate_event(event)
                events.append(event)
                programs.add(program_id)
                repos.add(repo)
                tools.add(tool_name)
                prior_gaps.append(duration_ms)
    if not events:
        warnings.append("No reusable replay intervals were found.")
    _validate_event_collection(events)
    summary = ExtractionSummary(
        source_id=source_id,
        events=len(events),
        programs=len(programs),
        repos=len(repos),
        tools=len(tools),
        observed_reuse_events=sum(
            event.outcome == "reuse" for event in events
        ),
        duration_origin=GENERATED_DURATION_ORIGIN,
        mismatched_programs=0,
        skipped_programs=0,
        exact_request_id_programs=0,
        positional_fallback_programs=0,
        unmatched_scheduler_requests=0,
        invalid_action_responses=0,
        warnings=tuple(warnings),
    )
    return tuple(events), summary


def extract_scheduler_bundle_events(
    scheduler_path: Path,
    trajectory_root: Path,
    metadata_path: Path,
    source_id: str,
) -> tuple[tuple[TraceEvent, ...], ExtractionSummary]:
    """Join Continuum server timestamps with mini-swe-agent trajectories."""
    scheduler = json.loads(scheduler_path.read_text(encoding="utf-8"))
    if not isinstance(scheduler, dict):
        raise ValueError("scheduler_timestamps must be a job-keyed object")
    _, metadata_by_instance = load_swebench_records(metadata_path)
    trajectory_files = sorted(trajectory_root.rglob("*.traj.json"))
    if not trajectory_files:
        raise ValueError(f"no mini-swe-agent trajectories in {trajectory_root}")

    events: list[TraceEvent] = []
    programs: set[str] = set()
    repos: set[str] = set()
    tools: set[str] = set()
    mismatched_programs = 0
    skipped_programs = 0
    exact_request_id_programs = 0
    positional_fallback_programs = 0
    unmatched_scheduler_requests = 0
    invalid_action_responses = 0
    warnings: list[str] = []
    seen_jobs: set[str] = set()
    for path in trajectory_files:
        trajectory = json.loads(path.read_text(encoding="utf-8"))
        instance_id = str(
            trajectory.get("instance_id")
            or trajectory.get("info", {}).get("instance_id")
            or path.parent.name
        )
        metadata = metadata_by_instance.get(instance_id)
        if metadata is None:
            skipped_programs += 1
            warnings.append(f"Missing SWE-Bench metadata for {instance_id}.")
            continue
        job_id = _trajectory_job_id(trajectory)
        history = scheduler.get(job_id)
        if history is None:
            history = scheduler.get(str(int(job_id))) if job_id.isdigit() else None
        if history is None:
            skipped_programs += 1
            warnings.append(f"Missing scheduler history for job {job_id}.")
            continue
        if job_id in seen_jobs:
            raise ValueError(f"duplicate mini-swe-agent job_id: {job_id}")
        seen_jobs.add(job_id)
        event_job_ids = {
            str(item["job_id"])
            for item in history
            if isinstance(item, dict) and item.get("job_id") is not None
        }
        if event_job_ids and event_job_ids != {job_id}:
            mismatched_programs += 1
            warnings.append(
                f"Scheduler event job mismatch for {instance_id}: "
                f"trajectory={job_id}, events={sorted(event_job_ids)}."
            )
            continue
        try:
            intervals, exact_join = _request_intervals(history)
        except ValueError as error:
            mismatched_programs += 1
            warnings.append(f"Invalid server history for {instance_id}: {error}")
            continue
        if not intervals:
            mismatched_programs += 1
            warnings.append(f"No complete server requests for {instance_id}.")
            continue
        if exact_join:
            assistant_messages = _assistant_response_messages(trajectory)
            scheduler_ids = [interval.request_id for interval in intervals]
            response_ids = [message[2] for message in assistant_messages]
            unmatched = len(set(scheduler_ids) - set(response_ids))
            unmatched_scheduler_requests += unmatched
            if (
                any(response_id is None for response_id in response_ids)
                or len(response_ids) != len(set(response_ids))
                or scheduler_ids != response_ids
            ):
                mismatched_programs += 1
                warnings.append(
                    f"Request-ID mismatch for {instance_id}: "
                    f"server={len(scheduler_ids)}, "
                    f"trajectory={len(response_ids)}, unmatched={unmatched}."
                )
                continue
            exact_request_id_programs += 1
        else:
            assistant_messages = [
                (message_index, text, None)
                for message_index, text in _assistant_action_messages(
                    trajectory
                )
            ]
            if len(assistant_messages) != len(intervals):
                mismatched_programs += 1
                warnings.append(
                    f"Turn mismatch for {instance_id}: "
                    f"requests={len(intervals)}, "
                    f"bash_actions={len(assistant_messages)}."
                )
                continue
            positional_fallback_programs += 1

        try:
            program_events, invalid_actions = _build_program_events(
                metadata=metadata,
                source_id=source_id,
                instance_id=instance_id,
                trajectory=trajectory,
                intervals=intervals,
                assistant_messages=assistant_messages,
            )
        except ValueError as error:
            mismatched_programs += 1
            warnings.append(f"Invalid timing for {instance_id}: {error}")
            continue
        invalid_action_responses += invalid_actions
        events.extend(program_events)
        if program_events:
            programs.add(instance_id)
            repos.add(str(metadata["repo"]))
            tools.update(event.tool_name for event in program_events)

    unused_jobs = {str(job_id) for job_id in scheduler} - seen_jobs
    for job_id in sorted(unused_jobs):
        history = scheduler[job_id]
        unmatched = sum(
            isinstance(item, dict)
            and _request_event_kind(item) == "arrival"
            for item in history
        )
        unmatched_scheduler_requests += unmatched
        warnings.append(
            f"Scheduler job {job_id} has no matching trajectory: "
            f"{unmatched} requests."
        )
    mismatched_programs += len(unused_jobs)

    _validate_event_collection(events)
    summary = ExtractionSummary(
        source_id=source_id,
        events=len(events),
        programs=len(programs),
        repos=len(repos),
        tools=len(tools),
        observed_reuse_events=sum(
            event.outcome == "reuse" for event in events
        ),
        duration_origin=MEASURED_DURATION_ORIGIN,
        mismatched_programs=mismatched_programs,
        skipped_programs=skipped_programs,
        exact_request_id_programs=exact_request_id_programs,
        positional_fallback_programs=positional_fallback_programs,
        unmatched_scheduler_requests=unmatched_scheduler_requests,
        invalid_action_responses=invalid_action_responses,
        warnings=tuple(warnings[:100]),
    )
    return tuple(events), summary


def _build_program_events(
    *,
    metadata: dict[str, Any],
    source_id: str,
    instance_id: str,
    trajectory: dict[str, Any],
    intervals: list[_RequestInterval],
    assistant_messages: list[tuple[int, str, str | None]],
) -> tuple[list[TraceEvent], int]:
    """Build tool-decision events after request alignment is established."""
    messages = list(trajectory.get("messages", []))
    prior_gaps: list[float] = []
    events: list[TraceEvent] = []
    invalid_actions = 0
    for turn_index, (message_index, action_text, _) in enumerate(
        assistant_messages
    ):
        tool_name, action = parse_bash_action(action_text)
        if not action:
            invalid_actions += 1
            continue
        interval = intervals[turn_index]
        if turn_index + 1 < len(intervals):
            next_interval = intervals[turn_index + 1]
            duration_ms = _inter_request_gap_ms(interval, next_interval)
            if duration_ms <= 0.0:
                raise ValueError(
                    f"non-positive gap at request {turn_index}: "
                    f"{duration_ms:.6f} ms"
                )
            next_arrival_time_s = next_interval.arrival_wall_s
            outcome = "reuse"
        else:
            duration_ms = None
            next_arrival_time_s = None
            outcome = _trajectory_final_outcome(trajectory)
        features = _decision_features(
            metadata=metadata,
            turn_index=turn_index,
            action_text=action,
            context_chars=sum(
                len(_message_text(message))
                for message in messages[: message_index + 1]
            ),
            previous_observation_chars=_previous_observation_chars(
                messages, message_index
            ),
            prior_gaps_ms=prior_gaps,
            prompt_tokens=None,
        )
        event = TraceEvent(
            event_id=f"{source_id}:{instance_id}:turn-{turn_index}",
            dataset="swebench_verified",
            program_id=instance_id,
            repo=str(metadata["repo"]),
            tool_name=tool_name,
            turn_index=turn_index,
            decision_time_s=interval.departure_wall_s,
            next_arrival_time_s=next_arrival_time_s,
            duration_ms=duration_ms,
            outcome=outcome,
            duration_origin=MEASURED_DURATION_ORIGIN,
            source_id=source_id,
            source_order=_source_order(
                metadata, int(metadata.get("_source_index", 0))
            ),
            features=features,
            action_hash=_text_hash(action),
        )
        validate_event(event)
        events.append(event)
        if duration_ms is not None:
            prior_gaps.append(duration_ms)
    return events, invalid_actions


def _request_intervals(
    history: Any,
) -> tuple[list[_RequestInterval], bool]:
    """Pair server events, preferring exact request IDs when available."""
    if not isinstance(history, list):
        raise ValueError("scheduler job history must be a list")
    timing_events = [
        item
        for item in history
        if isinstance(item, dict) and _request_event_kind(item) is not None
    ]
    if not timing_events:
        return [], False
    has_request_ids = any(item.get("request_id") for item in timing_events)
    if not has_request_ids:
        arrivals, departures = _request_timestamps(history)
        if len(arrivals) != len(departures):
            raise ValueError(
                f"arrival/departure mismatch: {len(arrivals)}/{len(departures)}"
            )
        return [
            _RequestInterval(
                request_id=None,
                arrival_wall_s=arrival,
                departure_wall_s=departure,
                arrival_monotonic_ns=None,
                departure_monotonic_ns=None,
            )
            for arrival, departure in zip(arrivals, departures)
        ], False

    by_request: dict[str, dict[str, float | int]] = {}
    arrival_order: list[str] = []
    for item in timing_events:
        request_id_value = item.get("request_id")
        if not request_id_value:
            raise ValueError("mixed request-ID and positional timing events")
        request_id = str(request_id_value)
        kind = _request_event_kind(item)
        assert kind is not None
        record = by_request.setdefault(request_id, {})
        if kind in record:
            raise ValueError(f"duplicate {kind} for request {request_id}")
        record[kind] = _request_wall_time(item, kind)
        monotonic_ns = _optional_monotonic_ns(item)
        if monotonic_ns is not None:
            record[f"{kind}_monotonic_ns"] = monotonic_ns
        if kind == "arrival":
            arrival_order.append(request_id)
    intervals = []
    for request_id in arrival_order:
        record = by_request[request_id]
        if "departure" not in record:
            raise ValueError(f"missing departure for request {request_id}")
        arrival_wall_s = float(record["arrival"])
        departure_wall_s = float(record["departure"])
        if departure_wall_s < arrival_wall_s:
            raise ValueError(f"departure precedes arrival for {request_id}")
        intervals.append(
            _RequestInterval(
                request_id=request_id,
                arrival_wall_s=arrival_wall_s,
                departure_wall_s=departure_wall_s,
                arrival_monotonic_ns=_optional_int(
                    record.get("arrival_monotonic_ns")
                ),
                departure_monotonic_ns=_optional_int(
                    record.get("departure_monotonic_ns")
                ),
            )
        )
    if len(intervals) != len(by_request):
        raise ValueError("server history contains a departure without arrival")
    return intervals, True


def _request_event_kind(item: dict[str, Any]) -> str | None:
    event_type = str(item.get("event_type") or "").lower()
    if "arrival" in event_type or "Request_arrival_time" in item:
        return "arrival"
    if "departure" in event_type or "Request_departure_time" in item:
        return "departure"
    return None


def _request_wall_time(item: dict[str, Any], kind: str) -> float:
    key = (
        "Request_arrival_time" if kind == "arrival" else "Request_departure_time"
    )
    value = item.get("wall_time_s", item.get(key))
    if value is None:
        raise ValueError(f"missing wall time for {kind} event")
    return float(value)


def _optional_monotonic_ns(item: dict[str, Any]) -> int | None:
    value = item.get("monotonic_ns", item.get("monotonic_time_ns"))
    return None if value is None else int(value)


def _inter_request_gap_ms(
    current: _RequestInterval, next_interval: _RequestInterval
) -> float:
    if (
        current.departure_monotonic_ns is not None
        and next_interval.arrival_monotonic_ns is not None
    ):
        return (
            next_interval.arrival_monotonic_ns
            - current.departure_monotonic_ns
        ) / 1_000_000.0
    return (
        next_interval.arrival_wall_s - current.departure_wall_s
    ) * 1000.0


def parse_bash_action(text: str) -> tuple[str, str]:
    """Parse the tool label with the same fenced-bash rule as Continuum."""
    classification, tool_name, action = classify_bash_action(text)
    if classification != "valid_action":
        return "unknown", ""
    return tool_name, action


def classify_bash_action(text: str) -> tuple[str, str, str]:
    """Classify one response's fenced-bash action without using outcomes."""
    actions = re.findall(r"```bash\s*\n(.*?)\n```", text, re.DOTALL)
    if not actions:
        return "no_action", "unknown", ""
    if len(actions) != 1:
        return "multiple_actions", "unknown", ""
    action = actions[0].strip()
    words = action.split()
    if not words:
        return "no_action", "unknown", ""
    return "valid_action", words[0], action


def summarize_events(events: Iterable[TraceEvent]) -> dict[str, Any]:
    """Return data-readiness statistics for canonical events."""
    rows = list(events)
    _validate_event_collection(rows)
    origins = sorted({event.duration_origin for event in rows})
    reuse = [
        event
        for event in rows
        if event.outcome == "reuse" and event.duration_ms is not None
    ]
    durations = [float(event.duration_ms) for event in reuse]
    feature_coverage: dict[str, float] = {}
    feature_names = sorted({name for event in rows for name in event.features})
    for name in feature_names:
        feature_coverage[name] = sum(
            event.features.get(name) is not None for event in rows
        ) / len(rows)
    return {
        "events": len(rows),
        "programs": len({event.program_id for event in rows}),
        "repos": len({event.repo for event in rows}),
        "tools": len({event.tool_name for event in rows}),
        "reuse_events": len(reuse),
        "censored_events": sum(event.outcome == "censored" for event in rows),
        "duration_origins": origins,
        "all_durations_measured": origins == [MEASURED_DURATION_ORIGIN],
        "duration_ms": (
            {
                "mean": statistics.fmean(durations),
                "min": min(durations),
                "max": max(durations),
            }
            if durations
            else None
        ),
        "feature_coverage": feature_coverage,
    }


def _decision_features(
    *,
    metadata: dict[str, Any],
    turn_index: int,
    action_text: str | None,
    context_chars: int | None,
    previous_observation_chars: int | None,
    prior_gaps_ms: list[float],
    prompt_tokens: int | None,
) -> dict[str, str | int | float | bool | None]:
    problem = str(metadata.get("problem_statement") or "")
    action = action_text or ""
    return {
        "problem_chars": len(problem),
        "problem_lines": len(problem.splitlines()),
        "problem_code_fences": problem.count("```"),
        "turn_index": turn_index,
        "action_chars": len(action) if action_text is not None else None,
        "action_lines": len(action.splitlines()) if action_text is not None else None,
        "action_tokens": len(action.split()) if action_text is not None else None,
        "action_pipe_count": action.count("|") if action_text is not None else None,
        "action_redirect_count": (
            action.count(">") + action.count("<")
            if action_text is not None
            else None
        ),
        "context_chars": context_chars,
        "previous_observation_chars": previous_observation_chars,
        "prior_gap_count": len(prior_gaps_ms),
        "prior_gap_last_ms": prior_gaps_ms[-1] if prior_gaps_ms else None,
        "prior_gap_mean_ms": (
            statistics.fmean(prior_gaps_ms) if prior_gaps_ms else None
        ),
        "prompt_tokens": prompt_tokens,
    }


def _trajectory_job_id(trajectory: dict[str, Any]) -> str:
    config = trajectory.get("info", {}).get("config", {})
    job_id = config.get("model", {}).get("job_id")
    if job_id is None:
        raise ValueError("trajectory is missing info.config.model.job_id")
    return str(job_id)


def _request_timestamps(
    history: Any,
) -> tuple[list[float], list[float]]:
    if not isinstance(history, list):
        raise ValueError("scheduler job history must be a list")
    arrivals: list[float] = []
    departures: list[float] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        if "Request_arrival_time" in item:
            arrivals.append(float(item["Request_arrival_time"]))
        if "Request_departure_time" in item:
            departures.append(float(item["Request_departure_time"]))
    for index in range(min(len(arrivals), len(departures))):
        if departures[index] < arrivals[index]:
            raise ValueError("request departure precedes its arrival")
    return arrivals, departures


def _assistant_action_messages(
    trajectory: dict[str, Any],
) -> list[tuple[int, str]]:
    """Return assistant messages containing exactly one fenced bash action."""
    result: list[tuple[int, str]] = []
    for index, message in enumerate(trajectory.get("messages", [])):
        if message.get("role") != "assistant":
            continue
        text = _message_text(message)
        _, action = parse_bash_action(text)
        if action:
            result.append((index, text))
    return result


def _assistant_response_messages(
    trajectory: dict[str, Any],
) -> list[tuple[int, str, str | None]]:
    """Return all assistant model responses and their exact server IDs."""
    result: list[tuple[int, str, str | None]] = []
    for index, message in enumerate(trajectory.get("messages", [])):
        if message.get("role") != "assistant":
            continue
        response = message.get("extra", {}).get("response", {})
        response_id = response.get("id") if isinstance(response, dict) else None
        result.append(
            (
                index,
                _message_text(message),
                None if response_id is None else str(response_id),
            )
        )
    return result


def _trajectory_final_outcome(trajectory: dict[str, Any]) -> str:
    status = str(trajectory.get("info", {}).get("exit_status") or "").lower()
    if not status:
        return "censored"
    if "limitsexceeded" in status:
        return "censored"
    if any(token in status for token in ("cancel", "interrupt", "timeout")):
        return "cancelled"
    return "terminal"


def _message_text(message: dict[str, Any]) -> str:
    value = message.get("content", "")
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _previous_observation_chars(
    messages: list[dict[str, Any]], assistant_index: int
) -> int | None:
    for message in reversed(messages[:assistant_index]):
        if message.get("role") == "user":
            return len(_message_text(message))
    return None


def _source_order(metadata: dict[str, Any], fallback: int) -> float:
    created_at = metadata.get("created_at")
    if created_at:
        try:
            return datetime.fromisoformat(
                str(created_at).replace("Z", "+00:00")
            ).timestamp()
        except ValueError:
            pass
    return float(fallback)


def _validate_event_collection(events: Iterable[TraceEvent]) -> None:
    seen: set[str] = set()
    for event in events:
        validate_event(event)
        if event.event_id in seen:
            raise ValueError(f"duplicate event_id: {event.event_id}")
        seen.add(event.event_id)


def _text_hash(value: str) -> str | None:
    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)
