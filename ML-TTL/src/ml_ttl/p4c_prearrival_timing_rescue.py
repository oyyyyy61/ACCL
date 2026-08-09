"""Run the P4c pre-arrival timing-rescue gate."""

from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import json
import shlex
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import e1t_online_load_canary as e1t  # noqa: E402
from ml_ttl import p4b_factorized_headroom as p4b  # noqa: E402
from ml_ttl.e1u_load_calibration import load_config  # noqa: E402

RUN_ID = "p4c_20260801_qwen3_8b_single_4090_prearrival_timing_rescue_v1"
BASE_CONFIG = p4b.BASE_CONFIG
GRACE_MS = (20.0, 250.0)
PAIR_GRACES_MS = ((20.0, 250.0), (250.0, 20.0))
POST_ARRIVAL_CAP_MS = 1000.0
OFFERED_WORKFLOWS_PER_S = 3.8
EXPECTED_SOURCE_LEASES_PER_SESSION = 17
REFERENCE_TOKEN_ANOMALY = 4576
MIN_FAILURE_REDUCTION_FRACTION = 0.8
MIN_TOKEN_RECOVERY_FRACTION = 0.75


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def fixed_prearrival_ttls(
    base_values: list[float], outcomes: list[str], grace_ms: float,
) -> list[float]:
    """Keep the frozen oracle source set and replace only positive TTLs."""

    if grace_ms <= 0.0:
        raise ValueError("pre-arrival grace must be positive")
    if len(base_values) != len(outcomes):
        raise ValueError("TTL values and outcomes must have the same length")
    return [
        grace_ms if value > 0.0 and outcome == "reuse" else 0.0
        for value, outcome in zip(base_values, outcomes, strict=True)
    ]


def pair_arm_names(pair_index: int) -> tuple[str, str]:
    return tuple(
        f"prearrival_{int(grace_ms)}_pair{pair_index}"
        for grace_ms in PAIR_GRACES_MS[pair_index]
    )


def _grace_for_arm(arm: str) -> float:
    for grace_ms in GRACE_MS:
        if arm.startswith(f"prearrival_{int(grace_ms)}_"):
            return grace_ms
    raise ValueError(f"unsupported P4c arm: {arm}")


def _source_paths(config: dict[str, Any]) -> tuple[Path, ...]:
    return tuple(dict.fromkeys((
        Path(__file__),
        *p4b._source_paths(config),
    )))


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumScheduler,
    )

    config = load_config(BASE_CONFIG)
    workflows = e1t.select_workflows(config)
    run_dir = output_root / RUN_ID
    funnel = p4b._selection_funnel(workflows)
    scheduler_source = inspect.getsource(CurrentVLLMContinuumScheduler)
    e1t_source = inspect.getsource(e1t.collect_gpu_sessions)
    source_paths = _source_paths(config)
    checks = {
        "run_dir_absent": not run_dir.exists(),
        "selected_workflows": len(workflows) == 15,
        "oracle_source_set_frozen": funnel["oracle_selected_sources"] == 17,
        "pair_order_is_ab_ba": PAIR_GRACES_MS == (
            (20.0, 250.0),
            (250.0, 20.0),
        ),
        "client_timeline_available": all(
            field in e1t_source
            for field in (
                "source_output_visible_mono_s",
                "continuation_submit_mono_s",
                "scheduler_add_request_mono_s",
            )
        ),
        "scheduler_arrival_timeline_available": (
            "continuum_scheduler_add_request_mono" in scheduler_source
        ),
        "source_manifest_hashable": bool(source_paths) and all(
            path.is_file() and len(p4b._sha256(path)) == 64
            for path in source_paths
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "run_id": RUN_ID,
        "grace_ms": list(GRACE_MS),
        "pair_graces_ms": [list(pair) for pair in PAIR_GRACES_MS],
        "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
        "offered_workflows_per_s": OFFERED_WORKFLOWS_PER_S,
        "expected_sessions": 4,
        "expected_workflow_runs": 60,
        "expected_engine_instances": 2,
        "selection_funnel": funnel,
    }, config, workflows


async def _collect_pair(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
    pair_index: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = copy.deepcopy(base_config)
    arms = pair_arm_names(pair_index)
    arm_graces = {
        arm: grace_ms
        for arm, grace_ms in zip(
            arms, PAIR_GRACES_MS[pair_index], strict=True
        )
    }
    config["measurement"] = {
        **config["measurement"],
        "arms": list(arms),
        "load_levels": [{
            "name": "overload",
            "interarrival_ms": 1000.0 / OFFERED_WORKFLOWS_PER_S,
        }],
        "repeats": 1,
        "expected_sessions": 2,
        "expected_workflow_runs": 30,
        "session_timeout_s": 120,
        "seed": 2026080103,
    }
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_workflow_order = e1t.workflow_order
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}

    def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
        return fixed_prearrival_ttls(
            p4b._base_ttls(spec),
            list(spec["raw_outcomes"]),
            arm_graces[arm],
        )

    def arm_order(_load_index: int, _repeat_index: int) -> tuple[str, ...]:
        return arms

    def workflow_order(
        rows: list[dict[str, Any]],
        _load_index: int,
        _repeat_index: int,
    ) -> list[dict[str, Any]]:
        return list(rows)

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter, **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        grace_ms = arm_graces[arm]
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update({
            "physical_policy": "p4c_prearrival_timing_rescue",
            "prearrival_grace_ms": grace_ms,
            "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
            "hindsight_reuse_filter": True,
            "admission_scope": "all_requests",
            "timing_pair_index": pair_index,
        })
        kwargs.update({
            "arrival_claim_enabled": False,
            "hard_admission_enabled": True,
            "hard_admission_policy": "observe_only",
            "ttl_decision": decision,
            "trace_file": str(trace_file),
            "run_id": RUN_ID,
            "phase": f"p4c_prearrival_pair_{pair_index}",
        })
        source_ttl_ms = float(kwargs["ttl_ms"])
        if turn_index == 0 and source_ttl_ms > 0.0:
            protected_program_ttls[program_id] = source_ttl_ms
        retained_source_ttl = protected_program_ttls.get(program_id)
        if retained_source_ttl is not None:
            decision["source_model_ttl_ms"] = retained_source_ttl
            kwargs.update({
                "ttl_ms": retained_source_ttl,
                "ttl_decision": decision,
                "hard_lease_enabled": True,
                "hard_lease_arrival_max_ms": POST_ARRIVAL_CAP_MS,
            })
        return original_build(self, **kwargs)

    e1t.ARMS = arms
    e1t.ttl_values = ttl_values
    e1t.arm_order = arm_order
    e1t.workflow_order = workflow_order
    CurrentVLLMContinuumAdapter.build_kv_params = build_kv_params
    try:
        sessions, environment = await e1t.collect_gpu_sessions(config, workflows)
    finally:
        CurrentVLLMContinuumAdapter.build_kv_params = original_build
        e1t.workflow_order = original_workflow_order
        e1t.arm_order = original_arm_order
        e1t.ttl_values = original_ttl_values
        e1t.ARMS = original_arms
    for session in sessions:
        session["pair_index"] = pair_index
        session["prearrival_grace_ms"] = _grace_for_arm(str(session["arm"]))
        session["engine_instance_index"] = pair_index
    environment["pair_index"] = pair_index
    environment["arm_order"] = list(arms)
    return sessions, environment


async def collect(
    config: dict[str, Any], workflows: list[dict[str, Any]], trace_file: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    sessions: list[dict[str, Any]] = []
    environments: list[dict[str, Any]] = []
    lease_rows: list[dict[str, Any]] = []
    admission_rows: list[dict[str, Any]] = []
    for pair_index in range(len(PAIR_GRACES_MS)):
        pair_sessions, environment = await _collect_pair(
            config, workflows, trace_file, pair_index
        )
        pair_leases, pair_admissions = p4b._telemetry_rows(
            pair_sessions, environment
        )
        for row in (*pair_leases, *pair_admissions):
            row["capture_pair_index"] = pair_index
        sessions.extend(pair_sessions)
        environments.append(environment)
        lease_rows.extend(pair_leases)
        admission_rows.extend(pair_admissions)
    return sessions, environments, lease_rows, admission_rows


def _unique_lease_transitions(
    rows: list[dict[str, Any]],
) -> dict[tuple[int, str], list[dict[str, Any]]]:
    grouped: dict[tuple[int, str], dict[tuple[Any, ...], dict[str, Any]]] = (
        defaultdict(dict)
    )
    for row in rows:
        lease_id = row.get("lease_id")
        if not isinstance(lease_id, str):
            continue
        key = (int(row["capture_pair_index"]), lease_id)
        transition_key = (
            row.get("event_type"),
            row.get("timestamp"),
            row.get("reason"),
            row.get("operation_id"),
        )
        grouped[key][transition_key] = row
    return {
        key: sorted(values.values(), key=lambda row: float(row["timestamp"]))
        for key, values in grouped.items()
    }


def build_edge_timelines(
    sessions: list[dict[str, Any]], lease_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    transitions = _unique_lease_transitions(lease_rows)
    edges = []
    for session in sessions:
        pair_index = int(session["pair_index"])
        grace_ms = float(session["prearrival_grace_ms"])
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                if not bool(agent["selected"]):
                    continue
                lease_id = agent.get("load_hard_lease_id")
                events = transitions.get((pair_index, str(lease_id)), [])
                acquired = next(
                    (row for row in events if row["event_type"] == "acquired"),
                    None,
                )
                renewed = next(
                    (row for row in events if row["event_type"] == "renewed"),
                    None,
                )
                expired = next(
                    (
                        row for row in events
                        if row["event_type"] == "terminal"
                        and row["reason"] == "deadline_expired"
                    ),
                    None,
                )
                terminal = next(
                    (row for row in reversed(events) if row["event_type"] == "terminal"),
                    None,
                )
                acquired_mono = (
                    float(acquired["timestamp"]) if acquired is not None else None
                )
                initial_deadline = (
                    float(acquired["deadline"]) if acquired is not None else None
                )
                visible_mono = float(agent["source_output_visible_mono_s"])
                submit_raw = agent.get("continuation_submit_mono_s")
                scheduler_raw = agent.get("scheduler_add_request_mono_s")
                submit_mono = float(submit_raw) if submit_raw is not None else None
                scheduler_mono = (
                    float(scheduler_raw) if scheduler_raw is not None else None
                )

                def delta_ms(later: float | None, earlier: float | None):
                    if later is None or earlier is None:
                        return None
                    return round((later - earlier) * 1000.0, 6)

                edges.append({
                    "pair_index": pair_index,
                    "session_id": session["session_id"],
                    "arm": session["arm"],
                    "prearrival_grace_ms": grace_ms,
                    "workflow_id": workflow["workflow_id"],
                    "workflow_type": workflow["workflow_type"],
                    "agent_index": int(agent["agent_index"]),
                    "lease_id": lease_id,
                    "acquired_mono_s": acquired_mono,
                    "initial_deadline_mono_s": initial_deadline,
                    "source_output_visible_mono_s": visible_mono,
                    "continuation_submit_mono_s": submit_mono,
                    "scheduler_add_request_mono_s": scheduler_mono,
                    "renewed_mono_s": (
                        float(renewed["timestamp"]) if renewed is not None else None
                    ),
                    "expiry_observed_mono_s": (
                        float(expired["timestamp"]) if expired is not None else None
                    ),
                    "terminal_reason": (
                        str(terminal["reason"]) if terminal is not None else None
                    ),
                    "renewed": renewed is not None,
                    "deadline_expired": expired is not None,
                    "continuation_requested": bool(agent["continuation_requested"]),
                    "final_cached_tokens": agent["cached_tokens"],
                    "final_computed_tokens": agent["computed_tokens"],
                    "prior_kv_outcome": agent["prior_kv_outcome"],
                    "acquire_to_output_visible_ms": delta_ms(
                        visible_mono, acquired_mono
                    ),
                    "output_visible_to_submit_ms": delta_ms(
                        submit_mono, visible_mono
                    ),
                    "submit_to_scheduler_add_ms": delta_ms(
                        scheduler_mono, submit_mono
                    ),
                    "acquire_to_scheduler_add_ms": delta_ms(
                        scheduler_mono, acquired_mono
                    ),
                    "scheduler_add_after_deadline_ms": delta_ms(
                        scheduler_mono, initial_deadline
                    ),
                })
    return edges


def _cell(
    sessions: list[dict[str, Any]], edges: list[dict[str, Any]], grace_ms: float,
) -> dict[str, Any]:
    selected_sessions = [
        row for row in sessions
        if float(row["prearrival_grace_ms"]) == grace_ms
    ]
    workflows = [
        workflow for session in selected_sessions
        for workflow in session["workflow_rows"]
    ]
    agents = [agent for workflow in workflows for agent in workflow["agents"]]
    selected_edges = [
        edge for edge in edges if float(edge["prearrival_grace_ms"]) == grace_ms
    ]
    jcts = [float(workflow["workflow_wall_ms"]) for workflow in workflows]
    return {
        "prearrival_grace_ms": grace_ms,
        "sessions": len(selected_sessions),
        "workflow_runs": len(workflows),
        "selected_source_edges": len(selected_edges),
        "renewed_edges": sum(bool(edge["renewed"]) for edge in selected_edges),
        "failed_renewal_edges": sum(
            not bool(edge["renewed"]) for edge in selected_edges
        ),
        "deadline_expired_edges": sum(
            bool(edge["deadline_expired"]) for edge in selected_edges
        ),
        "computed_continuation_tokens": sum(
            int(agent["computed_tokens"] or 0) for agent in agents
        ),
        "cached_continuation_tokens": sum(
            int(agent["cached_tokens"] or 0) for agent in agents
        ),
        "workflow_jct_ms_mean": round(statistics.fmean(jcts), 6),
        "workflow_jct_ms_p95": round(e1t._percentile(jcts, 0.95), 6),
        "throughput_workflows_per_s_pooled": round(
            len(workflows) * 1000.0
            / sum(float(session["session_wall_ms"]) for session in selected_sessions),
            8,
        ),
        "session_metrics": [{
            "pair_index": int(session["pair_index"]),
            "arm_order_index": int(session["arm_order_index"]),
            "workflow_jct_ms_mean": round(statistics.fmean(
                float(workflow["workflow_wall_ms"])
                for workflow in session["workflow_rows"]
            ), 6),
            "computed_continuation_tokens": sum(
                int(agent["computed_tokens"] or 0)
                for workflow in session["workflow_rows"]
                for agent in workflow["agents"]
            ),
            "throughput_workflows_per_s": float(
                session["throughput_workflows_per_s"]
            ),
        } for session in selected_sessions],
    }


def summarize(
    sessions: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    edges = build_edge_timelines(sessions, lease_rows)
    cells = {str(int(grace)): _cell(sessions, edges, grace) for grace in GRACE_MS}
    short = cells["20"]
    long = cells["250"]
    failure_reduction = (
        int(short["failed_renewal_edges"])
        - int(long["failed_renewal_edges"])
    )
    token_recovery = (
        int(short["computed_continuation_tokens"])
        - int(long["computed_continuation_tokens"])
    )
    action_events = sum(
        bool(row["probe"].get("revocation_applied"))
        for row in admission_rows
    )
    policy_failures = sum(
        int(
            session["hard_telemetry_after_session"]
            .get("scientific_status", {})
            .get("policy_failure_count", 0)
        )
        for session in sessions
    )
    workflow_orders = {
        tuple(session["workflow_order"]) for session in sessions
    }
    integrity = {
        "session_count": len(sessions) == 4,
        "workflow_run_count": sum(
            len(session["workflow_rows"]) for session in sessions
        ) == 60,
        "two_sessions_per_grace": all(
            int(cells[str(int(grace))]["sessions"]) == 2
            for grace in GRACE_MS
        ),
        "source_edges_per_session": all(
            int(cell["selected_source_edges"])
            == 2 * EXPECTED_SOURCE_LEASES_PER_SESSION
            for cell in cells.values()
        ),
        "workflow_order_fixed": len(workflow_orders) == 1,
        "independent_engine_pairs": len(environments) == 2,
        "timeline_complete": all(
            edge["lease_id"] is not None
            and edge["acquired_mono_s"] is not None
            and edge["source_output_visible_mono_s"] is not None
            and edge["continuation_submit_mono_s"] is not None
            and edge["scheduler_add_request_mono_s"] is not None
            for edge in edges
        ),
        "observe_only": action_events == 0,
        "hard_policy_valid": policy_failures == 0,
    }
    return {
        "cells": cells,
        "comparison_250_vs_20": {
            "failed_renewal_edges_reduced": failure_reduction,
            "failure_reduction_fraction": round(
                failure_reduction / max(1, int(short["failed_renewal_edges"])),
                6,
            ),
            "computed_tokens_recovered": token_recovery,
            "reference_anomaly_recovery_fraction": round(
                token_recovery / REFERENCE_TOKEN_ANOMALY, 6
            ),
            "mean_jct_improvement_pct": round(100.0 * (
                1.0
                - float(long["workflow_jct_ms_mean"])
                / float(short["workflow_jct_ms_mean"])
            ), 6),
            "p95_jct_change_pct": round(100.0 * (
                float(long["workflow_jct_ms_p95"])
                / float(short["workflow_jct_ms_p95"])
                - 1.0
            ), 6),
            "throughput_change_pct": round(100.0 * (
                float(long["throughput_workflows_per_s_pooled"])
                / float(short["throughput_workflows_per_s_pooled"])
                - 1.0
            ), 6),
        },
        "integrity": integrity,
        "telemetry": {
            "edge_timelines": len(edges),
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "action_events": action_events,
            "policy_failures": policy_failures,
        },
        "edge_timelines": edges,
    }


def evaluate(summary: dict[str, Any]) -> dict[str, Any]:
    integrity = dict(summary["integrity"])
    short = summary["cells"]["20"]
    long = summary["cells"]["250"]
    comparison = summary["comparison_250_vs_20"]
    signal = {
        "race_reproduced_at_20ms": int(short["failed_renewal_edges"]) > 0,
        "renewal_substantially_restored": (
            int(long["failed_renewal_edges"]) <= 1
            and float(comparison["failure_reduction_fraction"])
            >= MIN_FAILURE_REDUCTION_FRACTION
        ),
        "token_anomaly_mostly_removed": (
            float(comparison["reference_anomaly_recovery_fraction"])
            >= MIN_TOKEN_RECOVERY_FRACTION
        ),
    }
    if not all(integrity.values()):
        status = "HOLD_RUNTIME_INTEGRITY"
    elif not signal["race_reproduced_at_20ms"]:
        status = "HOLD_RACE_NOT_REPRODUCED"
    elif all(signal.values()):
        status = "GO_TIMING_RESCUED"
    elif signal["renewal_substantially_restored"]:
        status = "HOLD_TOKEN_ANOMALY_UNRESOLVED"
    else:
        status = "HOLD_ARRIVAL_EDGE_SEMANTICS"
    return {
        "status": status,
        "integrity_passed": all(integrity.values()),
        "signal_passed": all(signal.values()),
        "integrity_checks": integrity,
        "signal_checks": signal,
        "paper_performance_claim_allowed": False,
        "next_gate": (
            "CPU_CONFORMANCE"
            if status == "GO_TIMING_RESCUED"
            else "REPAIR_OR_REAUDIT_TIMING"
        ),
    }


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(exist_ok=False)
    _write_json(run_dir / "config/resolved.json", {
        "run_id": RUN_ID,
        "base_config": str(BASE_CONFIG),
        "selected_workflows": workflows,
        "execution_overrides": {
            "pair_graces_ms": [list(pair) for pair in PAIR_GRACES_MS],
            "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
            "offered_workflows_per_s": OFFERED_WORKFLOWS_PER_S,
            "workflow_order": "fixed_across_all_sessions",
            "engine_isolation": "one_engine_per_ab_or_ba_pair",
            "hard_admission_policy": "observe_only",
        },
    })
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    source_paths = _source_paths(config)
    source_hashes_before = {
        str(path): p4b._sha256(path) for path in source_paths
    }
    _write_json(
        run_dir / "hashes/source_manifest.before.json", source_hashes_before
    )
    try:
        sessions, environments, lease_rows, admission_rows = asyncio.run(collect(
            config, workflows, run_dir / "raw/hard_lease_trace.jsonl"
        ))
        source_hashes_after = {
            str(path): p4b._sha256(path) for path in source_paths
        }
        _write_json(
            run_dir / "hashes/source_manifest.after.json", source_hashes_after
        )
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4c")
        summary = summarize(
            sessions, environments, lease_rows, admission_rows
        )
        decision = evaluate(summary)
        edge_timelines = summary.pop("edge_timelines")
        _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        _write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        _write_jsonl(
            run_dir / "raw/hard_admission_trace.jsonl", admission_rows
        )
        _write_jsonl(run_dir / "raw/edge_timelines.jsonl", edge_timelines)
        _write_json(run_dir / "env/environments.json", environments)
        artifact_checks = {
            "session_count": len(sessions) == 4,
            "edge_timeline_count": len(edge_timelines) == 68,
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4c raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4c_prearrival_timing_rescue_result_v1",
            "experiment_id": "p4c_prearrival_timing_rescue",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "summary": summary,
            "decision": decision,
            "artifact_checks": artifact_checks,
        }
        _write_json(run_dir / "summary/result.json", result)
        _write_json(run_dir / "summary/decision.json", decision)
        manifest = {}
        for artifact in sorted(run_dir.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest[str(artifact.relative_to(run_dir))] = p4b._sha256(artifact)
        _write_json(run_dir / "hashes/manifest.json", manifest)
    except BaseException as error:
        _write_json(run_dir / "logs/failure.json", {
            "failed_at": datetime.now(UTC).isoformat(),
            "error_type": type(error).__name__,
            "error": str(error),
        })
        raise
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results/e1u",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check, config, workflows = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(args.output_root, command, config, workflows)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
