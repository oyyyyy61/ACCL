"""Run the P4e event-time and selective-revocation development canary."""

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
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
VLLM_ROOT = WORKSPACE_ROOT / "third_party/vllm"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import e1t_online_load_canary as e1t  # noqa: E402
from ml_ttl import p4b_factorized_headroom as p4b  # noqa: E402
from ml_ttl.e1u_load_calibration import load_config  # noqa: E402

RUN_ID = "p4e_20260801_qwen3_8b_single_4090_event_time_selective_v1"
BASE_CONFIG = p4b.BASE_CONFIG
P4C_RESULT = (
    PROJECT_ROOT
    / "results/e1u"
    / "p4c_20260801_qwen3_8b_single_4090_prearrival_timing_rescue_v1"
    / "summary/result.json"
)
P4D_SCREEN = PROJECT_ROOT / "results/e1u/p4d_20260801_p4b_episode_screen_v1.json"
P4D_SCREEN_SHA256 = "46abc0d3e8b81d8f440b20770381beb28a96be626fcd09e34d25e8d3c706f858"

SHORT_ARM = "event_short_observe"
GRACE_ARM = "event_grace_observe"
COARSE_ARM = "event_grace_revoke_all"
SELECTIVE_ARM = "event_grace_selective_episode"
ARMS = (SHORT_ARM, GRACE_ARM, COARSE_ARM, SELECTIVE_ARM)
ARM_POLICIES = {
    SHORT_ARM: "observe_only",
    GRACE_ARM: "observe_only",
    COARSE_ARM: "revoke_all_on_flip_v1",
    SELECTIVE_ARM: "selective_episode_v1",
}
INGRESS_GRACE_MS = 250.0
POST_ARRIVAL_CAP_MS = 1000.0
OFFERED_WORKFLOWS_PER_S = 3.8
REPEATS = 2
EPISODE_MIN_ATTEMPTS = 2
EPISODE_MIN_BLOCKED_MS = 0.0
SUBSET_LIMIT = 3
EXPECTED_SOURCE_LEASES_PER_SESSION = 17
EXPECTED_SESSIONS = len(ARMS) * REPEATS
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 15

CLAIM_BOUNDARY = (
    "This is a same-development-set mechanism canary at 3.8 offered workflows/s.",
    (
        "All arms use the frozen hindsight reuse source set; source selection is "
        "held constant and is not a deployable predictor."
    ),
    (
        "P4c held at the static 250 ms timing gate; P4e tests whether event-time "
        "eligibility plus pressure revocation recovers that admission cost."
    ),
    (
        "The 250 ms physical ingress envelope may still expire before scheduler "
        "observation when local ingress delay exceeds 250 ms."
    ),
    (
        "Client and scheduler timestamps share one host monotonic clock; a "
        "distributed-clock protocol remains outside this canary."
    ),
    (
        "The episode threshold was frozen by first-order screening of the P4b "
        "parent trace and must be judged prospectively here."
    ),
    (
        "Two order-balanced runs per arm are technical repeats of the same 15 "
        "workflows, so performance values remain descriptive."
    ),
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _arm_order(_load_index: int, repeat_index: int) -> tuple[str, ...]:
    return ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))


def oracle_reuse_ttls(spec: dict[str, Any]) -> list[float]:
    values = p4b._base_ttls(spec)
    return [
        value if outcome == "reuse" else 0.0
        for value, outcome in zip(values, spec["raw_outcomes"], strict=True)
    ]


def physical_ttl_ms(logical_ttl_ms: float, arm: str) -> float:
    if arm == SHORT_ARM:
        return float(logical_ttl_ms)
    if arm in (GRACE_ARM, COARSE_ARM, SELECTIVE_ARM):
        return INGRESS_GRACE_MS
    raise ValueError(f"unsupported P4e arm: {arm}")


def _source_paths(config: dict[str, Any]) -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                P4C_RESULT,
                P4D_SCREEN,
                *p4b._source_paths(config),
            )
        )
    )


def _screen_candidate(screen: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (
            row
            for row in screen.get("candidate_grid", [])
            if int(row["min_attempts"]) == EPISODE_MIN_ATTEMPTS
            and float(row["min_blocked_ms"]) == EPISODE_MIN_BLOCKED_MS
        ),
        None,
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = p4b.runtime_config(load_config(BASE_CONFIG))
    workflows = e1t.select_workflows(config)
    run_dir = output_root / RUN_ID
    p4c = json.loads(P4C_RESULT.read_text(encoding="utf-8"))
    p4d = json.loads(P4D_SCREEN.read_text(encoding="utf-8"))
    candidate = _screen_candidate(p4d)
    parameters = inspect.signature(
        CurrentVLLMContinuumAdapter.build_kv_params
    ).parameters
    e1t_source = inspect.getsource(e1t.collect_gpu_sessions)
    source_paths = _source_paths(config)
    checks = {
        "run_dir_absent": not run_dir.exists(),
        "selected_workflows": len(workflows) == 15,
        "selection_funnel_frozen": p4b._selection_funnel(workflows)
        == {
            "workflow_count": 15,
            "continuation_count": 23,
            "base_selected_sources": 26,
            "oracle_selected_sources": 17,
            "filtered_false_positive_sources": 9,
        },
        "p4c_integrity_passed": bool(p4c["decision"]["integrity_passed"]),
        "p4c_hold_boundary_preserved": (
            p4c["decision"]["status"] == "HOLD_ARRIVAL_EDGE_SEMANTICS"
        ),
        "p4d_hash_frozen": p4b._sha256(P4D_SCREEN) == P4D_SCREEN_SHA256,
        "p4d_candidate_frozen": candidate is not None
        and int(candidate["triggered_episodes"]) == 10
        and int(candidate["max_trigger_lease_count"]) <= SUBSET_LIMIT,
        "adapter_parameters_available": all(
            name in parameters
            for name in (
                "hard_lease_logical_ttl_ms",
                "hard_lease_event_time_enabled",
                "hard_admission_episode_min_attempts",
                "hard_admission_episode_min_blocked_ms",
                "hard_admission_subset_limit",
            )
        ),
        "client_event_telemetry_available": all(
            field in e1t_source
            for field in (
                "continuum_client_submit_mono",
                "continuum_hard_prior_arrival_event",
                "scheduler_add_request_mono_s",
            )
        ),
        "source_manifest_hashable": bool(source_paths)
        and all(
            path.is_file() and len(p4b._sha256(path)) == 64 for path in source_paths
        ),
    }
    return (
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "arms": list(ARMS),
            "arm_policies": ARM_POLICIES,
            "ingress_grace_ms": INGRESS_GRACE_MS,
            "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
            "episode_min_attempts": EPISODE_MIN_ATTEMPTS,
            "episode_min_blocked_ms": EPISODE_MIN_BLOCKED_MS,
            "subset_limit": SUBSET_LIMIT,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "selection_funnel": p4b._selection_funnel(workflows),
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
    )


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = copy.deepcopy(base_config)
    config["measurement"] = {
        **config["measurement"],
        "arms": list(ARMS),
        "load_levels": [
            {
                "name": "overload",
                "interarrival_ms": 1000.0 / OFFERED_WORKFLOWS_PER_S,
            }
        ],
        "repeats": REPEATS,
        "expected_sessions": EXPECTED_SESSIONS,
        "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
        "session_timeout_s": 120,
        "seed": 2026080104,
    }
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}

    def ttl_values(spec: dict[str, Any], _arm: str) -> list[float]:
        return oracle_reuse_ttls(spec)

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter,
        **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        policy = ARM_POLICIES.get(arm)
        if policy is None:
            raise ValueError(f"unsupported P4e arm: {arm}")
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4e_event_time_selective",
                "hindsight_reuse_filter": True,
                "logical_ttl_source": "frozen_gated_conditional",
                "physical_ingress_grace_ms": (
                    None if arm == SHORT_ARM else INGRESS_GRACE_MS
                ),
                "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
                "admission_scope": "all_requests",
                "hard_admission_policy": policy,
            }
        )
        kwargs.update(
            {
                "arrival_claim_enabled": False,
                "hard_admission_enabled": True,
                "hard_admission_policy": policy,
                "hard_admission_episode_min_attempts": EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": EPISODE_MIN_BLOCKED_MS,
                "hard_admission_subset_limit": SUBSET_LIMIT,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4e_event_time_selective",
            }
        )
        logical_ttl = float(kwargs["ttl_ms"])
        if turn_index == 0 and logical_ttl > 0.0:
            protected_program_ttls[program_id] = logical_ttl
        retained_logical_ttl = protected_program_ttls.get(program_id)
        if retained_logical_ttl is not None:
            physical_ttl = physical_ttl_ms(retained_logical_ttl, arm)
            decision.update(
                {
                    "source_model_ttl_ms": retained_logical_ttl,
                    "physical_source_ttl_ms": physical_ttl,
                    "event_time_enabled": True,
                }
            )
            kwargs.update(
                {
                    "ttl_ms": physical_ttl,
                    "ttl_decision": decision,
                    "hard_lease_enabled": True,
                    "hard_lease_arrival_max_ms": POST_ARRIVAL_CAP_MS,
                    "hard_lease_logical_ttl_ms": retained_logical_ttl,
                    "hard_lease_event_time_enabled": True,
                }
            )
        return original_build(self, **kwargs)

    e1t.ARMS = ARMS
    e1t.ttl_values = ttl_values
    e1t.arm_order = _arm_order
    CurrentVLLMContinuumAdapter.build_kv_params = build_kv_params
    try:
        return await e1t.collect_gpu_sessions(config, workflows)
    finally:
        CurrentVLLMContinuumAdapter.build_kv_params = original_build
        e1t.arm_order = original_arm_order
        e1t.ttl_values = original_ttl_values
        e1t.ARMS = original_arms


def extended_admission_counters(
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    counters: dict[str, Any] = p4b._admission_counters(observations)
    probes = [row["probe"] for row in observations]
    actions = [probe for probe in probes if bool(probe["revocation_applied"])]
    episodes = {str(probe["episode_id"]) for probe in probes}
    counters.update(
        {
            "hard_admission_subset_counterfactuals": sum(
                len(probe.get("subset_counterfactuals", [])) for probe in probes
            ),
            "hard_admission_probe_duration_ns": sum(
                int(probe.get("probe_duration_ns", 0)) for probe in probes
            ),
            "hard_admission_episodes": len(episodes),
            "max_active_lease_count": max(
                (len(probe["lease_ids"]) for probe in probes), default=0
            ),
            "max_action_lease_count": max(
                (len(probe["revoked_lease_ids"]) for probe in actions), default=0
            ),
            "min_action_episode_attempt": min(
                (int(probe["episode_attempt_index"]) for probe in actions),
                default=None,
            ),
        }
    )
    return counters


def _arrival_summary(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [
        agent
        for session in sessions
        for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
        if bool(agent["selected"]) and bool(agent["continuation_requested"])
    ]
    events = [
        agent["hard_prior_arrival_event"]
        for agent in selected
        if isinstance(agent.get("hard_prior_arrival_event"), dict)
    ]
    scheduler_lag_ms = [
        (
            float(agent["scheduler_add_request_mono_s"])
            - float(agent["continuation_submit_mono_s"])
        )
        * 1000.0
        for agent in selected
        if agent.get("scheduler_add_request_mono_s") is not None
        and agent.get("continuation_submit_mono_s") is not None
    ]
    return {
        "selected_continuation_edges": len(selected),
        "classified_event_time_edges": len(events),
        "eligible_event_time_edges": sum(bool(event["eligible"]) for event in events),
        "late_event_time_edges": sum(not bool(event["eligible"]) for event in events),
        "physical_expiry_before_classification_edges": len(selected) - len(events),
        "scheduler_ingress_lag_ms_mean": (
            round(statistics.fmean(scheduler_lag_ms), 6) if scheduler_lag_ms else None
        ),
        "scheduler_ingress_lag_ms_p95": (
            round(e1t._percentile(scheduler_lag_ms, 0.95), 6)
            if scheduler_lag_ms
            else None
        ),
        "scheduler_ingress_lag_ms_max": (
            round(max(scheduler_lag_ms), 6) if scheduler_lag_ms else None
        ),
    }


def _cell(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    cell = p4b._aggregate_cell(sessions)
    observations = [
        observation
        for session in sessions
        for observation in p4b._session_observations(session)
    ]
    counters = extended_admission_counters(observations)
    probes = int(counters["hard_admission_probes"])
    cell["hard_admission_counters"] = counters
    cell["probe_duration_us_per_probe"] = (
        round(float(counters["hard_admission_probe_duration_ns"]) / probes / 1000.0, 6)
        if probes
        else None
    )
    cell["event_time"] = _arrival_summary(sessions)
    return cell


def _repeat_comparisons(
    sessions: list[dict[str, Any]],
    candidate_arm: str,
    baseline_arm: str,
) -> list[dict[str, Any]]:
    lookup = {
        (int(session["repeat_index"]), str(session["arm"])): session
        for session in sessions
    }
    rows = []
    for repeat_index in range(REPEATS):
        candidate = lookup[(repeat_index, candidate_arm)]
        baseline = lookup[(repeat_index, baseline_arm)]
        comparison = p4b._comparison(
            p4b._aggregate_cell([candidate]),
            p4b._aggregate_cell([baseline]),
        )
        rows.append(
            {
                "repeat_index": repeat_index,
                "candidate": candidate_arm,
                "baseline": baseline_arm,
                "workflow_order_matched": (
                    candidate["workflow_order"] == baseline["workflow_order"]
                ),
                **comparison,
            }
        )
    return rows


def _action_rows_exact(rows: list[dict[str, Any]]) -> bool:
    actions = [row for row in rows if bool(row["probe"]["revocation_applied"])]
    return all(
        bool(row["probe"]["counterfactual"]["kv_admission_flip"])
        and row["actual_outcome"] == "admitted"
        and bool(row["prediction_consistent"])
        and bool(row["probe"]["revoked_lease_ids"])
        for row in actions
    )


def _selective_trace_integrity(rows: list[dict[str, Any]]) -> dict[str, bool]:
    probes = [row["probe"] for row in rows]
    flips = [probe for probe in probes if probe["counterfactual"]["kv_admission_flip"]]
    actions = [probe for probe in probes if bool(probe["revocation_applied"])]

    def selected_is_exact(probe: dict[str, Any]) -> bool:
        selected = tuple(probe["selected_subset_lease_ids"])
        revoked = tuple(probe["revoked_lease_ids"])
        match = next(
            (
                subset
                for subset in probe.get("subset_counterfactuals", [])
                if tuple(subset["lease_ids"]) == selected
            ),
            None,
        )
        return (
            bool(selected)
            and selected == revoked
            and match is not None
            and bool(match["counterfactual"]["kv_admission_flip"])
        )

    return {
        "selective_scope_within_frozen_limit": all(
            len(probe["lease_ids"]) <= SUBSET_LIMIT for probe in flips
        ),
        "selective_subsets_enumerated": all(
            bool(probe["subset_enumeration_complete"]) for probe in flips
        ),
        "selective_actions_exact": all(selected_is_exact(probe) for probe in actions),
        "selective_actions_respect_episode_threshold": all(
            int(probe["episode_attempt_index"]) >= EPISODE_MIN_ATTEMPTS
            and float(probe["episode_blocked_ms"]) >= EPISODE_MIN_BLOCKED_MS
            for probe in actions
        ),
    }


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in sessions:
        grouped[str(session["arm"])].append(session)
    cells = {arm: _cell(grouped[arm]) for arm in ARMS}
    comparison_specs = {
        "grace_vs_short": (GRACE_ARM, SHORT_ARM),
        "coarse_vs_grace": (COARSE_ARM, GRACE_ARM),
        "selective_vs_grace": (SELECTIVE_ARM, GRACE_ARM),
        "selective_vs_coarse": (SELECTIVE_ARM, COARSE_ARM),
        "selective_vs_short": (SELECTIVE_ARM, SHORT_ARM),
    }
    comparisons = {
        name: p4b._comparison(cells[candidate], cells[baseline])
        for name, (candidate, baseline) in comparison_specs.items()
    }
    repeat_comparisons = {
        name: _repeat_comparisons(sessions, candidate, baseline)
        for name, (candidate, baseline) in comparison_specs.items()
    }
    telemetry_checks = p4b._telemetry_integrity(lease_rows, admission_rows, environment)
    telemetry_checks["actions_exact"] = _action_rows_exact(admission_rows)
    selective_rows = [
        row for row in admission_rows if row.get("capture_arm") == SELECTIVE_ARM
    ]
    telemetry_checks.update(_selective_trace_integrity(selective_rows))
    final_counters = (
        environment.get("final_kv_cache_snapshot", {})
        .get("continuum_hard_admission_snapshot", {})
        .get("counters", {})
    )
    derived = extended_admission_counters(admission_rows)
    telemetry_checks["extended_counter_conservation"] = all(
        int(final_counters.get(key, -1)) == int(derived[key])
        for key in (
            "hard_admission_subset_counterfactuals",
            "hard_admission_probe_duration_ns",
            "hard_admission_episodes",
        )
    )
    expected_ids = {str(workflow["workflow_id"]) for workflow in workflows}
    return {
        "selection_funnel": p4b._selection_funnel(workflows),
        "cells": cells,
        "comparisons": comparisons,
        "repeat_comparisons": repeat_comparisons,
        "session_matrix": {
            "session_count": len(sessions),
            "workflow_run_count": sum(
                len(session["workflow_rows"]) for session in sessions
            ),
            "unique_cells": len(
                {
                    (int(session["repeat_index"]), str(session["arm"]))
                    for session in sessions
                }
            ),
            "workflow_population_matched": all(
                {str(row["workflow_id"]) for row in session["workflow_rows"]}
                == expected_ids
                for session in sessions
            ),
            "paired_workflow_order_matched": all(
                bool(row["workflow_order_matched"])
                for rows in repeat_comparisons.values()
                for row in rows
            ),
        },
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "integrity_checks": telemetry_checks,
        },
        "runtime_provenance": {
            "vllm_module_file": environment.get("vllm_module_file"),
            "expected_vllm_module_file": str(
                (VLLM_ROOT / "vllm/__init__.py").resolve()
            ),
            "vllm_module_matches": Path(
                str(environment.get("vllm_module_file", ""))
            ).resolve()
            == (VLLM_ROOT / "vllm/__init__.py").resolve(),
        },
    }


def _average_action_leases(cell: dict[str, Any]) -> float | None:
    counters = cell["hard_admission_counters"]
    events = int(counters["hard_admission_action_events"])
    if not events:
        return None
    return float(counters["hard_admission_action_leases"]) / events


def evaluate(summary: dict[str, Any]) -> dict[str, Any]:
    cells = summary["cells"]
    selective = cells[SELECTIVE_ARM]
    coarse = cells[COARSE_ARM]
    selective_counters = selective["hard_admission_counters"]
    telemetry = summary["telemetry"]["integrity_checks"]
    matrix = summary["session_matrix"]
    integrity = {
        "balanced_cells": all(
            int(cells[arm]["sessions"]) == REPEATS
            and int(cells[arm]["workflow_runs"]) == REPEATS * 15
            for arm in ARMS
        ),
        "frozen_selection_funnel": summary["selection_funnel"]
        == {
            "workflow_count": 15,
            "continuation_count": 23,
            "base_selected_sources": 26,
            "oracle_selected_sources": 17,
            "filtered_false_positive_sources": 9,
        },
        "hard_lease_sources": all(
            int(cells[arm]["hard_lease_sources"])
            == REPEATS * EXPECTED_SOURCE_LEASES_PER_SESSION
            for arm in ARMS
        ),
        "hard_scientific_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "exact_telemetry": all(bool(value) for value in telemetry.values()),
        "runtime_vllm_matches": bool(
            summary["runtime_provenance"]["vllm_module_matches"]
        ),
        "session_matrix": (
            int(matrix["session_count"]) == EXPECTED_SESSIONS
            and int(matrix["workflow_run_count"]) == EXPECTED_WORKFLOW_RUNS
            and int(matrix["unique_cells"]) == EXPECTED_SESSIONS
            and bool(matrix["workflow_population_matched"])
            and bool(matrix["paired_workflow_order_matched"])
        ),
        "prediction_consistent": int(
            selective_counters.get("hard_admission_prediction_mismatches", -1)
        )
        == 0,
    }
    selective_vs_grace = summary["comparisons"]["selective_vs_grace"]
    selective_vs_coarse = summary["comparisons"]["selective_vs_coarse"]
    selective_vs_short = summary["comparisons"]["selective_vs_short"]
    grace_vs_short = summary["comparisons"]["grace_vs_short"]
    selective_average = _average_action_leases(selective)
    coarse_average = _average_action_leases(coarse)
    signal = {
        "grace_increases_event_classification": (
            int(cells[GRACE_ARM]["event_time"]["classified_event_time_edges"])
            > int(cells[SHORT_ARM]["event_time"]["classified_event_time_edges"])
        ),
        "grace_reduces_recomputation": int(grace_vs_short["computed_token_delta"]) < 0,
        "selective_action_exercised": int(
            selective_counters.get("hard_admission_action_events", 0)
        )
        > 0,
        "selective_jct_relief_vs_grace": float(
            selective_vs_grace["mean_jct_improvement_pct"]
        )
        > 0.0,
        "selective_throughput_relief_vs_grace": float(
            selective_vs_grace["throughput_change_pct"]
        )
        > 0.0,
        "selective_net_jct_vs_short": float(
            selective_vs_short["mean_jct_improvement_pct"]
        )
        > 0.0,
        "selective_release_precision_vs_coarse": (
            selective_average is not None
            and coarse_average is not None
            and selective_average <= coarse_average
        ),
        "selective_jct_noninferior_to_coarse": float(
            selective_vs_coarse["mean_jct_improvement_pct"]
        )
        >= -5.0,
        "selective_recompute_noninferior_to_coarse": float(
            selective_vs_coarse["computed_token_change_pct"]
        )
        <= 5.0,
        "selective_positive_repeat_count": sum(
            float(row["mean_jct_improvement_pct"]) > 0.0
            for row in summary["repeat_comparisons"]["selective_vs_grace"]
        ),
    }
    core_signal = all(
        signal[key]
        for key in (
            "selective_action_exercised",
            "selective_jct_relief_vs_grace",
            "selective_throughput_relief_vs_grace",
            "selective_net_jct_vs_short",
            "selective_release_precision_vs_coarse",
        )
    )
    partial_signal = bool(signal["selective_action_exercised"]) and any(
        bool(signal[key])
        for key in (
            "selective_jct_relief_vs_grace",
            "selective_net_jct_vs_short",
            "selective_release_precision_vs_coarse",
        )
    )
    if not all(integrity.values()):
        status = "HOLD_RUNTIME_INTEGRITY"
    elif core_signal:
        status = "GO_SELECTIVE_MECHANISM_CANARY"
    elif partial_signal:
        status = "CONTINUE_SELECTIVE_REFINEMENT"
    elif not signal["selective_action_exercised"]:
        status = "HOLD_NO_SELECTIVE_PRESSURE_EVENT"
    else:
        status = "HOLD_NO_SELECTIVE_RELIEF"
    return {
        "status": status,
        "integrity_passed": all(integrity.values()),
        "core_signal_passed": core_signal,
        "worth_continuing": status
        in (
            "GO_SELECTIVE_MECHANISM_CANARY",
            "CONTINUE_SELECTIVE_REFINEMENT",
        ),
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "selective_vs_grace",
        "paper_performance_claim_allowed": False,
        "next_gate": (
            "ORDER_ROBUSTNESS_CANARY"
            if status == "GO_SELECTIVE_MECHANISM_CANARY"
            else "MECHANISM_DIAGNOSIS"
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
    _write_json(
        run_dir / "config/resolved.json",
        {
            "run_id": RUN_ID,
            "base_config": str(BASE_CONFIG),
            "selected_workflows": workflows,
            "execution_overrides": {
                "arms": list(ARMS),
                "arm_policies": ARM_POLICIES,
                "ingress_grace_ms": INGRESS_GRACE_MS,
                "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": EPISODE_MIN_BLOCKED_MS,
                "subset_limit": SUBSET_LIMIT,
                "offered_workflows_per_s": OFFERED_WORKFLOWS_PER_S,
                "repeats": REPEATS,
                "seed": 2026080104,
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
    )
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    source_paths = _source_paths(config)
    source_hashes_before = {str(path): p4b._sha256(path) for path in source_paths}
    _write_json(run_dir / "hashes/source_manifest.before.json", source_hashes_before)
    try:
        sessions, environment = asyncio.run(
            collect(config, workflows, run_dir / "raw/hard_lease_trace.jsonl")
        )
        source_hashes_after = {str(path): p4b._sha256(path) for path in source_paths}
        _write_json(run_dir / "hashes/source_manifest.after.json", source_hashes_after)
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4e")
        lease_rows, admission_rows = p4b._telemetry_rows(sessions, environment)
        summary = summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        decision = evaluate(summary)
        _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        _write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        _write_jsonl(run_dir / "raw/hard_admission_trace.jsonl", admission_rows)
        _write_json(run_dir / "env/environment.json", environment)
        artifact_checks = {
            "session_count": len(sessions) == EXPECTED_SESSIONS,
            "workflow_run_count": sum(
                len(session["workflow_rows"]) for session in sessions
            )
            == EXPECTED_WORKFLOW_RUNS,
            "lease_event_count": len(lease_rows) > 0,
            "admission_observation_count": len(admission_rows) > 0,
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4e raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4e_event_time_selective_result_v1",
            "experiment_id": "p4e_event_time_selective_canary",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "summary": summary,
            "decision": decision,
            "artifact_checks": artifact_checks,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
        _write_json(run_dir / "summary/result.json", result)
        _write_json(run_dir / "summary/decision.json", decision)
        manifest = {}
        for artifact in sorted(run_dir.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest[str(artifact.relative_to(run_dir))] = p4b._sha256(artifact)
        _write_json(run_dir / "hashes/manifest.json", manifest)
    except BaseException as error:
        _write_json(
            run_dir / "logs/failure.json",
            {
                "failed_at": datetime.now(UTC).isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results/e1u"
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
