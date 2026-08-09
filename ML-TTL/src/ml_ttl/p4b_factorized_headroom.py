"""Run the corrected P4b factorized ACCL headroom canary."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import shlex
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
VLLM_ROOT = WORKSPACE_ROOT / "third_party/vllm"
DEFAULT_MODEL_PATH = WORKSPACE_ROOT / "models/Qwen3-8B"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import e1t_online_load_canary as e1t  # noqa: E402
from ml_ttl.e1u_load_calibration import load_config  # noqa: E402

RUN_ID = "p4b_20260801_qwen3_8b_single_4090_factorized_hindsight_v2"
BASE_CONFIG = (
    PROJECT_ROOT
    / "experiments/e1u/configs/open_loop_load_calibration_single_4090_v2.json"
)
ARMS = (
    "hard_50",
    "hard_1000",
    "oracle_reuse_1000",
    "oracle_reuse_revoke_1000",
)
HARD_CAPS_MS = {
    "hard_50": 50.0,
    "hard_1000": 1000.0,
    "oracle_reuse_1000": 1000.0,
    "oracle_reuse_revoke_1000": 1000.0,
}
ACTION_ARM = "oracle_reuse_revoke_1000"
ACTION_PARENT_ARM = "oracle_reuse_1000"
BASELINE_ARM = "hard_50"
ADMISSION_OBSERVATION_LIMIT = 16384
STAGEWISE_COMPARISONS = (
    ("hard_1000_vs_hard_50", "hard_1000", "hard_50"),
    ("oracle_reuse_1000_vs_hard_1000", "oracle_reuse_1000", "hard_1000"),
    (
        "oracle_reuse_revoke_1000_vs_oracle_reuse_1000",
        "oracle_reuse_revoke_1000",
        "oracle_reuse_1000",
    ),
)


def runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    """Apply clone-local runtime paths without changing frozen configs."""

    model_path = Path(
        os.environ.get("ACCL_MODEL_PATH", DEFAULT_MODEL_PATH)
    ).expanduser()
    config["model"] = {
        **config["model"],
        "path": str(model_path),
        "tokenizer_path": str(model_path),
    }
    return config
RUNTIME_FROZEN_KEYS = {
    "current_adapter",
    "current_block_pool",
    "current_kv_manager",
}
CLAIM_BOUNDARY = (
    "This is a two-repeat development canary at 3.8 offered workflows/s.",
    (
        "The hard-50 and hard-1000 arms keep identical source selections and "
        "frozen source TTLs; only their post-arrival cap changes."
    ),
    (
        "Oracle arms use frozen future continuation outcomes to remove nine "
        "logical false-positive source leases; initial source-lease expiry can "
        "still prevent performance dominance."
    ),
    (
        "Admission probing is enabled for every request; observations cover "
        "eligible allocation attempts while hard leases are active."
    ),
    "The action arm uses coarse revoke-all-on-flip without critical-path ranking.",
    (
        "The finite fifteen-workflow burst does not establish steady-state "
        "overload behavior."
    ),
    (
        "The two runs per arm are order-balanced technical repeats of the same "
        "fifteen workflows, not thirty independent workflows."
    ),
    (
        "Repeat consistency covers mean-JCT direction; tail latency, throughput, "
        "and recompute guardrails are pooled canary metrics."
    ),
    "Admission observations are scheduler attempts and are not independent workflows.",
    (
        "Release proves reclaimability and same-step admission, not later "
        "eviction-to-miss causality."
    ),
    "Exact Continuum and fresh-workflow comparisons remain outside this canary.",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _arm_order(_load_index: int, repeat_index: int) -> tuple[str, ...]:
    return ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))


def _base_ttls(spec: dict[str, Any]) -> list[float]:
    return e1t.policy_ttls(spec, "gated_conditional")


def _arm_ttls(spec: dict[str, Any], arm: str) -> list[float]:
    values = _base_ttls(spec)
    if arm.startswith("oracle_reuse_"):
        return [
            value if outcome == "reuse" else 0.0
            for value, outcome in zip(values, spec["raw_outcomes"], strict=True)
        ]
    return values


def _selection_funnel(workflows: list[dict[str, Any]]) -> dict[str, int]:
    base_values = [_base_ttls(spec) for spec in workflows]
    return {
        "workflow_count": len(workflows),
        "continuation_count": sum(
            outcome == "reuse"
            for spec in workflows
            for outcome in spec["raw_outcomes"]
        ),
        "base_selected_sources": sum(
            value > 0.0 for values in base_values for value in values
        ),
        "oracle_selected_sources": sum(
            value > 0.0 and outcome == "reuse"
            for spec, values in zip(workflows, base_values, strict=True)
            for value, outcome in zip(values, spec["raw_outcomes"], strict=True)
        ),
        "filtered_false_positive_sources": sum(
            value > 0.0 and outcome != "reuse"
            for spec, values in zip(workflows, base_values, strict=True)
            for value, outcome in zip(values, spec["raw_outcomes"], strict=True)
        ),
    }


def _session_observations(session: dict[str, Any]) -> list[dict[str, Any]]:
    telemetry = session.get("hard_telemetry_after_session", {})
    return list(telemetry.get("admission_observations", []))


def _admission_counters(
    observations: list[dict[str, Any]],
) -> dict[str, int]:
    probes = [observation["probe"] for observation in observations]
    counterfactuals = [probe["counterfactual"] for probe in probes]
    flips = [
        (observation, probe, counterfactual)
        for observation, probe, counterfactual in zip(
            observations, probes, counterfactuals, strict=True
        )
        if bool(counterfactual["kv_admission_flip"])
    ]
    actions = [
        (observation, probe, counterfactual)
        for observation, probe, counterfactual in zip(
            observations, probes, counterfactuals, strict=True
        )
        if bool(probe["revocation_applied"])
    ]
    return {
        "hard_admission_probes": len(probes),
        "hard_admission_observations": len(observations),
        "hard_admission_prediction_mismatches": sum(
            not bool(observation["prediction_consistent"])
            for observation in observations
        ),
        "hard_admission_flips": len(flips),
        "hard_admission_actual_kv_blocked": sum(
            observation["actual_outcome"] == "kv_blocked"
            for observation in observations
        ),
        "hard_admission_flip_actual_kv_blocked": sum(
            observation["actual_outcome"] == "kv_blocked"
            for observation, _, _ in flips
        ),
        "hard_admission_marginal_reclaimable_blocks": sum(
            int(counterfactual["marginal_reclaimable_blocks"])
            for counterfactual in counterfactuals
        ),
        "hard_admission_candidate_overlap_blocks": sum(
            int(counterfactual["candidate_overlap_blocks"])
            for counterfactual in counterfactuals
        ),
        "hard_admission_effective_capacity_gain_blocks": sum(
            int(counterfactual["effective_capacity_gain"])
            for counterfactual in counterfactuals
        ),
        "hard_admission_action_events": len(actions),
        "hard_admission_action_leases": sum(
            len(probe["revoked_lease_ids"]) for _, probe, _ in actions
        ),
        "hard_admission_action_reclaimed_blocks": sum(
            int(probe["revoked_marginal_reclaimable_blocks"])
            for _, probe, _ in actions
        ),
        "hard_admission_flip_admitted_after_revocation": sum(
            observation["actual_outcome"] == "admitted"
            for observation, _, _ in actions
        ),
    }


def _telemetry_rows(
    sessions: list[dict[str, Any]], environment: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lease_rows: list[dict[str, Any]] = []
    admission_rows: list[dict[str, Any]] = []

    def append(
        telemetry: dict[str, Any], *, session: dict[str, Any] | None,
        boundary: str,
    ) -> None:
        capture = {
            "capture_boundary": boundary,
            "capture_session_id": session.get("session_id") if session else None,
            "capture_arm": session.get("arm") if session else None,
            "capture_repeat_index": (
                session.get("repeat_index") if session else None
            ),
        }
        lease_rows.extend(
            {**capture, **event} for event in telemetry.get("lease_events", [])
        )
        admission_rows.extend(
            {**capture, **observation}
            for observation in telemetry.get("admission_observations", [])
        )

    for session in sessions:
        append(
            session.get("hard_telemetry_before_session", {}),
            session=session,
            boundary="before_session",
        )
        append(
            session.get("hard_telemetry_after_session", {}),
            session=session,
            boundary="after_session",
        )
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    append(e1t._hard_telemetry(final_snapshot), session=None, boundary="final_cleanup")
    return lease_rows, admission_rows


def _telemetry_integrity(
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, bool]:
    event_ids = [str(row.get("event_id", "")) for row in lease_rows]
    acquired = {
        (
            str(row["lease_id"]),
            int(row["physical_slot"]),
            int(row["allocation_generation"]),
        ): row
        for row in lease_rows
        if row.get("event_type") == "acquired"
    }
    terminal = {
        (
            str(row["lease_id"]),
            int(row["physical_slot"]),
            int(row["allocation_generation"]),
        ): row
        for row in lease_rows
        if row.get("event_type") == "terminal"
    }
    linked = all(
        row.get("parent_event_id")
        == acquired.get(
            (
                str(row["lease_id"]),
                int(row["physical_slot"]),
                int(row["allocation_generation"]),
            ),
            {},
        ).get("operation_id")
        for row in lease_rows
        if row.get("event_type") in ("renewed", "terminal")
    )
    derived = _admission_counters(admission_rows)
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    final_admission = final_snapshot.get(
        "continuum_hard_admission_snapshot", {}
    ).get("counters", {})
    final_retention = final_snapshot.get(
        "continuum_hard_retention_snapshot", {}
    )
    final_status = final_snapshot.get(
        "continuum_hard_scientific_status", {}
    )
    actions = [
        row for row in admission_rows
        if bool(row.get("probe", {}).get("revocation_applied"))
    ]
    admission_counts: dict[str, int] = defaultdict(int)
    for row in admission_rows:
        admission_counts[str(row.get("capture_session_id"))] += 1
    return {
        "lease_trace_nonempty": bool(lease_rows),
        "lease_event_schema_valid": all(
            row.get("schema") == "hard_kv_lease_event_v1"
            for row in lease_rows
        ),
        "lease_event_ids_unique": (
            bool(event_ids) and all(event_ids) and len(event_ids) == len(set(event_ids))
        ),
        "lease_generations_closed": (
            bool(acquired) and acquired.keys() == terminal.keys()
        ),
        "lease_parent_lineage_exact": linked,
        "admission_trace_nonempty": bool(admission_rows),
        "admission_predictions_exact": all(
            bool(row.get("prediction_consistent")) for row in admission_rows
        ),
        "admission_counter_conservation": all(
            int(final_admission.get(key, -1)) == value
            for key, value in derived.items()
        ),
        "actions_exact": bool(actions) and all(
            bool(row["probe"]["counterfactual"]["kv_admission_flip"])
            and row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
            and bool(row["probe"]["revoked_lease_ids"])
            for row in actions
        ),
        "admissions_captured_within_session": all(
            row.get("capture_boundary") == "after_session"
            for row in admission_rows
        ),
        "admission_buffer_headroom": (
            max(admission_counts.values(), default=0)
            < ADMISSION_OBSERVATION_LIMIT
        ),
        "final_hard_state_quiescent": (
            int(final_retention.get("active_retention_pointers", -1)) == 0
            and int(final_retention.get("active_recovery_pointers", -1)) == 0
            and int(final_retention.get("active_leases", -1)) == 0
            and int(final_retention.get("terminal_event_reservations", -1)) == 0
        ),
        "final_scientific_status_valid": bool(final_status.get("valid")),
    }


def _percentile(values: list[float], probability: float) -> float:
    return float(e1t._percentile(values, probability))


def _aggregate_cell(
    sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    workflows = [
        workflow for session in sessions for workflow in session["workflow_rows"]
    ]
    agents = [agent for workflow in workflows for agent in workflow["agents"]]
    continuations = [
        agent for agent in agents if agent["computed_tokens"] is not None
    ]
    jcts = [float(workflow["workflow_wall_ms"]) for workflow in workflows]
    queue_waits = [float(agent["queue_wait_ms"]) for agent in continuations]
    observations = [
        observation for session in sessions
        for observation in _session_observations(session)
    ]
    statuses = [
        agent["hard_scientific_status"]
        for agent in agents
        if isinstance(agent.get("hard_scientific_status"), dict)
    ]
    return {
        "arm": str(sessions[0]["arm"]),
        "sessions": len(sessions),
        "workflow_runs": len(workflows),
        "workflow_jct_ms_mean": round(statistics.fmean(jcts), 6),
        "workflow_jct_ms_p95": round(_percentile(jcts, 0.95), 6),
        "queue_wait_ms_p95": round(_percentile(queue_waits, 0.95), 6),
        "throughput_workflows_per_s_mean": round(statistics.fmean(
            float(session["throughput_workflows_per_s"])
            for session in sessions
        ), 8),
        "throughput_workflows_per_s_pooled": round(
            len(workflows) * 1000.0
            / sum(float(session["session_wall_ms"]) for session in sessions),
            8,
        ),
        "computed_continuation_tokens": sum(
            int(agent["computed_tokens"]) for agent in continuations
        ),
        "cached_continuation_tokens": sum(
            int(agent["cached_tokens"]) for agent in continuations
        ),
        "hard_lease_sources": sum(
            agent.get("load_hard_lease_id") is not None for agent in agents
        ),
        "hard_scientific_valid": bool(statuses) and all(
            bool(status.get("valid")) for status in statuses
        ),
        "hard_admission_observations": len(observations),
        "hard_admission_counters": _admission_counters(observations),
    }


def _comparison(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean_jct_improvement_pct": round(100.0 * (
            1.0
            - float(candidate["workflow_jct_ms_mean"])
            / float(baseline["workflow_jct_ms_mean"])
        ), 6),
        "mean_jct_delta_ms": round(
            float(candidate["workflow_jct_ms_mean"])
            - float(baseline["workflow_jct_ms_mean"]),
            6,
        ),
        "p95_jct_change_pct": round(100.0 * (
            float(candidate["workflow_jct_ms_p95"])
            / float(baseline["workflow_jct_ms_p95"])
            - 1.0
        ), 6),
        "throughput_change_pct": round(100.0 * (
            float(candidate["throughput_workflows_per_s_pooled"])
            / float(baseline["throughput_workflows_per_s_pooled"])
            - 1.0
        ), 6),
        "computed_token_delta": (
            int(candidate["computed_continuation_tokens"])
            - int(baseline["computed_continuation_tokens"])
        ),
        "computed_token_change_pct": round(100.0 * (
            float(candidate["computed_continuation_tokens"])
            / float(baseline["computed_continuation_tokens"])
            - 1.0
        ), 6),
        "cached_token_delta": (
            int(candidate["cached_continuation_tokens"])
            - int(baseline["cached_continuation_tokens"])
        ),
    }


def _repeat_comparisons(
    sessions: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    lookup = {
        (int(session["repeat_index"]), str(session["arm"])): session
        for session in sessions
    }
    comparisons = {}
    for name, candidate_arm, parent_arm in STAGEWISE_COMPARISONS:
        rows = []
        for repeat_index in range(2):
            baseline = lookup[(repeat_index, parent_arm)]
            candidate = lookup[(repeat_index, candidate_arm)]
            baseline_jcts = [
                float(row["workflow_wall_ms"])
                for row in baseline["workflow_rows"]
            ]
            candidate_jcts = [
                float(row["workflow_wall_ms"])
                for row in candidate["workflow_rows"]
            ]
            rows.append({
                "repeat_index": repeat_index,
                "candidate": candidate_arm,
                "parent": parent_arm,
                "mean_jct_improvement_pct": round(100.0 * (
                    1.0
                    - statistics.fmean(candidate_jcts)
                    / statistics.fmean(baseline_jcts)
                ), 6),
                "workflow_order_matched": (
                    baseline["workflow_order"] == candidate["workflow_order"]
                ),
            })
        comparisons[name] = rows
    return comparisons


def _topology_comparisons(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for session in sessions:
        if session["arm"] not in (ACTION_PARENT_ARM, ACTION_ARM):
            continue
        for workflow in session["workflow_rows"]:
            grouped[(str(session["arm"]), str(workflow["workflow_type"]))].append(
                float(workflow["workflow_wall_ms"])
            )
    rows = {}
    for topology in ("join", "race", "screen"):
        baseline = grouped[(ACTION_PARENT_ARM, topology)]
        candidate = grouped[(ACTION_ARM, topology)]
        rows[topology] = {
            "workflow_runs_per_arm": len(baseline),
            "mean_jct_improvement_pct": round(100.0 * (
                1.0 - statistics.fmean(candidate) / statistics.fmean(baseline)
            ), 6),
        }
    return rows


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    session_keys = [
        (int(session["repeat_index"]), str(session["arm"]))
        for session in sessions
    ]
    expected_keys = {
        (repeat_index, arm) for repeat_index in range(2) for arm in ARMS
    }
    if (
        len(session_keys) != len(set(session_keys))
        or set(session_keys) != expected_keys
    ):
        raise ValueError("P4b session matrix is incomplete or duplicated")
    expected_workflow_ids = {
        str(workflow["workflow_id"]) for workflow in workflows
    }
    workflow_population_matched = all(
        len(session["workflow_rows"]) == 15
        and len({
            str(row["workflow_id"]) for row in session["workflow_rows"]
        }) == 15
        and {
            str(row["workflow_id"]) for row in session["workflow_rows"]
        } == expected_workflow_ids
        for session in sessions
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in sessions:
        grouped[str(session["arm"])].append(session)
    cells = {
        arm: _aggregate_cell(grouped[arm]) for arm in ARMS
    }
    baseline = cells[BASELINE_ARM]
    comparisons = {
        arm: _comparison(cells[arm], baseline)
        for arm in ARMS if arm != BASELINE_ARM
    }
    stagewise = {
        name: _comparison(cells[candidate], cells[parent])
        for name, candidate, parent in STAGEWISE_COMPARISONS
    }
    repeat_comparisons = _repeat_comparisons(sessions)
    telemetry_integrity = _telemetry_integrity(
        lease_rows, admission_rows, environment
    )
    admission_counts: dict[str, int] = defaultdict(int)
    for row in admission_rows:
        admission_counts[str(row.get("capture_session_id"))] += 1
    expected_vllm = (VLLM_ROOT / "vllm/__init__.py").resolve()
    return {
        "selection_funnel": _selection_funnel(workflows),
        "cells": cells,
        "comparisons_vs_hard_50": comparisons,
        "stagewise_comparisons": stagewise,
        "stagewise_repeat_comparisons": repeat_comparisons,
        "action_topology_comparisons": _topology_comparisons(sessions),
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "admission_observation_limit_per_session": (
                ADMISSION_OBSERVATION_LIMIT
            ),
            "max_admission_observations_per_session": max(
                admission_counts.values(), default=0
            ),
            "integrity_checks": telemetry_integrity,
        },
        "session_matrix": {
            "unique_cells": len(set(session_keys)),
            "expected_cells": len(expected_keys),
            "workflow_population_matched": workflow_population_matched,
            "workflow_order_matched": all(
                bool(row["workflow_order_matched"])
                for rows in repeat_comparisons.values()
                for row in rows
            ),
        },
        "runtime_provenance": {
            "vllm_module_file": environment.get("vllm_module_file"),
            "expected_vllm_module_file": str(expected_vllm),
            "vllm_module_matches": (
                Path(str(environment.get("vllm_module_file", ""))).resolve()
                == expected_vllm
            ),
        },
    }


def evaluate(summary: dict[str, Any]) -> dict[str, Any]:
    cells = summary["cells"]
    funnel = summary["selection_funnel"]
    candidate = cells[ACTION_ARM]
    counters = candidate["hard_admission_counters"]
    action_key = "oracle_reuse_revoke_1000_vs_oracle_reuse_1000"
    action_comparison = summary["stagewise_comparisons"][action_key]
    overall_comparison = summary["comparisons_vs_hard_50"][ACTION_ARM]
    action_repeats = summary["stagewise_repeat_comparisons"][action_key]
    telemetry_checks = summary["telemetry"]["integrity_checks"]
    integrity = {
        "cell_balance": all(
            int(cells[arm]["sessions"]) == 2
            and int(cells[arm]["workflow_runs"]) == 30
            for arm in ARMS
        ),
        "frozen_selection_funnel": funnel == {
            "workflow_count": 15,
            "continuation_count": 23,
            "base_selected_sources": 26,
            "oracle_selected_sources": 17,
            "filtered_false_positive_sources": 9,
        },
        "hard_scientific_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "observed_lease_selection": (
            int(cells["hard_50"]["hard_lease_sources"]) == 52
            and int(cells["hard_1000"]["hard_lease_sources"]) == 52
            and int(cells["oracle_reuse_1000"]["hard_lease_sources"]) == 34
            and int(cells[ACTION_ARM]["hard_lease_sources"]) == 34
        ),
        "exact_telemetry": all(telemetry_checks.values()),
        "runtime_vllm_matches": bool(
            summary["runtime_provenance"]["vllm_module_matches"]
        ),
        "workflow_population_matched": bool(
            summary["session_matrix"]["workflow_population_matched"]
        ),
        "prediction_consistent": int(counters.get(
            "hard_admission_prediction_mismatches", -1
        )) == 0,
        "action_exercised": int(counters.get(
            "hard_admission_action_events", 0
        )) > 0,
        "all_actions_admitted": int(counters.get(
            "hard_admission_flip_admitted_after_revocation", -1
        )) == int(counters.get("hard_admission_action_events", 0)),
        "workflow_order_matched": all(
            bool(row["workflow_order_matched"])
            for rows in summary["stagewise_repeat_comparisons"].values()
            for row in rows
        ),
    }
    signal = {
        "action_mean_jct_headroom": (
            float(action_comparison["mean_jct_improvement_pct"]) >= 2.0
        ),
        "action_p95_guardrail": (
            float(action_comparison["p95_jct_change_pct"]) <= 1.0
        ),
        "action_throughput_guardrail": (
            float(action_comparison["throughput_change_pct"]) >= -1.0
        ),
        "action_recompute_budget": (
            float(action_comparison["computed_token_change_pct"]) <= 5.0
        ),
        "action_repeat_direction_consistent": all(
            float(row["mean_jct_improvement_pct"]) > 0.0
            for row in action_repeats
        ),
        "overall_mean_jct_headroom": (
            float(overall_comparison["mean_jct_improvement_pct"]) >= 2.0
        ),
        "overall_computed_token_noninferiority": (
            int(overall_comparison["computed_token_delta"]) <= 0
        ),
    }
    if not all(integrity.values()):
        status = "HOLD_RUNTIME_INTEGRITY"
    elif all(signal.values()):
        status = "GO_COARSE_ACTION_HEADROOM"
    else:
        status = "HOLD_NO_COARSE_ACTION_HEADROOM"
    return {
        "status": status,
        "integrity_passed": all(integrity.values()),
        "signal_passed": all(signal.values()),
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": action_key,
        "paper_performance_claim_allowed": False,
    }


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
        CurrentVLLMContinuumScheduler,
    )

    config = runtime_config(load_config(BASE_CONFIG))
    workflows = e1t.select_workflows(config)
    run_dir = output_root / RUN_ID
    frozen_checks = {}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        frozen_checks[f"{name}_exists"] = path.is_file()
        if name not in RUNTIME_FROZEN_KEYS:
            frozen_checks[f"{name}_hash"] = (
                path.is_file() and _sha256(path) == item["sha256"]
            )
    funnel = _selection_funnel(workflows)
    adapter_path = WORKSPACE_ROOT / "offload/integrations/vllm_current_continuum.py"
    source_paths = _source_paths(config)
    overlay = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    overlay_parent = Path(overlay["parent_config_path"])
    adapter_parameters = inspect.signature(
        CurrentVLLMContinuumAdapter.build_kv_params
    ).parameters
    scheduler_observation_limit = (
        CurrentVLLMContinuumScheduler.DEFAULT_HARD_ADMISSION_OBSERVATION_LIMIT
    )
    checks = {
        "base_config_exists": BASE_CONFIG.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "selected_workflows": len(workflows) == 15,
        "selection_funnel_frozen": funnel == {
            "workflow_count": 15,
            "continuation_count": 23,
            "base_selected_sources": 26,
            "oracle_selected_sources": 17,
            "filtered_false_positive_sources": 9,
        },
        "adapter_policy_available": all(
            name in adapter_parameters
            for name in ("hard_admission_enabled", "hard_admission_policy")
        ),
        "scheduler_telemetry_drain_available": (
            "continuum_hard_admission_observations"
            in inspect.getsource(CurrentVLLMContinuumScheduler.get_kv_cache_snapshot)
        ),
        "scheduler_admission_buffer_capacity": (
            scheduler_observation_limit == ADMISSION_OBSERVATION_LIMIT
        ),
        "e1t_telemetry_capture_available": hasattr(e1t, "_hard_telemetry"),
        "adapter_source_exists": adapter_path.is_file(),
        "source_manifest_hashable": bool(source_paths) and all(
            len(_sha256(path)) == 64 for path in source_paths
        ),
        "source_manifest_includes_parent": overlay_parent in source_paths,
        **frozen_checks,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "run_id": RUN_ID,
        "arms": list(ARMS),
        "offered_workflows_per_s": 3.8,
        "repeats": 2,
        "expected_sessions": 8,
        "expected_workflow_runs": 120,
        "selection_funnel": funnel,
        "claim_boundary": list(CLAIM_BOUNDARY),
    }, config, workflows


async def collect(
    config: dict[str, Any], workflows: list[dict[str, Any]], trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config["measurement"] = {
        **config["measurement"],
        "arms": list(ARMS),
        "load_levels": [{
            "name": "overload",
            "interarrival_ms": 1000.0 / 3.8,
        }],
        "repeats": 2,
        "expected_sessions": 8,
        "expected_workflow_runs": 120,
        "session_timeout_s": 120,
        "seed": 2026080102,
    }
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}

    def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
        return _arm_ttls(spec, arm)

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter, **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        cap_ms = HARD_CAPS_MS.get(arm)
        if cap_ms is None:
            raise ValueError(f"unsupported P4b arm: {arm}")
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update({
            "physical_policy": "p4b_factorized_hard_admission",
            "post_arrival_cap_ms": cap_ms,
            "hindsight_reuse_filter": arm.startswith("oracle_reuse_"),
            "admission_scope": "all_requests",
        })
        kwargs.update({
            "arrival_claim_enabled": False,
            "hard_admission_enabled": True,
            "hard_admission_policy": (
                "revoke_all_on_flip_v1"
                if arm == ACTION_ARM
                else "observe_only"
            ),
            "ttl_decision": decision,
            "trace_file": str(trace_file),
            "run_id": RUN_ID,
            "phase": "p4b_factorized_hindsight",
        })
        source_ttl_ms = float(kwargs["ttl_ms"])
        if turn_index == 0 and source_ttl_ms > 0.0:
            protected_program_ttls[program_id] = source_ttl_ms
        retained_source_ttl = protected_program_ttls.get(program_id)
        if retained_source_ttl is not None:
            decision.update({
                "source_model_ttl_ms": retained_source_ttl,
            })
            kwargs.update({
                "ttl_ms": retained_source_ttl,
                "ttl_decision": decision,
                "hard_lease_enabled": True,
                "hard_lease_arrival_max_ms": cap_ms,
            })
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


def _source_paths(config: dict[str, Any]) -> tuple[Path, ...]:
    overlay = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    candidates = [
        Path(__file__),
        BASE_CONFIG,
        PROJECT_ROOT / "src/ml_ttl/e1t_online_load_canary.py",
        WORKSPACE_ROOT / "offload/integrations/vllm_current_continuum.py",
        VLLM_ROOT / "vllm/v1/core/block_pool.py",
        VLLM_ROOT / "vllm/v1/core/kv_cache_manager.py",
        VLLM_ROOT / "vllm/v1/core/sched/scheduler.py",
    ]
    candidates.extend(
        Path(raw_path)
        for raw_path in (
            config.get("parent_config_path"),
            config.get("base_config_path"),
            overlay.get("parent_config_path"),
            overlay.get("base_config_path"),
        )
        if isinstance(raw_path, str) and raw_path
    )
    candidates.extend(
        Path(item["path"])
        for item in config["inputs"]["frozen_files"].values()
    )
    return tuple(dict.fromkeys(path for path in candidates if path.is_file()))


def execute(
    output_root: Path, command: str, config: dict[str, Any],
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
        "base_config": str(BASE_CONFIG),
        "run_id": RUN_ID,
        "merged_input_config": config,
        "selected_workflows": workflows,
        "execution_overrides": {
            "arms": list(ARMS),
            "hard_caps_ms": HARD_CAPS_MS,
            "offered_workflows_per_s": 3.8,
            "repeats": 2,
            "seed": 2026080102,
            "hard_admission_scope": "all_requests",
        },
        "claim_boundary": list(CLAIM_BOUNDARY),
    })
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    try:
        source_paths = _source_paths(config)
        source_hashes_before = {
            str(path): _sha256(path) for path in source_paths
        }
        _write_json(
            run_dir / "hashes/source_manifest.before.json",
            source_hashes_before,
        )
        sessions, environment = asyncio.run(collect(
            config,
            workflows,
            run_dir / "raw/hard_lease_trace.jsonl",
        ))
        source_hashes_after = {
            str(path): _sha256(path) for path in source_paths
        }
        _write_json(
            run_dir / "hashes/source_manifest.after.json",
            source_hashes_after,
        )
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4b")
        lease_rows, admission_rows = _telemetry_rows(sessions, environment)
        summary = summarize(
            sessions,
            workflows,
            environment,
            lease_rows,
            admission_rows,
        )
        decision = evaluate(summary)
        _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        _write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        _write_jsonl(
            run_dir / "raw/hard_admission_trace.jsonl",
            admission_rows,
        )
        _write_json(run_dir / "env/environment.json", environment)
        parsed_counts = {
            "sessions": len([
                json.loads(line)
                for line in (run_dir / "raw/sessions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]),
            "lease_events": len([
                json.loads(line)
                for line in (run_dir / "raw/hard_lease_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]),
            "admission_observations": len([
                json.loads(line)
                for line in (run_dir / "raw/hard_admission_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]),
        }
        artifact_checks = {
            "session_count": parsed_counts["sessions"] == 8,
            "lease_event_count": (
                parsed_counts["lease_events"]
                == int(summary["telemetry"]["lease_event_rows"])
            ),
            "admission_observation_count": (
                parsed_counts["admission_observations"]
                == int(summary["telemetry"]["admission_observation_rows"])
            ),
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4b raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4b_factorized_headroom_result_v1",
            "experiment_id": "p4b_factorized_hindsight_headroom",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "offered_workflows_per_s": 3.8,
            "hard_caps_ms": HARD_CAPS_MS,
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
                manifest[str(artifact.relative_to(run_dir))] = _sha256(artifact)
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
