"""Run the P4i three-load grace-matched ACCL action ablation."""

from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import json
import shlex
import statistics
import sys
from collections import Counter, defaultdict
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
from ml_ttl import p4e_event_time_selective_canary as p4e  # noqa: E402
from ml_ttl import p4g_fresh_workflow_prospective as p4g  # noqa: E402
from ml_ttl import p4h_fresh_three_load_continuum as p4h  # noqa: E402

RUN_ID = "p4i_20260802_qwen3_8b_single_4090_three_load_action_ablation_v1"
P4H_RUN_DIR = (
    PROJECT_ROOT
    / "results/e1u/p4h_20260802_qwen3_8b_single_4090_fresh_three_load_v1"
)
P4H_RESULT = P4H_RUN_DIR / "summary/result.json"
P4H_MANIFEST = P4H_RUN_DIR / "hashes/manifest.json"
P4H_RESULT_SHA256 = (
    "7e514efe070d35e4b8a7e72b3cd2864d9e0a4eb8bd474d0c063303d949c0f360"
)

OBSERVE_ARM = "event_grace_observe"
SELECTIVE_ARM = "event_grace_selective_v2"
ARMS = (OBSERVE_ARM, SELECTIVE_ARM)
ARM_POLICIES = {
    OBSERVE_ARM: "observe_only",
    SELECTIVE_ARM: "selective_episode_v2",
}
LOAD_LEVELS = p4h.LOAD_LEVELS
REPEATS = 4
EXPECTED_SESSIONS = len(ARMS) * len(LOAD_LEVELS) * REPEATS
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 15
COLLECTION_SEED = 2026080261
EXPECTED_HARD_SOURCES_PER_SESSION = 24

CLAIM_BOUNDARY = (
    (
        "P4i reuses the fifteen scenario M-P workflows selected before P4h; "
        "this is a mechanism ablation and does not add a fresh-workflow claim."
    ),
    (
        "Both arms use the same frozen gated-conditional TTL source, 250 ms "
        "pre-arrival physical grace, 1000 ms post-arrival cap, event-time "
        "semantics, and program priority."
    ),
    (
        "The only configured policy switch is observe_only versus "
        "selective_episode_v2 with its episode gate, subset search, and "
        "overflow progress fallback."
    ),
    (
        "The comparison estimates the incremental effect of the complete "
        "selective controller, including the downstream reduction in pressure "
        "probes after successful admission relief."
    ),
    (
        "A shadow controller with identical subset work and disabled release "
        "would be required to separate release effects from controller-path "
        "overhead more finely."
    ),
    (
        "Four paired technical repeats cross arm order with two workflow "
        "orders independently within every load; the session block is the "
        "repeat unit."
    ),
    (
        "A positive result supports a single-GPU mechanism attribution within "
        "this harness; natural prevalence, cross-model, and cross-GPU claims "
        "remain outside this run."
    ),
)


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4i_three_load_action_ablation.py",
                P4H_RESULT,
                P4H_MANIFEST,
                Path(p4g.__file__),
                *p4h._source_paths(),
            )
        )
    )


def _parent_manifest_valid() -> bool:
    manifest = json.loads(P4H_MANIFEST.read_text(encoding="utf-8"))
    return len(manifest) == 11 and all(
        (P4H_RUN_DIR / relative_path).is_file()
        and p4b._sha256(P4H_RUN_DIR / relative_path) == digest
        for relative_path, digest in manifest.items()
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    import vllm

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = p4h.prospective_config()
    predictions, event_denominator = p4h.frozen_gate_population()
    workflows = p4h.select_workflows(config, predictions)
    parent = json.loads(P4H_RESULT.read_text(encoding="utf-8"))
    parent_selection = tuple(parent["summary"]["selection"]["workflow_ids"])
    source_paths = _source_paths()
    parameters = inspect.signature(
        CurrentVLLMContinuumAdapter.build_kv_params
    ).parameters
    expected_vllm = (VLLM_ROOT / "vllm/__init__.py").resolve()
    selected_ids = tuple(str(row["workflow_id"]) for row in workflows)
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "runtime_vllm_matches": Path(vllm.__file__).resolve() == expected_vllm,
        "p4h_result_frozen": p4b._sha256(P4H_RESULT) == P4H_RESULT_SHA256,
        "p4h_manifest_exact": _parent_manifest_valid(),
        "p4h_parent_passed": (
            parent["decision"]["status"] == "GO_FRESH_THREE_LOAD_MAINLINE"
            and bool(parent["decision"]["integrity_passed"])
            and all(bool(value) for value in parent["artifact_checks"].values())
        ),
        "handoff_evidence_boundary_frozen": (
            p4b._sha256(p4h.HANDOFF) == p4h.HANDOFF_SHA256
        ),
        "fresh_population_reproduced": (
            event_denominator == 1944 and len(predictions) == 208
        ),
        "selected_workflows_match_parent": (
            selected_ids == p4h.EXPECTED_WORKFLOW_IDS
            and selected_ids == parent_selection
        ),
        "shared_mechanism_constants_frozen": (
            p4e.INGRESS_GRACE_MS == 250.0
            and p4e.POST_ARRIVAL_CAP_MS == 1000.0
            and p4e.EPISODE_MIN_ATTEMPTS == 2
            and p4e.EPISODE_MIN_BLOCKED_MS == 0.0
            and p4e.SUBSET_LIMIT == 3
        ),
        "adapter_surface_complete": all(
            name in parameters
            for name in (
                "continuum_program_priority_enabled",
                "hard_admission_policy",
                "hard_admission_subset_limit",
                "hard_lease_event_time_enabled",
            )
        ),
        "source_manifest_hashable": bool(source_paths)
        and all(
            path.is_file() and len(p4b._sha256(path)) == 64
            for path in source_paths
        ),
    }
    return (
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "parent_run_id": parent["run_id"],
            "arms": list(ARMS),
            "load_levels": [dict(row) for row in LOAD_LEVELS],
            "repeats": REPEATS,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "selected_workflow_ids": list(selected_ids),
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
        predictions,
    )


def arm_order(load_index: int, repeat_index: int) -> tuple[str, ...]:
    if not 0 <= load_index < len(LOAD_LEVELS):
        raise ValueError("load index is outside the frozen P4i matrix")
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4i matrix")
    base = ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))
    return p4h._rotate(base, load_index)


def workflow_order(
    workflows: list[dict[str, Any]],
    load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    return p4h.workflow_order(workflows, load_index, repeat_index)


def workflow_shift(load_index: int, repeat_index: int) -> int:
    return p4h.workflow_shift(load_index, repeat_index)


def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
    if arm not in ARMS:
        raise ValueError(f"unsupported P4i arm: {arm}")
    return [float(value) for value in spec["gated_conditional_ttls_ms"]]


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
        "load_levels": [dict(row) for row in LOAD_LEVELS],
        "repeats": REPEATS,
        "expected_sessions": EXPECTED_SESSIONS,
        "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
        "session_timeout_s": 180,
        "seed": COLLECTION_SEED,
    }
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_workflow_order = e1t.workflow_order
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}
    program_orders: dict[str, int] = {}

    def runtime_ttls(spec: dict[str, Any], arm: str) -> list[float]:
        return ttl_values(spec, arm)

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter,
        **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        policy = ARM_POLICIES.get(arm)
        if policy is None:
            raise ValueError(f"unsupported P4i arm: {arm}")
        if program_id not in program_orders:
            program_orders[program_id] = len(program_orders)
        program_order_value = program_orders[program_id]
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4i_three_load_action_ablation",
                "program_order": program_order_value,
                "hindsight_reuse_filter": False,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "admission_scope": "all_requests",
                "arrival_process": "prospective_open_loop",
                "continuum_v6_mode_enabled": False,
                "physical_ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "hard_admission_policy": policy,
                "overflow_progress_fallback": arm == SELECTIVE_ARM,
                "event_time_enabled": True,
            }
        )
        kwargs.update(
            {
                "program_order": program_order_value,
                "continuum_program_priority_enabled": True,
                "arrival_claim_enabled": False,
                "continuum_v6_mode_enabled": False,
                "hard_admission_enabled": True,
                "hard_admission_policy": policy,
                "hard_admission_episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": (
                    p4e.EPISODE_MIN_BLOCKED_MS
                ),
                "hard_admission_subset_limit": p4e.SUBSET_LIMIT,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4i_three_load_action_ablation",
            }
        )
        logical_ttl = float(kwargs["ttl_ms"])
        if turn_index == 0 and logical_ttl > 0.0:
            protected_program_ttls[program_id] = logical_ttl
        retained_logical_ttl = protected_program_ttls.get(program_id)
        if retained_logical_ttl is not None:
            decision.update(
                {
                    "source_model_ttl_ms": retained_logical_ttl,
                    "physical_source_ttl_ms": p4e.INGRESS_GRACE_MS,
                }
            )
            kwargs.update(
                {
                    "ttl_ms": p4e.INGRESS_GRACE_MS,
                    "ttl_decision": decision,
                    "hard_lease_enabled": True,
                    "hard_lease_arrival_max_ms": p4e.POST_ARRIVAL_CAP_MS,
                    "hard_lease_logical_ttl_ms": retained_logical_ttl,
                    "hard_lease_event_time_enabled": True,
                }
            )
        return original_build(self, **kwargs)

    e1t.ARMS = ARMS
    e1t.ttl_values = runtime_ttls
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
        load_index = next(
            index
            for index, row in enumerate(LOAD_LEVELS)
            if row["name"] == session["load_level"]
        )
        repeat_index = int(session["repeat_index"])
        session.update(
            {
                "p4i_arm_order_id": ">".join(
                    arm_order(load_index, repeat_index)
                ),
                "p4i_workflow_shift": workflow_shift(load_index, repeat_index),
                "p4i_load_index": load_index,
            }
        )
    environment.update(
        {
            "p4i_arms": list(ARMS),
            "p4i_load_levels": [dict(row) for row in LOAD_LEVELS],
            "p4i_repeats": REPEATS,
            "p4i_collection_seed": COLLECTION_SEED,
            "p4i_program_count": len(program_orders),
            "p4i_program_order_unique": len(program_orders)
            == len(set(program_orders.values())),
        }
    )
    return sessions, environment


def _comparison_rows(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (
            str(session["load_level"]),
            int(session["repeat_index"]),
            str(session["arm"]),
        ): session
        for session in sessions
    }
    rows: list[dict[str, Any]] = []
    for level in LOAD_LEVELS:
        load = str(level["name"])
        for repeat_index in range(REPEATS):
            candidate = lookup[(load, repeat_index, SELECTIVE_ARM)]
            baseline = lookup[(load, repeat_index, OBSERVE_ARM)]
            rows.append(
                {
                    "load_level": load,
                    "repeat_index": repeat_index,
                    "candidate": SELECTIVE_ARM,
                    "baseline": OBSERVE_ARM,
                    "workflow_order_matched": (
                        candidate["workflow_order"] == baseline["workflow_order"]
                    ),
                    **p4b._comparison(
                        p4e._cell([candidate]),
                        p4e._cell([baseline]),
                    ),
                }
            )
    return rows


def _equal_load_mean(rows: list[dict[str, Any]]) -> dict[str, float]:
    metrics = (
        "mean_jct_improvement_pct",
        "mean_jct_delta_ms",
        "p95_jct_change_pct",
        "throughput_change_pct",
        "computed_token_delta",
        "computed_token_change_pct",
        "cached_token_delta",
    )
    return {
        metric: round(
            statistics.fmean(float(row[metric]) for row in rows), 6
        )
        for metric in metrics
    }


def _order_integrity(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
) -> dict[str, bool]:
    expected_ids = {str(row["workflow_id"]) for row in workflows}
    keys = {
        (
            str(session["load_level"]),
            int(session["repeat_index"]),
            str(session["arm"]),
        )
        for session in sessions
    }
    expected_keys = {
        (str(level["name"]), repeat_index, arm)
        for level in LOAD_LEVELS
        for repeat_index in range(REPEATS)
        for arm in ARMS
    }
    paired_orders = True
    balanced_positions = True
    crossed_orders = True
    frozen_shifts = True
    for load_index, level in enumerate(LOAD_LEVELS):
        load = str(level["name"])
        positions: dict[str, Counter[int]] = {
            arm: Counter() for arm in ARMS
        }
        orders_by_shift: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        for repeat_index in range(REPEATS):
            selected = [
                session
                for session in sessions
                if session["load_level"] == load
                and int(session["repeat_index"]) == repeat_index
            ]
            paired_orders = paired_orders and len(
                {tuple(session["workflow_order"]) for session in selected}
            ) == 1
            shift = workflow_shift(load_index, repeat_index)
            frozen_shifts = frozen_shifts and all(
                int(session["p4i_workflow_shift"]) == shift
                for session in selected
            )
            order = arm_order(load_index, repeat_index)
            orders_by_shift[shift].add(order)
            for position, arm in enumerate(order):
                positions[arm][position] += 1
        balanced_positions = balanced_positions and all(
            positions[arm] == Counter({0: 2, 1: 2}) for arm in ARMS
        )
        crossed_orders = crossed_orders and len(orders_by_shift) == 2 and all(
            len(orders) == 2 for orders in orders_by_shift.values()
        )
    return {
        "matrix_complete_and_unique": len(keys) == EXPECTED_SESSIONS
        and keys == expected_keys,
        "workflow_population_complete": all(
            len(session["workflow_rows"]) == 15
            and {
                str(row["workflow_id"])
                for row in session["workflow_rows"]
            }
            == expected_ids
            for session in sessions
        ),
        "paired_workflow_order_matched": paired_orders,
        "arm_position_balanced_within_load": balanced_positions,
        "arm_and_workflow_order_crossed": crossed_orders,
        "workflow_shifts_frozen": frozen_shifts,
    }


def _observe_trace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    probes = [row["probe"] for row in rows]
    return {
        "probe_count": len(probes),
        "action_count": sum(
            bool(probe["revocation_applied"]) for probe in probes
        ),
        "checks": {
            "policy_is_observe_only": bool(probes)
            and all(
                probe["revocation_policy"] == "observe_only"
                for probe in probes
            ),
            "no_revocation_applied": all(
                not bool(probe["revocation_applied"]) for probe in probes
            ),
            "predictions_exact": all(
                bool(row["prediction_consistent"]) for row in rows
            ),
        },
    }


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    overall_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in sessions:
        load = str(session["load_level"])
        arm = str(session["arm"])
        grouped[(load, arm)].append(session)
        overall_grouped[arm].append(session)
    cells_by_load = {
        str(level["name"]): {
            arm: p4e._cell(grouped[(str(level["name"]), arm)])
            for arm in ARMS
        }
        for level in LOAD_LEVELS
    }
    overall_cells = {
        arm: p4e._cell(overall_grouped[arm]) for arm in ARMS
    }
    comparisons_by_load = {
        str(level["name"]): p4b._comparison(
            cells_by_load[str(level["name"])][SELECTIVE_ARM],
            cells_by_load[str(level["name"])][OBSERVE_ARM],
        )
        for level in LOAD_LEVELS
    }
    repeat_comparisons = _comparison_rows(sessions)
    telemetry_checks = p4b._telemetry_integrity(
        lease_rows, admission_rows, environment
    )
    final_counters = (
        environment.get("final_kv_cache_snapshot", {})
        .get("continuum_hard_admission_snapshot", {})
        .get("counters", {})
    )
    derived = p4e.extended_admission_counters(admission_rows)
    telemetry_checks["extended_counter_conservation"] = all(
        int(final_counters.get(key, -1)) == int(derived[key])
        for key in (
            "hard_admission_subset_counterfactuals",
            "hard_admission_probe_duration_ns",
            "hard_admission_episodes",
        )
    )
    selective_rows = [
        row
        for row in admission_rows
        if row.get("capture_arm") == SELECTIVE_ARM
    ]
    observe_rows = [
        row for row in admission_rows if row.get("capture_arm") == OBSERVE_ARM
    ]
    selective_v2 = p4h._selective_v2_trace(selective_rows)
    observe = _observe_trace(observe_rows)
    telemetry_checks["progress_fallback_counter_conservation"] = int(
        final_counters.get("hard_admission_progress_fallback_events", -1)
    ) == int(selective_v2["progress_fallback_action_count"])
    return {
        "selection": {
            "workflow_ids": [str(row["workflow_id"]) for row in workflows],
            "selection_seed": p4h.SELECTION_SEED,
            "event_denominator": 1944,
            "selection_conflict_count": 208,
            "funnel": p4b._selection_funnel(workflows),
            "scenario_counts": dict(
                sorted(
                    Counter(
                        str(row["scenario_id"]) for row in workflows
                    ).items()
                )
            ),
            "strata_counts": {
                "|".join(key): value
                for key, value in sorted(
                    Counter(
                        (str(row["workflow_type"]), str(row["gate_action"]))
                        for row in workflows
                    ).items()
                )
            },
            "prior_physical_ids_excluded": set(
                str(row["workflow_id"]) for row in workflows
            ).isdisjoint(p4g.prior_physical_workflow_ids()),
        },
        "cells_by_load": cells_by_load,
        "overall_cells": overall_cells,
        "comparisons_by_load": comparisons_by_load,
        "overall_comparison": p4b._comparison(
            overall_cells[SELECTIVE_ARM], overall_cells[OBSERVE_ARM]
        ),
        "equal_load_comparison": _equal_load_mean(
            list(comparisons_by_load.values())
        ),
        "repeat_comparisons": repeat_comparisons,
        "order_integrity": _order_integrity(sessions, workflows),
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "integrity_checks": telemetry_checks,
            "observe_only": observe,
            "selective_v2": selective_v2,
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


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    cells = summary["cells_by_load"]
    overall = summary["overall_cells"]
    selection = summary["selection"]
    order_checks = summary["order_integrity"]
    telemetry_checks = summary["telemetry"]["integrity_checks"]
    observe = summary["telemetry"]["observe_only"]
    selective = summary["telemetry"]["selective_v2"]
    workflows = [
        workflow
        for session in sessions
        for workflow in session["workflow_rows"]
    ]
    agents = [
        agent for workflow in workflows for agent in workflow["agents"]
    ]
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    expected_cell_runs = REPEATS * 15
    expected_hard_sources = REPEATS * EXPECTED_HARD_SOURCES_PER_SESSION
    base_telemetry_checks = {
        key: value
        for key, value in telemetry_checks.items()
        if key != "actions_exact"
    }
    action_count = int(selective["action_count"])
    integrity = {
        "balanced_three_load_matrix": all(
            int(cells[str(level["name"])][arm]["sessions"]) == REPEATS
            and int(cells[str(level["name"])][arm]["workflow_runs"])
            == expected_cell_runs
            for level in LOAD_LEVELS
            for arm in ARMS
        ),
        "parent_selection_exact": (
            tuple(selection["workflow_ids"]) == p4h.EXPECTED_WORKFLOW_IDS
            and int(selection["event_denominator"]) == 1944
            and int(selection["selection_conflict_count"]) == 208
            and bool(selection["prior_physical_ids_excluded"])
        ),
        "deployable_selection_funnel_frozen": selection["funnel"]
        == {
            "workflow_count": 15,
            "continuation_count": 29,
            "base_selected_sources": 24,
            "oracle_selected_sources": 22,
            "filtered_false_positive_sources": 2,
        },
        "matched_hard_source_counts": all(
            int(cells[str(level["name"])][arm]["hard_lease_sources"])
            == expected_hard_sources
            for level in LOAD_LEVELS
            for arm in ARMS
        ),
        "hard_scientific_status_valid": all(
            bool(overall[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "hard_telemetry_exact": all(
            bool(value) for value in base_telemetry_checks.values()
        ),
        "actions_exact_when_exercised": action_count == 0
        or bool(telemetry_checks["actions_exact"]),
        "observe_only_exact": all(
            bool(value) for value in observe["checks"].values()
        ),
        "selective_v2_trace_exact": all(
            bool(value)
            for key, value in selective["checks"].items()
            if key != "action_exercised"
        ),
        "order_matrix_exact": all(
            bool(value) for value in order_checks.values()
        ),
        "tool_results_reproduced": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for agent in agents
        ),
        "open_loop_arrival_lag": e1t._percentile(
            [float(workflow["arrival_lag_ms"]) for workflow in workflows],
            0.95,
        )
        <= 25.0,
        "immediate_tool_start": e1t._percentile(
            [float(agent["load_to_tool_start_ms"]) for agent in agents],
            0.95,
        )
        <= 5.0,
        "no_synthetic_pressure": all(
            int(session["synthetic_pressure_requests"]) == 0
            for session in sessions
        ),
        "final_soft_protections_cleared": int(
            (final_snapshot.get("ttl_retention") or {}).get(
                "active_protections", -1
            )
        )
        == 0,
        "runtime_vllm_matches": bool(
            summary["runtime_provenance"]["vllm_module_matches"]
        ),
        "program_order_unique": bool(
            environment.get("p4i_program_order_unique")
        ),
    }
    overload = "overload_3p8"
    primary = summary["comparisons_by_load"][overload]
    per_load = summary["comparisons_by_load"]
    overload_repeats = [
        row
        for row in summary["repeat_comparisons"]
        if row["load_level"] == overload
    ]
    overload_actions = int(
        cells[overload][SELECTIVE_ARM]["hard_admission_counters"][
            "hard_admission_action_events"
        ]
    )
    positive_repeats = sum(
        float(row["mean_jct_improvement_pct"]) > 0.0
        for row in overload_repeats
    )
    signal = {
        "overload_action_exercised": overload_actions > 0,
        "overload_mean_jct_improvement_ge_2pct": float(
            primary["mean_jct_improvement_pct"]
        )
        >= 2.0,
        "overload_throughput_positive": float(
            primary["throughput_change_pct"]
        )
        > 0.0,
        "overload_p95_noninferior": float(primary["p95_jct_change_pct"])
        <= 1.0,
        "three_of_four_overload_repeats_positive": positive_repeats >= 3,
        "no_load_mean_jct_harm_gt_5pct": min(
            float(row["mean_jct_improvement_pct"]) for row in per_load.values()
        )
        >= -5.0,
        "low_and_knee_harm_le_2pct": min(
            float(per_load[name]["mean_jct_improvement_pct"])
            for name in ("sub_saturation_1p0", "knee_2p5")
        )
        >= -2.0,
        "computed_token_change_pct_reported": float(
            primary["computed_token_change_pct"]
        ),
        "overload_positive_repeat_count": positive_repeats,
        "overload_action_count": overload_actions,
    }
    integrity_passed = all(bool(value) for value in integrity.values())
    guardrail_passed = bool(signal["overload_p95_noninferior"]) and bool(
        signal["no_load_mean_jct_harm_gt_5pct"]
    )
    core_signal_keys = (
        "overload_action_exercised",
        "overload_mean_jct_improvement_ge_2pct",
        "overload_throughput_positive",
        "overload_p95_noninferior",
        "three_of_four_overload_repeats_positive",
        "no_load_mean_jct_harm_gt_5pct",
    )
    core_signal = all(bool(signal[key]) for key in core_signal_keys)
    partial_signal = (
        overload_actions > 0
        and float(primary["mean_jct_improvement_pct"]) > 0.0
        and float(primary["throughput_change_pct"]) > 0.0
        and positive_repeats >= 2
        and guardrail_passed
    )
    if not integrity_passed:
        status = "HOLD_P4I_RUNTIME_INTEGRITY"
    elif overload_actions == 0:
        status = "HOLD_NO_MECHANISM_EXPOSURE"
    elif not guardrail_passed:
        status = "HOLD_P4I_GUARDRAIL"
    elif core_signal:
        status = "GO_ACTION_MECHANISM_ABLATION"
    elif partial_signal:
        status = "CONTINUE_ACTION_ABLATION_REPLICATION"
    else:
        status = "HOLD_NO_CONTROLLER_RELIEF"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "mechanism_signal_passed": core_signal,
        "worth_continuing": status
        in (
            "GO_ACTION_MECHANISM_ABLATION",
            "CONTINUE_ACTION_ABLATION_REPLICATION",
        ),
        "scope_limited_mechanism_attribution_allowed": (
            status == "GO_ACTION_MECHANISM_ABLATION"
        ),
        "paper_performance_claim_allowed": False,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": (
            "overload_3p8::event_grace_selective_v2_vs_event_grace_observe"
        ),
        "computed_tokens_are_a_reported_tradeoff_not_a_primary_gate": True,
        "next_gate": (
            "INDEPENDENT_MULTI_WORKFLOW_REPLICATION"
            if status == "GO_ACTION_MECHANISM_ABLATION"
            else "P4I_BOUNDARY_DIAGNOSIS"
        ),
    }


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(exist_ok=False)
    p4h._write_json(
        run_dir / "config/resolved.json",
        {
            "run_id": RUN_ID,
            "parent_run_id": p4h.RUN_ID,
            "parent_result_sha256": P4H_RESULT_SHA256,
            "selected_workflows": workflows,
            "selection": config["selection"],
            "mechanism": {
                "arms": list(ARMS),
                "arm_policies": ARM_POLICIES,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "subset_limit": p4e.SUBSET_LIMIT,
                "program_priority_common_to_both_arms": True,
            },
            "matrix": {
                "load_levels": [dict(row) for row in LOAD_LEVELS],
                "repeats": REPEATS,
                "expected_sessions": EXPECTED_SESSIONS,
                "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
                "collection_seed": COLLECTION_SEED,
                "arm_orders": {
                    f"{level['name']}::r{repeat_index}": list(
                        arm_order(load_index, repeat_index)
                    )
                    for load_index, level in enumerate(LOAD_LEVELS)
                    for repeat_index in range(REPEATS)
                },
                "workflow_shifts": {
                    f"{level['name']}::r{repeat_index}": workflow_shift(
                        load_index, repeat_index
                    )
                    for load_index, level in enumerate(LOAD_LEVELS)
                    for repeat_index in range(REPEATS)
                },
            },
            "frozen_decision_gates": {
                "overload_mean_jct_improvement_pct_min": 2.0,
                "overload_throughput_change_pct_min_exclusive": 0.0,
                "overload_p95_jct_change_pct_max": 1.0,
                "overload_positive_repeats_min": 3,
                "per_load_mean_jct_harm_pct_max": 5.0,
                "computed_tokens_primary_gate": False,
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
    )
    p4h._write_jsonl(run_dir / "raw/frozen_predictions.jsonl", predictions)
    (run_dir / "logs/command.txt").write_text(
        command + "\n", encoding="utf-8"
    )
    source_paths = _source_paths()
    source_hashes_before = {
        str(path): p4b._sha256(path) for path in source_paths
    }
    p4h._write_json(
        run_dir / "hashes/source_manifest.before.json", source_hashes_before
    )
    try:
        sessions, environment = asyncio.run(
            collect(config, workflows, run_dir / "raw/hard_lease_trace.jsonl")
        )
        source_hashes_after = {
            str(path): p4b._sha256(path) for path in source_paths
        }
        p4h._write_json(
            run_dir / "hashes/source_manifest.after.json", source_hashes_after
        )
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4i")
        lease_rows, admission_rows = p4b._telemetry_rows(sessions, environment)
        summary = summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        decision = evaluate(summary, sessions, environment)
        p4h._write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        p4h._write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        p4h._write_jsonl(
            run_dir / "raw/hard_admission_trace.jsonl", admission_rows
        )
        p4h._write_json(run_dir / "env/environment.json", environment)
        artifact_checks = {
            "session_count": len(sessions) == EXPECTED_SESSIONS,
            "workflow_run_count": sum(
                len(session["workflow_rows"]) for session in sessions
            )
            == EXPECTED_WORKFLOW_RUNS,
            "lease_trace_nonempty": bool(lease_rows),
            "admission_trace_nonempty": bool(admission_rows),
            "frozen_prediction_count": len(predictions) == 208,
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4i raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4i_three_load_action_ablation_result_v1",
            "experiment_id": "p4i_three_load_action_ablation",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "summary": summary,
            "decision": decision,
            "artifact_checks": artifact_checks,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
        p4h._write_json(run_dir / "summary/result.json", result)
        p4h._write_json(run_dir / "summary/decision.json", decision)
        manifest = {}
        for artifact in sorted(run_dir.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest[str(artifact.relative_to(run_dir))] = p4b._sha256(
                    artifact
                )
        p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    except BaseException as error:
        p4h._write_json(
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
    check, config, workflows, predictions = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(
        args.output_root, command, config, workflows, predictions
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
