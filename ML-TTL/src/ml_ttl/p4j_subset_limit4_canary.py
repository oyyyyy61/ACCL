"""Run the P4j overload canary for exact four-lease subset search."""

from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import json
import shlex
import sys
from collections import Counter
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
from ml_ttl import p4h_fresh_three_load_continuum as p4h  # noqa: E402
from ml_ttl import p4i_three_load_action_ablation as p4i  # noqa: E402

RUN_ID = "p4j_20260802_qwen3_8b_single_4090_subset_limit4_canary_v1"
P4I_RUN_DIR = (
    PROJECT_ROOT
    / "results/e1u/p4i_20260802_qwen3_8b_single_4090_three_load_action_ablation_v1"
)
P4I_RESULT = P4I_RUN_DIR / "summary/result.json"
P4I_MANIFEST = P4I_RUN_DIR / "hashes/manifest.json"
P4I_SOURCE_MANIFEST = P4I_RUN_DIR / "hashes/source_manifest.after.json"
P4I_RESULT_SHA256 = (
    "3100c29b243f1042ca62e9e7fae6df4bcaf44be96096b5cfc2216e6055524818"
)
P4I_MANIFEST_SHA256 = (
    "2569a13557f539195f8f1ff5f2075e1bb5623e906bff8828c633429c39915319"
)

LIMIT3_ARM = "event_grace_selective_v2_limit3"
LIMIT4_ARM = "event_grace_selective_v3_limit4"
ARMS = (LIMIT3_ARM, LIMIT4_ARM)
ARM_SUBSET_LIMITS = {LIMIT3_ARM: 3, LIMIT4_ARM: 4}
LOAD_LEVELS = (
    {"name": "overload_3p8", "interarrival_ms": 1000.0 / 3.8},
)
REPEATS = 4
EXPECTED_SESSIONS = len(ARMS) * REPEATS
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 15
EXPECTED_HARD_SOURCES_PER_SESSION = 24
COLLECTION_SEED = 2026080271
P4I_OVERLOAD_LOAD_INDEX = 2

CLAIM_BOUNDARY = (
    (
        "P4j is a same-M-P-workflow development canary that follows P4i; it "
        "does not add independent workflow or performance generalization."
    ),
    (
        "Both arms use selective_episode_v2, the same frozen conditional TTL, "
        "250 ms ingress grace, 1000 ms post-arrival cap, event-time semantics, "
        "episode threshold, and program priority."
    ),
    (
        "The sole configured intervention is exact subset enumeration through "
        "three versus four active leases."
    ),
    (
        "The four workflow shifts reproduce the P4i overload shifts 10, 10, "
        "13, and 13, while arm order is paired and balanced."
    ),
    (
        "The canary succeeds only when limit four directly replaces exposed "
        "four-lease overflow fallback with exact strict-subset actions, avoids "
        "full-release blocks, and preserves JCT, throughput, P95, and "
        "same-step admission."
    ),
    (
        "A successful canary freezes the limit-four controller for the next "
        "disjoint-workflow replication; it is not a paper performance claim."
    ),
)


def _base_config_paths() -> tuple[Path, ...]:
    overlay_path = Path(p4e.BASE_CONFIG)
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    paths = [overlay_path]
    parent_path_raw = overlay.get("parent_config_path")
    if parent_path_raw:
        parent_path = Path(parent_path_raw)
        paths.append(parent_path)
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        base_path_raw = parent.get("base_config_path")
    else:
        base_path_raw = overlay.get("base_config_path")
    if not base_path_raw:
        raise ValueError("P4j base configuration chain is incomplete")
    paths.append(Path(base_path_raw))
    return tuple(paths)


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4j_subset_limit4_canary.py",
                P4I_RESULT,
                P4I_MANIFEST,
                P4I_SOURCE_MANIFEST,
                PROJECT_ROOT / "src/ml_ttl/e1d_benefit_calibration.py",
                PROJECT_ROOT / "src/ml_ttl/e1f_physical_ttl_value.py",
                PROJECT_ROOT / "src/ml_ttl/e1h_workflow_holdout.py",
                PROJECT_ROOT / "src/ml_ttl/e1l_action_reliability.py",
                PROJECT_ROOT / "src/ml_ttl/e1o_gated_physical_canary.py",
                PROJECT_ROOT / "src/ml_ttl/e1s_concurrency_canary.py",
                PROJECT_ROOT / "src/ml_ttl/e1u_load_calibration.py",
                WORKSPACE_ROOT / "offload/core/continuum_ttl.py",
                *_base_config_paths(),
                *p4i._source_paths(),
            )
        )
    )


def _manifest_valid(run_dir: Path, manifest_path: Path) -> bool:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return len(manifest) == 11 and all(
        (run_dir / relative_path).is_file()
        and p4b._sha256(run_dir / relative_path) == digest
        for relative_path, digest in manifest.items()
    )


def _parent_sources_match_current_checkout() -> bool:
    manifest = json.loads(P4I_SOURCE_MANIFEST.read_text(encoding="utf-8"))
    return bool(manifest) and all(
        Path(path).is_file() and p4b._sha256(Path(path)) == digest
        for path, digest in manifest.items()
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
    parent = json.loads(P4I_RESULT.read_text(encoding="utf-8"))
    source_paths = _source_paths()
    parameters = inspect.signature(
        CurrentVLLMContinuumAdapter.build_kv_params
    ).parameters
    expected_vllm = (VLLM_ROOT / "vllm/__init__.py").resolve()
    parent_v2 = parent["summary"]["telemetry"]["selective_v2"]
    selected_ids = tuple(str(row["workflow_id"]) for row in workflows)
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "runtime_vllm_matches": Path(vllm.__file__).resolve() == expected_vllm,
        "p4i_result_frozen": p4b._sha256(P4I_RESULT) == P4I_RESULT_SHA256,
        "p4i_manifest_frozen": (
            p4b._sha256(P4I_MANIFEST) == P4I_MANIFEST_SHA256
        ),
        "p4i_manifest_exact": _manifest_valid(P4I_RUN_DIR, P4I_MANIFEST),
        "p4i_sources_reproducible": _parent_sources_match_current_checkout(),
        "p4i_parent_passed": (
            parent["decision"]["status"] == "GO_ACTION_MECHANISM_ABLATION"
            and bool(parent["decision"]["integrity_passed"])
            and all(bool(value) for value in parent["artifact_checks"].values())
        ),
        "p4i_fallback_target_frozen": (
            int(parent_v2["progress_fallback_action_count"]) == 4
            and int(parent_v2["max_active_lease_count"]) == 4
        ),
        "population_reproduced": (
            event_denominator == 1944 and len(predictions) == 208
        ),
        "selected_workflows_match_parent": (
            selected_ids == p4h.EXPECTED_WORKFLOW_IDS
            and selected_ids
            == tuple(parent["summary"]["selection"]["workflow_ids"])
        ),
        "shared_mechanism_constants_frozen": (
            p4e.INGRESS_GRACE_MS == 250.0
            and p4e.POST_ARRIVAL_CAP_MS == 1000.0
            and p4e.EPISODE_MIN_ATTEMPTS == 2
            and p4e.EPISODE_MIN_BLOCKED_MS == 0.0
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
            "arm_subset_limits": ARM_SUBSET_LIMITS,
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


def arm_order(_load_index: int, repeat_index: int) -> tuple[str, ...]:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4j matrix")
    return ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))


def workflow_order(
    workflows: list[dict[str, Any]],
    _load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    return p4h.workflow_order(
        workflows, P4I_OVERLOAD_LOAD_INDEX, repeat_index
    )


def workflow_shift(repeat_index: int) -> int:
    return p4h.workflow_shift(P4I_OVERLOAD_LOAD_INDEX, repeat_index)


def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
    if arm not in ARMS:
        raise ValueError(f"unsupported P4j arm: {arm}")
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
        subset_limit = ARM_SUBSET_LIMITS.get(arm)
        if subset_limit is None:
            raise ValueError(f"unsupported P4j arm: {arm}")
        if program_id not in program_orders:
            program_orders[program_id] = len(program_orders)
        program_order_value = program_orders[program_id]
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4j_subset_limit4_canary",
                "controller_arm": arm,
                "program_order": program_order_value,
                "hindsight_reuse_filter": False,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "admission_scope": "all_requests",
                "arrival_process": "prospective_open_loop",
                "continuum_v6_mode_enabled": False,
                "physical_ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "hard_admission_policy": "selective_episode_v2",
                "hard_admission_subset_limit": subset_limit,
                "overflow_progress_fallback": True,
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
                "hard_admission_policy": "selective_episode_v2",
                "hard_admission_episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": (
                    p4e.EPISODE_MIN_BLOCKED_MS
                ),
                "hard_admission_subset_limit": subset_limit,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4j_subset_limit4_canary",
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
        repeat_index = int(session["repeat_index"])
        session.update(
            {
                "p4j_arm_order_id": ">".join(arm_order(0, repeat_index)),
                "p4j_workflow_shift": workflow_shift(repeat_index),
                "p4j_subset_limit": ARM_SUBSET_LIMITS[str(session["arm"])],
            }
        )
    environment.update(
        {
            "p4j_arms": list(ARMS),
            "p4j_arm_subset_limits": ARM_SUBSET_LIMITS,
            "p4j_load_levels": [dict(row) for row in LOAD_LEVELS],
            "p4j_repeats": REPEATS,
            "p4j_collection_seed": COLLECTION_SEED,
            "p4j_program_count": len(program_orders),
            "p4j_program_order_unique": len(program_orders)
            == len(set(program_orders.values())),
        }
    )
    return sessions, environment


def _comparison_rows(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (int(session["repeat_index"]), str(session["arm"])): session
        for session in sessions
    }
    rows: list[dict[str, Any]] = []
    for repeat_index in range(REPEATS):
        candidate = lookup[(repeat_index, LIMIT4_ARM)]
        baseline = lookup[(repeat_index, LIMIT3_ARM)]
        rows.append(
            {
                "repeat_index": repeat_index,
                "candidate": LIMIT4_ARM,
                "baseline": LIMIT3_ARM,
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


def _order_integrity(
    sessions: list[dict[str, Any]], workflows: list[dict[str, Any]]
) -> dict[str, bool]:
    expected_ids = {str(row["workflow_id"]) for row in workflows}
    keys = {
        (int(session["repeat_index"]), str(session["arm"]))
        for session in sessions
    }
    expected_keys = {
        (repeat_index, arm)
        for repeat_index in range(REPEATS)
        for arm in ARMS
    }
    positions = {arm: Counter() for arm in ARMS}
    paired = True
    shifts = True
    actual_arm_orders = True
    actual_arm_positions = True
    exact_workflow_orders = True
    for repeat_index in range(REPEATS):
        selected = [
            session
            for session in sessions
            if int(session["repeat_index"]) == repeat_index
        ]
        expected_arm_order = arm_order(0, repeat_index)
        expected_workflow_order = tuple(
            str(row["workflow_id"])
            for row in workflow_order(workflows, 0, repeat_index)
        )
        paired = paired and len(
            {tuple(session["workflow_order"]) for session in selected}
        ) == 1
        actual_arm_orders = actual_arm_orders and all(
            tuple(session["arm_order"]) == expected_arm_order
            for session in selected
        )
        actual_arm_positions = actual_arm_positions and all(
            int(session["arm_order_index"])
            == expected_arm_order.index(str(session["arm"]))
            for session in selected
        )
        exact_workflow_orders = exact_workflow_orders and all(
            tuple(str(value) for value in session["workflow_order"])
            == expected_workflow_order
            for session in selected
        )
        expected_shift = workflow_shift(repeat_index)
        shifts = shifts and all(
            int(session["p4j_workflow_shift"]) == expected_shift
            for session in selected
        )
        for session in selected:
            positions[str(session["arm"])][
                int(session["arm_order_index"])
            ] += 1
    return {
        "matrix_complete_and_unique": len(keys) == EXPECTED_SESSIONS
        and keys == expected_keys,
        "workflow_population_complete": all(
            len(session["workflow_rows"]) == 15
            and {
                str(row["workflow_id"]) for row in session["workflow_rows"]
            }
            == expected_ids
            for session in sessions
        ),
        "paired_workflow_order_matched": paired,
        "actual_arm_orders_match_frozen": actual_arm_orders,
        "actual_arm_positions_match_frozen": actual_arm_positions,
        "actual_workflow_orders_match_frozen": exact_workflow_orders,
        "arm_position_balanced": all(
            positions[arm] == Counter({0: 2, 1: 2}) for arm in ARMS
        ),
        "p4i_overload_workflow_shifts_reproduced": shifts,
    }


def _action_efficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    actions = [row for row in rows if bool(row["probe"]["revocation_applied"])]
    fallbacks = [
        row
        for row in actions
        if bool(row["probe"].get("progress_fallback_applied"))
    ]
    four_lease_flip_probes = [
        row
        for row in rows
        if len(row["probe"]["lease_ids"]) == 4
        and bool(row["probe"]["counterfactual"]["kv_admission_flip"])
    ]
    four_lease_actions = [
        row
        for row in four_lease_flip_probes
        if bool(row["probe"]["revocation_applied"])
    ]

    def deficit(row: dict[str, Any]) -> int:
        counterfactual = row["probe"]["counterfactual"]
        return max(
            0,
            int(counterfactual["full_required_blocks_now"])
            - int(counterfactual["full_available_blocks_now"]),
            int(counterfactual["step_required_blocks_now"])
            - int(counterfactual["step_available_blocks_now"]),
        )

    reclaimed = sum(
        int(row["probe"]["revoked_marginal_reclaimable_blocks"])
        for row in actions
    )
    required = sum(deficit(row) for row in actions)
    fallback_reclaimed = sum(
        int(row["probe"]["revoked_marginal_reclaimable_blocks"])
        for row in fallbacks
    )
    fallback_required = sum(deficit(row) for row in fallbacks)
    four_reclaimed = sum(
        int(row["probe"]["revoked_marginal_reclaimable_blocks"])
        for row in four_lease_actions
    )
    four_required = sum(deficit(row) for row in four_lease_actions)
    four_full_release_blocks = sum(
        int(row["probe"]["counterfactual"]["marginal_reclaimable_blocks"])
        for row in four_lease_actions
    )
    four_exact_actions = [
        row
        for row in four_lease_actions
        if bool(row["probe"]["subset_enumeration_complete"])
        and len(row["probe"]["subset_counterfactuals"]) == 15
        and tuple(row["probe"]["selected_subset_lease_ids"])
        == tuple(row["probe"]["revoked_lease_ids"])
        and not bool(row["probe"].get("progress_fallback_applied"))
    ]
    four_strict_subset_actions = [
        row
        for row in four_exact_actions
        if 0 < len(row["probe"]["revoked_lease_ids"]) < 4
    ]
    return {
        "action_count": len(actions),
        "action_lease_count": sum(
            len(row["probe"]["revoked_lease_ids"]) for row in actions
        ),
        "reclaimed_blocks": reclaimed,
        "required_deficit_blocks": required,
        "reclaimed_blocks_per_action": (
            round(reclaimed / len(actions), 6) if actions else None
        ),
        "fallback_action_count": len(fallbacks),
        "fallback_reclaimed_blocks": fallback_reclaimed,
        "fallback_required_deficit_blocks": fallback_required,
        "fallback_repeat_indices": sorted(
            {int(row["capture_repeat_index"]) for row in fallbacks}
        ),
        "four_lease_flip_probe_count": len(four_lease_flip_probes),
        "four_lease_flip_repeat_indices": sorted(
            {
                int(row["capture_repeat_index"])
                for row in four_lease_flip_probes
            }
        ),
        "four_lease_flip_all_enumerated_15": bool(four_lease_flip_probes)
        and all(
            bool(row["probe"]["subset_enumeration_complete"])
            and len(row["probe"]["subset_counterfactuals"]) == 15
            and row["probe"]["selection_scope"]
            == "exact_subsets_up_to_4_with_full_release_progress_fallback"
            for row in four_lease_flip_probes
        ),
        "four_lease_action_count": len(four_lease_actions),
        "four_lease_action_repeat_indices": sorted(
            {
                int(row["capture_repeat_index"])
                for row in four_lease_actions
            }
        ),
        "four_lease_exact_action_count": len(four_exact_actions),
        "four_lease_strict_subset_action_count": len(
            four_strict_subset_actions
        ),
        "four_lease_full_release_action_count": sum(
            len(row["probe"]["revoked_lease_ids"]) == 4
            for row in four_lease_actions
        ),
        "four_lease_reclaimed_blocks": four_reclaimed,
        "four_lease_required_deficit_blocks": four_required,
        "four_lease_release_excess_blocks": max(
            0, four_reclaimed - four_required
        ),
        "four_lease_full_release_blocks": four_full_release_blocks,
        "four_lease_full_release_blocks_avoided": (
            four_full_release_blocks - four_reclaimed
        ),
        "four_lease_all_actions_admit_same_step": bool(four_lease_actions)
        and all(
            row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
            for row in four_lease_actions
        ),
        "all_actions_admit_same_step": all(
            row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
            for row in actions
        ),
    }


def _hindsight_for_arm(
    arm: str,
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    original = p4h.ACCL_ARM
    p4h.ACCL_ARM = arm
    try:
        return p4h._hindsight_reuse_loss_oracle(
            sessions, lease_rows, admission_rows
        )
    finally:
        p4h.ACCL_ARM = original


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped = {
        arm: [session for session in sessions if session["arm"] == arm]
        for arm in ARMS
    }
    cells = {arm: p4e._cell(grouped[arm]) for arm in ARMS}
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
    admission_by_arm = {
        arm: [row for row in admission_rows if row.get("capture_arm") == arm]
        for arm in ARMS
    }
    traces = {
        arm: p4h._selective_v2_trace(admission_by_arm[arm]) for arm in ARMS
    }
    telemetry_checks["progress_fallback_counter_conservation"] = int(
        final_counters.get("hard_admission_progress_fallback_events", -1)
    ) == sum(
        int(traces[arm]["progress_fallback_action_count"]) for arm in ARMS
    )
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
        },
        "cells": cells,
        "comparison": p4b._comparison(cells[LIMIT4_ARM], cells[LIMIT3_ARM]),
        "repeat_comparisons": _comparison_rows(sessions),
        "order_integrity": _order_integrity(sessions, workflows),
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "integrity_checks": telemetry_checks,
            "selective_trace_by_arm": traces,
            "action_efficiency_by_arm": {
                arm: _action_efficiency(admission_by_arm[arm]) for arm in ARMS
            },
        },
        "hindsight_reuse_loss_oracle_by_arm": {
            arm: _hindsight_for_arm(
                arm, sessions, lease_rows, admission_rows
            )
            for arm in ARMS
        },
        "runtime_provenance": {
            "vllm_module_file": environment.get("vllm_module_file"),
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
    cells = summary["cells"]
    comparison = summary["comparison"]
    traces = summary["telemetry"]["selective_trace_by_arm"]
    efficiency = summary["telemetry"]["action_efficiency_by_arm"]
    telemetry_checks = summary["telemetry"]["integrity_checks"]
    order_checks = summary["order_integrity"]
    workflows = [
        workflow
        for session in sessions
        for workflow in session["workflow_rows"]
    ]
    agents = [
        agent for workflow in workflows for agent in workflow["agents"]
    ]
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    expected_hard_sources = REPEATS * EXPECTED_HARD_SOURCES_PER_SESSION
    integrity = {
        "balanced_overload_matrix": all(
            int(cells[arm]["sessions"]) == REPEATS
            and int(cells[arm]["workflow_runs"]) == REPEATS * 15
            for arm in ARMS
        ),
        "parent_selection_exact": (
            tuple(summary["selection"]["workflow_ids"])
            == p4h.EXPECTED_WORKFLOW_IDS
            and int(summary["selection"]["event_denominator"]) == 1944
        ),
        "matched_hard_source_counts": all(
            int(cells[arm]["hard_lease_sources"]) == expected_hard_sources
            for arm in ARMS
        ),
        "hard_scientific_status_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "hard_telemetry_exact": all(
            bool(value) for value in telemetry_checks.values()
        ),
        "both_selective_traces_exact": all(
            all(
                bool(value)
                for key, value in traces[arm]["checks"].items()
                if key != "action_exercised"
            )
            for arm in ARMS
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
            environment.get("p4j_program_order_unique")
        ),
    }
    repeats = summary["repeat_comparisons"]
    limit3_reclaimed_per_action = efficiency[LIMIT3_ARM][
        "reclaimed_blocks_per_action"
    ]
    limit4_reclaimed_per_action = efficiency[LIMIT4_ARM][
        "reclaimed_blocks_per_action"
    ]
    four_lease_actions = int(
        efficiency[LIMIT4_ARM]["four_lease_action_count"]
    )
    signal = {
        "limit3_fallback_reproduced": int(
            traces[LIMIT3_ARM]["progress_fallback_action_count"]
        )
        >= 2
        and len(efficiency[LIMIT3_ARM]["fallback_repeat_indices"]) >= 2,
        "limit4_fallback_eliminated": int(
            traces[LIMIT4_ARM]["progress_fallback_action_count"]
        )
        == 0,
        "limit4_actions_exercised": int(traces[LIMIT4_ARM]["action_count"]) > 0,
        "limit4_all_actions_exact": int(traces[LIMIT4_ARM]["action_count"])
        == int(traces[LIMIT4_ARM]["exact_subset_action_count"]),
        "limit4_same_step_admission": bool(
            efficiency[LIMIT4_ARM]["all_actions_admit_same_step"]
        ),
        "limit4_four_lease_flip_exposed": int(
            efficiency[LIMIT4_ARM]["four_lease_flip_probe_count"]
        )
        > 0
        and len(
            efficiency[LIMIT4_ARM]["four_lease_flip_repeat_indices"]
        )
        >= 2,
        "limit4_four_lease_enumeration_exact": bool(
            efficiency[LIMIT4_ARM]["four_lease_flip_all_enumerated_15"]
        ),
        "limit4_four_lease_actions_exercised": four_lease_actions > 0
        and len(
            efficiency[LIMIT4_ARM]["four_lease_action_repeat_indices"]
        )
        >= 2,
        "limit4_four_lease_actions_exact": four_lease_actions
        == int(efficiency[LIMIT4_ARM]["four_lease_exact_action_count"]),
        "limit4_four_lease_actions_strict_subset": four_lease_actions
        == int(
            efficiency[LIMIT4_ARM]["four_lease_strict_subset_action_count"]
        )
        and int(
            efficiency[LIMIT4_ARM]["four_lease_full_release_action_count"]
        )
        == 0,
        "limit4_four_lease_avoids_full_release_blocks": int(
            efficiency[LIMIT4_ARM]["four_lease_full_release_blocks_avoided"]
        )
        > 0,
        "limit4_four_lease_same_step_admission": bool(
            efficiency[LIMIT4_ARM][
                "four_lease_all_actions_admit_same_step"
            ]
        ),
        "computed_tokens_nonincreasing": float(
            comparison["computed_token_change_pct"]
        )
        <= 0.0,
        "reclaimed_blocks_per_action_lower": (
            limit3_reclaimed_per_action is not None
            and limit4_reclaimed_per_action is not None
            and float(limit4_reclaimed_per_action)
            < float(limit3_reclaimed_per_action)
        ),
        "mean_jct_noninferior_3pct": float(
            comparison["mean_jct_improvement_pct"]
        )
        >= -3.0,
        "throughput_noninferior_3pct": float(
            comparison["throughput_change_pct"]
        )
        >= -3.0,
        "p95_noninferior_5pct": float(comparison["p95_jct_change_pct"])
        <= 5.0,
        "three_of_four_repeats_avoid_5pct_jct_harm": sum(
            float(row["mean_jct_improvement_pct"]) >= -5.0 for row in repeats
        )
        >= 3,
        "computed_token_change_pct_reported": float(
            comparison["computed_token_change_pct"]
        ),
    }
    integrity_passed = all(bool(value) for value in integrity.values())
    core_keys = (
        "limit3_fallback_reproduced",
        "limit4_fallback_eliminated",
        "limit4_actions_exercised",
        "limit4_all_actions_exact",
        "limit4_same_step_admission",
        "limit4_four_lease_flip_exposed",
        "limit4_four_lease_enumeration_exact",
        "limit4_four_lease_actions_exercised",
        "limit4_four_lease_actions_exact",
        "limit4_four_lease_actions_strict_subset",
        "limit4_four_lease_avoids_full_release_blocks",
        "limit4_four_lease_same_step_admission",
        "mean_jct_noninferior_3pct",
        "throughput_noninferior_3pct",
        "p95_noninferior_5pct",
        "three_of_four_repeats_avoid_5pct_jct_harm",
    )
    core_signal = all(bool(signal[key]) for key in core_keys)
    if not integrity_passed:
        status = "HOLD_P4J_RUNTIME_INTEGRITY"
    elif not bool(signal["limit3_fallback_reproduced"]):
        status = "INCONCLUSIVE_P4J_NO_FALLBACK_EXPOSURE"
    elif not bool(signal["limit4_fallback_eliminated"]):
        status = "HOLD_P4J_LIMIT4_STILL_OVERFLOWS"
    elif not all(
        bool(signal[key])
        for key in (
            "mean_jct_noninferior_3pct",
            "throughput_noninferior_3pct",
            "p95_noninferior_5pct",
        )
    ):
        status = "HOLD_P4J_PERFORMANCE_GUARDRAIL"
    elif core_signal:
        status = "GO_FREEZE_SELECTIVE_V3_LIMIT4"
    else:
        status = "HOLD_P4J_NO_EFFICIENCY_GAIN"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "mechanism_signal_passed": core_signal,
        "worth_continuing": status == "GO_FREEZE_SELECTIVE_V3_LIMIT4",
        "paper_performance_claim_allowed": False,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": (
            "overload_3p8::subset_limit4_vs_subset_limit3"
        ),
        "next_gate": (
            "DISJOINT_WORKFLOW_REPLICATION"
            if status == "GO_FREEZE_SELECTIVE_V3_LIMIT4"
            else "P4J_BOUNDARY_DIAGNOSIS"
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
            "parent_run_id": p4i.RUN_ID,
            "parent_result_sha256": P4I_RESULT_SHA256,
            "selected_workflows": workflows,
            "selection": config["selection"],
            "mechanism": {
                "arms": list(ARMS),
                "arm_policies": {
                    arm: "selective_episode_v2" for arm in ARMS
                },
                "arm_subset_limits": ARM_SUBSET_LIMITS,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "program_priority_common_to_both_arms": True,
            },
            "matrix": {
                "load_levels": [dict(row) for row in LOAD_LEVELS],
                "repeats": REPEATS,
                "expected_sessions": EXPECTED_SESSIONS,
                "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
                "collection_seed": COLLECTION_SEED,
                "arm_orders": {
                    f"overload_3p8::r{repeat_index}": list(
                        arm_order(0, repeat_index)
                    )
                    for repeat_index in range(REPEATS)
                },
                "workflow_shifts": {
                    f"overload_3p8::r{repeat_index}": workflow_shift(
                        repeat_index
                    )
                    for repeat_index in range(REPEATS)
                },
            },
            "frozen_decision_gates": {
                "limit3_fallback_count_min": 2,
                "limit3_fallback_repeat_coverage_min": 2,
                "limit4_fallback_count_max": 0,
                "limit4_four_lease_flip_repeat_coverage_min": 2,
                "limit4_four_lease_action_repeat_coverage_min": 2,
                "limit4_four_lease_subset_counterfactual_count": 15,
                "limit4_four_lease_full_release_action_count_max": 0,
                "limit4_four_lease_full_release_blocks_avoided_min": 1,
                "computed_token_change_pct": "reported_supporting_signal",
                "reclaimed_blocks_per_action": "reported_supporting_signal",
                "mean_jct_improvement_pct_min": -3.0,
                "throughput_change_pct_min": -3.0,
                "p95_jct_change_pct_max": 5.0,
                "repeat_mean_jct_improvement_pct_min": -5.0,
                "repeat_mean_jct_min_passing": 3,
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
            raise RuntimeError("runtime source files changed during P4j")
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
            raise RuntimeError("P4j raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4j_subset_limit4_canary_result_v1",
            "experiment_id": "p4j_subset_limit4_canary",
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
