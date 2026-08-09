"""Run a narrow v3-versus-v4 critical-path lease selector canary."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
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

from ml_ttl import p4b_factorized_headroom as p4b  # noqa: E402
from ml_ttl import p4h_fresh_three_load_continuum as p4h  # noqa: E402
from ml_ttl import p4k_value_tiebreak_canary as p4k  # noqa: E402
from ml_ttl import p4p_disjoint_multiworkflow_bridge as p4p  # noqa: E402

RUN_ID = "p4q_20260802_qwen3_8b_single_4090_critical_path_selector_canary_v3"
BASELINE_ARM = "event_grace_selective_v3_ttl_value_limit4"
CANDIDATE_ARM = "event_grace_selective_v4_critical_path_limit4"
ARMS = (BASELINE_ARM, CANDIDATE_ARM)
ARM_POLICIES = {
    BASELINE_ARM: "selective_episode_v3",
    CANDIDATE_ARM: "selective_episode_v4",
}
ARM_SUBSET_LIMITS = {arm: 4 for arm in ARMS}
LOAD_LEVELS = ({"name": "overload_3p8", "interarrival_ms": 1000.0 / 3.8},)
COLLECTION_SEED = 2026080291
P4P_BLOCK_INDEX = 1
PHYSICAL_INGRESS_GRACE_MS = 1000.0
EXPECTED_WORKFLOWS = 15
REPEATS = 2

P4P_RUN_DIR = PROJECT_ROOT / "results/e1u" / p4p.RUN_ID
P4P_RESULT = P4P_RUN_DIR / "summary/result.json"

CLAIM_BOUNDARY = (
    "P4q is a mechanism and protocol canary on one previously observed P4p "
    "workflow block; it is not an independent performance estimate.",
    "The only candidate-only mechanism is v4 victim selection plus explicit "
    "orchestrator-known pending or terminal lease state.",
    "Continuation state uses tool outcomes already visible to the orchestrator "
    "before child submission and does not use future child execution results.",
    "A GO permits integration into a real workflow workload; it does not permit "
    "a paper-level performance claim.",
    "Two paired repeats reverse arm order to separate the protocol correction "
    "from a fixed arm-position effect.",
    "Capacity-forced critical eviction is reported as a pressure diagnostic; "
    "only online-avoidable critical loss is a selector failure.",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _selected_workflows() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = p4h.prospective_config()
    predictions, _ = p4h.frozen_gate_population()
    blocks = p4p.select_workflow_blocks(config, predictions)
    workflows = copy.deepcopy(blocks[P4P_BLOCK_INDEX])
    return config, workflows


def _source_paths() -> tuple[Path, ...]:
    return (
        Path(__file__),
        WORKSPACE_ROOT / "offload/integrations/vllm_current_continuum.py",
        PROJECT_ROOT / "src/ml_ttl/e1t_online_load_canary.py",
        VLLM_ROOT / "vllm/v1/engine/async_llm.py",
        VLLM_ROOT / "vllm/v1/engine/core.py",
        VLLM_ROOT / "vllm/v1/engine/core_client.py",
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    import torch
    import vllm

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config, workflows = _selected_workflows()
    parent = json.loads(P4P_RESULT.read_text(encoding="utf-8"))
    parent_ids = parent["summary"]["selection"]["workflow_blocks"][
        P4P_BLOCK_INDEX
    ]
    selected_ids = [str(row["workflow_id"]) for row in workflows]
    params = CurrentVLLMContinuumAdapter().build_kv_params(
        program_id="p4q-preflight",
        program_order=0,
        turn_index=0,
        total_turns=2,
        tool_name="search",
        ttl_ms=1000.0,
        mode="p4q_preflight",
        prompt_tokens=1024,
        trace_file="/tmp/p4q-preflight.jsonl",
        hard_lease_enabled=True,
        hard_lease_logical_ttl_ms=20.0,
        hard_lease_event_time_enabled=True,
        hard_lease_critical_path_weight=1.0,
        hard_admission_policy="selective_episode_v4",
        hard_admission_subset_limit=4,
        run_id="p4q-preflight",
        phase="p4q",
    )
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "runtime_vllm_matches": Path(vllm.__file__).resolve()
        == (VLLM_ROOT / "vllm/__init__.py").resolve(),
        "parent_result_available": P4P_RESULT.is_file(),
        "parent_block_exact": selected_ids == parent_ids,
        "workflow_count_exact": len(workflows) == EXPECTED_WORKFLOWS,
        "v4_adapter_available": params["continuum_hard_admission_policy"]
        == "selective_episode_v4",
        "source_paths_hashable": all(path.is_file() for path in _source_paths()),
    }
    check = {
        "passed": all(checks.values()),
        "checks": checks,
        "run_id": RUN_ID,
        "parent_run_id": p4p.RUN_ID,
        "workflow_ids": selected_ids,
        "claim_boundary": list(CLAIM_BOUNDARY),
    }
    return check, config, workflows


@contextlib.contextmanager
def _runtime_patch():
    replacements = {
        "RUN_ID": RUN_ID,
        "ARMS": ARMS,
        "ARM_POLICIES": ARM_POLICIES,
        "ARM_SUBSET_LIMITS": ARM_SUBSET_LIMITS,
        "LOAD_LEVELS": LOAD_LEVELS,
        "REPEATS": REPEATS,
        "EXPECTED_SESSIONS": len(ARMS) * REPEATS,
        "EXPECTED_WORKFLOW_RUNS": len(ARMS) * REPEATS * EXPECTED_WORKFLOWS,
        "COLLECTION_SEED": COLLECTION_SEED,
        "arm_order": (
            lambda _load_index, repeat_index: (
                ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))
            )
        ),
        "workflow_order": (
            lambda workflows, _load_index, _repeat_index: list(workflows)
        ),
        "workflow_shift": lambda _repeat_index: 0,
    }
    originals = {name: getattr(p4k, name) for name in replacements}
    original_grace = p4k.p4e.INGRESS_GRACE_MS
    try:
        for name, value in replacements.items():
            setattr(p4k, name, value)
        p4k.p4e.INGRESS_GRACE_MS = PHYSICAL_INGRESS_GRACE_MS
        yield
    finally:
        p4k.p4e.INGRESS_GRACE_MS = original_grace
        for name, value in originals.items():
            setattr(p4k, name, value)


def _flatten_telemetry(
    sessions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lease_rows: list[dict[str, Any]] = []
    admission_rows: list[dict[str, Any]] = []
    for session in sessions:
        capture = {
            "capture_arm": str(session["arm"]),
            "capture_repeat_index": int(session["repeat_index"]),
        }
        telemetry = session["hard_telemetry_after_session"]
        lease_rows.extend({**capture, **row} for row in telemetry["lease_events"])
        admission_rows.extend(
            {**capture, **row} for row in telemetry["admission_observations"]
        )
    return lease_rows, admission_rows


def _selector_protocol(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        session for session in sessions if session["arm"] == CANDIDATE_ARM
    ]
    actions = [
        observation["probe"]
        for candidate in candidates
        for observation in candidate["hard_telemetry_after_session"][
            "admission_observations"
        ]
        if bool(observation["probe"]["revocation_applied"])
    ]
    complete_actions = [
        action
        for action in actions
        if bool(action["subset_enumeration_complete"])
        and bool(action["subset_counterfactuals"])
    ]
    selection_regret = 0
    priority_regret = 0
    avoidable_critical_loss = 0
    forced_critical_loss = 0
    noncritical_release = 0
    secondary_reclaim_excess: list[int] = []
    for action in complete_actions:
        feasible = [
            subset
            for subset in action["subset_counterfactuals"]
            if bool(subset["counterfactual"]["kv_admission_flip"])
        ]
        selected_ids = tuple(action["selected_subset_lease_ids"])
        selected = next(
            subset
            for subset in feasible
            if tuple(subset["lease_ids"]) == selected_ids
        )
        min_arrived = min(int(subset["arrived_lease_count"]) for subset in feasible)
        arrival_safe = [
            subset
            for subset in feasible
            if int(subset["arrived_lease_count"]) == min_arrived
        ]

        def critical_class(subset: dict[str, Any]) -> tuple[int, int, float]:
            return (
                int(subset["confirmed_pending_lease_count"]),
                int(subset["critical_pending_lease_count"]),
                float(subset["critical_path_weight"]),
            )

        min_critical = min(critical_class(subset) for subset in arrival_safe)
        critical_safe = [
            subset
            for subset in arrival_safe
            if critical_class(subset) == min_critical
        ]
        min_reclaim = min(
            int(subset["counterfactual"]["marginal_reclaimable_blocks"])
            for subset in critical_safe
        )
        near_minimal = [
            subset
            for subset in critical_safe
            if int(subset["counterfactual"]["marginal_reclaimable_blocks"])
            <= min_reclaim + 1
        ]
        expected = min(
            near_minimal,
            key=lambda subset: (
                float(subset["remaining_horizon_token_ms"]),
                float(subset["logical_ttl_token_ms"]),
                int(subset["retained_tokens"]),
                int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
                len(subset["lease_ids"]),
                tuple(subset["lease_ids"]),
            ),
        )
        selected_class = critical_class(selected)
        selected_arrived = int(selected["arrived_lease_count"])
        selection_regret += tuple(expected["lease_ids"]) != selected_ids
        has_priority_regret = (
            selected_arrived != min_arrived or selected_class != min_critical
        )
        priority_regret += has_priority_regret
        avoidable_critical_loss += (
            selected_class != (0, 0, 0.0) and has_priority_regret
        )
        forced_critical_loss += min_critical != (0, 0, 0.0)
        noncritical_release += selected_class == (0, 0, 0.0)
        secondary_reclaim_excess.append(
            int(selected["counterfactual"]["marginal_reclaimable_blocks"])
            - min_reclaim
        )
    return {
        "action_count": len(actions),
        "complete_enumeration_action_count": len(complete_actions),
        "online_selection_regret_events": selection_regret,
        "online_priority_regret_events": priority_regret,
        "avoidable_online_critical_loss_events": avoidable_critical_loss,
        "capacity_forced_critical_loss_events": forced_critical_loss,
        "noncritical_release_events": noncritical_release,
        "secondary_reclaim_excess_blocks": sum(secondary_reclaim_excess),
        "secondary_reclaim_excess_blocks_max": max(
            secondary_reclaim_excess,
            default=0,
        ),
        "complete_enumeration": len(complete_actions) == len(actions),
        "strict_online_priority_satisfied": priority_regret == 0,
        "no_avoidable_online_critical_loss": avoidable_critical_loss == 0,
        "bounded_secondary_reclaim": all(
            excess in (0, 1) for excess in secondary_reclaim_excess
        ),
    }


def _state_protocol(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        session for session in sessions if session["arm"] == CANDIDATE_ARM
    ]
    revocations = [
        {
            "repeat_index": int(candidate["repeat_index"]),
            "decision_time": float(observation["probe"]["decision_time"]),
            "lease_ids": tuple(observation["probe"]["revoked_lease_ids"]),
        }
        for candidate in candidates
        for observation in candidate["hard_telemetry_after_session"][
            "admission_observations"
        ]
        if bool(observation["probe"]["revocation_applied"])
    ]
    selected_contexts = [
        (int(candidate["repeat_index"]), workflow, agent)
        for candidate in candidates
        for workflow in candidate["workflow_rows"]
        for agent in workflow["agents"]
        if bool(agent["selected"])
    ]
    selected = [agent for _, _, agent in selected_contexts]
    pending_contexts = [
        context
        for context in selected_contexts
        if bool(context[2]["continuation_requested"])
    ]
    terminal_contexts = [
        context
        for context in selected_contexts
        if not context[2]["continuation_requested"]
    ]
    pending = [agent for _, _, agent in pending_contexts]
    terminal = [agent for _, _, agent in terminal_contexts]
    join_selected = [
        (repeat_index, agent)
        for repeat_index, workflow, agent in selected_contexts
        if workflow["workflow_type"] == "join"
    ]

    def was_revoked_before(
        repeat_index: int,
        lease_id: str,
        event_mono: float,
    ) -> bool:
        return any(
            revocation["repeat_index"] == repeat_index
            and lease_id in revocation["lease_ids"]
            and revocation["decision_time"] <= event_mono
            for revocation in revocations
        )

    def child_consumed(agent: dict[str, Any]) -> bool:
        arrival = agent.get("hard_prior_arrival_event")
        return isinstance(arrival, dict) and bool(arrival.get("eligible"))

    pending_results = [agent.get("continuation_lease_state") for agent in pending]
    terminal_results = [agent.get("continuation_lease_state") for agent in terminal]
    pending_outcomes_valid = []
    pending_missing_reasons: Counter[str] = Counter()
    for repeat_index, _, agent in pending_contexts:
        result = agent.get("continuation_lease_state")
        status = result.get("status") if isinstance(result, dict) else None
        confirmed_updates = [
            update
            for update in agent.get("continuation_lease_state_history", [])
            if update.get("requested_state") == "confirmed_pending"
        ]
        event_mono = float(confirmed_updates[-1]["event_mono_s"])
        revoked = was_revoked_before(
            repeat_index,
            str(agent["load_hard_lease_id"]),
            event_mono,
        )
        consumed = child_consumed(agent)
        if status == "missing" and revoked:
            pending_missing_reasons["admission_revocation"] += 1
        elif status == "missing" and consumed:
            pending_missing_reasons["child_consumed_retention"] += 1
        pending_outcomes_valid.append(
            status == "updated" or (status == "missing" and (revoked or consumed))
        )
    ack_before_add = [
        float(agent["continuation_submit_mono_s"])
        + float(agent["continuation_lease_state_ack_ms"]) / 1000.0
        <= float(agent["scheduler_add_request_mono_s"])
        for agent in pending
        if agent.get("continuation_lease_state_ack_ms") is not None
        and agent.get("scheduler_add_request_mono_s") is not None
    ]
    event_before_add = [
        float(agent["continuation_submit_mono_s"])
        <= float(agent["scheduler_add_request_mono_s"])
        for agent in pending
        if agent.get("continuation_submit_mono_s") is not None
        and agent.get("scheduler_add_request_mono_s") is not None
    ]
    pending_statuses = Counter(
        str(result.get("status"))
        for result in pending_results
        if isinstance(result, dict)
    )
    terminal_statuses = Counter(
        str(result.get("status"))
        for result in terminal_results
        if isinstance(result, dict)
    )
    critical_updates = [
        (repeat_index, agent, update)
        for repeat_index, agent in join_selected
        for update in agent.get("continuation_lease_state_history", [])
        if update.get("requested_state") == "critical_pending"
    ]
    critical_outcomes_valid = []
    critical_missing_reasons: Counter[str] = Counter()
    for repeat_index, agent, update in critical_updates:
        status = update["result"].get("status")
        lease_id = str(agent["load_hard_lease_id"])
        event_mono = float(update["event_mono_s"])
        ack_mono = float(update["ack_mono_s"])
        revoked_before_event = was_revoked_before(
            repeat_index,
            lease_id,
            event_mono,
        )
        revoked_while_inflight = not revoked_before_event and was_revoked_before(
            repeat_index,
            lease_id,
            ack_mono,
        )
        if status == "missing" and revoked_before_event:
            critical_missing_reasons["revoked_before_event"] += 1
        elif status == "missing" and revoked_while_inflight:
            critical_missing_reasons["revoked_while_state_inflight"] += 1
        critical_outcomes_valid.append(
            status == "updated"
            or (
                status == "missing"
                and (revoked_before_event or revoked_while_inflight)
            )
        )
    critical_event_before_tool = [
        float(update["event_mono_s"])
        <= float(agent["source_output_visible_mono_s"])
        + float(agent["load_to_tool_start_ms"]) / 1000.0
        for _, agent, update in critical_updates
    ]
    return {
        "selected_source_count": len(selected),
        "pending_source_count": len(pending),
        "terminal_source_count": len(terminal),
        "join_critical_source_count": len(join_selected),
        "join_critical_update_count": len(critical_updates),
        "join_critical_status_counts": dict(
            sorted(
                Counter(
                    str(update["result"].get("status"))
                    for _, _, update in critical_updates
                ).items()
            )
        ),
        "join_critical_missing_reason_counts": dict(
            sorted(critical_missing_reasons.items())
        ),
        "join_critical_event_before_tool_count": sum(critical_event_before_tool),
        "state_update_count": sum(
            isinstance(agent.get("continuation_lease_state"), dict)
            for agent in selected
        ),
        "pending_status_counts": dict(sorted(pending_statuses.items())),
        "terminal_status_counts": dict(sorted(terminal_statuses.items())),
        "pending_ack_before_scheduler_add_count": sum(ack_before_add),
        "pending_ack_order_observation_count": len(ack_before_add),
        "pending_event_before_scheduler_add_count": sum(event_before_add),
        "pending_event_order_observation_count": len(event_before_add),
        "pending_missing_reason_counts": dict(sorted(pending_missing_reasons.items())),
        "pending_ack_ms_max": max(
            (
                float(agent["continuation_lease_state_ack_ms"])
                for agent in pending
                if agent.get("continuation_lease_state_ack_ms") is not None
            ),
            default=None,
        ),
        "pending_outcomes_explained": len(pending_outcomes_valid) == len(pending)
        and all(pending_outcomes_valid),
        "pending_late_count": pending_statuses.get("late", 0),
        "terminal_updates_complete": len(terminal_results) == len(terminal)
        and all(
            isinstance(result, dict)
            and result.get("status") in ("released", "missing")
            for result in terminal_results
        ),
        "pending_ack_precedes_child_add": len(ack_before_add) == len(pending)
        and all(ack_before_add),
        "pending_event_precedes_child_add": len(event_before_add) == len(pending)
        and all(event_before_add),
        "join_critical_outcomes_explained": len(critical_updates)
        == len(join_selected)
        and all(critical_outcomes_valid),
        "join_critical_event_precedes_tool": len(critical_event_before_tool)
        == len(join_selected)
        and all(critical_event_before_tool),
    }


def summarize(
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    grouped = {
        arm: [session for session in sessions if session["arm"] == arm]
        for arm in ARMS
    }
    cells = {arm: p4b._aggregate_cell(grouped[arm]) for arm in ARMS}
    comparison = p4b._comparison(cells[CANDIDATE_ARM], cells[BASELINE_ARM])
    selector = _selector_protocol(sessions)
    protocol = _state_protocol(sessions)
    final_snapshot = environment["final_kv_cache_snapshot"]
    final_retention = final_snapshot["continuum_hard_retention_snapshot"]
    final_status = final_snapshot["continuum_hard_scientific_status"]
    integrity = {
        "session_matrix_complete": len(sessions) == len(ARMS) * REPEATS,
        "workflow_population_matched": all(
            session["workflow_order"] == sessions[0]["workflow_order"]
            for session in sessions
        ),
        "workflow_count_exact": all(
            len(session["workflow_rows"]) == EXPECTED_WORKFLOWS
            for session in sessions
        ),
        "scientific_status_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in ARMS
        )
        and bool(final_status["valid"]),
        "prediction_consistent": all(
            int(cells[arm]["hard_admission_counters"][
                "hard_admission_prediction_mismatches"
            ])
            == 0
            for arm in ARMS
        ),
        "final_hard_state_quiescent": all(
            int(final_retention[key]) == 0
            for key in (
                "active_retention_pointers",
                "active_recovery_pointers",
                "active_leases",
                "terminal_event_reservations",
            )
        ),
    }
    protocol_checks = {
        "all_selected_sources_signaled": protocol["state_update_count"]
        == protocol["selected_source_count"],
        "pending_outcomes_explained": protocol["pending_outcomes_explained"],
        "pending_has_no_late_state": protocol["pending_late_count"] == 0,
        "terminal_updates_complete": protocol["terminal_updates_complete"],
        "pending_event_precedes_child_add": protocol[
            "pending_event_precedes_child_add"
        ],
        "join_critical_outcomes_explained": protocol[
            "join_critical_outcomes_explained"
        ],
        "join_critical_event_precedes_tool": protocol[
            "join_critical_event_precedes_tool"
        ],
    }
    selector_checks = {
        "complete_enumeration": selector["complete_enumeration"],
        "strict_online_priority_satisfied": selector[
            "strict_online_priority_satisfied"
        ],
        "no_avoidable_online_critical_loss": selector[
            "no_avoidable_online_critical_loss"
        ],
        "bounded_secondary_reclaim": selector["bounded_secondary_reclaim"],
    }
    guardrails = {
        "mean_jct_change_within_10pct": comparison[
            "mean_jct_improvement_pct"
        ]
        >= -10.0,
        "throughput_change_within_10pct": comparison["throughput_change_pct"]
        >= -10.0,
        "p95_jct_change_within_15pct": comparison["p95_jct_change_pct"] <= 15.0,
    }
    if not all(integrity.values()):
        status = "HOLD_P4Q_RUNTIME_INTEGRITY"
    elif not all(selector_checks.values()):
        status = "HOLD_P4Q_LEASE_SELECTOR"
    elif not all(protocol_checks.values()):
        status = "HOLD_P4Q_CONTINUATION_PROTOCOL"
    elif not all(guardrails.values()):
        status = "HOLD_P4Q_PERFORMANCE_GUARDRAIL"
    else:
        status = "GO_P4Q_REAL_WORKFLOW_INTEGRATION"
    return {
        "schema_version": "ml_ttl_p4q_critical_path_selector_result_v1",
        "experiment_id": "p4q_critical_path_selector_canary",
        "run_id": RUN_ID,
        "parent_run_id": p4p.RUN_ID,
        "claim_boundary": list(CLAIM_BOUNDARY),
        "summary": {
            "cells": cells,
            "candidate_vs_baseline": comparison,
            "lease_selector_protocol": selector,
            "continuation_state_protocol": protocol,
        },
        "decision": {
            "status": status,
            "integrity_passed": all(integrity.values()),
            "selector_passed": all(selector_checks.values()),
            "protocol_passed": all(protocol_checks.values()),
            "guardrails_passed": all(guardrails.values()),
            "integrity_checks": integrity,
            "selector_checks": selector_checks,
            "protocol_checks": protocol_checks,
            "guardrail_checks": guardrails,
            "paper_performance_claim_allowed": False,
        },
    }


async def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    run_dir.mkdir(parents=True)
    trace_file = run_dir / "raw/hard_runtime_trace.jsonl"
    source_hashes = {str(path): _sha256(path) for path in _source_paths()}
    resolved = {
        "schema_version": "ml_ttl_p4q_critical_path_selector_config_v1",
        "run_id": RUN_ID,
        "created_at": datetime.now(UTC).isoformat(),
        "parent_run_id": p4p.RUN_ID,
        "parent_result_sha256": _sha256(P4P_RESULT),
        "p4p_block_index": P4P_BLOCK_INDEX,
        "workflow_ids": [str(row["workflow_id"]) for row in workflows],
        "arms": list(ARMS),
        "arm_policies": ARM_POLICIES,
        "subset_limit": 4,
        "load_levels": list(LOAD_LEVELS),
        "collection_seed": COLLECTION_SEED,
        "repeats": REPEATS,
        "physical_ingress_grace_ms": PHYSICAL_INGRESS_GRACE_MS,
        "claim_boundary": list(CLAIM_BOUNDARY),
        "material_passport": {
            "workflow_source": "frozen M-P P4p workflow block 1",
            "model_path": config["model"]["path"],
            "tokenizer_path": config["model"]["tokenizer_path"],
            "engine_geometry": config["engine"],
            "code_sha256": source_hashes,
            "random_seed": COLLECTION_SEED,
        },
    }
    _write_json(run_dir / "config/resolved.json", resolved)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    with _runtime_patch():
        sessions, environment = await p4k.collect(config, workflows, trace_file)
    lease_rows, admission_rows = _flatten_telemetry(sessions)
    _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
    _write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
    _write_jsonl(run_dir / "raw/hard_admission_trace.jsonl", admission_rows)
    _write_json(run_dir / "env/environment.json", environment)
    result = summarize(sessions, environment)
    _write_json(run_dir / "summary/result.json", result)
    _write_json(run_dir / "summary/decision.json", result["decision"])
    manifest = {
        str(path.relative_to(run_dir)): _sha256(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    _write_json(run_dir / "hashes/manifest.json", manifest)
    return run_dir, result


def main() -> None:
    import asyncio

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
    run_dir, result = asyncio.run(
        execute(args.output_root, command, config, workflows)
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
