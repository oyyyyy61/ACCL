"""Run the M1 current-versus-lifecycle bounded AB/BA development block."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from ml_ttl import deepresearchbench_odr_formal as h1
from ml_ttl import deepresearchbench_odr_formal_snapshot as snapshot
from ml_ttl import deepresearchbench_odr_workload as workload
from ml_ttl import p4z_odr_topk_online_value as p4z

PROJECT_ROOT = h1.PROJECT_ROOT
PROFILE_ID = "deepresearchbench-odr-dependency-lifecycle-m1-v1-c512"
MATRIX_SCHEMA = "ml_ttl_deepresearchbench_odr_dependency_lifecycle_matrix_v1"
MATRIX_ID = "deepresearchbench_odr_dependency_lifecycle_c512_m1_v1"
SUMMARY_SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_dependency_lifecycle_summary_v1"
ARRIVAL_TRACE_PATH = h1.ARRIVAL_TRACE_PATH
TRACE_ID = h1.TRACE_ID
REPEAT_BLOCK_IDS = ("M1A", "M1B")

CAPACITY_BLOCKS = h1.CAPACITY_BLOCKS
USABLE_BLOCKS = h1.USABLE_BLOCKS
WORKFLOW_ADMINISTRATIVE_DEADLINE_S = h1.WORKFLOW_ADMINISTRATIVE_DEADLINE_S
SLO_JCT_MS = h1.SLO_JCT_MS
WAVE_START_OFFSETS_MS = h1.WAVE_START_OFFSETS_MS
INTRA_WAVE_OFFSETS_MS = h1.INTRA_WAVE_OFFSETS_MS
ARRIVAL_OFFSETS_MS = h1.ARRIVAL_OFFSETS_MS
BOOTSTRAP_SEED = h1.BOOTSTRAP_SEED
DRB_BRIEF_MAX_TOKENS = h1.DRB_BRIEF_MAX_TOKENS
DRB_SUPERVISOR_MAX_TOKENS = h1.DRB_SUPERVISOR_MAX_TOKENS
DRB_FINAL_REPORT_MAX_TOKENS = h1.DRB_FINAL_REPORT_MAX_TOKENS
DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE = h1.DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE
DRB_BRIEF_PROMPT_MAX_WORDS = h1.DRB_BRIEF_PROMPT_MAX_WORDS
DRB_BRIEF_PROMPT_SUFFIX = h1.DRB_BRIEF_PROMPT_SUFFIX
SUPERVISOR_ORCHESTRATION_CONTRACT = h1.SUPERVISOR_ORCHESTRATION_CONTRACT

CURRENT_MODE = h1.AWARE_MODE
LIFECYCLE_MODE = p4z.DEPENDENCY_LIFECYCLE_MODE
ARM_SEQUENCE = (CURRENT_MODE, LIFECYCLE_MODE)
ORDERS = {
    "M1A": (CURRENT_MODE, LIFECYCLE_MODE),
    "M1B": (LIFECYCLE_MODE, CURRENT_MODE),
}
ARM_ROLES = {
    "current": p4z.EXPERIMENT_MODES[CURRENT_MODE].arm_key,
    "lifecycle": p4z.EXPERIMENT_MODES[LIFECYCLE_MODE].arm_key,
}
ARM_ROLE_ORDER = ("current", "lifecycle")
CRITICALITY_TREATMENT_ROLE = "lifecycle"

EXPOSURE_REQUIREMENTS = (
    "all cells execute the H1/H2 frozen 24-workflow three-wave arrival trace",
    "both arms share frozen v5 ranking, trigger, release budget, and TTL",
    "only fanout dependency lifecycle transition timing differs",
    "the lifecycle arm reports every deferred and ready promotion event",
    "failures and administrative timeouts remain in endpoint denominators",
    "M1A and M1B reverse current and lifecycle execution order",
)
CLAIM_BOUNDARY = (
    "Bounded M1 development diagnosis of dependency lifecycle under real GPU KV "
    "pressure. The same DeepResearch-Bench-derived tasks, evidence fixture, "
    "open-loop trace, model, GPU geometry, token limits, selector ranking, and "
    "release budget are reused. The lifecycle arm keeps a supervisor fanout "
    "continuation critical_pending while the join is open and promotes it to "
    "confirmed_pending when the joined child becomes ready. Endpoint, mechanism, "
    "and resource directions are reported together. The block makes no RACE, "
    "FACT, content-quality, or official DeepResearch-Bench score claim."
)

RUN_IDENTITIES = {
    CURRENT_MODE: (
        "deepresearchbench_20260811_qwen3_8b_current_c512_m1_v1",
        "deepresearchbench-current-c512-m1-v1",
    ),
    LIFECYCLE_MODE: (
        "deepresearchbench_20260811_qwen3_8b_dependency_lifecycle_c512_m1_v1",
        "deepresearchbench-dependency-lifecycle-c512-m1-v1",
    ),
}


def task_specs() -> tuple[dict[str, Any], ...]:
    """Return fresh copies of the frozen H1 task specifications."""

    return h1.task_specs()


def configure_runner() -> None:
    """Apply H1, then isolate the M1 identities, arms, and AB/BA order."""

    h1.configure_runner()

    p4z.WORKLOAD_PROFILE = PROFILE_ID
    p4z.WORKLOAD_CONFIG_SOURCE_PATH = Path(__file__).resolve()
    p4z.BASELINE_MATRIX_SCHEMA = MATRIX_SCHEMA
    p4z.BASELINE_MATRIX_ID = MATRIX_ID
    p4z.BASELINE_MATRIX_MODE_NAMES = ARM_SEQUENCE
    p4z.BASELINE_MATRIX_ORDERS = ORDERS
    p4z.BASELINE_PLANNED_REPEAT_COUNT = len(REPEAT_BLOCK_IDS)
    p4z.BASELINE_BOOTSTRAP_SEED = BOOTSTRAP_SEED
    p4z.BASELINE_MATRIX_CLAIM_BOUNDARY = CLAIM_BOUNDARY
    p4z.BASELINE_EXPOSURE_REQUIREMENTS = EXPOSURE_REQUIREMENTS
    p4z.BASELINE_ARM_ROLES = dict(ARM_ROLES)
    p4z.BASELINE_CRITICALITY_TREATMENT_ROLE = CRITICALITY_TREATMENT_ROLE
    p4z.BASELINE_SUMMARY_SCHEMA_VERSION = SUMMARY_SCHEMA_VERSION
    p4z.BASELINE_CANDIDATE_ARM_KEY = ARM_ROLES["lifecycle"]
    p4z.BASELINE_BASELINE_ARM_KEYS = (ARM_ROLES["current"],)
    p4z.BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION = None
    p4z.DEVELOPMENT_ONLY_MODE_NAMES = frozenset()

    for mode_name, (run_id, phase) in RUN_IDENTITIES.items():
        p4z.EXPERIMENT_MODES[mode_name] = replace(
            p4z.EXPERIMENT_MODES[mode_name], run_id=run_id, phase=phase
        )

    loaded = p4z.load_arrival_trace()
    if loaded["trace_id"] != TRACE_ID:
        raise ValueError("DeepResearch-Bench M1 arrival trace identity drifted")
    if tuple(p4z.TASK_SPECS) != task_specs():
        raise ValueError("DeepResearch-Bench M1 task specifications drifted")


def matrix_manifest() -> dict[str, Any]:
    """Build the frozen M1 AB/BA matrix manifest."""

    configure_runner()
    manifest = p4z.baseline_matrix_manifest()
    manifest.pop("continuum_baseline_provenance", None)
    manifest.pop("fixed_baseline_provenance", None)
    manifest.pop("adaptive_headroom_budget", None)
    manifest.update(
        {
            "study_role": "bounded_dependency_lifecycle_development",
            "powered_comparison": False,
            "formal_block_ids": list(REPEAT_BLOCK_IDS),
            "branches_per_workflow": 4,
            "top_k": 1,
            "fresh_server_per_cell": True,
            "administrative_deadline_s": WORKFLOW_ADMINISTRATIVE_DEADLINE_S,
            "slo_deadline_ms": SLO_JCT_MS,
            "deadline_roles_separate": True,
            "brief_max_tokens": DRB_BRIEF_MAX_TOKENS,
            "brief_prompt_max_words": DRB_BRIEF_PROMPT_MAX_WORDS,
            "supervisor_max_tokens": DRB_SUPERVISOR_MAX_TOKENS,
            "final_report_max_tokens": DRB_FINAL_REPORT_MAX_TOKENS,
            "arm_role_order": list(ARM_ROLE_ORDER),
            "execution_orders": {
                block_id: [
                    "current" if mode == CURRENT_MODE else "lifecycle" for mode in order
                ]
                for block_id, order in ORDERS.items()
            },
            "protocol_parent": {
                "matrix_id": h1.MATRIX_ID,
                "profile_id": h1.PROFILE_ID,
                "repeat_block_id": h1.REPEAT_BLOCK_ID,
                "shared_trace_id": h1.TRACE_ID,
                "shared_arrival_trace_sha256": p4z.p4v._sha256(ARRIVAL_TRACE_PATH),
            },
            "dependency_lifecycle_contract": {
                "current_arm_key": ARM_ROLES["current"],
                "lifecycle_arm_key": ARM_ROLES["lifecycle"],
                "enabled_by_arm": {
                    ARM_ROLES["current"]: False,
                    ARM_ROLES["lifecycle"]: True,
                },
                "ranking_changed": False,
                "release_budget_changed": False,
                "ttl_changed": False,
                "trigger_changed": False,
                "current_fanout_state": "confirmed_pending",
                "lifecycle_open_join_state": "critical_pending",
                "lifecycle_ready_state": "confirmed_pending",
                "promotion_event": "fanout_join_closed",
                "age_threshold_used": False,
            },
            "adaptive_headroom_budget": {
                "max_extra_leases_per_action": 1,
                "max_extra_reclaimable_blocks_per_action": 128,
                "arrived_extra_leases_allowed": False,
                "identical_across_arms": True,
            },
            "protocol_repairs_inherited": {
                "lease_event_drain": "arm_invariant_periodic_snapshot_drain",
                "brief_generation": (
                    "arm_invariant_400_word_prompt_contract_with_1024_token_cap"
                ),
                "selector_or_controller_changed": False,
            },
            "wave_contract": {
                "wave_count": 3,
                "workflows_per_wave": 8,
                "wave_start_offsets_ms": list(WAVE_START_OFFSETS_MS),
                "intra_wave_offsets_ms": list(INTRA_WAVE_OFFSETS_MS),
            },
            "researcher_tool_choice_contract": {
                "mode": "explicit_staged_sequence",
                "sequence": list(DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE),
                "applies_identically_to_all_arms": True,
            },
            "resource_budgets": {
                "compute_amplification_max": 0.60,
                "total_energy_kwh_max": 0.80,
                "total_gpu_hours_max": 1.50,
            },
            "required_telemetry": [
                "failure_inclusive_jct_throughput_and_slo_goodput",
                "actual_victim_identity_and_reclaimed_blocks",
                "critical_and_off_critical_computed_tokens",
                "retained_block_ms",
                "admission_wait_ttft_tpot_and_decode",
                "active_sequences_and_batch_occupancy",
                "gpu_utilization_and_gpu_seconds_per_workflow",
                "workflow_stage_times",
                "fanout_deferred_and_join_ready_lifecycle_events",
            ],
            "public_workload": {
                "name": "DeepResearch-Bench-derived frozen ODR formal workload",
                "official_commit": workload.DATASET_COMMIT,
                "source_path": p4z.p4v.source_hash_key(snapshot.QUERY_SOURCE_PATH),
                "source_sha256": workload.DATASET_SOURCE_SHA256,
                "selection_manifest_sha256": p4z.p4v._sha256(
                    workload.SELECTION_MANIFEST_PATH
                ),
                "selection_split": workload.FORMAL_SPLIT,
                "task_count": len(p4z.TASK_SPECS),
                "topic_count": 17,
                "evidence_origin": "authored_local_systems_fixture_v1",
                "evidence_card_char_count": snapshot.CARD_CHAR_COUNT,
                "evidence_snapshot_id": snapshot.FROZEN_MCP_SNAPSHOT_ID,
                "evidence_snapshot_sha256": snapshot.EVIDENCE_SNAPSHOT_SHA256,
                "evidence_loader_sha256": p4z.p4v._sha256(Path(snapshot.__file__)),
                "frozen_mcp_script_sha256": p4z.p4v._sha256(
                    snapshot.FROZEN_MCP_SCRIPT_PATH
                ),
                "content_quality_evaluation": False,
                "race_or_fact_claim": False,
            },
        }
    )
    expected_modes = [
        CURRENT_MODE,
        LIFECYCLE_MODE,
        LIFECYCLE_MODE,
        CURRENT_MODE,
    ]
    if [cell["mode"] for cell in manifest["cells"]] != expected_modes:
        raise ValueError("M1 cells must execute in AB/BA order")
    return manifest


def _command() -> str:
    return " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:8100")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            PROJECT_ROOT / "results/e1u_deepresearchbench_odr_dependency_lifecycle_"
            "c512_m1_v1_20260811"
        ),
    )
    parser.add_argument("--mode", choices=ARM_SEQUENCE, default=CURRENT_MODE)
    parser.add_argument("--repeat-block-id", choices=REPEAT_BLOCK_IDS, default="M1A")
    parser.add_argument("--matrix-manifest-input", type=Path)
    parser.add_argument("--matrix-id", default=MATRIX_ID)
    parser.add_argument("--arm-position", type=int, choices=(1, 2))
    parser.add_argument("--order-id")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--execute", action="store_true")
    actions.add_argument("--matrix-manifest-output", type=Path)
    args = parser.parse_args()

    configure_runner()
    mode = p4z.EXPERIMENT_MODES[args.mode]
    if args.matrix_manifest_output is not None:
        if args.matrix_manifest_output.exists():
            parser.error("--matrix-manifest-output must not already exist")
        payload = matrix_manifest()
        p4z.p4v._write_json(args.matrix_manifest_output, payload)
        print(
            json.dumps(
                {
                    "output": str(args.matrix_manifest_output),
                    "sha256": p4z.p4v._sha256(args.matrix_manifest_output),
                    "matrix_id": payload["matrix_id"],
                    "cell_count": len(payload["cells"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise SystemExit(0)

    expected_order = ORDERS[args.repeat_block_id]
    order_id = args.order_id or ">".join(expected_order)
    check = p4z.preflight(
        args.server_url,
        args.output_root,
        require_conformance=args.execute,
        mode=mode,
        repeat_block_id=args.repeat_block_id,
        matrix_manifest_path=args.matrix_manifest_input,
        matrix_id=args.matrix_id,
        arm_position=args.arm_position,
        order_id=order_id,
    )
    if not args.execute:
        print(json.dumps(check, indent=2, sort_keys=True))
        raise SystemExit(0 if check["passed"] else 2)
    missing = [
        flag
        for flag, value in (
            ("--matrix-manifest-input", args.matrix_manifest_input),
            ("--arm-position", args.arm_position),
        )
        if value is None
    ]
    if missing:
        parser.error("--execute requires " + ", ".join(missing))
    run_dir, result = p4z.execute(
        args.server_url,
        args.output_root,
        _command(),
        None,
        mode,
        repeat_block_id=args.repeat_block_id,
        matrix_manifest_path=args.matrix_manifest_input,
        matrix_id=args.matrix_id,
        arm_position=args.arm_position,
        order_id=order_id,
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
