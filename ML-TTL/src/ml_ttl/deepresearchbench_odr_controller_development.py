"""Run the bounded DeepResearch-Bench ranked-fallback controller diagnosis."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from ml_ttl import deepresearchbench_odr_canary as canary
from ml_ttl import deepresearchbench_odr_snapshot as snapshot
from ml_ttl import deepresearchbench_odr_workload as workload
from ml_ttl import p4z_odr_topk_online_value as p4z

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_ID = "deepresearchbench-odr-controller-dev-three-arm-v1-c512"
MATRIX_SCHEMA = "ml_ttl_deepresearchbench_odr_controller_dev_matrix_v1"
MATRIX_ID = "deepresearchbench_odr_controller_c512_f1_v1"
SUMMARY_SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_controller_dev_summary_v1"
ARRIVAL_TRACE_PATH = canary.ARRIVAL_TRACE_PATH
REPEAT_BLOCK_ID = "F1"
BOOTSTRAP_SEED = 20_260_810_41

CURRENT_MODE = canary.AWARE_MODE
RANKED_FALLBACK_MODE = p4z.RANKED_FALLBACK_MODE
BLIND_MODE = canary.BLIND_MODE
ARM_SEQUENCE = (CURRENT_MODE, RANKED_FALLBACK_MODE, BLIND_MODE)
ORDERS = {REPEAT_BLOCK_ID: ARM_SEQUENCE}

CLAIM_BOUNDARY = (
    "Bounded single-repeat DeepResearch-Bench controller diagnosis. It keeps the "
    "online v5 selector score, adaptive headroom, lease TTLs, c512 geometry, "
    "evidence, tasks, and open-loop arrivals fixed. The treatment only replaces "
    "over-limit release-all fallback with the shortest v5-ranked prefix that "
    "flips admission. Results select the next implementation step and do not "
    "provide a powered paper endpoint estimate."
)
EXPOSURE_REQUIREMENTS = (
    "all three arms execute the repaired common DeepResearch-Bench tool protocol",
    "current and ranked-fallback ACCL differ only in over-limit fallback control",
    "v5 ranking, adaptive headroom, TTLs, tasks, evidence, and arrivals remain fixed",
    "fallback exposure and release overshoot are reported with serving endpoints",
)


def arm_roles() -> dict[str, str]:
    return {
        "aware": p4z.EXPERIMENT_MODES[RANKED_FALLBACK_MODE].arm_key,
        "current_accl": p4z.EXPERIMENT_MODES[CURRENT_MODE].arm_key,
        "capacity_matched_blind": p4z.EXPERIMENT_MODES[BLIND_MODE].arm_key,
    }


def configure_runner() -> None:
    """Install the repaired DRB profile and the one-variable controller contrast."""

    canary.ARRIVAL_TRACE_PATH = ARRIVAL_TRACE_PATH
    canary.configure_runner()

    current = replace(
        p4z.EXPERIMENT_MODES[CURRENT_MODE],
        run_id="deepresearchbench_20260810_qwen3_8b_accl_current_c512_f1_v1",
        phase="deepresearchbench-accl-current-c512-f1-v1",
        hard_admission_overlimit_policy=p4z.HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
    )
    ranked = replace(
        current,
        name=RANKED_FALLBACK_MODE,
        run_id=(
            "deepresearchbench_20260810_qwen3_8b_accl_ranked_fallback_"
            "c512_f1_v1"
        ),
        phase="deepresearchbench-accl-ranked-fallback-c512-f1-v1",
        hard_admission_overlimit_policy=(
            p4z.HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
        ),
    )
    blind = replace(
        p4z.EXPERIMENT_MODES[BLIND_MODE],
        run_id="deepresearchbench_20260810_qwen3_8b_blind_c512_f1_v1",
        phase="deepresearchbench-capacity-matched-blind-c512-f1-v1",
        hard_admission_overlimit_policy=p4z.HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
    )
    p4z.EXPERIMENT_MODES[CURRENT_MODE] = current
    p4z.EXPERIMENT_MODES[RANKED_FALLBACK_MODE] = ranked
    p4z.EXPERIMENT_MODES[BLIND_MODE] = blind

    roles = arm_roles()
    p4z.WORKLOAD_PROFILE = PROFILE_ID
    p4z.WORKLOAD_CONFIG_SOURCE_PATH = Path(__file__).resolve()
    p4z.BASELINE_MATRIX_SCHEMA = MATRIX_SCHEMA
    p4z.BASELINE_MATRIX_ID = MATRIX_ID
    p4z.BASELINE_MATRIX_MODE_NAMES = ARM_SEQUENCE
    p4z.BASELINE_MATRIX_ORDERS = ORDERS
    p4z.BASELINE_PLANNED_REPEAT_COUNT = 1
    p4z.BASELINE_BOOTSTRAP_SEED = BOOTSTRAP_SEED
    p4z.BASELINE_ARRIVAL_TRACE_SHA256 = p4z.p4v._sha256(ARRIVAL_TRACE_PATH)
    p4z.BASELINE_MATRIX_CLAIM_BOUNDARY = CLAIM_BOUNDARY
    p4z.BASELINE_EXPOSURE_REQUIREMENTS = EXPOSURE_REQUIREMENTS
    p4z.BASELINE_ARM_ROLES = roles
    p4z.BASELINE_CRITICALITY_TREATMENT_ROLE = "capacity_matched_blind"
    p4z.BASELINE_SUMMARY_SCHEMA_VERSION = SUMMARY_SCHEMA_VERSION
    p4z.BASELINE_CANDIDATE_ARM_KEY = roles["aware"]
    p4z.BASELINE_BASELINE_ARM_KEYS = (
        roles["current_accl"],
        roles["capacity_matched_blind"],
    )
    p4z.BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION = None
    p4z.CONTINUUM_ADAPTIVE_CALIBRATION_PATH = None
    p4z.DEVELOPMENT_ONLY_MODE_NAMES = frozenset()


def matrix_manifest() -> dict[str, Any]:
    configure_runner()
    manifest = p4z.baseline_matrix_manifest()
    manifest.update(
        {
            "study_role": "bounded_controller_development",
            "powered_comparison": False,
            "branches_per_workflow": 4,
            "top_k": 1,
            "fresh_server_per_cell": True,
            "administrative_deadline_s": (
                canary.WORKFLOW_ADMINISTRATIVE_DEADLINE_S
            ),
            "slo_deadline_ms": canary.SLO_JCT_MS,
            "deadline_roles_separate": True,
            "brief_max_tokens": canary.DRB_BRIEF_MAX_TOKENS,
            "supervisor_max_tokens": canary.DRB_SUPERVISOR_MAX_TOKENS,
            "final_report_max_tokens": canary.DRB_FINAL_REPORT_MAX_TOKENS,
            "researcher_tool_choice_contract": {
                "mode": "explicit_staged_sequence",
                "sequence": list(canary.DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE),
                "applies_identically_to_all_arms": True,
            },
            "controller_treatment": {
                "field": "continuum_hard_admission_overlimit_policy",
                "control": p4z.HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
                "treatment": p4z.HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX,
                "selector_score_frozen": True,
                "headroom_frozen": True,
                "ttl_frozen": True,
            },
            "required_telemetry": [
                "ranked_fallback_events_and_evaluations",
                "release_overshoot_blocks",
                "critical_and_off_critical_computed_tokens",
                "retained_block_ms",
                "admission_wait_ttft_tpot_and_batch_occupancy",
                "gpu_utilization_energy_and_gpu_seconds_per_workflow",
                "workflow_stage_times",
            ],
            "public_workload": {
                "name": "DeepResearch-Bench-derived frozen ODR workload",
                "official_commit": workload.DATASET_COMMIT,
                "source_sha256": workload.DATASET_SOURCE_SHA256,
                "selection_split": workload.CANARY_SPLIT,
                "task_count": len(p4z.TASK_SPECS),
                "evidence_snapshot_id": snapshot.FROZEN_MCP_SNAPSHOT_ID,
                "evidence_snapshot_sha256": snapshot.EVIDENCE_SNAPSHOT_SHA256,
            },
        }
    )
    return manifest


def _command() -> str:
    return " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:8100")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results/e1u_deepresearchbench_odr_controller_dev",
    )
    parser.add_argument("--mode", choices=ARM_SEQUENCE, default=CURRENT_MODE)
    parser.add_argument("--repeat-block-id", default=REPEAT_BLOCK_ID)
    parser.add_argument("--matrix-manifest-input", type=Path)
    parser.add_argument("--matrix-id", default=MATRIX_ID)
    parser.add_argument("--arm-position", type=int, choices=(1, 2, 3))
    parser.add_argument("--order-id")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--execute", action="store_true")
    actions.add_argument("--arrival-trace-output", type=Path)
    actions.add_argument("--matrix-manifest-output", type=Path)
    args = parser.parse_args()

    if args.arrival_trace_output is not None:
        payload = canary.write_arrival_trace(args.arrival_trace_output)
        print(json.dumps({"output": str(args.arrival_trace_output), **payload}, indent=2))
        raise SystemExit(0)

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

    order_id = args.order_id or ">".join(ARM_SEQUENCE)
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
    if args.matrix_manifest_input is None or args.arm_position is None:
        parser.error("--execute requires --matrix-manifest-input and --arm-position")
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
