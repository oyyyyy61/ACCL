"""Run the frozen DeepResearch-Bench-derived ODR integration canary."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from ml_ttl import deepresearchbench_odr_snapshot as snapshot
from ml_ttl import deepresearchbench_odr_workload as workload
from ml_ttl import p4ae_five_arm_workload as p4ae
from ml_ttl import p4z_odr_topk_online_value as p4z

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_ID = "deepresearchbench-odr-canary-three-arm-v1-c512"
MATRIX_SCHEMA = "ml_ttl_deepresearchbench_odr_canary_matrix_v1"
MATRIX_ID = "deepresearchbench_odr_canary_c512_d1_v1"
SUMMARY_SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_canary_summary_v1"
ARRIVAL_TRACE_PATH = (
    PROJECT_ROOT / "data/e1u/deepresearchbench_odr_canary_arrival_trace_v1.json"
)
TRACE_ID = "deepresearchbench-odr-canary-eight-workflow-open-loop-v1"
REPEAT_BLOCK_ID = "D1"
CAPACITY_BLOCKS = 512
USABLE_BLOCKS = 511
WORKFLOW_ADMINISTRATIVE_DEADLINE_S = 180.0
SLO_JCT_MS = 75_000
ARRIVAL_OFFSETS_MS = (
    0.0,
    35_000.0,
    45_000.0,
    55_000.0,
    65_000.0,
    75_000.0,
    85_000.0,
    95_000.0,
)
BOOTSTRAP_SEED = 20_260_810_31
DRB_BRIEF_MAX_TOKENS = 768
DRB_SUPERVISOR_MAX_TOKENS = 768
DRB_FINAL_REPORT_MAX_TOKENS = 1280
DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE = (
    *p4z.RESEARCHER_TOOL_SEQUENCE,
    "ResearchComplete",
)

AWARE_MODE = p4ae.AWARE_MODE
BLIND_MODE = p4ae.BLIND_MODE
CONTINUUM_MODE = p4ae.CONTINUUM_MODE
ARM_SEQUENCE = (AWARE_MODE, BLIND_MODE, CONTINUUM_MODE)
ORDERS = {REPEAT_BLOCK_ID: ARM_SEQUENCE}
ARM_ROLES = {
    "aware": p4ae.ARM_ROLES["aware"],
    "capacity_matched_blind": p4ae.ARM_ROLES["capacity_matched_blind"],
    "adaptive_continuum": p4ae.ARM_ROLES["adaptive_continuum"],
}
CRITICALITY_TREATMENT_ROLE = "capacity_matched_blind"

SUPERVISOR_ORCHESTRATION_CONTRACT = {
    "schema_version": "deepresearchbench_deterministic_four_way_fanout_v1",
    "planner_turn": ("think_tool",),
    "fanout_turn": ("ConductResearch",) * 4,
    "topic_source": "frozen_decomposition.candidate_phrases",
    "canonical_topics_exact": True,
    "researcher_tool_choice_mode": "explicit_staged_sequence",
    "researcher_tool_choice_sequence": DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE,
    "model_request_executed": True,
    "applies_identically_to_all_arms": True,
}
EXPOSURE_REQUIREMENTS = (
    "all three arms execute the same eight-workflow open-loop arrival trace",
    "the aware and blind arms share trigger and reclaimed-capacity contracts",
    "the frozen four-branch decomposition and evidence snapshot are arm invariant",
    "the 180-second administrative deadline is separate from the 75-second SLO",
)
CLAIM_BOUNDARY = (
    "Integration canary on eight frozen English DeepResearch Bench tasks. The "
    "single D1 block compares online-value-aware ACCL, its capacity-matched "
    "criticality-blind treatment, and paper-derived adaptive Continuum. It tests "
    "workflow integration and whether natural victim contrast reaches serving "
    "endpoints; it does not provide a powered external-validity estimate."
)


def task_specs() -> tuple[dict[str, Any], ...]:
    """Load the eight immutable canary tasks with their frozen branch programs."""

    specs = tuple(dict(row) for row in snapshot.load_canary_task_specs())
    if len(specs) != len(ARRIVAL_OFFSETS_MS):
        raise ValueError("DeepResearch-Bench canary must contain exactly eight tasks")
    for index, spec in enumerate(specs):
        phrases = tuple(spec.get("candidate_phrases") or ())
        doc_ids = tuple(spec.get("candidate_doc_ids") or ())
        rank_terms = dict(spec.get("rank_terms") or {})
        if len(phrases) != 4 or len(set(phrases)) != 4:
            raise ValueError(f"canary task {index} must have four unique branches")
        if len(doc_ids) != 4 or len(set(doc_ids)) != 4:
            raise ValueError(f"canary task {index} must have four unique documents")
        if not rank_terms:
            raise ValueError(f"canary task {index} must have a frozen ranking rubric")
    return specs


def arrival_trace_payload() -> dict[str, Any]:
    """Build the immutable open-loop trace after validating the evidence snapshot."""

    specs = task_specs()
    return {
        "schema_version": "ml_ttl_p4z_odr_arrival_trace_v1",
        "trace_id": TRACE_ID,
        "time_unit": "ms",
        "clock_origin": "session_start_mono",
        "dispatch_mode": "open_loop",
        "tie_break": "arrival_index",
        "seed": p4z.SEED,
        "model": "Qwen3-8B",
        "tokenizer": "Qwen3-8B",
        "researcher_max_tokens": p4z.RESEARCHER_MAX_TOKENS,
        "frozen_mcp_snapshot_id": snapshot.FROZEN_MCP_SNAPSHOT_ID,
        "task_specs_sha256": p4z._sha256_json(list(specs)),
        "odr_commit": p4z.p4v.ODR_COMMIT,
        "frozen_mcp_script_sha256": p4z.p4v._sha256(
            snapshot.FROZEN_MCP_SCRIPT_PATH
        ),
        "arrivals": [
            {
                "arrival_index": index,
                "offset_ms": offset_ms,
                "task_id": str(spec["task_id"]),
            }
            for index, (spec, offset_ms) in enumerate(
                zip(specs, ARRIVAL_OFFSETS_MS, strict=True)
            )
        ],
    }


def write_arrival_trace(path: Path = ARRIVAL_TRACE_PATH) -> dict[str, Any]:
    """Write the trace once and reject accidental replacement."""

    if path.exists():
        raise FileExistsError(f"arrival trace already exists: {path}")
    payload = arrival_trace_payload()
    path.parent.mkdir(parents=True, exist_ok=True)
    p4z.p4v._write_json(path, payload)
    return payload


def configure_runner() -> None:
    """Install the canary profile on the shared P4z execution engine."""

    if not ARRIVAL_TRACE_PATH.is_file():
        raise FileNotFoundError(
            f"generate the frozen arrival trace first: {ARRIVAL_TRACE_PATH}"
        )
    p4z.configure_workload_profile(p4ae.PROFILE_ID)
    specs = task_specs()

    p4z.WORKLOAD_PROFILE = PROFILE_ID
    p4z.BRANCHES_PER_WORKFLOW = 4
    p4z.TOPK_SUPERVISOR_SUFFIX = p4z._topk_supervisor_suffix(4)
    p4z.WORKLOAD_CONFIG_SOURCE_PATH = Path(__file__).resolve()
    p4z.ARRIVAL_TRACE_PATH = ARRIVAL_TRACE_PATH
    p4z.TASK_SPECS = specs
    p4z.BASELINE_MATRIX_SCHEMA = MATRIX_SCHEMA
    p4z.BASELINE_MATRIX_ID = MATRIX_ID
    p4z.BASELINE_MATRIX_MODE_NAMES = ARM_SEQUENCE
    p4z.BASELINE_MATRIX_ORDERS = ORDERS
    p4z.BASELINE_PLANNED_REPEAT_COUNT = 1
    p4z.BASELINE_BOOTSTRAP_SEED = BOOTSTRAP_SEED
    p4z.BASELINE_ARRIVAL_TRACE_SHA256 = p4z.p4v._sha256(ARRIVAL_TRACE_PATH)
    p4z.BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH = False
    p4z.BASELINE_SLO_JCT_MS = SLO_JCT_MS
    p4z.BASELINE_MATRIX_CLAIM_BOUNDARY = CLAIM_BOUNDARY
    p4z.BASELINE_EXPOSURE_REQUIREMENTS = EXPOSURE_REQUIREMENTS
    p4z.BASELINE_ARM_ROLES = dict(ARM_ROLES)
    p4z.BASELINE_CRITICALITY_TREATMENT_ROLE = CRITICALITY_TREATMENT_ROLE
    p4z.BASELINE_SUMMARY_SCHEMA_VERSION = SUMMARY_SCHEMA_VERSION
    p4z.BASELINE_CANDIDATE_ARM_KEY = ARM_ROLES["aware"]
    p4z.BASELINE_BASELINE_ARM_KEYS = (
        ARM_ROLES["capacity_matched_blind"],
        ARM_ROLES["adaptive_continuum"],
    )
    p4z.BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION = None
    p4z.BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE = CAPACITY_BLOCKS
    p4z.BASELINE_RUNTIME_USABLE_BLOCKS = USABLE_BLOCKS
    p4z.BASELINE_SERVER_LAUNCH_CONTRACT = {
        **p4z.BASELINE_SERVER_LAUNCH_CONTRACT,
        "num_gpu_blocks_override": CAPACITY_BLOCKS,
    }
    p4z.PRESSURE_TIMEOUT_S = WORKFLOW_ADMINISTRATIVE_DEADLINE_S
    p4z.BARRIER_TIMEOUT_S = WORKFLOW_ADMINISTRATIVE_DEADLINE_S
    p4z.FROZEN_MCP_SCRIPT_PATH = snapshot.FROZEN_MCP_SCRIPT_PATH
    p4z.FROZEN_MCP_SNAPSHOT_ID = snapshot.FROZEN_MCP_SNAPSHOT_ID
    p4z.FROZEN_MCP_SEARCH_SCORER_VERSION = (
        snapshot.FROZEN_MCP_SEARCH_SCORER_VERSION
    )
    p4z.CONTINUUM_ADAPTIVE_CALIBRATION_PATH = p4ae.CONTINUUM_CALIBRATION_PATH
    p4z.SUPERVISOR_ORCHESTRATION_CONTRACT = dict(
        SUPERVISOR_ORCHESTRATION_CONTRACT
    )
    p4z.BRIEF_MAX_TOKENS = DRB_BRIEF_MAX_TOKENS
    p4z.SUPERVISOR_MAX_TOKENS = DRB_SUPERVISOR_MAX_TOKENS
    p4z.NODE_REQUEST_OVERRIDES = {
        node: {
            **settings,
            "chat_template_kwargs": dict(
                settings.get("chat_template_kwargs") or {}
            ),
        }
        for node, settings in p4z.NODE_REQUEST_OVERRIDES.items()
    }
    p4z.NODE_REQUEST_OVERRIDES["write_research_brief"]["max_tokens"] = (
        DRB_BRIEF_MAX_TOKENS
    )
    p4z.NODE_REQUEST_OVERRIDES["supervisor"]["max_tokens"] = (
        DRB_SUPERVISOR_MAX_TOKENS
    )
    p4z.NODE_REQUEST_OVERRIDES["final_report_generation"]["max_tokens"] = (
        DRB_FINAL_REPORT_MAX_TOKENS
    )
    p4z.DEVELOPMENT_ONLY_MODE_NAMES = frozenset()

    run_identity = {
        AWARE_MODE: (
            "deepresearchbench_20260810_qwen3_8b_accl_online_c512_canary_v1",
            "deepresearchbench-accl-online-c512-canary-v1",
        ),
        BLIND_MODE: (
            (
                "deepresearchbench_20260810_qwen3_8b_capacity_matched_blind_"
                "c512_canary_v1"
            ),
            "deepresearchbench-capacity-matched-blind-c512-canary-v1",
        ),
        CONTINUUM_MODE: (
            (
                "deepresearchbench_20260810_qwen3_8b_continuum_adaptive_"
                "c512_canary_v1"
            ),
            "deepresearchbench-continuum-adaptive-c512-canary-v1",
        ),
    }
    for mode_name, (run_id, phase) in run_identity.items():
        p4z.EXPERIMENT_MODES[mode_name] = replace(
            p4z.EXPERIMENT_MODES[mode_name], run_id=run_id, phase=phase
        )

    loaded = p4z.load_arrival_trace()
    if loaded["trace_id"] != TRACE_ID:
        raise ValueError("DeepResearch-Bench arrival trace identity drifted")


def matrix_manifest() -> dict[str, Any]:
    """Build the D1 three-cell manifest with public-workload provenance."""

    configure_runner()
    manifest = p4z.baseline_matrix_manifest()
    manifest.update(
        {
            "study_role": "integration_canary",
            "powered_comparison": False,
            "branches_per_workflow": 4,
            "top_k": 1,
            "fresh_server_per_cell": True,
            "administrative_deadline_s": WORKFLOW_ADMINISTRATIVE_DEADLINE_S,
            "slo_deadline_ms": SLO_JCT_MS,
            "deadline_roles_separate": True,
            "brief_max_tokens": DRB_BRIEF_MAX_TOKENS,
            "supervisor_max_tokens": DRB_SUPERVISOR_MAX_TOKENS,
            "final_report_max_tokens": DRB_FINAL_REPORT_MAX_TOKENS,
            "researcher_tool_choice_contract": {
                "mode": "explicit_staged_sequence",
                "sequence": list(DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE),
                "applies_identically_to_all_arms": True,
            },
            "public_workload": {
                "name": "DeepResearch-Bench-derived frozen ODR workload",
                "official_commit": workload.DATASET_COMMIT,
                "source_sha256": workload.DATASET_SOURCE_SHA256,
                "selection_split": workload.CANARY_SPLIT,
                "task_count": len(p4z.TASK_SPECS),
                "evidence_snapshot_id": snapshot.FROZEN_MCP_SNAPSHOT_ID,
                "evidence_snapshot_sha256": snapshot.EVIDENCE_SNAPSHOT_SHA256,
                "evidence_loader_sha256": p4z.p4v._sha256(Path(snapshot.__file__)),
                "frozen_mcp_script_sha256": p4z.p4v._sha256(
                    snapshot.FROZEN_MCP_SCRIPT_PATH
                ),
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
        default=PROJECT_ROOT / "results/e1u_deepresearchbench_odr_canary",
    )
    parser.add_argument("--mode", choices=ARM_SEQUENCE, default=AWARE_MODE)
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
        payload = write_arrival_trace(args.arrival_trace_output)
        print(
            json.dumps(
                {
                    "output": str(args.arrival_trace_output),
                    "trace_id": payload["trace_id"],
                    "task_count": len(payload["arrivals"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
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
