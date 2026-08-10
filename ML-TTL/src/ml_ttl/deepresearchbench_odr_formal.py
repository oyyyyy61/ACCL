"""Run the 24-task DeepResearch-Bench prospective four-arm formal block."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from ml_ttl import deepresearchbench_odr_canary as canary
from ml_ttl import deepresearchbench_odr_formal_snapshot as snapshot
from ml_ttl import deepresearchbench_odr_workload as workload
from ml_ttl import p4ae_five_arm_workload as p4ae
from ml_ttl import p4z_odr_topk_online_value as p4z

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_ID = "deepresearchbench-odr-formal-four-arm-v2-c512"
MATRIX_SCHEMA = "ml_ttl_deepresearchbench_odr_formal_matrix_v2"
MATRIX_ID = "deepresearchbench_odr_formal_c512_h1_v2"
SUMMARY_SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_formal_summary_v2"
ARRIVAL_TRACE_PATH = (
    PROJECT_ROOT / "data/e1u/deepresearchbench_odr_formal_arrival_trace_v1.json"
)
TRACE_ID = "deepresearchbench-odr-formal-three-wave-open-loop-v1"
REPEAT_BLOCK_ID = "H1"
CAPACITY_BLOCKS = 512
USABLE_BLOCKS = 511
WORKFLOW_ADMINISTRATIVE_DEADLINE_S = 180.0
SLO_JCT_MS = 75_000
WAVE_START_OFFSETS_MS = (0.0, 240_000.0, 480_000.0)
INTRA_WAVE_OFFSETS_MS = canary.ARRIVAL_OFFSETS_MS
ARRIVAL_OFFSETS_MS = tuple(
    wave_start + intra_wave
    for wave_start in WAVE_START_OFFSETS_MS
    for intra_wave in INTRA_WAVE_OFFSETS_MS
)
BOOTSTRAP_SEED = 20_260_810_61
DRB_BRIEF_MAX_TOKENS = 1_024
DRB_SUPERVISOR_MAX_TOKENS = canary.DRB_SUPERVISOR_MAX_TOKENS
DRB_FINAL_REPORT_MAX_TOKENS = canary.DRB_FINAL_REPORT_MAX_TOKENS
DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE = canary.DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE
DRB_BRIEF_PROMPT_MAX_WORDS = 400
DRB_BRIEF_PROMPT_SUFFIX = (
    "\nKeep the research_brief focused and under 400 words. Preserve all "
    "user-specified dimensions, comparisons, and scope while omitting general "
    "background exposition."
)

AWARE_MODE = p4ae.AWARE_MODE
BLIND_MODE = p4ae.BLIND_MODE
FIXED_MODE = "fixed-observe-c768"
CONTINUUM_MODE = p4ae.CONTINUUM_MODE
ARM_SEQUENCE = (AWARE_MODE, BLIND_MODE, FIXED_MODE, CONTINUUM_MODE)
ORDERS = {REPEAT_BLOCK_ID: ARM_SEQUENCE}
ARM_ROLES = {
    "aware": p4z.EXPERIMENT_MODES[AWARE_MODE].arm_key,
    "capacity_matched_blind": p4z.EXPERIMENT_MODES[BLIND_MODE].arm_key,
    "fixed_retention": p4z.EXPERIMENT_MODES[FIXED_MODE].arm_key,
    "adaptive_continuum": p4z.EXPERIMENT_MODES[CONTINUUM_MODE].arm_key,
}
ARM_ROLE_ORDER = (
    "aware",
    "capacity_matched_blind",
    "fixed_retention",
    "adaptive_continuum",
)
CRITICALITY_TREATMENT_ROLE = "capacity_matched_blind"

SUPERVISOR_ORCHESTRATION_CONTRACT = {
    **canary.SUPERVISOR_ORCHESTRATION_CONTRACT,
    "schema_version": "deepresearchbench_formal_deterministic_four_way_fanout_v1",
}
EXPOSURE_REQUIREMENTS = (
    "all four arms execute the same frozen 24-workflow three-wave arrival trace",
    "aware and blind share trigger, reclaimed-capacity, headroom, and TTL contracts",
    "all arms use the same four-branch authored local evidence fixture",
    "failures and administrative timeouts remain in endpoint denominators",
)
CLAIM_BOUNDARY = (
    "Prospective H1 systems block on 24 disjoint English DeepResearch-Bench-derived "
    "queries arranged as three open-loop pressure waves. Current online-value-aware "
    "ACCL is compared with its capacity-matched criticality-blind treatment, an "
    "internal fixed hard-retention control, and a paper-derived adaptive-TTL "
    "Continuum reproduction. Evidence cards are deterministic authored local systems "
    "fixtures with equal character budgets. The block measures failure-inclusive "
    "serving and resource endpoints and makes no RACE, FACT, content-quality, or "
    "official DeepResearch-Bench score claim."
)


def task_specs() -> tuple[dict[str, Any], ...]:
    specs = tuple(dict(row) for row in snapshot.load_formal_task_specs())
    if len(specs) != len(ARRIVAL_OFFSETS_MS):
        raise ValueError("DeepResearch-Bench formal block must contain 24 tasks")
    for index, spec in enumerate(specs):
        phrases = tuple(spec.get("candidate_phrases") or ())
        doc_ids = tuple(spec.get("candidate_doc_ids") or ())
        rank_terms = dict(spec.get("rank_terms") or {})
        if len(phrases) != 4 or len(set(phrases)) != 4:
            raise ValueError(f"formal task {index} must have four unique branches")
        if len(doc_ids) != 4 or len(set(doc_ids)) != 4:
            raise ValueError(f"formal task {index} must have four unique documents")
        if not rank_terms:
            raise ValueError(f"formal task {index} must have a frozen ranking rubric")
        if spec.get("selection_split") != workload.FORMAL_SPLIT:
            raise ValueError(f"formal task {index} has the wrong selection split")
    return specs


def arrival_trace_payload() -> dict[str, Any]:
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
        "frozen_mcp_script_sha256": p4z.p4v._sha256(snapshot.FROZEN_MCP_SCRIPT_PATH),
        "wave_contract": {
            "wave_count": 3,
            "workflows_per_wave": 8,
            "wave_start_offsets_ms": list(WAVE_START_OFFSETS_MS),
            "intra_wave_offsets_ms": list(INTRA_WAVE_OFFSETS_MS),
        },
        "arrivals": [
            {
                "arrival_index": index,
                "offset_ms": offset_ms,
                "wave_index": index // len(INTRA_WAVE_OFFSETS_MS),
                "task_id": str(spec["task_id"]),
            }
            for index, (spec, offset_ms) in enumerate(
                zip(specs, ARRIVAL_OFFSETS_MS, strict=True)
            )
        ],
    }


def write_arrival_trace(path: Path = ARRIVAL_TRACE_PATH) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"formal arrival trace already exists: {path}")
    payload = arrival_trace_payload()
    path.parent.mkdir(parents=True, exist_ok=True)
    p4z.p4v._write_json(path, payload)
    return payload


def configure_runner() -> None:
    if not ARRIVAL_TRACE_PATH.is_file():
        raise FileNotFoundError(
            f"generate the frozen formal arrival trace first: {ARRIVAL_TRACE_PATH}"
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
    p4z.BASELINE_BASELINE_ARM_KEYS = tuple(
        ARM_ROLES[role] for role in ARM_ROLE_ORDER if role != "aware"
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
    p4z.FROZEN_MCP_SEARCH_SCORER_VERSION = snapshot.FROZEN_MCP_SEARCH_SCORER_VERSION
    p4z.CONTINUUM_ADAPTIVE_CALIBRATION_PATH = p4ae.CONTINUUM_CALIBRATION_PATH
    p4z.SUPERVISOR_ORCHESTRATION_CONTRACT = dict(SUPERVISOR_ORCHESTRATION_CONTRACT)
    p4z.BRIEF_MAX_TOKENS = DRB_BRIEF_MAX_TOKENS
    p4z.BRIEF_PROMPT_SUFFIX = DRB_BRIEF_PROMPT_SUFFIX
    p4z.SUPERVISOR_MAX_TOKENS = DRB_SUPERVISOR_MAX_TOKENS
    p4z.NODE_REQUEST_OVERRIDES = {
        node: {
            **settings,
            "chat_template_kwargs": dict(settings.get("chat_template_kwargs") or {}),
        }
        for node, settings in p4z.NODE_REQUEST_OVERRIDES.items()
    }
    p4z.NODE_REQUEST_OVERRIDES["write_research_brief"][
        "max_tokens"
    ] = DRB_BRIEF_MAX_TOKENS
    p4z.NODE_REQUEST_OVERRIDES["supervisor"]["max_tokens"] = DRB_SUPERVISOR_MAX_TOKENS
    p4z.NODE_REQUEST_OVERRIDES["final_report_generation"][
        "max_tokens"
    ] = DRB_FINAL_REPORT_MAX_TOKENS
    p4z.DEVELOPMENT_ONLY_MODE_NAMES = frozenset()

    run_identity = {
        AWARE_MODE: (
            "deepresearchbench_20260810_qwen3_8b_accl_current_c512_h1_v2",
            "deepresearchbench-formal-accl-current-c512-h1-v2",
        ),
        BLIND_MODE: (
            "deepresearchbench_20260810_qwen3_8b_blind_c512_h1_v2",
            "deepresearchbench-formal-capacity-matched-blind-c512-h1-v2",
        ),
        FIXED_MODE: (
            "deepresearchbench_20260810_qwen3_8b_fixed_c512_h1_v2",
            "deepresearchbench-formal-fixed-retention-c512-h1-v2",
        ),
        CONTINUUM_MODE: (
            "deepresearchbench_20260810_qwen3_8b_continuum_c512_h1_v2",
            "deepresearchbench-formal-continuum-adaptive-c512-h1-v2",
        ),
    }
    for mode_name, (run_id, phase) in run_identity.items():
        p4z.EXPERIMENT_MODES[mode_name] = replace(
            p4z.EXPERIMENT_MODES[mode_name], run_id=run_id, phase=phase
        )

    loaded = p4z.load_arrival_trace()
    if loaded["trace_id"] != TRACE_ID:
        raise ValueError("DeepResearch-Bench formal arrival trace identity drifted")


def matrix_manifest() -> dict[str, Any]:
    configure_runner()
    manifest = p4z.baseline_matrix_manifest()
    manifest.update(
        {
            "study_role": "prospective_formal_external_validity",
            "powered_comparison": False,
            "formal_block_id": REPEAT_BLOCK_ID,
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
            "protocol_repairs": {
                "supersedes": "deepresearchbench_odr_formal_c512_h1_v1",
                "v1_status": "excluded_diagnostic_attempt",
                "lease_event_drain": "arm_invariant_periodic_snapshot_drain",
                "brief_generation": (
                    "arm_invariant_400_word_prompt_contract_with_1024_token_cap"
                ),
                "selector_or_controller_changed": False,
            },
            "arm_role_order": list(ARM_ROLE_ORDER),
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
            "public_workload": {
                "name": "DeepResearch-Bench-derived frozen ODR formal workload",
                "official_commit": workload.DATASET_COMMIT,
                "source_path": p4z.p4v.source_hash_key(
                    snapshot.QUERY_SOURCE_PATH
                ),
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
            PROJECT_ROOT
            / "results/e1u_deepresearchbench_odr_formal_c512_h1_v2_20260810"
        ),
    )
    parser.add_argument("--mode", choices=ARM_SEQUENCE, default=AWARE_MODE)
    parser.add_argument("--repeat-block-id", default=REPEAT_BLOCK_ID)
    parser.add_argument("--matrix-manifest-input", type=Path)
    parser.add_argument("--matrix-id", default=MATRIX_ID)
    parser.add_argument("--arm-position", type=int, choices=(1, 2, 3, 4))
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
