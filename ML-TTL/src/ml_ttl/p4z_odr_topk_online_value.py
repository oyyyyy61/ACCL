"""Qualify online value-aware leases in a staged ODR top-k workflow."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import hashlib
import json
import math
import re
import shlex
import socket
import sys
import time
import traceback
import uuid
from collections.abc import Callable
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_ttl import p4v_odr_accl_canary as p4v
from ml_ttl import p4w_odr_accl_multiworkflow as p4w
from ml_ttl import p4y_physical_online_selector_canary as p4y

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "p4z_20260804_qwen3_8b_single_4090_odr_top1_observe_v6"
PHASE = "p4z-odr-top1-observe-v6"
POLICY = "selective_episode_v5"
TOP_K = 1
BRANCHES_PER_WORKFLOW = 3
PROBE_TURNS = 3
RESEARCHER_TTL_MS = 15_000.0
SUPERVISOR_TTL_MS = 60_000.0
ARRIVAL_CAP_MS = 5_000.0
CONTINUUM_QUEUE_CLAIM_MS = 600_000.0
SUBSET_LIMIT = 8
ACTION_FENCE_ATTEMPTS = 1_000_000
KV_BLOCK_SIZE_TOKENS = 16
MAX_MODEL_LEN = 4_096
TARGET_RECLAIM_BLOCKS = 128
PRESSURE_REQUEST_ID = "p4z-pressure-0001"
PRESSURE_TIMEOUT_S = 90.0
PRESSURE_POLL_S = 0.01
NATURAL_TELEMETRY_DRAIN_INTERVAL_S = 1.0
BARRIER_TIMEOUT_S = 60.0
ARRIVAL_TRACE_PATH = PROJECT_ROOT / "data/e1u/p4z_odr_arrival_trace_v1.json"
IMMEDIATE_CHILD_PENDING = "immediate_child_pending"
FANOUT_JOIN_PENDING = "fanout_join_pending"
ACTION_RELEASE_REASONS = frozenset(
    {
        "admission_flip_revocation",
        "admission_episode_selective_revocation",
        "admission_episode_progress_fallback",
    }
)
ACTION_RECLAIM_AUDIT_SCHEMA = "p4z_action_reclaim_audit_v1"
NO_RUNTIME_BLOCK_DIFFERENCE = "no_runtime_block_accounting_difference"
RUNTIME_BLOCK_DIFFERENCE = "same_scheduler_step_global_free_block_movement"
RUNTIME_BLOCK_DELTA_UNAVAILABLE = "runtime_observed_free_delta_unavailable"
RUNTIME_BLOCK_DELTA_INCONSISTENT = "runtime_observed_free_delta_inconsistent"
DEFAULT_REPEAT_BLOCK_ID = "canary"
ACCL_HARD_V5 = "accl_hard_v5"
FIXED_HARD_OBSERVE = "fixed_hard_observe"
CONTINUUM_SOFT_V6 = "continuum_soft_v6"
NO_LEASE_VLLM_EQUIVALENT = "no_lease_vllm_equivalent"
RETENTION_CONTRACTS = frozenset(
    {
        ACCL_HARD_V5,
        FIXED_HARD_OBSERVE,
        CONTINUUM_SOFT_V6,
        NO_LEASE_VLLM_EQUIVALENT,
    }
)
BASELINE_MATRIX_SCHEMA = "ml_ttl_p4z_baseline_matrix_v4"
BASELINE_MATRIX_ID = "p4z_three_arm_c768_b1_b6_v4"
DEVELOPMENT_BLOCK_SCHEMA = "ml_ttl_p4z_development_block_v1"
DEVELOPMENT_BLOCK_MATRIX_ID = "p4z_accl_continuum_c512_dev_d1_v1"
DEVELOPMENT_BLOCK_STUDY_ROLE = "bounded_development"
DEVELOPMENT_BLOCK_CLAIM_BOUNDARY = "development_only_no_paper_system_claim"
DEVELOPMENT_BLOCK_REPEAT_ID = "D1"
DEVELOPMENT_BLOCK_ORDER = (
    "accl-v5-action-c768",
    "continuum-v6-c768",
)
DEVELOPMENT_ADAPTIVE_HEADROOM_MATRIX_ID = "p4z_accl_adaptive_headroom_c512_dev_d2_v3"
DEVELOPMENT_ADAPTIVE_HEADROOM_REPEAT_ID = "D2"
DEVELOPMENT_ADAPTIVE_HEADROOM_ORDER = (
    "accl-v5-action-c768",
    "accl-v5-adaptive-headroom-c768",
    "continuum-v6-c768",
)
DEVELOPMENT_CAPACITY_MATCHED_MATRIX_ID = (
    "p4ab_accl_capacity_matched_c512_dev_c2_v1"
)
DEVELOPMENT_CAPACITY_MATCHED_REPEAT_ID = "C2"
DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID = (
    "p4ad_accl_capacity_matched_c512_dev_e1_v1"
)
DEVELOPMENT_P4AD_CAPACITY_MATCHED_REPEAT_ID = "E1"
DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_MATRIX_ID = (
    "p4ad_accl_capacity_matched_c512_dev_e2_v1"
)
DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_REPEAT_ID = "E2"
DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID = (
    "p4ad_accl_capacity_matched_c480_dev_e3_v1"
)
DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_REPEAT_ID = "E3"
DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID = (
    "p4ad_accl_capacity_matched_c512_dev_e4_v1"
)
DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_REPEAT_ID = "E4"
CAPACITY_MATCHED_MODE = (
    "accl-v5-adaptive-headroom-criticality-capacity-matched-c768"
)
CAPACITY_MATCHED_POLICY = (
    "selective_episode_v5_adaptive_headroom_criticality_blind_capacity_matched"
)
DEVELOPMENT_CAPACITY_MATCHED_ORDER = (
    "accl-v5-adaptive-headroom-c768",
    CAPACITY_MATCHED_MODE,
)
DEVELOPMENT_CAPACITY_MATCHED_REVERSE_ORDER = (
    CAPACITY_MATCHED_MODE,
    "accl-v5-adaptive-headroom-c768",
)
DEVELOPMENT_MATRIX_IDS = frozenset(
    {
        DEVELOPMENT_BLOCK_MATRIX_ID,
        DEVELOPMENT_ADAPTIVE_HEADROOM_MATRIX_ID,
        DEVELOPMENT_CAPACITY_MATCHED_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID,
    }
)
BOUNDED_REPAIR_MODE = (
    "accl-v5-adaptive-headroom-off-critical-non-confirmed-c768"
)
DEPENDENCY_LIFECYCLE_MODE = (
    "accl-v5-adaptive-headroom-dependency-lifecycle-c768"
)
DEVELOPMENT_ONLY_MODE_NAMES = frozenset(
    {
        "accl-v5-adaptive-headroom-c768",
        BOUNDED_REPAIR_MODE,
        DEPENDENCY_LIFECYCLE_MODE,
    }
)
ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES = 1
ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS = 128
HARD_ADMISSION_OVERLIMIT_RELEASE_ALL = "release_all"
HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX = "v5_ranked_prefix"
HARD_ADMISSION_OVERLIMIT_POLICIES = frozenset(
    {
        HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
        HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX,
    }
)
RANKED_FALLBACK_MODE = "accl-v5-adaptive-headroom-ranked-fallback-c768"
BASELINE_MATRIX_MODE_NAMES = (
    "accl-v5-action-c768",
    "fixed-observe-c768",
    "continuum-v6-c768",
)
BASELINE_MATRIX_ORDERS = {
    "B1": (
        "accl-v5-action-c768",
        "fixed-observe-c768",
        "continuum-v6-c768",
    ),
    "B2": (
        "fixed-observe-c768",
        "continuum-v6-c768",
        "accl-v5-action-c768",
    ),
    "B3": (
        "continuum-v6-c768",
        "accl-v5-action-c768",
        "fixed-observe-c768",
    ),
    "B4": (
        "accl-v5-action-c768",
        "continuum-v6-c768",
        "fixed-observe-c768",
    ),
    "B5": (
        "continuum-v6-c768",
        "fixed-observe-c768",
        "accl-v5-action-c768",
    ),
    "B6": (
        "fixed-observe-c768",
        "accl-v5-action-c768",
        "continuum-v6-c768",
    ),
}
BASELINE_PLANNED_REPEAT_COUNT = 6
BASELINE_BOOTSTRAP_DRAWS = 10_000
BASELINE_BOOTSTRAP_SEED = 20_260_806
BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE = 512
BASELINE_RUNTIME_USABLE_BLOCKS = 511
BASELINE_SLO_JCT_MS = 75_000
BASELINE_SLO_ARTIFACT_PATH = (
    PROJECT_ROOT / "results/e1u/p4z_no_action_metric_calibration_c768_v2_20260806.json"
)
BASELINE_SLO_ARTIFACT_SHA256 = (
    "b9556b338ad169f50597578ee37eb58749064f7223fc2fdf376ed0bc315c47c5"
)
BASELINE_ARRIVAL_TRACE_SHA256 = (
    "5f80b0ff1fbd14ed24a1179fd2b42ad25b4e19e184829965a2f5f20baf2710ca"
)
WORKLOAD_PROFILE = "p4z-two-workflow-v4"
WORKLOAD_CONFIG_SOURCE_PATH: Path | None = None
SUPERVISOR_ORCHESTRATION_CONTRACT: dict[str, Any] | None = None
FROZEN_MCP_SCRIPT_PATH = p4v.FROZEN_MCP_PATH
CONTINUUM_ADAPTIVE_CALIBRATION_PATH: Path | None = None
BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH = True
BASELINE_MATRIX_CLAIM_BOUNDARY: str | None = None
BASELINE_EXPOSURE_REQUIREMENTS: tuple[str, ...] = ()
BASELINE_ARM_ROLES: dict[str, str] | None = None
BASELINE_CRITICALITY_TREATMENT_ROLE: str | None = None
BASELINE_SUMMARY_SCHEMA_VERSION: str | None = None
BASELINE_CANDIDATE_ARM_KEY = "accl_v5_action_c768"
BASELINE_BASELINE_ARM_KEYS = ("fixed_observe_c768", "continuum_v6_c768")
BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION = "lower"
BASELINE_FAILURE_RULE = {
    "workflow_terminal_failures": [
        "failed",
        "truncated",
        "cancelled",
        "timed_out",
        "oom",
    ],
    "workflow_jct_imputation": ("drain_deadline_mono - workflow_submit_mono"),
    "missing_request_admission": "exclude_only_from_admission_wait_metrics",
    "missing_request_tokens": "exclude_only_from_token_metrics",
}
BASELINE_VICTIM_ACCOUNTING = {
    "primary_actual_victim_count_unit": "retained_owner_victim_generation",
    "accl_hard_v5_identity": "distinct_applied_lease_generation",
    "fixed_hard_observe_identity": "zero_applied_release",
    "no_lease_vllm_equivalent_identity": "zero_retention_zero_applied_release",
    "continuum_soft_v6_identity": (
        "distinct_action_id_and_released_owner_request_generation"
    ),
    "physical_generation_victim_count": (
        "global_distinct_runtime_physical_generation_triple_count"
    ),
    "physical_protection_generation_edge_count": (
        "owner_action_scoped_physical_protection_generation_edge_count"
    ),
    "reclaimed_blocks": "separate_action_attributed_capacity_gain_blocks",
}
BASELINE_SERVER_LAUNCH_CONTRACT = {
    "num_gpu_blocks_override": BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE,
    "max_model_len": MAX_MODEL_LEN,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 8_192,
    "gpu_memory_utilization": 0.82,
    "scheduling_policy": "priority",
    "custom_scheduler": True,
    "enable_prefix_caching": True,
    "enforce_eager": True,
    "control_middleware": "ml_ttl.accl_control_middleware",
    "tool_call_parser": "hermes",
    "reasoning_parser": "qwen3",
    "structured_output_backend": "xgrammar",
    "enable_prompt_tokens_details": True,
}
SEED = p4v.SEED
SCORER_VERSION = "p4z_search_metadata_softmax_v2"
RANKER_VERSION = "p4z_fetch_rubric_v1"
BRIEF_MAX_TOKENS = 512
SUPERVISOR_MAX_TOKENS = 512
RESEARCHER_MAX_TOKENS = 224
COMPRESSION_MAX_TOKENS = 512
REMEDIATION_COMPRESSION_MAX_TOKENS = 768
RESEARCHER_TOOL_SEQUENCE = (
    "frozen_search",
    "think_tool",
    "frozen_fetch",
)
RESEARCHER_TOOL_CHOICE = "required"
RESEARCHER_TOOL_CHOICE_MODE = "required_all_researcher_turns"
PROTOCOL_CONCURRENCY_LEVELS = (1, 2, 3, 6)
PREFILL_REUSE_MIN_FRACTION = 0.5
FROZEN_MCP_SNAPSHOT_ID = "odr-canary-20260803-v2"
FROZEN_MCP_SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
MIN_SEARCH_TOP1_MARGIN = 0.05
PROTOCOL_CONFORMANCE_SCHEMA = "ml_ttl_p4z_protocol_conformance_v6_4"
PROTOCOL_PARENT_TERMINAL_REASONS = (
    "arrival_admitted",
    "deadline_expired",
)
PROTOCOL_CONTINUATION_COUNTER_EXPECTED = {
    "hard_arrival_event_on_time": 12,
    "hard_arrival_event_latched": 0,
    "hard_arrival_event_late": 0,
    "hard_continuation_pending_updates": 12,
    "hard_continuation_critical_pending_updates": 0,
    "hard_continuation_pending_late_updates": 0,
    "hard_continuation_terminal_updates": 6,
    "hard_continuation_state_missing": 0,
}
def _topk_supervisor_suffix(branch_count: int) -> str:
    return (
        f"\nFor this top-k task, emit exactly {branch_count} independent "
        "ConductResearch calls in the order stated by the user, all in one "
        "response immediately after think_tool. After they return, call "
        "ResearchComplete without dispatching more research."
    )


TOPK_SUPERVISOR_SUFFIX = _topk_supervisor_suffix(BRANCHES_PER_WORKFLOW)
BRIEF_PROMPT_SUFFIX = ""
NO_THINK_NODES = (
    "write_research_brief",
    "supervisor",
    "researcher",
    "compress_research",
    "final_report_generation",
)
NODE_REQUEST_OVERRIDES = {
    **{
        node: {"chat_template_kwargs": {"enable_thinking": False}}
        for node in NO_THINK_NODES
    },
    "p4z_pressure": {
        "max_tokens": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}
NODE_REQUEST_OVERRIDES["write_research_brief"]["max_tokens"] = BRIEF_MAX_TOKENS
NODE_REQUEST_OVERRIDES["supervisor"]["max_tokens"] = SUPERVISOR_MAX_TOKENS
NODE_REQUEST_OVERRIDES["researcher"]["max_tokens"] = RESEARCHER_MAX_TOKENS


def _install_brief_prompt_suffix(dr: Any) -> Callable[[], None]:
    original = dr.transform_messages_into_research_topic_prompt
    dr.transform_messages_into_research_topic_prompt = original + BRIEF_PROMPT_SUFFIX

    def restore() -> None:
        dr.transform_messages_into_research_topic_prompt = original

    return restore


@dataclass(frozen=True)
class ExperimentMode:
    name: str
    run_id: str
    phase: str
    policy: str
    action_fence_attempts: int
    synthetic_pressure: bool = False
    compression_max_tokens: int = COMPRESSION_MAX_TOKENS
    retention_contract: str = ACCL_HARD_V5
    adaptive_headroom_max_extra_leases: int = 0
    adaptive_headroom_max_extra_blocks: int = 0
    adaptive_headroom_off_critical_non_confirmed_only: bool = False
    dependency_lifecycle_enabled: bool = False
    hard_admission_overlimit_policy: str = HARD_ADMISSION_OVERLIMIT_RELEASE_ALL
    continuum_ttl_strategy: str = "frozen_topology"
    criticality_source: str = "online"

    def __post_init__(self) -> None:
        if self.retention_contract not in RETENTION_CONTRACTS:
            raise ValueError(
                f"unsupported retention_contract: {self.retention_contract}"
            )
        if (
            self.retention_contract
            in {
                FIXED_HARD_OBSERVE,
                CONTINUUM_SOFT_V6,
                NO_LEASE_VLLM_EQUIVALENT,
            }
            and self.policy != "observe_only"
        ):
            raise ValueError(
                f"{self.retention_contract} requires the observe_only policy"
            )
        if self.policy in {
            "selective_episode_v5_adaptive_headroom",
            "selective_episode_v5_adaptive_headroom_criticality_blind",
            (
                "selective_episode_v5_adaptive_headroom_criticality_blind_"
                "deficit_matched"
            ),
            CAPACITY_MATCHED_POLICY,
        }:
            if (
                self.adaptive_headroom_max_extra_leases != 1
                or self.adaptive_headroom_max_extra_blocks != 128
            ):
                raise ValueError(
                    "adaptive headroom requires the frozen 1-lease/128-block budget"
                )
        elif (
            self.adaptive_headroom_max_extra_leases != 0
            or self.adaptive_headroom_max_extra_blocks != 0
        ):
            raise ValueError("adaptive headroom budget requires the adaptive policy")
        if not isinstance(
            self.adaptive_headroom_off_critical_non_confirmed_only,
            bool,
        ):
            raise ValueError("adaptive headroom extra eligibility flag must be boolean")
        if self.adaptive_headroom_off_critical_non_confirmed_only and (
            self.policy != "selective_episode_v5_adaptive_headroom"
            or self.retention_contract != ACCL_HARD_V5
        ):
            raise ValueError(
                "adaptive headroom extra eligibility requires adaptive ACCL v5"
            )
        if not isinstance(self.dependency_lifecycle_enabled, bool):
            raise ValueError("dependency lifecycle flag must be boolean")
        if self.dependency_lifecycle_enabled and (
            self.policy != "selective_episode_v5_adaptive_headroom"
            or self.retention_contract != ACCL_HARD_V5
        ):
            raise ValueError("dependency lifecycle requires adaptive ACCL v5")
        if self.hard_admission_overlimit_policy not in (
            HARD_ADMISSION_OVERLIMIT_POLICIES
        ):
            raise ValueError("unsupported hard admission over-limit policy")
        if (
            self.hard_admission_overlimit_policy
            == HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
            and (
                self.policy != "selective_episode_v5_adaptive_headroom"
                or self.retention_contract != ACCL_HARD_V5
            )
        ):
            raise ValueError(
                "v5 ranked over-limit fallback requires adaptive ACCL v5"
            )
        if self.continuum_ttl_strategy not in {
            "frozen_topology",
            "paper_adaptive_ecdf",
        }:
            raise ValueError("unsupported Continuum TTL strategy")
        if (
            self.continuum_ttl_strategy == "paper_adaptive_ecdf"
            and self.retention_contract != CONTINUUM_SOFT_V6
        ):
            raise ValueError("adaptive Continuum TTL requires the soft-v6 contract")
        if self.criticality_source not in {"online", "static_dag", "none"}:
            raise ValueError("unsupported criticality source")
        if (
            self.criticality_source == "static_dag"
            and self.retention_contract != ACCL_HARD_V5
        ):
            raise ValueError("static-DAG criticality requires the ACCL hard contract")
        if (
            self.retention_contract != ACCL_HARD_V5
            and self.criticality_source != "none"
        ):
            object.__setattr__(self, "criticality_source", "none")

    @property
    def action_enabled(self) -> bool:
        return (
            self.retention_contract == ACCL_HARD_V5 and self.action_fence_attempts == 1
        )

    @property
    def matrix_arm(self) -> bool:
        return (
            self.name in BASELINE_MATRIX_MODE_NAMES
            or self.name in DEVELOPMENT_ONLY_MODE_NAMES
        )

    @property
    def arm_key(self) -> str:
        return {
            "accl-v5-action-c768": "accl_v5_action_c768",
            "accl-v5-adaptive-headroom-c768": ("accl_v5_adaptive_headroom_c768"),
            BOUNDED_REPAIR_MODE: (
                "accl_v5_adaptive_headroom_off_critical_non_confirmed_c768"
            ),
            DEPENDENCY_LIFECYCLE_MODE: (
                "accl_v5_adaptive_headroom_dependency_lifecycle_c768"
            ),
            RANKED_FALLBACK_MODE: (
                "accl_v5_adaptive_headroom_ranked_fallback_c768"
            ),
            "accl-v5-adaptive-headroom-criticality-blind-c768": (
                "accl_v5_adaptive_headroom_criticality_blind_c768"
            ),
            CAPACITY_MATCHED_MODE: (
                "accl_v5_adaptive_headroom_criticality_capacity_matched_c768"
            ),
            "fixed-observe-c768": "fixed_observe_c768",
            "continuum-v6-c768": "continuum_v6_c768",
            "continuum-v6-adaptive-c768": "continuum_v6_adaptive_c768",
            "accl-v5-static-dag-c768": "accl_v5_static_dag_c768",
            "leases-off-vllm-equivalent": "leases_off_vllm_equivalent",
        }.get(self.name, self.name)

    @property
    def hard_retention_enabled(self) -> bool:
        return self.retention_contract in {ACCL_HARD_V5, FIXED_HARD_OBSERVE}

    @property
    def program_priority_enabled(self) -> bool:
        return self.matrix_arm and self.retention_contract != NO_LEASE_VLLM_EQUIVALENT

    @property
    def online_value_enabled(self) -> bool:
        return (
            self.retention_contract == ACCL_HARD_V5
            and self.criticality_source == "online"
        )

    @property
    def static_dag_criticality_enabled(self) -> bool:
        return (
            self.retention_contract == ACCL_HARD_V5
            and self.criticality_source == "static_dag"
        )

    @property
    def criticality_enabled(self) -> bool:
        return self.online_value_enabled or self.static_dag_criticality_enabled

    @property
    def adaptive_continuum_enabled(self) -> bool:
        return self.continuum_ttl_strategy == "paper_adaptive_ecdf"


LEGACY_MODE = ExperimentMode(
    name="legacy-synthetic",
    run_id=RUN_ID,
    phase=PHASE,
    policy=POLICY,
    action_fence_attempts=ACTION_FENCE_ATTEMPTS,
    synthetic_pressure=True,
)
EXPERIMENT_MODES = {
    "natural-observe": ExperimentMode(
        name="natural-observe",
        run_id="p4z_20260805_qwen3_8b_single_4090_odr_natural_observe_v1",
        phase="p4z-odr-natural-observe-v1",
        policy="selective_episode_v5",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
    ),
    "v5-action": ExperimentMode(
        name="v5-action",
        run_id="p4z_20260805_qwen3_8b_single_4090_odr_v5_action_v1",
        phase="p4z-odr-v5-action-v1",
        policy="selective_episode_v5",
        action_fence_attempts=1,
    ),
    "v4-action": ExperimentMode(
        name="v4-action",
        run_id="p4z_20260805_qwen3_8b_single_4090_odr_v4_action_v1",
        phase="p4z-odr-v4-action-v1",
        policy="selective_episode_v4",
        action_fence_attempts=1,
    ),
    "natural-observe-c768": ExperimentMode(
        name="natural-observe-c768",
        run_id=("p4z_20260806_qwen3_8b_single_4090_odr_natural_observe_c768_v2"),
        phase="p4z-odr-natural-observe-c768-v2",
        policy="selective_episode_v5",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
    ),
    "v5-action-c768": ExperimentMode(
        name="v5-action-c768",
        run_id="p4z_20260806_qwen3_8b_single_4090_odr_v5_action_c768_v2",
        phase="p4z-odr-v5-action-c768-v2",
        policy="selective_episode_v5",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
    ),
    "v4-action-c768": ExperimentMode(
        name="v4-action-c768",
        run_id="p4z_20260806_qwen3_8b_single_4090_odr_v4_action_c768_v2",
        phase="p4z-odr-v4-action-c768-v2",
        policy="selective_episode_v4",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
    ),
    "accl-v5-action-c768": ExperimentMode(
        name="accl-v5-action-c768",
        run_id="p4z_20260806_qwen3_8b_baseline_accl_v5_action_c768_v4",
        phase="p4z-baseline-accl-v5-action-c768-v4",
        policy="selective_episode_v5",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
    ),
    "accl-v5-adaptive-headroom-c768": ExperimentMode(
        name="accl-v5-adaptive-headroom-c768",
        run_id=("p4z_20260806_qwen3_8b_development_accl_v5_adaptive_headroom_c768_d2"),
        phase="p4z-development-accl-v5-adaptive-headroom-c768-d2",
        policy="selective_episode_v5_adaptive_headroom",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
    ),
    BOUNDED_REPAIR_MODE: ExperimentMode(
        name=BOUNDED_REPAIR_MODE,
        run_id="accl_bounded_headroom_repair_c768_v1",
        phase="accl-bounded-headroom-repair-c768-v1",
        policy="selective_episode_v5_adaptive_headroom",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
        adaptive_headroom_off_critical_non_confirmed_only=True,
    ),
    DEPENDENCY_LIFECYCLE_MODE: ExperimentMode(
        name=DEPENDENCY_LIFECYCLE_MODE,
        run_id="accl_dependency_lifecycle_c768_m1_v1",
        phase="accl-dependency-lifecycle-c768-m1-v1",
        policy="selective_episode_v5_adaptive_headroom",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
        dependency_lifecycle_enabled=True,
    ),
    RANKED_FALLBACK_MODE: ExperimentMode(
        name=RANKED_FALLBACK_MODE,
        run_id="p4af_placeholder_accl_ranked_fallback_c768_v1",
        phase="p4af-placeholder-accl-ranked-fallback-c768-v1",
        policy="selective_episode_v5_adaptive_headroom",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
        hard_admission_overlimit_policy=(
            HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
        ),
    ),
    "accl-v5-adaptive-headroom-criticality-blind-c768": ExperimentMode(
        name="accl-v5-adaptive-headroom-criticality-blind-c768",
        run_id="p4ab_placeholder_accl_criticality_blind_c768_v1",
        phase="p4ab-placeholder-accl-criticality-blind-c768-v1",
        policy="selective_episode_v5_adaptive_headroom_criticality_blind",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
    ),
    "accl-v5-static-dag-c768": ExperimentMode(
        name="accl-v5-static-dag-c768",
        run_id="p4ae_placeholder_accl_static_dag_c768_v1",
        phase="p4ae-placeholder-accl-static-dag-c768-v1",
        policy="selective_episode_v5_adaptive_headroom",
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
        criticality_source="static_dag",
    ),
    CAPACITY_MATCHED_MODE: ExperimentMode(
        name=CAPACITY_MATCHED_MODE,
        run_id="p4ac_placeholder_accl_capacity_matched_c768_v1",
        phase="p4ac-placeholder-accl-capacity-matched-c768-v1",
        policy=CAPACITY_MATCHED_POLICY,
        action_fence_attempts=1,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=ACCL_HARD_V5,
        adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
    ),
    "fixed-observe-c768": ExperimentMode(
        name="fixed-observe-c768",
        run_id="p4z_20260806_qwen3_8b_baseline_fixed_observe_c768_v4",
        phase="p4z-baseline-fixed-observe-c768-v4",
        policy="observe_only",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=FIXED_HARD_OBSERVE,
    ),
    "continuum-v6-c768": ExperimentMode(
        name="continuum-v6-c768",
        run_id="p4z_20260806_qwen3_8b_baseline_continuum_v6_c768_v4",
        phase="p4z-baseline-continuum-v6-c768-v4",
        policy="observe_only",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=CONTINUUM_SOFT_V6,
    ),
    "continuum-v6-adaptive-c768": ExperimentMode(
        name="continuum-v6-adaptive-c768",
        run_id="p4ab_placeholder_continuum_adaptive_c768_v1",
        phase="p4ab-placeholder-continuum-adaptive-c768-v1",
        policy="observe_only",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=CONTINUUM_SOFT_V6,
        continuum_ttl_strategy="paper_adaptive_ecdf",
    ),
    "leases-off-vllm-equivalent": ExperimentMode(
        name="leases-off-vllm-equivalent",
        run_id="p4ae_placeholder_leases_off_vllm_equivalent_v1",
        phase="p4ae-placeholder-leases-off-vllm-equivalent-v1",
        policy="observe_only",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=NO_LEASE_VLLM_EQUIVALENT,
        criticality_source="none",
    ),
}

TASK_SPECS = (
    {
        "task_id": "grid-long-duration",
        "task": (
            "Use an equal-budget probe of exactly three candidates in this order: "
            "flow batteries, lithium-ion batteries, and sodium-ion batteries. "
            "Then select only the strongest one for an 8-12 hour grid-storage "
            "deployment prioritizing low fire risk, long cycle life, and project "
            "economics. Dispatch all three ConductResearch calls together."
        ),
        "rank_terms": {
            "long": 3.0,
            "duration": 2.0,
            "cycle": 2.0,
            "fire": 3.0,
            "risk": 1.0,
            "economics": 2.0,
            "cost": 1.0,
        },
        "candidate_phrases": (
            "flow batteries",
            "lithium-ion batteries",
            "sodium-ion batteries",
        ),
        "candidate_doc_ids": (
            "flow-2024",
            "li-ion-2024",
            "sodium-2024",
        ),
    },
    {
        "task_id": "semiconductor-leading-edge",
        "task": (
            "Use an equal-budget probe of exactly three candidates in this order: "
            "China, the United States, and the European Union. Then select only "
            "the strongest one for a semiconductor strategy focused on leading-"
            "edge tool constraints, upstream equipment and materials, supply-chain "
            "resilience, and implementation risk. Dispatch all three "
            "ConductResearch calls together."
        ),
        "rank_terms": {
            "leading": 3.0,
            "tools": 3.0,
            "constraints": 2.0,
            "upstream": 2.0,
            "equipment": 2.0,
            "materials": 2.0,
            "implementation": 1.0,
            "delays": 1.0,
        },
        "candidate_phrases": (
            "China",
            "United States",
            "European Union",
        ),
        "candidate_doc_ids": (
            "policy-cn-2025",
            "policy-us-2025",
            "policy-eu-2025",
        ),
    },
)


def configure_workload_profile(profile: str) -> None:
    """Install one frozen workload profile before manifest or cell execution."""

    global ARRIVAL_TRACE_PATH
    global BASELINE_ARRIVAL_TRACE_SHA256
    global BASELINE_ARM_ROLES
    global BASELINE_BASELINE_ARM_KEYS
    global BASELINE_BOOTSTRAP_SEED
    global BASELINE_CANDIDATE_ARM_KEY
    global BASELINE_CRITICALITY_TREATMENT_ROLE
    global BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION
    global BASELINE_EXPOSURE_REQUIREMENTS
    global BASELINE_MATRIX_CLAIM_BOUNDARY
    global BASELINE_MATRIX_ID
    global BASELINE_MATRIX_MODE_NAMES
    global BASELINE_MATRIX_ORDERS
    global BASELINE_MATRIX_SCHEMA
    global BASELINE_PLANNED_REPEAT_COUNT
    global BASELINE_RUNTIME_USABLE_BLOCKS
    global BASELINE_SERVER_LAUNCH_CONTRACT
    global BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE
    global BASELINE_SUMMARY_SCHEMA_VERSION
    global BARRIER_TIMEOUT_S
    global BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH
    global BRANCHES_PER_WORKFLOW
    global CONTINUUM_ADAPTIVE_CALIBRATION_PATH
    global DEVELOPMENT_ONLY_MODE_NAMES
    global FROZEN_MCP_SCRIPT_PATH
    global FROZEN_MCP_SEARCH_SCORER_VERSION
    global FROZEN_MCP_SNAPSHOT_ID
    global PRESSURE_TIMEOUT_S
    global SUPERVISOR_ORCHESTRATION_CONTRACT
    global TASK_SPECS
    global TOPK_SUPERVISOR_SUFFIX
    global WORKLOAD_CONFIG_SOURCE_PATH
    global WORKLOAD_PROFILE

    if profile == WORKLOAD_PROFILE:
        return
    if profile == "p4aa-three-workflow-prospective-v1":
        from ml_ttl import p4aa_prospective_workload as p4aa

        WORKLOAD_PROFILE = p4aa.PROFILE_ID
        BRANCHES_PER_WORKFLOW = 3
        TOPK_SUPERVISOR_SUFFIX = _topk_supervisor_suffix(BRANCHES_PER_WORKFLOW)
        WORKLOAD_CONFIG_SOURCE_PATH = Path(p4aa.__file__).resolve()
        ARRIVAL_TRACE_PATH = p4aa.ARRIVAL_TRACE_PATH
        TASK_SPECS = p4aa.TASK_SPECS
        BASELINE_MATRIX_SCHEMA = p4aa.MATRIX_SCHEMA
        BASELINE_MATRIX_ID = p4aa.MATRIX_ID
        BASELINE_MATRIX_MODE_NAMES = (p4aa.CANDIDATE_MODE, *p4aa.BASELINE_MODES)
        BASELINE_MATRIX_ORDERS = p4aa.ORDERS
        BASELINE_PLANNED_REPEAT_COUNT = p4aa.PLANNED_REPEAT_COUNT
        BASELINE_BOOTSTRAP_SEED = p4aa.BOOTSTRAP_SEED
        BASELINE_ARRIVAL_TRACE_SHA256 = p4v._sha256(ARRIVAL_TRACE_PATH)
        BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH = False
        BASELINE_MATRIX_CLAIM_BOUNDARY = p4aa.CLAIM_BOUNDARY
        BASELINE_EXPOSURE_REQUIREMENTS = tuple(p4aa.EXPOSURE_REQUIREMENTS)
        BASELINE_ARM_ROLES = None
        BASELINE_CRITICALITY_TREATMENT_ROLE = None
        BASELINE_SUMMARY_SCHEMA_VERSION = None
        BASELINE_CANDIDATE_ARM_KEY = "accl_v5_adaptive_headroom_c768"
        BASELINE_BASELINE_ARM_KEYS = ("fixed_observe_c768", "continuum_v6_c768")
        BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION = None
        BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE = 512
        BASELINE_RUNTIME_USABLE_BLOCKS = 511
        BASELINE_SERVER_LAUNCH_CONTRACT = {
            **BASELINE_SERVER_LAUNCH_CONTRACT,
            "num_gpu_blocks_override": 512,
        }
        PRESSURE_TIMEOUT_S = 90.0
        BARRIER_TIMEOUT_S = 60.0
        FROZEN_MCP_SCRIPT_PATH = p4v.FROZEN_MCP_PATH
        FROZEN_MCP_SNAPSHOT_ID = "odr-canary-20260803-v2"
        FROZEN_MCP_SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
        CONTINUUM_ADAPTIVE_CALIBRATION_PATH = None
        SUPERVISOR_ORCHESTRATION_CONTRACT = None
        DEVELOPMENT_ONLY_MODE_NAMES = frozenset()
        EXPERIMENT_MODES[p4aa.CANDIDATE_MODE] = ExperimentMode(
            name=p4aa.CANDIDATE_MODE,
            run_id="p4aa_20260806_qwen3_8b_accl_adaptive_c768_v1",
            phase="p4aa-prospective-accl-adaptive-c768-v1",
            policy="selective_episode_v5_adaptive_headroom",
            action_fence_attempts=1,
            compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
            retention_contract=ACCL_HARD_V5,
            adaptive_headroom_max_extra_leases=ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
            adaptive_headroom_max_extra_blocks=ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
        )
        EXPERIMENT_MODES["fixed-observe-c768"] = ExperimentMode(
            name="fixed-observe-c768",
            run_id="p4aa_20260806_qwen3_8b_fixed_c768_v1",
            phase="p4aa-prospective-fixed-c768-v1",
            policy="observe_only",
            action_fence_attempts=ACTION_FENCE_ATTEMPTS,
            compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
            retention_contract=FIXED_HARD_OBSERVE,
        )
        EXPERIMENT_MODES["continuum-v6-c768"] = ExperimentMode(
            name="continuum-v6-c768",
            run_id="p4aa_20260806_qwen3_8b_continuum_c768_v1",
            phase="p4aa-prospective-continuum-c768-v1",
            policy="observe_only",
            action_fence_attempts=ACTION_FENCE_ATTEMPTS,
            compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
            retention_contract=CONTINUUM_SOFT_V6,
        )
        return

    from ml_ttl import p4ab_branching_pressure_workload as p4ab_workload
    from ml_ttl import p4ad_branching_exposure_workload as p4ad_workload
    from ml_ttl import p4ae_five_arm_workload as p4ae_workload

    if profile in p4ae_workload.PROFILE_IDS.values():
        p4ab = p4ae_workload
        run_family = "p4ae"
        run_date = "20260809"
    elif profile in p4ad_workload.PROFILE_IDS.values():
        p4ab = p4ad_workload
        run_family = "p4ad"
        run_date = "20260809"
    else:
        p4ab = p4ab_workload
        run_family = "p4ab"
        run_date = "20260807"

    level = p4ab.pressure_level(profile)
    capacity = p4ab.CAPACITY_BLOCKS[level]
    capacity_label = f"c{capacity}"
    WORKLOAD_PROFILE = profile
    BRANCHES_PER_WORKFLOW = int(getattr(p4ab, "BRANCHES_PER_WORKFLOW", 3))
    TOPK_SUPERVISOR_SUFFIX = _topk_supervisor_suffix(BRANCHES_PER_WORKFLOW)
    WORKLOAD_CONFIG_SOURCE_PATH = Path(p4ab.__file__).resolve()
    ARRIVAL_TRACE_PATH = p4ab.ARRIVAL_TRACE_PATH
    TASK_SPECS = p4ab.TASK_SPECS
    BASELINE_MATRIX_SCHEMA = p4ab.MATRIX_SCHEMA
    BASELINE_MATRIX_ID = p4ab.MATRIX_IDS[level]
    BASELINE_MATRIX_MODE_NAMES = (p4ab.AWARE_MODE, *p4ab.BASELINE_MODES)
    BASELINE_MATRIX_ORDERS = p4ab.ORDERS
    BASELINE_PLANNED_REPEAT_COUNT = p4ab.PLANNED_REPEAT_COUNT
    BASELINE_BOOTSTRAP_SEED = p4ab.BOOTSTRAP_SEEDS[level]
    BASELINE_ARRIVAL_TRACE_SHA256 = p4v._sha256(ARRIVAL_TRACE_PATH)
    BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH = False
    BASELINE_MATRIX_CLAIM_BOUNDARY = p4ab.CLAIM_BOUNDARY
    BASELINE_EXPOSURE_REQUIREMENTS = tuple(p4ab.EXPOSURE_REQUIREMENTS)
    BASELINE_ARM_ROLES = (
        dict(p4ab.ARM_ROLES) if hasattr(p4ab, "ARM_ROLES") else None
    )
    BASELINE_CRITICALITY_TREATMENT_ROLE = getattr(
        p4ab, "CRITICALITY_TREATMENT_ROLE", None
    )
    BASELINE_SUMMARY_SCHEMA_VERSION = getattr(
        p4ab, "SUMMARY_SCHEMA_VERSION", None
    )
    BASELINE_CANDIDATE_ARM_KEY = "accl_v5_adaptive_headroom_c768"
    BASELINE_BASELINE_ARM_KEYS = (
        tuple(BASELINE_ARM_ROLES.values())[1:]
        if BASELINE_ARM_ROLES is not None
        else (
            "accl_v5_adaptive_headroom_criticality_blind_c768",
            "fixed_observe_c768",
            "continuum_v6_adaptive_c768",
        )
    )
    BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION = None
    BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE = capacity
    BASELINE_RUNTIME_USABLE_BLOCKS = p4ab.USABLE_BLOCKS[level]
    BASELINE_SERVER_LAUNCH_CONTRACT = {
        **BASELINE_SERVER_LAUNCH_CONTRACT,
        "num_gpu_blocks_override": capacity,
    }
    PRESSURE_TIMEOUT_S = p4ab.WORKFLOW_DEADLINE_S
    BARRIER_TIMEOUT_S = (
        p4ab.WORKFLOW_DEADLINE_S if run_family == "p4ae" else 60.0
    )
    FROZEN_MCP_SCRIPT_PATH = p4ab.FROZEN_MCP_SCRIPT_PATH
    FROZEN_MCP_SNAPSHOT_ID = p4ab.FROZEN_MCP_SNAPSHOT_ID
    FROZEN_MCP_SEARCH_SCORER_VERSION = p4ab.FROZEN_MCP_SEARCH_SCORER_VERSION
    CONTINUUM_ADAPTIVE_CALIBRATION_PATH = p4ab.CONTINUUM_CALIBRATION_PATH
    SUPERVISOR_ORCHESTRATION_CONTRACT = dict(
        p4ab.SUPERVISOR_ORCHESTRATION_CONTRACT
    )
    DEVELOPMENT_ONLY_MODE_NAMES = frozenset({CAPACITY_MATCHED_MODE})

    common_accl = {
        "action_fence_attempts": 1,
        "compression_max_tokens": REMEDIATION_COMPRESSION_MAX_TOKENS,
        "retention_contract": ACCL_HARD_V5,
        "adaptive_headroom_max_extra_leases": ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES,
        "adaptive_headroom_max_extra_blocks": ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS,
    }
    if run_family == "p4ae":
        DEVELOPMENT_ONLY_MODE_NAMES = frozenset()
        EXPERIMENT_MODES[p4ab.AWARE_MODE] = ExperimentMode(
            name=p4ab.AWARE_MODE,
            run_id=f"p4ae_{run_date}_qwen3_8b_accl_online_{capacity_label}_v1",
            phase=f"p4ae-accl-online-{capacity_label}-v1",
            policy="selective_episode_v5_adaptive_headroom",
            criticality_source="online",
            **common_accl,
        )
        EXPERIMENT_MODES[p4ab.STATIC_DAG_MODE] = ExperimentMode(
            name=p4ab.STATIC_DAG_MODE,
            run_id=f"p4ae_{run_date}_qwen3_8b_static_dag_{capacity_label}_v1",
            phase=f"p4ae-static-dag-{capacity_label}-v1",
            policy="selective_episode_v5_adaptive_headroom",
            criticality_source="static_dag",
            **common_accl,
        )
        EXPERIMENT_MODES[p4ab.BLIND_MODE] = ExperimentMode(
            name=p4ab.BLIND_MODE,
            run_id=(
                f"p4ae_{run_date}_qwen3_8b_capacity_matched_blind_"
                f"{capacity_label}_v1"
            ),
            phase=f"p4ae-capacity-matched-blind-{capacity_label}-v1",
            policy=CAPACITY_MATCHED_POLICY,
            criticality_source="online",
            **common_accl,
        )
        EXPERIMENT_MODES[p4ab.CONTINUUM_MODE] = ExperimentMode(
            name=p4ab.CONTINUUM_MODE,
            run_id=(
                f"p4ae_{run_date}_qwen3_8b_continuum_adaptive_"
                f"{capacity_label}_v1"
            ),
            phase=f"p4ae-continuum-adaptive-{capacity_label}-v1",
            policy="observe_only",
            action_fence_attempts=ACTION_FENCE_ATTEMPTS,
            compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
            retention_contract=CONTINUUM_SOFT_V6,
            continuum_ttl_strategy="paper_adaptive_ecdf",
            criticality_source="none",
        )
        EXPERIMENT_MODES[p4ab.LEASES_OFF_MODE] = ExperimentMode(
            name=p4ab.LEASES_OFF_MODE,
            run_id=(
                f"p4ae_{run_date}_qwen3_8b_leases_off_"
                f"{capacity_label}_v1"
            ),
            phase=f"p4ae-leases-off-{capacity_label}-v1",
            policy="observe_only",
            action_fence_attempts=ACTION_FENCE_ATTEMPTS,
            compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
            retention_contract=NO_LEASE_VLLM_EQUIVALENT,
            criticality_source="none",
        )
        return

    EXPERIMENT_MODES[p4ab.AWARE_MODE] = ExperimentMode(
        name=p4ab.AWARE_MODE,
        run_id=(
            f"{run_family}_{run_date}_qwen3_8b_accl_aware_{capacity_label}_v1"
        ),
        phase=f"{run_family}-accl-aware-{capacity_label}-v1",
        policy="selective_episode_v5_adaptive_headroom",
        **common_accl,
    )
    EXPERIMENT_MODES[p4ab.BLIND_MODE] = ExperimentMode(
        name=p4ab.BLIND_MODE,
        run_id=(
            f"{run_family}_{run_date}_qwen3_8b_accl_blind_{capacity_label}_v1"
        ),
        phase=f"{run_family}-accl-criticality-blind-{capacity_label}-v1",
        policy=(
            "selective_episode_v5_adaptive_headroom_criticality_blind_"
            "deficit_matched"
        ),
        **common_accl,
    )
    EXPERIMENT_MODES[CAPACITY_MATCHED_MODE] = ExperimentMode(
        name=CAPACITY_MATCHED_MODE,
        run_id=(
            f"{run_family}_{run_date}_qwen3_8b_capacity_matched_"
            f"{capacity_label}_v1"
        ),
        phase=f"{run_family}-criticality-capacity-matched-{capacity_label}-v1",
        policy=CAPACITY_MATCHED_POLICY,
        **common_accl,
    )
    EXPERIMENT_MODES[p4ab.FIXED_MODE] = ExperimentMode(
        name=p4ab.FIXED_MODE,
        run_id=f"{run_family}_{run_date}_qwen3_8b_fixed_{capacity_label}_v1",
        phase=f"{run_family}-fixed-{capacity_label}-v1",
        policy="observe_only",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=FIXED_HARD_OBSERVE,
    )
    EXPERIMENT_MODES[p4ab.CONTINUUM_MODE] = ExperimentMode(
        name=p4ab.CONTINUUM_MODE,
        run_id=(
            f"{run_family}_{run_date}_qwen3_8b_continuum_adaptive_"
            f"{capacity_label}_v1"
        ),
        phase=f"{run_family}-continuum-adaptive-{capacity_label}-v1",
        policy="observe_only",
        action_fence_attempts=ACTION_FENCE_ATTEMPTS,
        compression_max_tokens=REMEDIATION_COMPRESSION_MAX_TOKENS,
        retention_contract=CONTINUUM_SOFT_V6,
        continuum_ttl_strategy="paper_adaptive_ecdf",
    )


def load_arrival_trace(path: Path | None = None) -> dict[str, Any]:
    path = ARRIVAL_TRACE_PATH if path is None else path
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("arrival trace must be a JSON object")
    expected_task_ids = [str(task["task_id"]) for task in TASK_SPECS]
    arrivals = list(payload.get("arrivals") or ())
    checks = {
        "schema": payload.get("schema_version") == "ml_ttl_p4z_odr_arrival_trace_v1",
        "time_unit": payload.get("time_unit") == "ms",
        "clock_origin": payload.get("clock_origin") == "session_start_mono",
        "dispatch_mode": payload.get("dispatch_mode") == "open_loop",
        "tie_break": payload.get("tie_break") == "arrival_index",
        "seed": payload.get("seed") == SEED,
        "model": payload.get("model") == "Qwen3-8B",
        "tokenizer": payload.get("tokenizer") == "Qwen3-8B",
        "researcher_cap": payload.get("researcher_max_tokens") == RESEARCHER_MAX_TOKENS,
        "corpus": payload.get("frozen_mcp_snapshot_id") == FROZEN_MCP_SNAPSHOT_ID,
        "task_specs_sha256": payload.get("task_specs_sha256")
        == _sha256_json(list(TASK_SPECS)),
        "odr_commit": payload.get("odr_commit") == p4v.ODR_COMMIT,
        "frozen_mcp_script_sha256": payload.get("frozen_mcp_script_sha256")
        == p4v._sha256(FROZEN_MCP_SCRIPT_PATH),
        "arrival_count": len(arrivals) == len(TASK_SPECS),
        "arrival_indices": [row.get("arrival_index") for row in arrivals]
        == list(range(len(arrivals))),
        "task_ids": [str(row.get("task_id") or "") for row in arrivals]
        == expected_task_ids,
        "offsets": all(
            isinstance(row.get("offset_ms"), (int, float))
            and not isinstance(row.get("offset_ms"), bool)
            and math.isfinite(float(row["offset_ms"]))
            and float(row["offset_ms"]) >= 0.0
            for row in arrivals
        ),
    }
    offsets = [float(row.get("offset_ms", -1.0)) for row in arrivals]
    checks["ordered"] = offsets == sorted(offsets)
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"arrival trace contract failed: {failed}")
    return {
        **payload,
        "source_path": str(path.resolve()),
        "sha256": p4v._sha256(path),
        "arrivals": [
            {
                "arrival_index": int(row["arrival_index"]),
                "offset_ms": float(row["offset_ms"]),
                "task_id": str(row["task_id"]),
            }
            for row in arrivals
        ],
    }


ONLINE_SIGNAL_FIELDS = {
    "source",
    "scorer_version",
    "scorer_sha256",
    "planner_rank",
    "search_top_score",
    "search_margin",
    "topic_objective_overlap",
    "critical_probability_proxy",
    "prefix_benefit_ms",
    "expected_critical_loss_ms",
    "signal_frozen_mono",
}

_ACTIVE_COORDINATOR: contextvars.ContextVar[WorkflowCoordinator | None] = (
    contextvars.ContextVar("p4z_active_coordinator", default=None)
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def branch_program_id(workflow_id: str, topic: str) -> str:
    branch = hashlib.sha256(topic.encode()).hexdigest()[:12]
    return f"{workflow_id}:branch:{branch}"


def _planner_rank(topic: str, candidate_phrases: tuple[str, ...]) -> int:
    topic_tokens = _tokens(topic)
    matches = [
        index
        for index, phrase in enumerate(candidate_phrases)
        if _tokens(phrase) <= topic_tokens
    ]
    if len(matches) != 1:
        raise ValueError(
            "research topic must identify exactly one frozen candidate: "
            f"topic={topic!r}, matches={matches}"
        )
    return matches[0]


def prefix_benefit_ms(prompt_tokens: int) -> float:
    """Interpolate the same-model P4y prefix recomputation calibration."""

    blocks = max(1.0, float(prompt_tokens // 16))
    anchors = (
        (32.0, 39.229278),
        (64.0, 88.360409),
        (128.0, 185.354940),
    )
    if blocks <= anchors[1][0]:
        left, right = anchors[0], anchors[1]
    else:
        left, right = anchors[1], anchors[2]
    slope = (right[1] - left[1]) / (right[0] - left[0])
    return max(0.0, left[1] + slope * (blocks - left[0]))


def adaptive_continuum_tool_name(node: str, turn_index: int) -> str:
    """Map a pending continuation to the protocol tool whose gap TTL covers."""

    if node == "researcher":
        sequence = (*RESEARCHER_TOOL_SEQUENCE, "think_tool")
        return sequence[min(max(0, turn_index), len(sequence) - 1)]
    if node in {"research_supervisor", "supervisor"}:
        sequence = ("think_tool", "ConductResearch", "ResearchComplete")
        return sequence[min(max(0, turn_index), len(sequence) - 1)]
    return node


def _parse_json_payload(content: Any) -> Any:
    if (
        isinstance(content, list)
        and content
        and all(
            isinstance(row, dict)
            and row.get("type") == "text"
            and isinstance(row.get("text"), str)
            for row in content
        )
    ):
        content = "".join(str(row["text"]) for row in content)
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        raise ValueError("tool payload must be JSON text or structured JSON")
    return json.loads(content)


def _search_features(payload: Any) -> tuple[float, float, str]:
    rows = _parse_json_payload(payload)
    if not isinstance(rows, list) or not rows:
        raise ValueError("frozen_search returned no ranked rows")
    scores = [float(row["score"]) for row in rows]
    top = scores[0]
    second = scores[1] if len(scores) > 1 else 0.0
    return top, top - second, str(rows[0]["doc_id"])


def _fetch_content(payload: Any) -> tuple[str, str]:
    row = _parse_json_payload(payload)
    if not isinstance(row, dict):
        raise ValueError("frozen_fetch returned a non-object payload")
    return str(row["doc_id"]), str(row["content"])


def freeze_online_signals(
    branches: list[dict[str, Any]],
    rank_terms: dict[str, float],
    *,
    top_k: int = TOP_K,
    signal_frozen_mono: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Freeze a pre-fetch probability proxy from search-only observations."""

    if not 0 < top_k < len(branches):
        raise ValueError("top_k must leave at least one branch pruned")
    if signal_frozen_mono is None:
        signal_frozen_mono = max(
            float(branch["search_observed_mono"]) for branch in branches
        )
    frozen_rows = []
    objective = set(rank_terms)
    for branch in branches:
        top, margin, doc_id = _search_features(branch["search_payload"])
        overlap = len(_tokens(str(branch["topic"])) & objective)
        planner_rank = int(branch["planner_rank"])
        raw_score = (
            top + 0.5 * margin + 0.25 * overlap + 0.75 * (len(branches) - planner_rank)
        )
        frozen_rows.append(
            {
                "program_id": str(branch["program_id"]),
                "planner_rank": planner_rank,
                "search_top_score": top,
                "search_margin": margin,
                "topic_objective_overlap": overlap,
                "top_doc_id": doc_id,
                "raw_score": raw_score,
                "observed_mono": float(branch["search_observed_mono"]),
            }
        )
    maximum = max(row["raw_score"] for row in frozen_rows)
    exponentials = [math.exp((row["raw_score"] - maximum) / 2.0) for row in frozen_rows]
    denominator = sum(exponentials)
    scorer_spec = {
        "version": SCORER_VERSION,
        "temperature": 2.0,
        "top_k": top_k,
        "features": [
            "planner_rank",
            "search_top_score",
            "search_margin",
            "topic_objective_overlap",
        ],
    }
    scorer_hash = _sha256_json(scorer_spec)
    result = {}
    for row, exponential in zip(frozen_rows, exponentials, strict=True):
        probability = min(0.999, top_k * exponential / denominator)
        result[row["program_id"]] = {
            "source": "pre_fetch_search_metadata",
            "scorer_version": SCORER_VERSION,
            "scorer_sha256": scorer_hash,
            "planner_rank": row["planner_rank"],
            "search_top_score": row["search_top_score"],
            "search_margin": row["search_margin"],
            "topic_objective_overlap": row["topic_objective_overlap"],
            "critical_probability_proxy": probability,
            "signal_frozen_mono": signal_frozen_mono,
        }
    return result


def select_top_k(
    branches: list[dict[str, Any]],
    rank_terms: dict[str, float],
    *,
    top_k: int = TOP_K,
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    """Apply the frozen post-fetch ranker that defines actual continuations."""

    scored = []
    for branch in branches:
        doc_id, content = _fetch_content(branch["fetch_payload"])
        content_tokens = _tokens(content)
        rubric_score = sum(
            weight for token, weight in rank_terms.items() if token in content_tokens
        )
        scored.append(
            {
                "program_id": str(branch["program_id"]),
                "doc_id": doc_id,
                "rubric_score": rubric_score,
                "tie_break": str(branch["program_id"]),
            }
        )
    ordered = sorted(
        scored,
        key=lambda row: (-float(row["rubric_score"]), str(row["tie_break"])),
    )
    selected = tuple(str(row["program_id"]) for row in ordered[:top_k])
    return selected, ordered


def topk_evidence_checks(
    branches: list[dict[str, Any]],
    ranking: list[dict[str, Any]],
    *,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    search_top_doc_ids = [
        str(branch.get("search_top_doc_id") or "") for branch in branches
    ]
    fetched_doc_ids = [str(branch.get("fetched_doc_id") or "") for branch in branches]
    cutoff_untied = len(ranking) > top_k and float(
        ranking[top_k - 1]["rubric_score"]
    ) > float(ranking[top_k]["rubric_score"])
    return {
        "search_top_doc_ids": search_top_doc_ids,
        "fetched_doc_ids": fetched_doc_ids,
        "fetch_matches_search_top1": bool(search_top_doc_ids)
        and fetched_doc_ids == search_top_doc_ids,
        "candidate_documents_unique": len(set(search_top_doc_ids))
        == len(search_top_doc_ids)
        and all(search_top_doc_ids),
        "topk_cutoff_untied": cutoff_untied,
    }


def _latest_tool_payload(state: dict[str, Any], tool_name: str) -> Any:
    for message in reversed(list(state.get("researcher_messages") or ())):
        if (
            getattr(message, "type", "") == "tool"
            and getattr(message, "name", None) == tool_name
        ):
            return getattr(message, "content", "")
    raise ValueError(f"probe stage did not produce {tool_name}")


def _latest_ai_tool_names(state: dict[str, Any]) -> list[str]:
    for message in reversed(list(state.get("researcher_messages") or ())):
        if getattr(message, "type", "") == "ai":
            return [str(row.get("name")) for row in message.tool_calls]
    return []


@dataclass
class PressureWindow:
    expected_programs: int
    issued: dict[str, float] = field(default_factory=dict)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    probe_observed: asyncio.Event = field(default_factory=asyncio.Event)
    trigger_mono: float | None = None
    probe_decision_mono: float | None = None
    probe_observed_mono: float | None = None

    def mark_fetch_issued(self, program_id: str, event_mono: float) -> None:
        self.issued.setdefault(program_id, event_mono)
        if len(self.issued) == self.expected_programs and not self.ready.is_set():
            self.trigger_mono = time.monotonic()
            self.ready.set()


def record_natural_target(
    pressure_window: PressureWindow,
    natural_capture: dict[str, Any],
    observation: dict[str, Any],
    decision_snapshot: dict[str, Any],
    *,
    observed_mono: float | None = None,
) -> None:
    probe = dict(observation["probe"])
    pressure_window.probe_decision_mono = float(probe["decision_time"])
    pressure_window.probe_observed_mono = (
        time.monotonic() if observed_mono is None else observed_mono
    )
    pressure_window.probe_observed.set()
    natural_capture.update(
        {
            "observation": observation,
            "decision_snapshot": decision_snapshot,
            "probe_decision_mono": pressure_window.probe_decision_mono,
            "probe_observed_mono": pressure_window.probe_observed_mono,
            "attempt_id": str(probe.get("attempt_id") or ""),
            "request_id": str(probe.get("request_id") or ""),
            "completed": True,
        }
    )


class WorkflowCoordinator:
    """Coordinate search-only signals and the later top-k branch decision."""

    def __init__(
        self,
        workflow_id: str,
        task_spec: dict[str, Any],
        expected_branches: int = BRANCHES_PER_WORKFLOW,
        top_k: int = TOP_K,
        start_mono: float | None = None,
    ) -> None:
        self.workflow_id = workflow_id
        self.task_spec = task_spec
        self.expected_branches = expected_branches
        self.top_k = top_k
        self.start_mono = time.monotonic() if start_mono is None else start_mono
        self.barrier_deadline_mono = self.start_mono + BARRIER_TIMEOUT_S
        self.lock = asyncio.Lock()
        self.search_ready = asyncio.Event()
        self.decision_ready = asyncio.Event()
        self.branches: dict[str, dict[str, Any]] = {}
        self.online_signals: dict[str, dict[str, Any]] = {}
        self.selected: tuple[str, ...] = ()
        self.ranking: list[dict[str, Any]] = []
        self.decision_mono: float | None = None
        self.tracker: TopKLeaseTracker | None = None
        self.protocol_errors: list[str] = []
        self.branch_execution_errors: list[dict[str, Any]] = []

    def barrier_remaining_s(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        remaining = self.barrier_deadline_mono - current
        if remaining <= 0.0:
            raise TimeoutError(
                f"workflow {self.workflow_id} crossed its absolute barrier deadline"
            )
        return remaining

    def set_dispatch_mono(self, dispatch_mono: float) -> None:
        self.start_mono = dispatch_mono
        self.barrier_deadline_mono = dispatch_mono + BARRIER_TIMEOUT_S

    async def wait_for_barrier(
        self,
        event: asyncio.Event,
        *,
        barrier_name: str,
    ) -> None:
        try:
            timeout = self.barrier_remaining_s()
            await asyncio.wait_for(
                event.wait(),
                timeout=timeout,
            )
        except TimeoutError:
            error = (
                f"workflow {self.workflow_id} timed out at {barrier_name} before "
                f"absolute deadline {self.barrier_deadline_mono}"
            )
            self.protocol_errors.append(error)
            raise TimeoutError(error) from None

    async def register(self, topic: str) -> str:
        program_id = branch_program_id(self.workflow_id, topic)
        try:
            planner_rank = _planner_rank(
                topic, tuple(self.task_spec["candidate_phrases"])
            )
        except ValueError as error:
            self.protocol_errors.append(str(error))
            raise
        async with self.lock:
            if program_id not in self.branches:
                if any(
                    int(branch["planner_rank"]) == planner_rank
                    for branch in self.branches.values()
                ):
                    error = f"duplicate frozen planner rank {planner_rank}"
                    self.protocol_errors.append(error)
                    raise RuntimeError(error)
                self.branches[program_id] = {
                    "program_id": program_id,
                    "topic": topic,
                    "planner_rank": planner_rank,
                    "tool_sequence": [],
                }
        return program_id

    async def search_barrier(self, program_id: str, payload: Any) -> None:
        async with self.lock:
            branch = self.branches[program_id]
            branch["search_payload"] = payload
            branch["search_observed_mono"] = time.monotonic()
            branch["search_top_doc_id"] = _search_features(payload)[2]
            branch["tool_sequence"].append("frozen_search")
            if (
                len([row for row in self.branches.values() if "search_payload" in row])
                == self.expected_branches
            ):
                signal_frozen_mono = time.monotonic()
                self.online_signals = freeze_online_signals(
                    list(self.branches.values()),
                    dict(self.task_spec["rank_terms"]),
                    top_k=self.top_k,
                    signal_frozen_mono=signal_frozen_mono,
                )
                self.search_ready.set()
        await self.wait_for_barrier(
            self.search_ready,
            barrier_name="search_ready",
        )

    async def record_think(self, program_id: str) -> None:
        async with self.lock:
            self.branches[program_id]["tool_sequence"].append("think_tool")

    async def fetch_barrier(self, program_id: str, payload: Any) -> bool:
        should_decide = False
        async with self.lock:
            branch = self.branches[program_id]
            branch["fetch_payload"] = payload
            branch["fetch_observed_mono"] = time.monotonic()
            branch["fetched_doc_id"] = _fetch_content(payload)[0]
            branch["tool_sequence"].append("frozen_fetch")
            fetch_count = len(
                [row for row in self.branches.values() if "fetch_payload" in row]
            )
            if (
                fetch_count == self.expected_branches
                and not self.decision_ready.is_set()
            ):
                self.decision_mono = time.monotonic()
                self.selected, self.ranking = select_top_k(
                    list(self.branches.values()),
                    dict(self.task_spec["rank_terms"]),
                    top_k=self.top_k,
                )
                should_decide = True
        if should_decide:
            if self.tracker is None:
                raise RuntimeError("top-k coordinator has no lease tracker")
            await self.tracker.apply_topk_decision(self)
            self.decision_ready.set()
        await self.wait_for_barrier(
            self.decision_ready,
            barrier_name="decision_ready",
        )
        return program_id in self.selected

    def signal_for(self, program_id: str) -> dict[str, Any]:
        if program_id not in self.online_signals:
            raise RuntimeError("online signal was not frozen before conditional lease")
        return dict(self.online_signals[program_id])

    def summary(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "task_id": self.task_spec["task_id"],
            "expected_branches": self.expected_branches,
            "top_k": self.top_k,
            "start_mono": self.start_mono,
            "barrier_deadline_mono": self.barrier_deadline_mono,
            "online_signals": self.online_signals,
            "selected_program_ids": list(self.selected),
            "ranking": self.ranking,
            "topk_evidence": topk_evidence_checks(
                list(self.branches.values()), self.ranking, top_k=self.top_k
            ),
            "decision_mono": self.decision_mono,
            "protocol_errors": list(self.protocol_errors),
            "branch_execution_errors": list(self.branch_execution_errors),
            "branches": [
                {
                    key: value
                    for key, value in branch.items()
                    if key not in {"search_payload", "fetch_payload"}
                }
                for branch in self.branches.values()
            ],
        }


def dependency_wait_contract(
    node: str,
    turn_index: int,
    barrier_deadline_mono: float,
) -> tuple[str | None, float | None]:
    """Map a workflow edge to scheduler-neutral dependency metadata."""

    if node in {"research_supervisor", "supervisor"} and turn_index == 1:
        return FANOUT_JOIN_PENDING, barrier_deadline_mono
    if node in {"research_supervisor", "supervisor", "researcher"}:
        return IMMEDIATE_CHILD_PENDING, None
    return None, None


def observed_dependency_wait_class(
    node: str,
    tool_names: list[str],
    *,
    terminal: bool,
    expected_branches: int = BRANCHES_PER_WORKFLOW,
) -> str | None:
    if terminal:
        return None
    conduct_count = tool_names.count("ConductResearch")
    if conduct_count:
        if (
            node not in {"research_supervisor", "supervisor"}
            or conduct_count != expected_branches
            or len(tool_names) != conduct_count
        ):
            raise RuntimeError(
                "ConductResearch fanout does not match the frozen DAG contract: "
                f"expected {expected_branches}, observed {tool_names}"
            )
        return FANOUT_JOIN_PENDING
    if tool_names:
        return IMMEDIATE_CHILD_PENDING
    return None


def dependency_wait_upper_bound_mono(
    wait_class: str | None,
    *,
    event_mono: float,
    barrier_deadline_mono: float | None,
) -> float | None:
    if wait_class == IMMEDIATE_CHILD_PENDING:
        return event_mono + ARRIVAL_CAP_MS / 1000.0
    if wait_class == FANOUT_JOIN_PENDING:
        if barrier_deadline_mono is None:
            raise ValueError("fanout join wait requires an absolute barrier deadline")
        return barrier_deadline_mono
    if wait_class is not None:
        raise ValueError(f"unsupported dependency wait class: {wait_class}")
    return None


def build_topk_kv_params(
    *,
    program_id: str,
    program_order: int,
    turn_index: int,
    continuing: bool,
    node: str,
    ttl_ms: float,
    prompt_tokens: int,
    trace_file: str,
    critical_weight: float,
    initial_latched: bool,
    online_signal: dict[str, Any] | None,
    ttl_decision: dict[str, Any] | None = None,
    dependency_wait_class: str | None = None,
    dependency_wait_deadline_mono: float | None = None,
    run_id: str = RUN_ID,
    phase: str = PHASE,
    policy: str = POLICY,
    action_fence_attempts: int = ACTION_FENCE_ATTEMPTS,
    retention_contract: str = ACCL_HARD_V5,
    program_priority_enabled: bool = False,
    adaptive_headroom_max_extra_leases: int = 0,
    adaptive_headroom_max_extra_blocks: int = 0,
    adaptive_headroom_off_critical_non_confirmed_only: bool = False,
    hard_admission_overlimit_policy: str = HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
) -> dict[str, Any]:
    if retention_contract not in RETENTION_CONTRACTS:
        raise ValueError(f"unsupported retention_contract: {retention_contract}")
    if (
        retention_contract
        in {
            FIXED_HARD_OBSERVE,
            CONTINUUM_SOFT_V6,
            NO_LEASE_VLLM_EQUIVALENT,
        }
        and policy != "observe_only"
    ):
        raise ValueError(f"{retention_contract} requires the observe_only policy")
    effective_program_order = (
        0 if retention_contract == NO_LEASE_VLLM_EQUIVALENT else program_order
    )
    effective_ttl_ms = 0.0 if retention_contract == NO_LEASE_VLLM_EQUIVALENT else ttl_ms
    params = p4v.build_online_kv_params(
        program_id=program_id,
        program_order=effective_program_order,
        turn_index=turn_index if continuing else 0,
        continuing=continuing,
        node=node,
        ttl_ms=effective_ttl_ms,
        prompt_tokens=prompt_tokens,
        trace_file=trace_file,
        run_id=run_id,
        phase=phase,
    )
    params.update(
        {
            "continuum_retention_contract": retention_contract,
            "continuum_program_priority_enabled": bool(program_priority_enabled),
            "continuum_hard_lease_arrival_max_ms": ARRIVAL_CAP_MS,
            "continuum_hard_lease_initial_continuation_state": (
                "critical_pending" if continuing else "unresolved"
            ),
            "continuum_hard_lease_initial_continuation_latched": (
                bool(initial_latched and continuing)
            ),
            "continuum_hard_lease_critical_path_weight": critical_weight,
            "continuum_hard_admission_policy": policy,
            "continuum_hard_admission_episode_min_attempts": (action_fence_attempts),
            "continuum_hard_admission_episode_min_blocked_ms": 0.0,
            "continuum_hard_admission_subset_limit": SUBSET_LIMIT,
            "continuum_hard_admission_overlimit_policy": (
                hard_admission_overlimit_policy
            ),
            "continuum_hard_admission_adaptive_headroom_max_extra_leases": (
                adaptive_headroom_max_extra_leases
            ),
            "continuum_hard_admission_adaptive_headroom_max_extra_blocks": (
                adaptive_headroom_max_extra_blocks
            ),
            (
                "continuum_hard_admission_adaptive_headroom_"
                "off_critical_non_confirmed_only"
            ): bool(adaptive_headroom_off_critical_non_confirmed_only),
            "offload_run_id": run_id,
            "offload_phase": phase,
            "offload_trace_id": (f"continuum:p4z:{program_id}:turn-{turn_index}"),
            "continuum_ttl_decision": {
                "source": (
                    "p4z_causal_online_value"
                    if retention_contract == ACCL_HARD_V5
                    else "p4z_frozen_topology_fixed_hard_observe"
                    if retention_contract == FIXED_HARD_OBSERVE
                    else "p4ae_leases_off_vllm_equivalent"
                    if retention_contract == NO_LEASE_VLLM_EQUIVALENT
                    else str(
                        (ttl_decision or {}).get(
                            "source",
                            "p4z_frozen_topology_continuum_v6_soft_ttl",
                        )
                    )
                ),
                "node": node,
                "online_signal": (
                    online_signal if retention_contract == ACCL_HARD_V5 else None
                ),
                "logical_ttl_source": (
                    (ttl_decision or {}).get(
                        "logical_ttl_source",
                        "frozen_p4z_supervisor_researcher_topology",
                    )
                ),
                "retention_contract": retention_contract,
                **dict(ttl_decision or {}),
            },
        }
    )
    if retention_contract != CONTINUUM_SOFT_V6 and dependency_wait_class is not None:
        params["continuum_hard_lease_dependency_wait_class"] = dependency_wait_class
    if (
        retention_contract != CONTINUUM_SOFT_V6
        and dependency_wait_deadline_mono is not None
    ):
        params["continuum_hard_lease_dependency_wait_deadline_mono"] = (
            dependency_wait_deadline_mono
        )
    if retention_contract == CONTINUUM_SOFT_V6:
        params.update(
            {
                "continuum_mode": "p4z_continuum_v6",
                "continuum_arrival_claim_enabled": True,
                "continuum_arrival_claim_max_ms": CONTINUUM_QUEUE_CLAIM_MS,
                "continuum_v6_mode_enabled": True,
                "continuum_program_priority_enabled": True,
                "continuum_hard_lease_enabled": False,
                "continuum_hard_lease_logical_ttl_ms": None,
                "continuum_hard_lease_event_time_enabled": False,
                "continuum_hard_lease_initial_continuation_state": "unresolved",
                "continuum_hard_lease_initial_continuation_latched": False,
                "continuum_hard_lease_critical_path_weight": 0.0,
                "continuum_hard_lease_dependency_wait_class": None,
                "continuum_hard_lease_dependency_wait_deadline_mono": None,
                "continuum_hard_admission_enabled": False,
                "continuum_hard_admission_policy": "observe_only",
                "continuum_hard_lease_scope": None,
                "kv_policy_scope": "ttl_only",
            }
        )
        for segment in params.get("kv_segments") or ():
            if segment.get("ttl_state") == "hard_leased":
                segment["ttl_state"] = "ttl_protected"
        for intent in params.get("kv_policy_intents") or ():
            if intent.get("action") == "keep_gpu_hard_leased":
                intent["action"] = "keep_gpu_protected"
        params["offload_trace_id"] = f"continuum:p4z-v6:{program_id}:turn-{turn_index}"
    elif retention_contract == NO_LEASE_VLLM_EQUIVALENT:
        params.update(
            {
                "continuum_mode": "p4ae_leases_off_vllm_equivalent",
                "continuum_program_order": 0,
                "continuum_ttl_ms": 0.0,
                "continuum_arrival_claim_enabled": False,
                "continuum_v6_mode_enabled": False,
                "continuum_program_priority_enabled": False,
                "continuum_hard_lease_enabled": False,
                "continuum_hard_lease_logical_ttl_ms": None,
                "continuum_hard_lease_event_time_enabled": False,
                "continuum_hard_lease_initial_continuation_state": "unresolved",
                "continuum_hard_lease_initial_continuation_latched": False,
                "continuum_hard_lease_critical_path_weight": 0.0,
                "continuum_hard_lease_dependency_wait_class": None,
                "continuum_hard_lease_dependency_wait_deadline_mono": None,
                "continuum_hard_admission_enabled": False,
                "continuum_hard_admission_policy": "observe_only",
                "continuum_hard_lease_scope": None,
                "kv_policy_scope": "ttl_only",
                "kv_policy_intents": [],
            }
        )
        for segment in params.get("kv_segments") or ():
            segment.update(
                {
                    "task_tier": "l1",
                    "ttl_state": "ttl_invalid",
                    "ttl_duration": 0.0,
                }
            )
        params["offload_trace_id"] = (
            f"continuum:p4ae-leases-off:{program_id}:turn-{turn_index}"
        )
    return params


def _request_telemetry(result: Any) -> dict[str, Any]:
    generation = result.generations[0]
    message = generation.message
    usage = dict(message.usage_metadata or {})
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    input_details = dict(usage.get("input_token_details") or {})
    cached_raw = input_details.get("cache_read")
    cached_tokens = None if cached_raw is None else int(cached_raw)
    if cached_tokens is not None and not 0 <= cached_tokens <= input_tokens:
        raise ValueError("cached prompt tokens must be within input token count")
    computed_tokens = None if cached_tokens is None else input_tokens - cached_tokens
    generation_info = dict(generation.generation_info or {})
    kv_telemetry = generation_info.get("kv_transfer_params")
    if kv_telemetry is None:
        kv_telemetry = dict(getattr(result, "llm_output", None) or {}).get(
            "kv_transfer_params"
        )
    kv_telemetry = dict(kv_telemetry or {})
    scheduler_add = kv_telemetry.get("continuum_scheduler_add_request_mono")
    scheduler_add_mono = (
        None
        if scheduler_add is None or float(scheduler_add) <= 0.0
        else float(scheduler_add)
    )
    queue_wait = kv_telemetry.get("continuum_queue_wait_ms")
    queue_wait_ms = None if queue_wait is None else float(queue_wait)
    ttft_raw = kv_telemetry.get("continuum_ttft_ms")
    first_token_raw = kv_telemetry.get("continuum_first_token_mono")
    last_token_raw = kv_telemetry.get("continuum_last_token_mono")
    ttft_ms = None if ttft_raw is None else float(ttft_raw)
    first_token_mono = None if first_token_raw is None else float(first_token_raw)
    last_token_mono = None if last_token_raw is None else float(last_token_raw)
    decode_ms = (
        None
        if first_token_mono is None or last_token_mono is None
        else (last_token_mono - first_token_mono) * 1000.0
    )
    if (ttft_ms is not None and (not math.isfinite(ttft_ms) or ttft_ms < 0.0)) or (
        decode_ms is not None and (not math.isfinite(decode_ms) or decode_ms < 0.0)
    ):
        raise ValueError("request timing telemetry must be finite and non-negative")
    tpot_ms = (
        decode_ms / (output_tokens - 1)
        if decode_ms is not None and output_tokens > 1
        else None
    )
    finish_reason = generation_info.get("finish_reason")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_prompt_tokens": cached_tokens,
        "computed_prompt_tokens": computed_tokens,
        "computed_prompt_tokens_source": (
            "usage.input_tokens_minus_input_token_details.cache_read"
            if computed_tokens is not None
            else None
        ),
        "scheduler_add_request_mono": scheduler_add_mono,
        "scheduler_request_id": kv_telemetry.get("continuum_scheduler_request_id"),
        "queue_wait_ms": queue_wait_ms,
        "admission_wait_ms": queue_wait_ms,
        "ttft_ms": ttft_ms,
        "first_token_mono": first_token_mono,
        "last_token_mono": last_token_mono,
        "decode_ms": decode_ms,
        "tpot_ms": tpot_ms,
        "kv_blocked_before_admission": (
            None
            if "continuum_kv_blocked_before_first_admission" not in kv_telemetry
            else bool(kv_telemetry["continuum_kv_blocked_before_first_admission"])
        ),
        "prior_kv_outcome": kv_telemetry.get("continuum_prior_kv_outcome"),
        "prior_kv_evicted": kv_telemetry.get("continuum_prior_kv_evicted"),
        "finish_reason": finish_reason,
        "failure": False,
        "truncated": finish_reason == "length",
        "response_kv_transfer_params": kv_telemetry,
    }


class TopKLeaseTracker(p4v.LeaseTracker):
    """Attach conditional expected-loss weights and exact state transitions."""

    def __init__(
        self,
        control: p4v.ControlClient,
        trace_file: Path,
        workflow_id: str,
        coordinator: WorkflowCoordinator,
        pressure_window: PressureWindow,
        *,
        request_prefix: str,
        mode: ExperimentMode = LEGACY_MODE,
        continuum_controller: Any | None = None,
        continuum_calibration: dict[str, Any] | None = None,
    ) -> None:
        self.mode = mode
        self.continuum_controller = continuum_controller
        self.continuum_calibration = dict(continuum_calibration or {})
        super().__init__(
            control,
            trace_file,
            workflow_id,
            run_id=mode.run_id,
            phase=mode.phase,
            request_prefix=request_prefix,
        )
        self.coordinator = coordinator
        self.pressure_window = pressure_window
        self.state_events: list[dict[str, Any]] = []
        self.pending_dependencies: dict[tuple[str, int], dict[str, Any]] = {}
        self._cleanup_lock = asyncio.Lock()
        self._cleanup_finalized = False
        coordinator.tracker = self

    async def prepare(
        self,
        model: Any,
        messages: list[Any],
        stop: list[str] | None,
        run_manager: Any,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(getattr(run_manager, "metadata", {}) or {})
        node = str(metadata.get("langgraph_node") or "unknown")
        if node in {"research_supervisor", "supervisor"}:
            program_id = f"{self.workflow_id}:supervisor"
            continuing = True
            ttl_ms = SUPERVISOR_TTL_MS
        elif node == "researcher":
            topic = next(
                (
                    p4v._message_content(message)
                    for message in messages
                    if getattr(message, "type", "") in {"human", "user"}
                ),
                "missing-research-topic",
            )
            program_id = branch_program_id(self.workflow_id, topic)
            continuing = True
            ttl_ms = RESEARCHER_TTL_MS
        else:
            marker = hashlib.sha256(
                f"{node}:{time.monotonic_ns()}".encode()
            ).hexdigest()[:12]
            program_id = f"{self.workflow_id}:single:{node}:{marker}"
            continuing = False
            ttl_ms = p4v.SINGLE_TTL_MS
        async with self.lock:
            self.sequence += 1
            sequence = self.sequence
            if program_id not in self.program_orders:
                self.program_orders[program_id] = len(self.program_orders)
            turn_index = self.program_turns.get(program_id, 0)
            self.program_turns[program_id] = turn_index + 1
            program_order = self.program_orders[program_id]
            consumes_dependency_key = (
                (program_id, turn_index)
                if (program_id, turn_index) in self.pending_dependencies
                else None
            )
            consumed_dependency = (
                dict(self.pending_dependencies[consumes_dependency_key])
                if consumes_dependency_key is not None
                else None
            )
            consumed_dependency_wait_class = (
                consumed_dependency.get("dependency_wait_class")
                if consumed_dependency is not None
                else None
            )
        prompt_kwargs = dict(kwargs)
        if stop is not None:
            prompt_kwargs["stop"] = stop
        prompt_tokens = await self._prompt_tokens(model, messages, prompt_kwargs)
        extra_body = dict(kwargs.get("extra_body") or {})
        effective_max_tokens = kwargs.get(
            "max_tokens", getattr(model, "max_tokens", None)
        )
        benefit_ms = prefix_benefit_ms(prompt_tokens)
        ttl_decision = None
        adaptive_history_update = None
        if self.mode.adaptive_continuum_enabled:
            if self.continuum_controller is None:
                raise RuntimeError("adaptive Continuum mode has no frozen controller")
            decision_mono = time.monotonic()
            prior_rows = [
                row
                for row in self.rows
                if row.get("program_id") == program_id
                and row.get("finish_mono") is not None
            ]
            if prior_rows:
                prior = max(prior_rows, key=lambda row: int(row["turn_index"]))
                observed_tools = list(prior.get("tool_names") or ())
                observed_tool = (
                    "ConductResearch"
                    if "ConductResearch" in observed_tools
                    else str(observed_tools[0])
                    if observed_tools
                    else adaptive_continuum_tool_name(
                        str(prior["node"]), int(prior["turn_index"])
                    )
                )
                observed_gap_ms = max(
                    0.0,
                    (decision_mono - float(prior["finish_mono"])) * 1000.0,
                )
                self.continuum_controller.observe_tool_duration(
                    observed_tool, observed_gap_ms
                )
                adaptive_history_update = {
                    "tool_name": observed_tool,
                    "duration_ms": observed_gap_ms,
                    "source_turn_index": int(prior["turn_index"]),
                }
            tool_name = adaptive_continuum_tool_name(node, turn_index)
            ttl_ms, raw_ttl_decision = self.continuum_controller.select_ttl_ms(
                tool_name=tool_name,
                prefill_reload_ms=benefit_ms,
                memoryfulness=1.0,
                natural_prefix_eviction_probability=1.0,
            )
            ttl_decision = {
                **raw_ttl_decision,
                "source": "paper_derived_continuum_adaptive_ecdf",
                "logical_ttl_source": "frozen_repaired_p4z_history_ecdf",
                "tool_name": tool_name,
                "calibration_sha256": self.continuum_calibration.get("sha256"),
                "online_history_update": adaptive_history_update,
            }
        online_signal = None
        initial_latched = node in {"research_supervisor", "supervisor"}
        critical_weight = benefit_ms if continuing else 0.0
        if node == "researcher" and turn_index == 2 and self.mode.online_value_enabled:
            online_signal = self.coordinator.signal_for(program_id)
            probability = float(online_signal["critical_probability_proxy"])
            critical_weight = probability * benefit_ms
            initial_latched = False
        elif (
            node == "researcher"
            and turn_index == 2
            and self.mode.static_dag_criticality_enabled
        ):
            probability = float(self.coordinator.top_k) / float(
                self.coordinator.expected_branches
            )
            static_spec = {
                "version": "p4ae_static_dag_frontier_uniform_v1",
                "expected_branches": self.coordinator.expected_branches,
                "top_k": self.coordinator.top_k,
                "runtime_outcomes_used": False,
            }
            branch = self.coordinator.branches.get(program_id) or {}
            online_signal = {
                "source": "static_dag_frontier_uniform",
                "scorer_version": static_spec["version"],
                "scorer_sha256": _sha256_json(static_spec),
                "planner_rank": int(branch.get("planner_rank", -1)),
                "search_top_score": None,
                "search_margin": None,
                "topic_objective_overlap": None,
                "critical_probability_proxy": probability,
                "signal_frozen_mono": self.coordinator.start_mono,
            }
            critical_weight = probability * benefit_ms
            initial_latched = False
        if not self.mode.criticality_enabled:
            critical_weight = 0.0
            initial_latched = False
        if online_signal is not None:
            online_signal = {
                **online_signal,
                "prefix_benefit_ms": benefit_ms,
                "expected_critical_loss_ms": critical_weight,
            }
        dependency_lifecycle_event = await self._promote_fanout_dependency(
            program_id=program_id,
            turn_index=turn_index,
            dependency=consumed_dependency,
        )
        submit_mono = time.monotonic()
        dependency_wait_class, dependency_wait_deadline_mono = (
            dependency_wait_contract(
                node,
                turn_index,
                self.coordinator.barrier_deadline_mono,
            )
            if continuing
            else (None, None)
        )
        params = build_topk_kv_params(
            program_id=program_id,
            program_order=program_order,
            turn_index=turn_index,
            continuing=continuing,
            node=node,
            ttl_ms=ttl_ms,
            prompt_tokens=prompt_tokens,
            trace_file=str(self.trace_file),
            critical_weight=critical_weight,
            initial_latched=initial_latched,
            online_signal=online_signal,
            ttl_decision=ttl_decision,
            dependency_wait_class=dependency_wait_class,
            dependency_wait_deadline_mono=dependency_wait_deadline_mono,
            run_id=self.mode.run_id,
            phase=self.mode.phase,
            policy=self.mode.policy,
            action_fence_attempts=self.mode.action_fence_attempts,
            retention_contract=self.mode.retention_contract,
            program_priority_enabled=self.mode.program_priority_enabled,
            adaptive_headroom_max_extra_leases=(
                self.mode.adaptive_headroom_max_extra_leases
            ),
            adaptive_headroom_max_extra_blocks=(
                self.mode.adaptive_headroom_max_extra_blocks
            ),
            adaptive_headroom_off_critical_non_confirmed_only=(
                self.mode.adaptive_headroom_off_critical_non_confirmed_only
            ),
            hard_admission_overlimit_policy=(
                self.mode.hard_admission_overlimit_policy
            ),
        )
        params["continuum_client_submit_mono"] = submit_mono
        return {
            "sequence": sequence,
            "node": node,
            "program_id": program_id,
            "program_order": program_order,
            "turn_index": turn_index if continuing else 0,
            "continuing": continuing,
            "mode": self.mode.name,
            "retention_contract": self.mode.retention_contract,
            "run_id": self.mode.run_id,
            "phase": self.mode.phase,
            "critical_path_weight": critical_weight,
            "prefix_benefit_ms": benefit_ms,
            "online_signal": online_signal,
            "dependency_wait_class": dependency_wait_class,
            "produced_dependency_wait_class": dependency_wait_class,
            "consumed_dependency_wait_class": consumed_dependency_wait_class,
            "wait_class": consumed_dependency_wait_class,
            "dependency_lifecycle_event": dependency_lifecycle_event,
            "dependency_wait_deadline_mono": dependency_wait_deadline_mono,
            "ttl_ms": ttl_ms,
            "ttl_decision": ttl_decision,
            "adaptive_history_update": adaptive_history_update,
            "prompt_tokens_local": prompt_tokens,
            "effective_request": {
                "max_tokens": (
                    None if effective_max_tokens is None else int(effective_max_tokens)
                ),
                "chat_template_kwargs": dict(
                    extra_body.get("chat_template_kwargs") or {}
                ),
                "tool_choice": kwargs.get("tool_choice"),
            },
            "submit_mono": submit_mono,
            "request_id": (
                PRESSURE_REQUEST_ID
                if node == "p4z_pressure"
                else f"{self.request_prefix}-{sequence:04d}"
            ),
            "trace_id": params["offload_trace_id"],
            "metadata": {
                key: str(value)
                for key, value in metadata.items()
                if key.startswith("langgraph_")
            },
            "kv_transfer_params": params,
            "_consumes_dependency_key": consumes_dependency_key,
        }

    async def _promote_fanout_dependency(
        self,
        *,
        program_id: str,
        turn_index: int,
        dependency: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if (
            not self.mode.dependency_lifecycle_enabled
            or dependency is None
            or dependency.get("state") != "critical_pending"
            or dependency.get("dependency_wait_class") != FANOUT_JOIN_PENDING
        ):
            return None
        return await self._state_update(
            program_id=program_id,
            expected_child_turn_index=turn_index,
            state="confirmed_pending",
            critical_path_weight=float(dependency["critical_path_weight"]),
            source="fanout_join_ready",
            cause="fanout_join_closed",
            dependency_wait_class=FANOUT_JOIN_PENDING,
            dependency_wait_deadline_mono=dependency.get(
                "dependency_wait_deadline_mono"
            ),
        )

    async def _state_update(
        self,
        *,
        program_id: str,
        expected_child_turn_index: int,
        state: str,
        critical_path_weight: float,
        event_mono: float | None = None,
        source: str,
        cause: str,
        dependency_wait_class: str | None = None,
        dependency_wait_deadline_mono: float | None = None,
    ) -> dict[str, Any]:
        event_mono = time.monotonic() if event_mono is None else event_mono
        dependency_upper_bound = None
        if state != "terminal_confirmed":
            dependency_upper_bound = dependency_wait_upper_bound_mono(
                dependency_wait_class,
                event_mono=event_mono,
                barrier_deadline_mono=dependency_wait_deadline_mono,
            )
        payload = {
            "run_id": self.mode.run_id,
            "phase": self.mode.phase,
            "workflow_id": program_id,
            "expected_child_turn_index": expected_child_turn_index,
            "state": state,
            "event_mono": event_mono,
            "critical_path_weight": critical_path_weight,
            "source": source,
            "cause": cause,
            "dependency_wait_class": dependency_wait_class,
            "dependency_wait_deadline_mono": dependency_wait_deadline_mono,
            "dependency_wait_upper_bound_mono": dependency_upper_bound,
        }
        control_posted = self.mode.hard_retention_enabled
        result = (
            await self.control.post(
                "/accl-control/continuation-state",
                payload,
            )
            if control_posted
            else {"status": "tracked_locally", "control_posted": False}
        )
        effective_deadline = (result or {}).get("renewal_target_deadline_mono")
        if effective_deadline is not None:
            effective_deadline = float(effective_deadline)
            if (
                dependency_upper_bound is not None
                and effective_deadline > dependency_upper_bound + 1e-9
            ):
                raise RuntimeError(
                    "scheduler renewal target exceeds the dependency wait bound"
                )
        row = {
            "program_id": program_id,
            "expected_child_turn_index": expected_child_turn_index,
            "state": state,
            "critical_path_weight": critical_path_weight,
            "event_mono": event_mono,
            "ack_mono": time.monotonic(),
            "source": source,
            "cause": cause,
            "dependency_wait_class": dependency_wait_class,
            "dependency_wait_deadline_mono": dependency_wait_deadline_mono,
            "dependency_wait_upper_bound_mono": dependency_upper_bound,
            "effective_wait_deadline_mono": effective_deadline,
            "result": result,
            "control_posted": control_posted,
        }
        self.state_events.append(row)
        key = (program_id, expected_child_turn_index)
        if state == "terminal_confirmed":
            self.pending_dependencies.pop(key, None)
        elif (result or {}).get("status") in {"updated", "tracked_locally"}:
            self.pending_dependencies[key] = row
        return row

    def _mark_dependency_consumed(
        self,
        call: dict[str, Any],
        telemetry: dict[str, Any],
    ) -> None:
        key = call.get("_consumes_dependency_key")
        if key is None:
            return
        dependency = self.pending_dependencies.pop(tuple(key), None)
        if dependency is None:
            return
        now = time.monotonic()
        scheduler_add = telemetry.get("scheduler_add_request_mono")
        queue_wait_ms = telemetry.get("queue_wait_ms")
        admission_mono = (
            float(scheduler_add) + float(queue_wait_ms) / 1000.0
            if scheduler_add is not None and queue_wait_ms is not None
            else now
        )
        wait_class = dependency.get("dependency_wait_class")
        self.state_events.append(
            {
                "program_id": str(call["program_id"]),
                "expected_child_turn_index": int(call["turn_index"]),
                "state": "dependency_consumed",
                "critical_path_weight": 0.0,
                "event_mono": admission_mono,
                "ack_mono": now,
                "source": "workflow_child_admission",
                "cause": "join" if wait_class == FANOUT_JOIN_PENDING else "arrival",
                "dependency_wait_class": wait_class,
                "dependency_wait_deadline_mono": dependency.get(
                    "dependency_wait_deadline_mono"
                ),
                "effective_wait_deadline_mono": dependency.get(
                    "effective_wait_deadline_mono"
                ),
                "result": {
                    "status": "consumed",
                    "prior_kv_outcome": telemetry.get("prior_kv_outcome"),
                    "scheduler_add_request_mono": scheduler_add,
                    "queue_wait_ms": queue_wait_ms,
                },
            }
        )

    async def cleanup(self, *, cause: str, source: str) -> None:
        async with self._cleanup_lock:
            if self._cleanup_finalized:
                return
            for (program_id, child_turn), dependency in list(
                self.pending_dependencies.items()
            ):
                try:
                    await self._state_update(
                        program_id=program_id,
                        expected_child_turn_index=child_turn,
                        state="terminal_confirmed",
                        critical_path_weight=0.0,
                        source=source,
                        cause=cause,
                        dependency_wait_class=dependency.get("dependency_wait_class"),
                        dependency_wait_deadline_mono=dependency.get(
                            "dependency_wait_deadline_mono"
                        ),
                    )
                except BaseException as error:
                    self.errors.append(
                        {
                            "node": "workflow_cleanup",
                            "program_id": program_id,
                            "exception_type": type(error).__name__,
                            "message": str(error),
                            "cause": cause,
                        }
                    )
                    self.pending_dependencies.pop((program_id, child_turn), None)
            now = time.monotonic()
            self.state_events.append(
                {
                    "program_id": self.workflow_id,
                    "expected_child_turn_index": None,
                    "state": "cleanup_complete",
                    "critical_path_weight": 0.0,
                    "event_mono": now,
                    "ack_mono": now,
                    "source": source,
                    "cause": cause,
                    "result": {
                        "status": "clean",
                        "remaining_dependencies": len(self.pending_dependencies),
                    },
                }
            )
            self._cleanup_finalized = True

    def _track_source_lease_pending_topk(
        self,
        call: dict[str, Any],
        event_mono: float,
    ) -> dict[str, Any]:
        key = (str(call["program_id"]), int(call["turn_index"]) + 1)
        row = {
            "program_id": key[0],
            "expected_child_turn_index": key[1],
            "state": "source_lease_pending_topk",
            "critical_path_weight": float(call["critical_path_weight"]),
            "event_mono": event_mono,
            "ack_mono": event_mono,
            "source": "fetch_barrier_source_lease",
            "cause": "topk_decision_pending",
            "dependency_wait_class": call.get("dependency_wait_class"),
            "dependency_wait_deadline_mono": call.get("dependency_wait_deadline_mono"),
            "effective_wait_deadline_mono": None,
            "result": {"status": "tracked_locally"},
        }
        self.pending_dependencies[key] = row
        self.state_events.append(row)
        return row

    def fail(self, call: dict[str, Any], error: BaseException) -> None:
        super().fail(call, error)
        finished_mono = time.monotonic()
        self.rows.append(
            {
                **{
                    key: value
                    for key, value in call.items()
                    if key != "kv_transfer_params" and not key.startswith("_")
                },
                "finish_mono": finished_mono,
                "wall_ms": round(
                    (finished_mono - float(call["submit_mono"])) * 1000.0,
                    6,
                ),
                "input_tokens": None,
                "output_tokens": None,
                "cached_prompt_tokens": None,
                "computed_prompt_tokens": None,
                "computed_prompt_tokens_source": None,
                "scheduler_add_request_mono": None,
                "scheduler_request_id": None,
                "queue_wait_ms": None,
                "admission_wait_ms": None,
                "ttft_ms": None,
                "first_token_mono": None,
                "last_token_mono": None,
                "decode_ms": None,
                "tpot_ms": None,
                "kv_blocked_before_admission": None,
                "prior_kv_outcome": None,
                "prior_kv_evicted": None,
                "finish_reason": None,
                "failure": True,
                "truncated": False,
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "response_kv_transfer_params": {},
                "tool_names": [],
                "state_event": None,
            }
        )

    async def finish(self, call: dict[str, Any], result: Any) -> None:
        finished_mono = time.monotonic()
        generation = result.generations[0]
        message = generation.message
        tool_names = [str(row.get("name")) for row in message.tool_calls]
        supervisor_orchestration = dict(
            (getattr(message, "additional_kwargs", None) or {}).get(
                "p4ab_supervisor_orchestration"
            )
            or {}
        )
        telemetry = _request_telemetry(result)
        adaptive_queue_wait_observation = None
        if (
            self.mode.adaptive_continuum_enabled
            and self.continuum_controller is not None
            and telemetry.get("prior_kv_evicted") is True
            and telemetry.get("queue_wait_ms") is not None
        ):
            adaptive_queue_wait_observation = float(telemetry["queue_wait_ms"])
            self.continuum_controller.observe_evicted_queue_wait(
                adaptive_queue_wait_observation
            )
        turn_index = int(call["turn_index"])
        if call["node"] == "researcher":
            terminal = not (
                (turn_index in {0, 1} and bool(tool_names))
                or (turn_index == 2 and "frozen_fetch" in tool_names)
            )
        elif call["node"] in {"research_supervisor", "supervisor"}:
            terminal = p4v.terminal_after_response(call["node"], turn_index, tool_names)
        else:
            terminal = True
        expected_wait_class = call.get("dependency_wait_class")
        if expected_wait_class is None and bool(call.get("continuing", True)):
            expected_wait_class, _ = dependency_wait_contract(
                str(call["node"]),
                turn_index,
                self.coordinator.barrier_deadline_mono,
            )
        observed_wait_class = observed_dependency_wait_class(
            str(call["node"]),
            tool_names,
            terminal=terminal,
            expected_branches=self.coordinator.expected_branches,
        )
        if (
            expected_wait_class == FANOUT_JOIN_PENDING
            and observed_wait_class != FANOUT_JOIN_PENDING
        ) or (
            observed_wait_class is not None
            and observed_wait_class != expected_wait_class
        ):
            error = (
                f"{call['program_id']} turn {turn_index} mapped "
                f"{expected_wait_class}, observed {observed_wait_class} from "
                f"tool calls {tool_names}"
            )
            self.coordinator.protocol_errors.append(error)
            raise RuntimeError(error)
        self._mark_dependency_consumed(call, telemetry)
        state_event = None
        if call["node"] == "researcher":
            if turn_index in {0, 1} and tool_names:
                state_event = await self._state_update(
                    program_id=str(call["program_id"]),
                    expected_child_turn_index=turn_index + 1,
                    state="confirmed_pending",
                    critical_path_weight=float(call["prefix_benefit_ms"]),
                    source="equal_probe_budget",
                    cause="adjacent_child_pending",
                    dependency_wait_class=expected_wait_class,
                    dependency_wait_deadline_mono=call.get(
                        "dependency_wait_deadline_mono"
                    ),
                )
            elif turn_index == 2 and "frozen_fetch" in tool_names:
                self.pressure_window.mark_fetch_issued(
                    str(call["program_id"]), finished_mono
                )
                state_event = self._track_source_lease_pending_topk(
                    call,
                    finished_mono,
                )
            else:
                state_event = await self._state_update(
                    program_id=str(call["program_id"]),
                    expected_child_turn_index=turn_index + 1,
                    state="terminal_confirmed",
                    critical_path_weight=0.0,
                    source="researcher_terminal",
                    cause="terminal",
                    dependency_wait_class=expected_wait_class,
                    dependency_wait_deadline_mono=call.get(
                        "dependency_wait_deadline_mono"
                    ),
                )
        elif call["node"] in {"research_supervisor", "supervisor"}:
            if terminal:
                state_event = await self._state_update(
                    program_id=str(call["program_id"]),
                    expected_child_turn_index=turn_index + 1,
                    state="terminal_confirmed",
                    critical_path_weight=0.0,
                    source="supervisor_terminal",
                    cause="terminal",
                    dependency_wait_class=expected_wait_class,
                    dependency_wait_deadline_mono=call.get(
                        "dependency_wait_deadline_mono"
                    ),
                )
            else:
                deferred_fanout = (
                    self.mode.dependency_lifecycle_enabled
                    and expected_wait_class == FANOUT_JOIN_PENDING
                )
                state_event = await self._state_update(
                    program_id=str(call["program_id"]),
                    expected_child_turn_index=turn_index + 1,
                    state=(
                        "critical_pending" if deferred_fanout else "confirmed_pending"
                    ),
                    critical_path_weight=float(call["prefix_benefit_ms"]),
                    source=(
                        "supervisor_fanout_deferred"
                        if deferred_fanout
                        else "supervisor_continuation"
                    ),
                    cause=(
                        "fanout_join_pending"
                        if expected_wait_class == FANOUT_JOIN_PENDING
                        else "adjacent_child_pending"
                    ),
                    dependency_wait_class=expected_wait_class,
                    dependency_wait_deadline_mono=call.get(
                        "dependency_wait_deadline_mono"
                    ),
                )
        self.rows.append(
            {
                **{
                    key: value
                    for key, value in call.items()
                    if key != "kv_transfer_params" and not key.startswith("_")
                },
                "finish_mono": finished_mono,
                "wall_ms": round(
                    (finished_mono - float(call["submit_mono"])) * 1000.0,
                    6,
                ),
                **telemetry,
                "adaptive_queue_wait_observation_ms": (
                    adaptive_queue_wait_observation
                ),
                "tool_names": tool_names,
                "supervisor_orchestration": supervisor_orchestration or None,
                "observed_dependency_wait_class": observed_wait_class,
                "dependency_mapping_valid": True,
                "state_event": state_event,
            }
        )

    async def apply_topk_decision(self, coordinator: WorkflowCoordinator) -> None:
        if coordinator.decision_mono is None:
            raise RuntimeError("top-k decision has no causal event time")
        event_mono = coordinator.decision_mono
        for program_id in coordinator.selected:
            signal = coordinator.signal_for(program_id)
            rows = [
                row
                for row in self.rows
                if row["program_id"] == program_id and row["turn_index"] == 2
            ]
            if len(rows) != 1:
                raise RuntimeError("selected branch source lease is not unique")
            await self._state_update(
                program_id=program_id,
                expected_child_turn_index=3,
                state="confirmed_pending",
                critical_path_weight=float(rows[0]["prefix_benefit_ms"]),
                event_mono=event_mono,
                source="topk_selected",
                cause="topk_selected_continuation",
                dependency_wait_class=rows[0].get("dependency_wait_class"),
                dependency_wait_deadline_mono=rows[0].get(
                    "dependency_wait_deadline_mono"
                ),
            )
            if float(signal["signal_frozen_mono"]) > event_mono:
                raise RuntimeError("online signal was observed after top-k decision")
        for program_id in sorted(set(coordinator.branches) - set(coordinator.selected)):
            rows = [
                row
                for row in self.rows
                if row["program_id"] == program_id and row["turn_index"] == 2
            ]
            if len(rows) != 1:
                raise RuntimeError("pruned branch source lease is not unique")
            await self._state_update(
                program_id=program_id,
                expected_child_turn_index=3,
                state="terminal_confirmed",
                critical_path_weight=0.0,
                event_mono=event_mono,
                source="topk_pruned",
                cause="prune",
                dependency_wait_class=rows[0].get("dependency_wait_class"),
                dependency_wait_deadline_mono=rows[0].get(
                    "dependency_wait_deadline_mono"
                ),
            )


def _tool_definition_names(tools: Any) -> set[str]:
    names: set[str] = set()
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if isinstance(function, dict) and function.get("name"):
            names.add(str(function["name"]))
        elif tool.get("name"):
            names.add(str(tool["name"]))
    return names


def _stable_supervisor_tool_call_id(
    workflow_id: str,
    turn_index: int,
    call_index: int,
    tool_name: str,
) -> str:
    marker = hashlib.sha256(
        f"{workflow_id}:{turn_index}:{call_index}:{tool_name}".encode()
    ).hexdigest()[:24]
    return f"call_{marker}"


def normalize_p4ab_supervisor_tool_calls(
    *,
    workflow_id: str,
    task_spec: dict[str, Any],
    turn_index: int,
    raw_tool_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Freeze P4ab DAG fanout while retaining model-produced calls when aligned."""

    if turn_index not in {0, 1}:
        return [dict(call) for call in raw_tool_calls], None

    raw = [dict(call) for call in raw_tool_calls]
    preserved_raw_indices: set[int] = set()
    effective: list[dict[str, Any]] = []
    synthesized = 0
    effective_topics: list[str] = []

    if turn_index == 0:
        for raw_index, call in enumerate(raw):
            if str(call.get("name") or "") == "think_tool":
                effective.append(call)
                preserved_raw_indices.add(raw_index)
                break
        if not effective:
            effective.append(
                {
                    "name": "think_tool",
                    "args": {
                        "reflection": (
                            "Plan the frozen equal-budget "
                            f"{len(task_spec['candidate_phrases'])}-candidate fanout."
                        )
                    },
                    "id": _stable_supervisor_tool_call_id(
                        workflow_id, turn_index, 0, "think_tool"
                    ),
                    "type": "tool_call",
                }
            )
            synthesized = 1
    else:
        candidates = [str(value) for value in task_spec["candidate_phrases"]]
        canonical_topics_exact = bool(
            (SUPERVISOR_ORCHESTRATION_CONTRACT or {}).get(
                "canonical_topics_exact", False
            )
        )
        for call_index, candidate in enumerate(candidates):
            if canonical_topics_exact:
                effective.append(
                    {
                        "name": "ConductResearch",
                        "args": {"research_topic": candidate},
                        "id": _stable_supervisor_tool_call_id(
                            workflow_id,
                            turn_index,
                            call_index,
                            "ConductResearch",
                        ),
                        "type": "tool_call",
                    }
                )
                synthesized += 1
                effective_topics.append(candidate)
                continue
            match_index = next(
                (
                    raw_index
                    for raw_index, call in enumerate(raw)
                    if raw_index not in preserved_raw_indices
                    and str(call.get("name") or "") == "ConductResearch"
                    and candidate.casefold()
                    in str((call.get("args") or {}).get("research_topic") or "")
                    .casefold()
                ),
                None,
            )
            if match_index is None:
                effective.append(
                    {
                        "name": "ConductResearch",
                        "args": {"research_topic": candidate},
                        "id": _stable_supervisor_tool_call_id(
                            workflow_id,
                            turn_index,
                            call_index,
                            "ConductResearch",
                        ),
                        "type": "tool_call",
                    }
                )
                synthesized += 1
                effective_topics.append(candidate)
                continue
            preserved_raw_indices.add(match_index)
            effective.append(raw[match_index])
            effective_topics.append(
                str(
                    (raw[match_index].get("args") or {}).get("research_topic")
                    or candidate
                )
            )

    raw_names = [str(call.get("name") or "") for call in raw]
    effective_names = [str(call.get("name") or "") for call in effective]
    audit = {
        "schema_version": str(
            (SUPERVISOR_ORCHESTRATION_CONTRACT or {}).get(
                "schema_version",
                "p4z_deterministic_fanout_v1",
            )
        ),
        "source": "shared_workflow_orchestration_control",
        "turn_index": turn_index,
        "raw_tool_names": raw_names,
        "effective_tool_names": effective_names,
        "raw_tool_call_count": len(raw),
        "effective_tool_call_count": len(effective),
        "preserved_model_call_count": len(preserved_raw_indices),
        "synthesized_call_count": synthesized,
        "dropped_model_call_count": len(raw) - len(preserved_raw_indices),
        "effective_research_topics": effective_topics,
        "canonical_topics_exact": bool(
            (SUPERVISOR_ORCHESTRATION_CONTRACT or {}).get(
                "canonical_topics_exact", False
            )
        ),
        "effective_topics_match_frozen_candidates": (
            turn_index != 1
            or effective_topics
            == [str(value) for value in task_spec["candidate_phrases"]]
        ),
        "contract_applied": raw != effective,
        "model_request_executed": True,
        "cache_policy_independent": True,
    }
    return effective, audit


def _pydantic_copy(instance: Any, update: dict[str, Any]) -> Any:
    copier = getattr(instance, "model_copy", None)
    if copier is not None:
        return copier(update=update)
    return instance.copy(update=update)


def _install_p4ab_supervisor_fanout_patch() -> Any:
    """Apply the shared P4ab DAG contract inside request telemetry wrapping."""

    from langchain_openai import ChatOpenAI

    original = ChatOpenAI._agenerate

    async def instrumented(
        model: Any,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        result = await original(
            model,
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )
        metadata = dict(getattr(run_manager, "metadata", {}) or {})
        node = str(metadata.get("langgraph_node") or "unknown")
        tracker = p4w._ACTIVE_TRACKER.get()
        if (
            SUPERVISOR_ORCHESTRATION_CONTRACT is None
            or node not in {"research_supervisor", "supervisor"}
            or tracker is None
            or not hasattr(tracker, "coordinator")
        ):
            return result

        program_id = f"{tracker.workflow_id}:supervisor"
        turn_index = int(tracker.program_turns.get(program_id, 0)) - 1
        generation = result.generations[0]
        message = generation.message
        effective_calls, audit = normalize_p4ab_supervisor_tool_calls(
            workflow_id=str(tracker.workflow_id),
            task_spec=dict(tracker.coordinator.task_spec),
            turn_index=turn_index,
            raw_tool_calls=[dict(call) for call in message.tool_calls],
        )
        if audit is None:
            return result

        additional_kwargs = dict(message.additional_kwargs or {})
        additional_kwargs.pop("tool_calls", None)
        additional_kwargs["p4ab_supervisor_orchestration"] = audit
        response_metadata = dict(message.response_metadata or {})
        raw_response_finish = response_metadata.get("finish_reason")
        response_metadata.update(
            {
                "finish_reason": "tool_calls",
                "p4ab_raw_finish_reason": raw_response_finish,
            }
        )
        effective_message = _pydantic_copy(
            message,
            {
                "content": "",
                "tool_calls": effective_calls,
                "invalid_tool_calls": [],
                "additional_kwargs": additional_kwargs,
                "response_metadata": response_metadata,
            },
        )
        generation_info = dict(generation.generation_info or {})
        raw_finish_reason = generation_info.get("finish_reason")
        generation_info.update(
            {
                "finish_reason": "tool_calls",
                "p4ab_raw_finish_reason": raw_finish_reason,
                "p4ab_supervisor_orchestration": audit,
            }
        )
        effective_generation = _pydantic_copy(
            generation,
            {
                "message": effective_message,
                "generation_info": generation_info,
            },
        )
        return _pydantic_copy(
            result,
            {
                "generations": [effective_generation, *result.generations[1:]],
            },
        )

    ChatOpenAI._agenerate = instrumented

    def restore() -> None:
        ChatOpenAI._agenerate = original

    return restore


def _install_researcher_tool_choice_patch() -> Any:
    """Apply the active workload's researcher tool-choice contract."""

    from langchain_openai import ChatOpenAI

    original = ChatOpenAI._agenerate

    async def instrumented(
        model: Any,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        request_kwargs = dict(kwargs)
        metadata = dict(getattr(run_manager, "metadata", {}) or {})
        node = str(metadata.get("langgraph_node") or "unknown")
        if node == "researcher":
            available_tools = _tool_definition_names(request_kwargs.get("tools"))
            explicit_sequence = tuple(
                str(name)
                for name in (
                    (SUPERVISOR_ORCHESTRATION_CONTRACT or {}).get(
                        "researcher_tool_choice_sequence"
                    )
                    or ()
                )
            )
            required_tools = (
                set(explicit_sequence)
                if explicit_sequence
                else set(RESEARCHER_TOOL_SEQUENCE)
            )
            if not required_tools <= available_tools:
                raise RuntimeError(
                    "researcher required-tool request lacks staged tools: "
                    f"{sorted(available_tools)}"
                )
            existing_choice = request_kwargs.get("tool_choice")
            if explicit_sequence:
                turn_index = sum(
                    getattr(message, "type", "") == "ai" for message in messages
                )
                if turn_index >= len(explicit_sequence):
                    raise RuntimeError(
                        "researcher exceeded the explicit tool-choice sequence: "
                        f"turn {turn_index}"
                    )
                expected_tool = explicit_sequence[turn_index]
                existing_name = None
                if isinstance(existing_choice, str):
                    existing_name = existing_choice
                elif isinstance(existing_choice, dict):
                    existing_name = str(
                        (existing_choice.get("function") or {}).get("name") or ""
                    )
                if existing_choice is not None and existing_name not in {
                    RESEARCHER_TOOL_CHOICE,
                    expected_tool,
                }:
                    raise RuntimeError(
                        "researcher tool choice conflicts with the explicit sequence"
                    )
                request_kwargs["tool_choice"] = {
                    "type": "function",
                    "function": {"name": expected_tool},
                }
            else:
                if existing_choice is not None and existing_choice != (
                    RESEARCHER_TOOL_CHOICE
                ):
                    raise RuntimeError(
                        "researcher tool choice conflicts with the required mode"
                    )
                request_kwargs["tool_choice"] = RESEARCHER_TOOL_CHOICE
        return await original(
            model,
            messages,
            stop=stop,
            run_manager=run_manager,
            **request_kwargs,
        )

    ChatOpenAI._agenerate = instrumented

    def restore() -> None:
        ChatOpenAI._agenerate = original

    return restore


class StagedResearcherProxy:
    """Run equal probe turns before allowing selected branch continuations."""

    def __init__(self, probe_graph: Any, original_subgraph: Any) -> None:
        self.probe_graph = probe_graph
        self.original_subgraph = original_subgraph

    async def ainvoke(self, input_state: dict[str, Any], config: Any) -> Any:
        coordinator = _ACTIVE_COORDINATOR.get()
        if coordinator is None:
            raise RuntimeError("staged researcher has no workflow coordinator")
        state = dict(input_state)
        topic = str(state["research_topic"])
        program_id = await coordinator.register(topic)
        branch_config = _isolated_branch_config(config, program_id)
        expected_tools = ("frozen_search", "think_tool", "frozen_fetch")
        for turn_index, expected_tool in enumerate(expected_tools):
            try:
                state = dict(await self.probe_graph.ainvoke(state, branch_config))
            except BaseException as error:
                coordinator.branch_execution_errors.append(
                    {
                        "program_id": program_id,
                        "turn_index": turn_index,
                        "expected_tool": expected_tool,
                        "exception_type": type(error).__name__,
                        "message": str(error),
                    }
                )
                raise
            state.pop("__interrupt__", None)
            tool_names = _latest_ai_tool_names(state)
            if tool_names != [expected_tool]:
                error = (
                    f"{program_id} turn {turn_index} expected {expected_tool}, "
                    f"observed {tool_names}"
                )
                coordinator.protocol_errors.append(error)
                raise RuntimeError(error)
            if expected_tool == "frozen_search":
                await coordinator.search_barrier(
                    program_id,
                    _latest_tool_payload(state, "frozen_search"),
                )
            elif expected_tool == "think_tool":
                await coordinator.record_think(program_id)
            else:
                selected = await coordinator.fetch_barrier(
                    program_id,
                    _latest_tool_payload(state, "frozen_fetch"),
                )
        if selected:
            return await self.original_subgraph.ainvoke(state, branch_config)
        return {
            "compressed_research": (
                "Equal-budget probe completed. This branch was pruned by the "
                "frozen top-k ranker before deep continuation."
            ),
            "raw_notes": [],
        }


def _isolated_branch_config(config: Any, program_id: str) -> dict[str, Any]:
    """Detach a nested researcher graph from its parent Pregel runtime."""

    source = dict(config or {})
    parent_configurable = dict(source.get("configurable") or {})
    configurable = {
        key: value
        for key, value in parent_configurable.items()
        if not str(key).startswith("__pregel_")
        and key
        not in {
            "checkpoint_id",
            "checkpoint_map",
            "checkpoint_ns",
            "thread_id",
        }
    }
    configurable["thread_id"] = program_id
    metadata = {
        key: value
        for key, value in dict(source.get("metadata") or {}).items()
        if not str(key).startswith("langgraph_")
    }
    isolated = {
        key: source[key]
        for key in ("tags", "callbacks", "recursion_limit", "max_concurrency")
        if source.get(key) is not None
    }
    isolated.update(
        {
            "configurable": configurable,
            "metadata": metadata,
            "run_name": f"p4z-branch-{program_id.rsplit(':', 1)[-1]}",
        }
    )
    return isolated


def pressure_probe_barrier(
    pressure_window: PressureWindow,
    mode: ExperimentMode,
) -> tuple[asyncio.Event, str] | None:
    """Keep causal probe synchronization out of natural workflow execution."""

    if not mode.synthetic_pressure:
        return None
    return pressure_window.probe_observed, "pressure_probe_observed"


def _build_probe_graph(dr: Any, mode: ExperimentMode) -> Any:
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph import END, START, StateGraph
    from open_deep_research.state import ResearcherState

    async def gated_researcher_tools(state: Any, config: RunnableConfig) -> Any:
        if _latest_ai_tool_names(state) == ["frozen_fetch"]:
            coordinator = _ACTIVE_COORDINATOR.get()
            if coordinator is None or coordinator.tracker is None:
                raise RuntimeError("frozen_fetch has no pressure-window tracker")
            barrier = pressure_probe_barrier(
                coordinator.tracker.pressure_window,
                mode,
            )
            if barrier is not None:
                event, barrier_name = barrier
                await coordinator.wait_for_barrier(event, barrier_name=barrier_name)
        return await dr.researcher_tools(state, config)

    builder = StateGraph(ResearcherState, config_schema=dr.Configuration)
    builder.add_node("researcher", dr.researcher)
    builder.add_node("researcher_tools", gated_researcher_tools)
    builder.add_node("compress_research", dr.compress_research)
    builder.add_edge(START, "researcher")
    builder.add_edge("compress_research", END)
    return builder.compile(interrupt_after=["researcher_tools"])


async def _build_pressure_text(
    control: p4v.ControlClient,
    target_tokens: int,
) -> tuple[str, int]:
    prefix = "Quartz P4z independent pressure context. "

    async def count(repetitions: int) -> int:
        text = prefix + " x" * repetitions
        return await control.tokenize(
            {
                "messages": [{"role": "user", "content": text}],
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )

    lower = 0
    upper = target_tokens
    while lower < upper:
        middle = (lower + upper) // 2
        if await count(middle) < target_tokens:
            lower = middle + 1
        else:
            upper = middle
    text = prefix + " x" * lower
    actual_tokens = await count(lower)
    if actual_tokens != target_tokens:
        raise RuntimeError(
            "pressure tokenizer cannot construct the exact target length: "
            f"target={target_tokens}, actual={actual_tokens}"
        )
    return text, actual_tokens


def pressure_geometry(free_blocks: int) -> dict[str, int]:
    if free_blocks < 0:
        raise ValueError("free_blocks must be non-negative")
    target_full_blocks = free_blocks + TARGET_RECLAIM_BLOCKS
    max_blocks = MAX_MODEL_LEN // KV_BLOCK_SIZE_TOKENS
    if target_full_blocks > max_blocks:
        raise ValueError(
            "128-block pressure target exceeds the model context: "
            f"free={free_blocks}, target_full={target_full_blocks}, "
            f"max={max_blocks}"
        )
    return {
        "free_blocks_snapshot": free_blocks,
        "target_reclaim_blocks": TARGET_RECLAIM_BLOCKS,
        "target_full_blocks": target_full_blocks,
        "target_prompt_tokens": (target_full_blocks * KV_BLOCK_SIZE_TOKENS - 1),
    }


def _active_lease_ids(snapshot: dict[str, Any]) -> list[str]:
    acquired: set[str] = set()
    terminal: set[str] = set()
    for event in snapshot.get("continuum_hard_lease_events") or ():
        lease_id = str(event.get("lease_id") or "")
        if not lease_id:
            continue
        if event.get("event_type") == "acquired":
            acquired.add(lease_id)
        elif event.get("event_type") == "terminal":
            terminal.add(lease_id)
    return sorted(acquired - terminal)


def select_first_natural_target(
    snapshot: dict[str, Any],
    mode: ExperimentMode,
    *,
    request_prefixes: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    """Select the first complete natural flip for the requested mode."""

    candidates: list[dict[str, Any]] = []
    for observation in snapshot.get("continuum_hard_admission_observations") or ():
        probe = dict(observation.get("probe") or {})
        request_id = str(probe.get("request_id") or "")
        counterfactual = dict(probe.get("counterfactual") or {})
        if not request_id or _request_matches(PRESSURE_REQUEST_ID, request_id):
            continue
        if request_prefixes and not any(
            _request_matches(prefix, request_id) for prefix in request_prefixes
        ):
            continue
        if not bool(probe.get("subset_enumeration_complete")):
            continue
        if not bool(counterfactual.get("kv_admission_flip")):
            continue
        if not any(
            bool((subset.get("counterfactual") or {}).get("kv_admission_flip"))
            for subset in probe.get("subset_counterfactuals") or ()
        ):
            continue
        if mode.action_enabled:
            if not (
                bool(probe.get("revocation_applied"))
                and observation.get("actual_outcome") == "admitted"
                and bool(observation.get("prediction_consistent"))
                and int(probe.get("revoked_marginal_reclaimable_blocks", 0)) > 0
            ):
                continue
        elif observation.get("actual_outcome") != "kv_blocked":
            continue
        candidates.append(dict(observation))
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda row: (
            float((row.get("probe") or {}).get("decision_time", math.inf)),
            str((row.get("probe") or {}).get("attempt_id") or ""),
        ),
    )


def reconstruct_active_lease_ids(
    events: list[dict[str, Any]],
    decision_time: float,
    *,
    run_id: str,
    phase: str,
) -> list[str]:
    """Rebuild active lease generations from causal events at decision time."""

    acquired: set[str] = set()
    terminal: set[str] = set()
    for event in events:
        if event.get("run_id") != run_id or event.get("phase") != phase:
            continue
        timestamp = float(event.get("timestamp", math.inf))
        lease_id = str(event.get("lease_id") or "")
        if not lease_id or timestamp > decision_time:
            continue
        if event.get("event_type") == "acquired":
            acquired.add(lease_id)
        elif event.get("event_type") == "terminal" and timestamp < decision_time:
            terminal.add(lease_id)
    return sorted(acquired - terminal)


def lease_program_turn_mapping(
    events: list[dict[str, Any]],
    lease_ids: list[str] | tuple[str, ...],
    *,
    run_id: str,
    phase: str,
) -> dict[str, dict[str, Any]]:
    candidate_ids = {str(lease_id) for lease_id in lease_ids}
    mapping: dict[str, dict[str, Any]] = {}
    for event in events:
        lease_id = str(event.get("lease_id") or "")
        if (
            event.get("event_type") != "acquired"
            or lease_id not in candidate_ids
            or event.get("run_id") != run_id
            or event.get("phase") != phase
        ):
            continue
        value = {
            "program_id": str(event.get("workflow_id") or ""),
            "source_turn_index": int(event.get("source_turn_index", -1)),
            "expected_child_turn_index": int(
                event.get("expected_child_turn_index", -1)
            ),
        }
        previous = mapping.setdefault(lease_id, value)
        if previous != value:
            raise ValueError(f"lease {lease_id} has conflicting program lineage")
    return mapping


def _action_operation_id(event: dict[str, Any]) -> str:
    return str(event.get("aggregate_event_id") or event.get("operation_id") or "")


def _expected_action_release_reason(probe: dict[str, Any]) -> str | None:
    if not bool(probe.get("revocation_applied")):
        return None
    if bool(probe.get("progress_fallback_applied")):
        return "admission_episode_progress_fallback"
    policy = str(probe.get("revocation_policy") or "")
    if policy == "revoke_all_on_flip_v1":
        return "admission_flip_revocation"
    if policy.startswith("selective_episode_"):
        return "admission_episode_selective_revocation"
    return None


def _corresponding_action_terminal_events(
    events: list[dict[str, Any]],
    revoked_lease_ids: list[str],
    *,
    decision_time: float,
    release_reason: str | None,
    run_id: str,
    phase: str,
) -> list[dict[str, Any]]:
    """Return complete release operations touching this action's victim set."""

    revoked = set(revoked_lease_ids)
    if not revoked or release_reason not in ACTION_RELEASE_REASONS:
        return []
    operations: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        try:
            timestamp = float(event.get("timestamp", math.nan))
        except (TypeError, ValueError):
            continue
        if (
            event.get("event_type") != "terminal"
            or event.get("run_id") != run_id
            or event.get("phase") != phase
            or event.get("reason") != release_reason
            or not math.isfinite(timestamp)
            or timestamp < decision_time
        ):
            continue
        operations.setdefault(_action_operation_id(event), []).append(event)
    matching_operations = [
        operation
        for operation in operations.values()
        if revoked & {str(event.get("lease_id") or "") for event in operation}
    ]
    return [event for operation in matching_operations for event in operation]


def _consistent_event_int(
    events: list[dict[str, Any]], field_name: str
) -> tuple[int | None, bool]:
    values = [event.get(field_name) for event in events]
    if not values or any(value is None or isinstance(value, bool) for value in values):
        return None, False
    try:
        integers = [int(value) for value in values]
        values_are_integral = all(
            float(value) == integer
            for value, integer in zip(values, integers, strict=True)
        )
    except (TypeError, ValueError):
        return None, False
    if not values_are_integral:
        return None, False
    unique = set(integers)
    return (unique.pop(), True) if len(unique) == 1 else (None, False)


def action_reclaim_audit(
    terminal_events: list[dict[str, Any]],
    *,
    predicted_reclaimed_blocks: int | None,
    probe_reclaimed_blocks: int,
    required_reclaim_blocks: int,
) -> dict[str, Any]:
    attributed, attributed_complete = _consistent_event_int(
        terminal_events,
        "set_marginal_reclaimable_blocks",
    )
    observed_values_present = any(
        event.get("observed_free_delta") is not None for event in terminal_events
    )
    observed, observed_complete = _consistent_event_int(
        terminal_events,
        "observed_free_delta",
    )
    if not observed_values_present:
        observed = None
        observed_status = RUNTIME_BLOCK_DELTA_UNAVAILABLE
        runtime_difference_explicit = True
    elif observed_complete:
        assert observed is not None
        observed_status = (
            NO_RUNTIME_BLOCK_DIFFERENCE
            if attributed is not None and observed == attributed
            else RUNTIME_BLOCK_DIFFERENCE
        )
        runtime_difference_explicit = attributed is not None
    else:
        observed_status = RUNTIME_BLOCK_DELTA_INCONSISTENT
        runtime_difference_explicit = False
    observed_minus_attributed = (
        observed - attributed
        if observed is not None and attributed is not None
        else None
    )
    free_before, free_before_complete = _consistent_event_int(
        terminal_events,
        "free_blocks_before",
    )
    free_after, free_after_complete = _consistent_event_int(
        terminal_events,
        "free_blocks_after",
    )
    free_block_identity_valid = True
    if observed_values_present and (free_before_complete or free_after_complete):
        free_block_identity_valid = (
            free_before_complete
            and free_after_complete
            and observed_complete
            and free_before is not None
            and free_after is not None
            and observed == free_after - free_before
        )
    return {
        "schema_version": ACTION_RECLAIM_AUDIT_SCHEMA,
        "action_event_attributed_lease_ids": sorted(
            {str(event.get("lease_id") or "") for event in terminal_events}
        ),
        "action_event_operation_ids": sorted(
            {_action_operation_id(event) for event in terminal_events}
        ),
        "action_attributed_reclaim_source": (
            "hard_kv_lease_terminal_event.set_marginal_reclaimable_blocks"
        ),
        "runtime_observed_free_delta_source": (
            "hard_kv_lease_terminal_event.observed_free_delta"
            if observed_values_present
            else None
        ),
        "selector_predicted_marginal_reclaimable_blocks": (predicted_reclaimed_blocks),
        "probe_reported_reclaimed_blocks": probe_reclaimed_blocks,
        "action_event_attributed_reclaimed_blocks": attributed,
        "runtime_observed_free_delta_blocks": observed,
        "runtime_observed_minus_attributed_blocks": observed_minus_attributed,
        "runtime_block_accounting_difference_reason": observed_status,
        "action_event_accounting_complete": attributed_complete,
        "selector_matches_action_attribution": (
            isinstance(predicted_reclaimed_blocks, int)
            and not isinstance(predicted_reclaimed_blocks, bool)
            and predicted_reclaimed_blocks == attributed
        ),
        "probe_matches_action_attribution": probe_reclaimed_blocks == attributed,
        "attributed_reclaim_closes_deficit": (
            attributed is not None and attributed >= required_reclaim_blocks
        ),
        "runtime_difference_explicit": runtime_difference_explicit,
        "event_free_block_identity_valid": free_block_identity_valid,
    }


def action_conservation(target: dict[str, Any]) -> bool:
    selected_values = [
        str(value) for value in target.get("runtime_selected_lease_ids") or ()
    ]
    revoked_values = [str(value) for value in target.get("revoked_lease_ids") or ()]
    selected = set(selected_values)
    revoked = set(revoked_values)
    acknowledgements = target.get("release_acknowledgements")
    if not isinstance(acknowledgements, dict):
        return False
    action_terminal_values = [
        str(value) for value in target.get("action_terminal_lease_ids") or ()
    ]
    action_terminal_ids = set(action_terminal_values)
    decision_time = float(target.get("decision_time", math.nan))
    release_reason = target.get("action_release_reason")
    release_operation_id = str(target.get("action_release_operation_id") or "")
    predicted_reclaim = target.get("predicted_marginal_reclaimable_blocks")
    actual_reclaim = int(target.get("revoked_marginal_reclaimable_blocks", 0))
    reclaim_audit = target.get("reclaim_conservation_audit")
    acknowledgements_conserved = set(acknowledgements) == revoked and all(
        isinstance(acknowledgement, dict)
        and acknowledgement.get("acknowledged") is True
        and acknowledgement.get("source") == "hard_kv_lease_terminal_event"
        and acknowledgement.get("reason") == release_reason
        and acknowledgement.get("operation_id") == release_operation_id
        and isinstance(acknowledgement.get("ack_mono"), (int, float))
        and math.isfinite(float(acknowledgement["ack_mono"]))
        and float(acknowledgement["ack_mono"]) >= decision_time
        for acknowledgement in acknowledgements.values()
    )
    reclaim_conserved = (
        isinstance(reclaim_audit, dict)
        and reclaim_audit.get("schema_version") == ACTION_RECLAIM_AUDIT_SCHEMA
        and reclaim_audit.get("selector_predicted_marginal_reclaimable_blocks")
        == predicted_reclaim
        and reclaim_audit.get("probe_reported_reclaimed_blocks") == actual_reclaim
        and set(reclaim_audit.get("action_event_attributed_lease_ids") or ()) == revoked
        and reclaim_audit.get("action_event_operation_ids") == [release_operation_id]
        and reclaim_audit.get("action_event_attributed_reclaimed_blocks")
        == predicted_reclaim
        and reclaim_audit.get("action_event_attributed_reclaimed_blocks")
        == actual_reclaim
        and reclaim_audit.get("action_event_accounting_complete") is True
        and reclaim_audit.get("selector_matches_action_attribution") is True
        and reclaim_audit.get("probe_matches_action_attribution") is True
        and reclaim_audit.get("attributed_reclaim_closes_deficit") is True
        and reclaim_audit.get("runtime_difference_explicit") is True
        and reclaim_audit.get("event_free_block_identity_valid") is True
    )
    if reclaim_conserved:
        attributed = int(reclaim_audit["action_event_attributed_reclaimed_blocks"])
        observed = reclaim_audit.get("runtime_observed_free_delta_blocks")
        delta = reclaim_audit.get("runtime_observed_minus_attributed_blocks")
        reason = reclaim_audit.get("runtime_block_accounting_difference_reason")
        if observed is None:
            reclaim_conserved = (
                delta is None and reason == RUNTIME_BLOCK_DELTA_UNAVAILABLE
            )
        else:
            expected_delta = int(observed) - attributed
            reclaim_conserved = delta == expected_delta and reason == (
                NO_RUNTIME_BLOCK_DIFFERENCE
                if expected_delta == 0
                else RUNTIME_BLOCK_DIFFERENCE
            )
    return (
        bool(selected)
        and len(selected_values) == len(selected)
        and len(revoked_values) == len(revoked)
        and selected == revoked
        and len(action_terminal_values) == len(action_terminal_ids)
        and action_terminal_ids == revoked
        and release_reason in ACTION_RELEASE_REASONS
        and bool(release_operation_id)
        and math.isfinite(decision_time)
        and acknowledgements_conserved
        and target.get("actual_outcome") == "admitted"
        and bool(target.get("prediction_consistent"))
        and isinstance(predicted_reclaim, int)
        and not isinstance(predicted_reclaim, bool)
        and reclaim_conserved
    )


def hard_action_accounting_complete(target: dict[str, Any]) -> bool:
    """Check reconstructable treatment accounting without outcome-sign gates."""

    selected_values = [
        str(value) for value in target.get("runtime_selected_lease_ids") or ()
    ]
    revoked_values = [str(value) for value in target.get("revoked_lease_ids") or ()]
    selected = set(selected_values)
    revoked = set(revoked_values)
    terminal_values = [
        str(value) for value in target.get("action_terminal_lease_ids") or ()
    ]
    acknowledgements = target.get("release_acknowledgements")
    reclaim_audit = target.get("reclaim_conservation_audit")
    operation_id = str(target.get("action_release_operation_id") or "")
    release_reason = target.get("action_release_reason")
    decision_time = float(target.get("decision_time", math.nan))
    if not isinstance(acknowledgements, dict) or not isinstance(reclaim_audit, dict):
        return False
    acknowledgements_complete = set(acknowledgements) == revoked and all(
        isinstance(acknowledgement, dict)
        and acknowledgement.get("acknowledged") is True
        and acknowledgement.get("source") == "hard_kv_lease_terminal_event"
        and acknowledgement.get("reason") == release_reason
        and acknowledgement.get("operation_id") == operation_id
        and isinstance(acknowledgement.get("ack_mono"), (int, float))
        and math.isfinite(float(acknowledgement["ack_mono"]))
        and float(acknowledgement["ack_mono"]) >= decision_time
        for acknowledgement in acknowledgements.values()
    )
    release_identity_complete = selected == revoked or (
        release_reason == "admission_episode_progress_fallback"
        and not selected
        and bool(revoked)
    )
    return (
        bool(revoked)
        and len(selected_values) == len(selected)
        and len(revoked_values) == len(revoked)
        and release_identity_complete
        and len(terminal_values) == len(set(terminal_values))
        and set(terminal_values) == revoked
        and release_reason in ACTION_RELEASE_REASONS
        and bool(operation_id)
        and math.isfinite(decision_time)
        and acknowledgements_complete
        and reclaim_audit.get("schema_version") == ACTION_RECLAIM_AUDIT_SCHEMA
        and set(reclaim_audit.get("action_event_attributed_lease_ids") or ()) == revoked
        and reclaim_audit.get("action_event_operation_ids") == [operation_id]
        and reclaim_audit.get("action_event_accounting_complete") is True
        and reclaim_audit.get("probe_matches_action_attribution") is True
    )


def _distinct_terminal_lease_ids(
    terminal_events: list[dict[str, Any]],
) -> list[str]:
    lease_ids = [str(event.get("lease_id") or "") for event in terminal_events]
    if any(not lease_id for lease_id in lease_ids):
        raise ValueError("terminal event is missing a lease generation ID")
    return sorted(set(lease_ids))


def _workflow_config(
    workflow_id: str,
    callback: Any,
    *,
    compression_max_tokens: int = COMPRESSION_MAX_TOKENS,
) -> dict[str, Any]:
    if not 0 < compression_max_tokens < MAX_MODEL_LEN:
        raise ValueError("compression_max_tokens must be within model context")
    config = p4w._workflow_config(workflow_id, callback)
    configurable = config["configurable"]
    configurable["max_concurrent_research_units"] = BRANCHES_PER_WORKFLOW
    configurable["max_react_tool_calls"] = 4
    configurable["research_model_max_tokens"] = SUPERVISOR_MAX_TOKENS
    configurable["compression_model_max_tokens"] = compression_max_tokens
    configurable["mcp_prompt"] = (
        "Live web search is disabled. Follow this exact researcher sequence: "
        "first call frozen_search once; next call think_tool once; next call "
        "frozen_fetch once on the best returned document; after the top-k gate, "
        "call ResearchComplete. Do not combine tools in one response."
    )
    return config


def _retention_is_clear(snapshot: dict[str, Any]) -> bool:
    return p4w._retention_is_clear(snapshot)


def _baseline_pre_reset_is_clean(
    snapshot: dict[str, Any],
    mode: ExperimentMode,
) -> bool:
    if mode.retention_contract != CONTINUUM_SOFT_V6:
        return _retention_is_clear(snapshot)
    retention = snapshot.get("continuum_hard_retention_snapshot") or {}
    hard_fields = (
        "active_retention_pointers",
        "active_recovery_pointers",
        "active_leases",
        "terminal_event_reservations",
    )
    return int(snapshot.get("used_blocks", -1)) == 0 and all(
        int(retention.get(field, 0)) == 0 for field in hard_fields
    )


def _merge_scheduler_snapshots(
    snapshots: list[dict[str, Any]],
) -> dict[str, Any]:
    if not snapshots:
        return {}
    merged = dict(snapshots[-1])
    for snapshot_field, identity in (
        ("continuum_hard_lease_events", "event_id"),
        ("continuum_hard_admission_observations", None),
        ("continuum_v6_pressure_actions", "action_id"),
    ):
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for snapshot in snapshots:
            for row in snapshot.get(snapshot_field) or ():
                if identity is None:
                    probe = row.get("probe") or {}
                    key = str(probe.get("attempt_id") or _sha256_json(row))
                else:
                    key = str(row.get(identity) or _sha256_json(row))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(row))
        merged[snapshot_field] = rows
    return merged


async def _run_natural_snapshot_monitor(
    control: Any,
    mode: ExperimentMode,
    request_prefixes: tuple[str, ...],
    pressure_window: PressureWindow,
    natural_capture: dict[str, Any],
    pressure_captures: list[dict[str, Any]],
    workflows_done: asyncio.Event,
    *,
    started: float,
    target_deadline: float,
    target_poll_s: float = PRESSURE_POLL_S,
    telemetry_drain_interval_s: float = NATURAL_TELEMETRY_DRAIN_INTERVAL_S,
) -> None:
    """Capture the first natural exposure, then drain evidence until completion."""

    if target_poll_s <= 0.0 or not math.isfinite(target_poll_s):
        raise ValueError("target_poll_s must be positive and finite")
    if telemetry_drain_interval_s <= 0.0 or not math.isfinite(
        telemetry_drain_interval_s
    ):
        raise ValueError("telemetry_drain_interval_s must be positive and finite")
    natural_capture.update(
        {
            "monitor_start_mono": started,
            "telemetry_drain_interval_s": telemetry_drain_interval_s,
            "post_exposure_drain_capture_count": 0,
            "post_target_deadline_drain_capture_count": 0,
        }
    )
    target_recorded = False
    target_search_closed = False
    while True:
        capture = await control.get("/accl-control/snapshot")
        pressure_captures.append(capture)
        accumulated = _merge_scheduler_snapshots(pressure_captures)
        if target_recorded:
            natural_capture["post_exposure_drain_capture_count"] += 1
        elif target_search_closed:
            natural_capture["post_target_deadline_drain_capture_count"] += 1
        else:
            observation = select_first_natural_target(
                accumulated, mode, request_prefixes=request_prefixes
            )
            if observation is not None:
                record_natural_target(
                    pressure_window, natural_capture, observation, accumulated
                )
                target_recorded = True
        if workflows_done.is_set():
            if not target_recorded and not target_search_closed:
                natural_capture.update(
                    {
                        "decision_snapshot": accumulated,
                        "probe_observed_mono": None,
                        "completed": True,
                        "target_absent": True,
                    }
                )
            natural_capture["telemetry_drain_completed_mono"] = time.monotonic()
            return
        if (
            not target_recorded
            and not target_search_closed
            and time.monotonic() >= target_deadline
        ):
            natural_capture.update(
                {
                    "decision_snapshot": accumulated,
                    "probe_observed_mono": None,
                    "completed": True,
                    "target_absent": True,
                    "target_search_closed_mono": time.monotonic(),
                }
            )
            target_search_closed = True
        interval_s = (
            telemetry_drain_interval_s
            if target_recorded or target_search_closed
            else target_poll_s
        )
        try:
            await asyncio.wait_for(workflows_done.wait(), timeout=interval_s)
        except TimeoutError:
            pass


def _request_matches(logical_id: str, runtime_id: str) -> bool:
    canonical_ids = (logical_id, f"chatcmpl-{logical_id}")
    return any(
        runtime_id == canonical or runtime_id.startswith(f"{canonical}-")
        for canonical in canonical_ids
    )


def _protocol_continuation_counter_evidence(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    before_counters = dict(
        (before.get("continuum_hard_admission_snapshot") or {}).get("counters") or {}
    )
    after_counters = dict(
        (after.get("continuum_hard_admission_snapshot") or {}).get("counters") or {}
    )
    expected = dict(PROTOCOL_CONTINUATION_COUNTER_EXPECTED)
    missing_before = sorted(set(expected) - set(before_counters))
    missing_after = sorted(set(expected) - set(after_counters))
    deltas = {
        key: int(after_counters.get(key, 0)) - int(before_counters.get(key, 0))
        for key in expected
    }
    return {
        "expected_deltas": expected,
        "observed_deltas": deltas,
        "missing_before_keys": missing_before,
        "missing_after_keys": missing_after,
        "passed": not missing_before and not missing_after and deltas == expected,
    }


def _conditional_lease_to_program(
    snapshot: dict[str, Any], lease_ids: list[str] | tuple[str, ...]
) -> dict[str, str]:
    candidate_ids = {str(lease_id) for lease_id in lease_ids}
    lease_to_program: dict[str, str] = {}
    for event in snapshot.get("continuum_hard_lease_events") or ():
        lease_id = str(event.get("lease_id") or "")
        if (
            event.get("event_type") != "acquired"
            or lease_id not in candidate_ids
            or event.get("source_turn_index") != 2
            or event.get("expected_child_turn_index") != 3
        ):
            continue
        program_id = str(event.get("workflow_id") or "")
        previous = lease_to_program.setdefault(lease_id, program_id)
        if previous != program_id:
            raise ValueError(f"lease {lease_id} maps to multiple programs")
    return lease_to_program


def _target_pressure_probe(
    snapshot: dict[str, Any],
    pressure_request_id: str,
    *,
    before_mono: float | None = None,
    required_program_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    observations = list(snapshot.get("continuum_hard_admission_observations") or ())
    candidates = [
        row
        for row in observations
        if _request_matches(
            pressure_request_id,
            str((row.get("probe") or {}).get("request_id")),
        )
        and row.get("actual_outcome") == "kv_blocked"
        and bool(
            ((row.get("probe") or {}).get("counterfactual") or {}).get(
                "kv_admission_flip"
            )
        )
        and bool((row.get("probe") or {}).get("subset_enumeration_complete"))
        and (
            before_mono is None
            or float((row.get("probe") or {}).get("decision_time", math.inf))
            <= before_mono
        )
    ]
    if required_program_ids is not None:
        candidates = [
            row
            for row in candidates
            if set(
                _conditional_lease_to_program(
                    snapshot,
                    list((row.get("probe") or {}).get("lease_ids") or ()),
                ).values()
            )
            == required_program_ids
        ]
    if not candidates:
        return None
    return dict(candidates[0])


def analyze_target_probe(
    snapshot: dict[str, Any],
    pressure_request_id: str,
    coordinators: list[dict[str, Any]],
) -> dict[str, Any] | None:
    branch_programs = {
        str(branch["program_id"])
        for coordinator in coordinators
        for branch in coordinator["branches"]
    }
    decision_times = [
        float(row["decision_mono"])
        for row in coordinators
        if row.get("decision_mono") is not None
    ]
    if len(decision_times) != len(coordinators):
        return None
    observation = _target_pressure_probe(
        snapshot,
        pressure_request_id,
        before_mono=min(decision_times),
        required_program_ids=branch_programs,
    )
    if observation is None:
        return None
    probe = dict(observation["probe"])
    feasible = [
        dict(row)
        for row in probe.get("subset_counterfactuals") or ()
        if bool((row.get("counterfactual") or {}).get("kv_admission_flip"))
    ]
    if not feasible:
        return None
    v4 = p4y.select_v4_shadow(feasible)
    v5 = p4y.select_v5_shadow(feasible)
    replay_v4_lease_ids = tuple(str(value) for value in v4["lease_ids"])
    replay_v5_lease_ids = tuple(str(value) for value in v5["lease_ids"])
    runtime_v4_lease_ids = tuple(
        str(value)
        for value in probe.get("critical_path_selected_subset_lease_ids") or ()
    )
    runtime_v5_lease_ids = tuple(
        str(value)
        for value in probe.get("expected_loss_selected_subset_lease_ids") or ()
    )
    runtime_selected_lease_ids = tuple(
        str(value) for value in probe.get("selected_subset_lease_ids") or ()
    )
    candidate_lease_ids = [str(value) for value in probe.get("lease_ids") or ()]
    lease_to_program = _conditional_lease_to_program(snapshot, candidate_lease_ids)
    winners = {
        program_id
        for coordinator in coordinators
        for program_id in coordinator["selected_program_ids"]
    }

    def selected_programs(subset: dict[str, Any]) -> list[str]:
        return sorted(
            {
                lease_to_program.get(str(lease_id), "missing")
                for lease_id in subset.get("lease_ids") or ()
            }
        )

    v4_programs = selected_programs(v4)
    v5_programs = selected_programs(v5)
    candidate_programs = sorted(
        {
            lease_to_program[str(lease_id)]
            for lease_id in candidate_lease_ids
            if str(lease_id) in lease_to_program
        }
    )
    counterfactual = dict(probe.get("counterfactual") or {})
    pruned = branch_programs - winners

    def subset_programs(subset: dict[str, Any]) -> set[str]:
        return {
            lease_to_program[str(lease_id)]
            for lease_id in subset.get("lease_ids") or ()
            if str(lease_id) in lease_to_program
        }

    feasible_program_sets = [subset_programs(subset) for subset in feasible]
    feasible_all_conditional = [
        all(
            str(lease_id) in lease_to_program
            for lease_id in subset.get("lease_ids") or ()
        )
        for subset in feasible
    ]
    return {
        "request_id": pressure_request_id,
        "actual_outcome": observation.get("actual_outcome"),
        "candidate_lease_ids": sorted(candidate_lease_ids),
        "required_reclaim_blocks": int(probe.get("required_reclaim_blocks", 0)),
        "num_new_local_computed_tokens": int(
            probe.get("num_new_local_computed_tokens", 0)
        ),
        "num_new_tokens": int(probe.get("num_new_tokens", 0)),
        "free_blocks_now": int(counterfactual.get("free_blocks_now", 0)),
        "full_available_blocks_now": int(
            counterfactual.get("full_available_blocks_now", 0)
        ),
        "step_available_blocks_now": int(
            counterfactual.get("step_available_blocks_now", 0)
        ),
        "full_required_blocks_now": int(
            counterfactual.get("full_required_blocks_now", 0)
        ),
        "step_required_blocks_now": int(
            counterfactual.get("step_required_blocks_now", 0)
        ),
        "prefix_hit_blocks": int(counterfactual.get("prefix_hit_blocks", 0)),
        "candidate_overlap_blocks": int(
            counterfactual.get("candidate_overlap_blocks", 0)
        ),
        "watermark_blocks": int(counterfactual.get("watermark_blocks", 0)),
        "reserved_blocks": int(counterfactual.get("reserved_blocks", 0)),
        "full_gate_enabled": bool(counterfactual.get("full_gate_enabled")),
        "blocking_gates_now": sorted(
            str(value) for value in counterfactual.get("blocking_gates_now") or ()
        ),
        "decision_time": float(probe.get("decision_time", 0.0)),
        "conditional_candidate_lease_ids": sorted(lease_to_program),
        "nonconditional_candidate_lease_ids": sorted(
            set(candidate_lease_ids) - set(lease_to_program)
        ),
        "candidate_program_ids": candidate_programs,
        "candidate_branch_program_ids": sorted(
            set(candidate_programs) & branch_programs
        ),
        "feasible_subsets": len(feasible),
        "v4_program_ids": v4_programs,
        "v5_program_ids": v5_programs,
        "replay_v4_lease_ids": list(replay_v4_lease_ids),
        "replay_v5_lease_ids": list(replay_v5_lease_ids),
        "runtime_v4_lease_ids": list(runtime_v4_lease_ids),
        "runtime_v5_lease_ids": list(runtime_v5_lease_ids),
        "runtime_selected_lease_ids": list(runtime_selected_lease_ids),
        "runtime_v4_matches_replay": runtime_v4_lease_ids == replay_v4_lease_ids,
        "runtime_v5_matches_replay": runtime_v5_lease_ids == replay_v5_lease_ids,
        "runtime_selected_matches_v5": runtime_selected_lease_ids
        == runtime_v5_lease_ids,
        "v4_winner_victims": sorted(set(v4_programs) & winners),
        "v5_winner_victims": sorted(set(v5_programs) & winners),
        "v4_expected_loss": float(v4.get("critical_path_weight", 0.0)),
        "v5_expected_loss": float(v5.get("critical_path_weight", 0.0)),
        "v4_unmapped_lease_ids": sorted(
            str(lease_id)
            for lease_id in v4.get("lease_ids") or ()
            if str(lease_id) not in lease_to_program
        ),
        "v5_unmapped_lease_ids": sorted(
            str(lease_id)
            for lease_id in v5.get("lease_ids") or ()
            if str(lease_id) not in lease_to_program
        ),
        "feasible_winner_victim_subset_exists": any(
            all_conditional and bool(programs & winners)
            for programs, all_conditional in zip(
                feasible_program_sets, feasible_all_conditional, strict=True
            )
        ),
        "feasible_pruned_only_subset_exists": any(
            all_conditional and bool(programs) and programs <= pruned
            for programs, all_conditional in zip(
                feasible_program_sets, feasible_all_conditional, strict=True
            )
        ),
        "revocation_policy": str(probe.get("revocation_policy") or ""),
        "episode_attempt_index": int(probe.get("episode_attempt_index", 0)),
        "progress_fallback_applied": bool(probe.get("progress_fallback_applied")),
        "revoked_lease_ids": list(probe.get("revoked_lease_ids") or ()),
        "revocation_applied": bool(probe.get("revocation_applied")),
    }


def analyze_natural_target(
    snapshot: dict[str, Any],
    observation: dict[str, Any] | None,
    coordinators: list[dict[str, Any]],
    mode: ExperimentMode,
    requests: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if observation is None:
        return None
    probe = dict(observation.get("probe") or {})
    feasible = [
        dict(row)
        for row in probe.get("subset_counterfactuals") or ()
        if bool((row.get("counterfactual") or {}).get("kv_admission_flip"))
    ]
    if not feasible:
        return None
    replay_v4_result = p4y.select_v4_shadow(feasible)
    replay_v5_result = p4y.select_v5_shadow(feasible)
    replay_v4 = tuple(str(value) for value in replay_v4_result["lease_ids"])
    replay_v5 = tuple(str(value) for value in replay_v5_result["lease_ids"])
    runtime_v4 = tuple(
        str(value)
        for value in probe.get("critical_path_selected_subset_lease_ids") or ()
    )
    runtime_v5 = tuple(
        str(value)
        for value in probe.get("expected_loss_selected_subset_lease_ids") or ()
    )
    runtime_adaptive_headroom = tuple(
        str(value)
        for value in probe.get("adaptive_headroom_selected_subset_lease_ids") or ()
    )
    runtime_criticality_blind = tuple(
        str(value)
        for value in probe.get(
            "criticality_blind_budget_matched_subset_lease_ids"
        )
        or ()
    )
    runtime_selected = tuple(
        str(value) for value in probe.get("selected_subset_lease_ids") or ()
    )
    selected_counterfactuals = [
        row
        for row in feasible
        if {str(value) for value in row.get("lease_ids") or ()} == set(runtime_selected)
    ]
    predicted_marginal_reclaimable_blocks = (
        int(
            (selected_counterfactuals[0].get("counterfactual") or {}).get(
                "marginal_reclaimable_blocks",
                0,
            )
        )
        if len(selected_counterfactuals) == 1
        else None
    )
    candidate_ids = sorted(str(value) for value in probe.get("lease_ids") or ())
    decision_time = float(probe.get("decision_time", 0.0))
    events = list(snapshot.get("continuum_hard_lease_events") or ())
    revoked_lease_ids = [str(value) for value in probe.get("revoked_lease_ids") or ()]
    action_release_reason = _expected_action_release_reason(probe)
    action_terminal_events = _corresponding_action_terminal_events(
        events,
        revoked_lease_ids,
        decision_time=decision_time,
        release_reason=action_release_reason,
        run_id=mode.run_id,
        phase=mode.phase,
    )
    action_operation_ids = sorted(
        {_action_operation_id(event) for event in action_terminal_events}
    )
    action_release_operation_id = (
        action_operation_ids[0]
        if len(action_operation_ids) == 1 and action_operation_ids[0]
        else None
    )
    release_acknowledgements = {}
    for lease_id in revoked_lease_ids:
        terminal_events = [
            event
            for event in action_terminal_events
            if str(event.get("lease_id") or "") == lease_id
        ]
        release_acknowledgements[lease_id] = (
            {
                "acknowledged": True,
                "ack_mono": min(float(event["timestamp"]) for event in terminal_events),
                "source": "hard_kv_lease_terminal_event",
                "reason": str(terminal_events[0].get("reason") or ""),
                "operation_id": _action_operation_id(terminal_events[0]),
            }
            if terminal_events
            else {
                "acknowledged": False,
                "ack_mono": None,
                "source": None,
                "reason": None,
                "operation_id": None,
            }
        )
    required_reclaim_blocks = int(probe.get("required_reclaim_blocks", 0))
    probe_reclaimed_blocks = int(probe.get("revoked_marginal_reclaimable_blocks", 0))
    reclaim_audit = action_reclaim_audit(
        action_terminal_events,
        predicted_reclaimed_blocks=predicted_marginal_reclaimable_blocks,
        probe_reclaimed_blocks=probe_reclaimed_blocks,
        required_reclaim_blocks=required_reclaim_blocks,
    )
    active_ids = reconstruct_active_lease_ids(
        events,
        decision_time,
        run_id=mode.run_id,
        phase=mode.phase,
    )
    mapping = lease_program_turn_mapping(
        events,
        candidate_ids,
        run_id=mode.run_id,
        phase=mode.phase,
    )
    acquired_at = {
        lease_id: min(
            float(event["timestamp"])
            for event in events
            if event.get("event_type") == "acquired"
            and str(event.get("lease_id") or "") == lease_id
            and event.get("run_id") == mode.run_id
            and event.get("phase") == mode.phase
        )
        for lease_id in mapping
    }
    value_signal_causal = True
    candidate_wait_classes: dict[str, str | None] = {}
    if requests is not None:
        for lease_id, lineage in mapping.items():
            source_rows = [
                row
                for row in requests
                if row.get("program_id") == lineage["program_id"]
                and int(row.get("turn_index", -1)) == lineage["source_turn_index"]
            ]
            if len(source_rows) != 1:
                value_signal_causal = False
                break
            source_row = source_rows[0]
            candidate_wait_classes[lease_id] = source_row.get(
                "produced_dependency_wait_class",
                source_row.get("dependency_wait_class"),
            )
            signal = source_row.get("online_signal")
            if (
                signal is not None
                and float(signal["signal_frozen_mono"]) > acquired_at[lease_id]
            ):
                value_signal_causal = False
                break
    winner_program_ids = {
        str(program_id)
        for coordinator in coordinators
        for program_id in coordinator.get("selected_program_ids") or ()
    }
    branch_program_ids = {
        str(branch["program_id"])
        for coordinator in coordinators
        for branch in coordinator.get("branches") or ()
    }
    pruned_program_ids = branch_program_ids - winner_program_ids

    def subset_program_ids(subset: dict[str, Any]) -> set[str]:
        return {
            str(mapping[lease_id]["program_id"])
            for lease_id in (str(value) for value in subset.get("lease_ids") or ())
            if lease_id in mapping
        }

    v4_program_ids = subset_program_ids({"lease_ids": replay_v4})
    v5_program_ids = subset_program_ids({"lease_ids": replay_v5})
    fanout_join_lease_ids = {
        lease_id
        for lease_id, wait_class in candidate_wait_classes.items()
        if wait_class == FANOUT_JOIN_PENDING
    }
    winner_lease_ids = {
        lease_id
        for lease_id, lineage in mapping.items()
        if str(lineage["program_id"]) in winner_program_ids
    }

    def is_low_value_branch_only(subset: dict[str, Any]) -> bool:
        lease_ids = {str(value) for value in subset.get("lease_ids") or ()}
        return bool(lease_ids) and all(
            lease_id in mapping
            and str(mapping[lease_id]["program_id"]) in pruned_program_ids
            for lease_id in lease_ids
        )

    feasible_low_value_branch_only = any(
        is_low_value_branch_only(row) for row in feasible
    )
    protected_lease_ids = fanout_join_lease_ids | winner_lease_ids
    v5_protects_priority = not feasible_low_value_branch_only or not (
        set(replay_v5) & protected_lease_ids
    )
    v5_prefers_low_value = not feasible_low_value_branch_only or (
        bool(v5_program_ids) and v5_program_ids <= pruned_program_ids
    )
    fetch_times = [
        float(branch["fetch_observed_mono"])
        for coordinator in coordinators
        for branch in coordinator.get("branches") or ()
        if branch.get("fetch_observed_mono") is not None
    ]
    topk_times = [
        float(coordinator["decision_mono"])
        for coordinator in coordinators
        if coordinator.get("decision_mono") is not None
    ]
    expected_runtime = (
        runtime_criticality_blind
        if mode.policy.startswith(
            "selective_episode_v5_adaptive_headroom_criticality_blind"
        )
        else
        runtime_adaptive_headroom
        if mode.policy == "selective_episode_v5_adaptive_headroom"
        else runtime_v5
        if mode.policy == "selective_episode_v5"
        else runtime_v4
    )
    target = {
        "attempt_id": str(probe.get("attempt_id") or ""),
        "request_id": str(probe.get("request_id") or ""),
        "decision_time": decision_time,
        "episode_blocked_ms": float(probe["episode_blocked_ms"]),
        "actual_outcome": observation.get("actual_outcome"),
        "prediction_consistent": bool(observation.get("prediction_consistent")),
        "candidate_lease_ids": candidate_ids,
        "candidate_count": len(candidate_ids),
        "required_reclaim_blocks": required_reclaim_blocks,
        "predicted_marginal_reclaimable_blocks": (
            predicted_marginal_reclaimable_blocks
        ),
        "expected_active_lease_ids": active_ids,
        "candidate_set_matches_active": candidate_ids == active_ids,
        "lease_program_turn": mapping,
        "all_candidates_mapped": set(mapping) == set(candidate_ids),
        "candidate_wait_classes": candidate_wait_classes,
        "candidate_wait_classes_complete": set(candidate_wait_classes)
        == set(candidate_ids),
        "fanout_join_candidate_lease_ids": sorted(fanout_join_lease_ids),
        "winner_candidate_lease_ids": sorted(winner_lease_ids),
        "winner_program_ids": sorted(winner_program_ids),
        "pruned_program_ids": sorted(pruned_program_ids),
        "v4_program_ids": sorted(v4_program_ids),
        "v5_program_ids": sorted(v5_program_ids),
        "feasible_low_value_branch_only_subset_exists": (
            feasible_low_value_branch_only
        ),
        "v5_protects_fanout_and_winners_when_feasible": v5_protects_priority,
        "v5_prefers_low_value_branches_when_feasible": v5_prefers_low_value,
        "v4_expected_loss": float(replay_v4_result.get("critical_path_weight", 0.0)),
        "v5_expected_loss": float(replay_v5_result.get("critical_path_weight", 0.0)),
        "v5_expected_loss_noninferior": float(
            replay_v5_result.get("critical_path_weight", 0.0)
        )
        <= float(replay_v4_result.get("critical_path_weight", 0.0)),
        "candidate_acquisitions_precede_decision": all(
            timestamp <= decision_time for timestamp in acquired_at.values()
        ),
        "value_signals_precede_acquisition": value_signal_causal,
        "subset_enumeration_complete": bool(probe.get("subset_enumeration_complete")),
        "replay_v4_lease_ids": list(replay_v4),
        "replay_v5_lease_ids": list(replay_v5),
        "runtime_v4_lease_ids": list(runtime_v4),
        "runtime_v5_lease_ids": list(runtime_v5),
        "runtime_adaptive_headroom_lease_ids": list(runtime_adaptive_headroom),
        "runtime_criticality_blind_lease_ids": list(runtime_criticality_blind),
        "criticality_aware_shadow_lease_ids": list(
            probe.get("criticality_aware_shadow_subset_lease_ids") or ()
        ),
        "criticality_aware_shadow_reclaimable_blocks": int(
            probe.get("criticality_aware_shadow_reclaimable_blocks", 0)
        ),
        "criticality_blind_reclaimable_blocks": int(
            probe.get("criticality_blind_budget_matched_reclaimable_blocks", 0)
        ),
        "criticality_blind_matched_candidate_count": int(
            probe.get("criticality_blind_budget_matched_candidate_count", 0)
        ),
        "criticality_blind_budget_match": bool(
            probe.get("criticality_blind_budget_match")
        ),
        "criticality_blind_deficit_match": bool(
            probe.get("criticality_blind_deficit_match")
        ),
        "criticality_blind_capacity_match": bool(
            probe.get("criticality_blind_capacity_match")
        ),
        "criticality_blind_capacity_tolerance_blocks": int(
            probe.get("criticality_blind_capacity_tolerance_blocks", 0)
        ),
        "criticality_blind_capacity_block_delta": int(
            probe.get("criticality_blind_capacity_block_delta", 0)
        ),
        "criticality_blind_alternative_candidate_count": int(
            probe.get("criticality_blind_alternative_candidate_count", 0)
        ),
        "criticality_blind_forced_alternative": bool(
            probe.get("criticality_blind_forced_alternative")
        ),
        "criticality_blind_critical_tuple_contrast": bool(
            probe.get("criticality_blind_critical_tuple_contrast")
        ),
        "criticality_blind_matching_contract": probe.get(
            "criticality_blind_matching_contract"
        ),
        "criticality_blind_victim_contrast": bool(
            probe.get("criticality_blind_victim_contrast")
        ),
        "adaptive_headroom_extra_lease_ids": list(
            probe.get("adaptive_headroom_extra_lease_ids") or ()
        ),
        "adaptive_headroom_extra_reclaimable_blocks": int(
            probe.get("adaptive_headroom_extra_reclaimable_blocks", 0)
        ),
        "runtime_selected_lease_ids": list(runtime_selected),
        "runtime_v4_matches_replay": runtime_v4 == replay_v4,
        "runtime_v5_matches_replay": runtime_v5 == replay_v5,
        "runtime_selected_matches_policy": runtime_selected == expected_runtime,
        "revocation_policy": str(probe.get("revocation_policy") or ""),
        "revocation_applied": bool(probe.get("revocation_applied")),
        "revoked_lease_ids": revoked_lease_ids,
        "action_release_reason": action_release_reason,
        "action_release_operation_id": action_release_operation_id,
        "action_terminal_lease_ids": _distinct_terminal_lease_ids(
            action_terminal_events
        ),
        "revoked_marginal_reclaimable_blocks": probe_reclaimed_blocks,
        "reclaim_conservation_audit": reclaim_audit,
        "release_acknowledgements": release_acknowledgements,
        "decision_precedes_fetch_evidence": bool(fetch_times)
        and decision_time <= min(fetch_times),
        "decision_precedes_final_topk": bool(topk_times)
        and decision_time <= min(topk_times),
    }
    target["action_conservation"] = action_conservation(target)
    return target


def _output_budget_evidence(
    rows: list[dict[str, Any]], cap_tokens: int
) -> dict[str, Any]:
    output_tokens = [int(row.get("output_tokens", 0)) for row in rows]
    maximum = max(output_tokens, default=0)
    outside_cap_count = sum(
        tokens <= 0 or tokens > cap_tokens for tokens in output_tokens
    )
    boundary_rows = [
        row
        for row, tokens in zip(rows, output_tokens, strict=True)
        if tokens == cap_tokens
    ]
    return {
        "status": (
            "HARD_FAIL_OUTSIDE_CAP"
            if outside_cap_count
            else "ADVISORY_ZERO_HEADROOM"
            if boundary_rows
            else "CLEAR"
        ),
        "cap_tokens": cap_tokens,
        "max_output_tokens": maximum,
        "min_output_headroom_tokens": cap_tokens - maximum,
        "boundary_hit_count": len(boundary_rows),
        "outside_cap_count": outside_cap_count,
        "boundary_hits": [
            {
                "sequence": int(row.get("sequence", -1)),
                "request_id": str(row.get("request_id") or ""),
                "program_id": str(row.get("program_id") or ""),
                "turn_index": int(row.get("turn_index", -1)),
                "output_tokens": int(row.get("output_tokens", 0)),
                "finish_reason": row.get("finish_reason"),
            }
            for row in boundary_rows
        ],
        "all_outputs_positive_and_within_cap": bool(rows)
        and all(0 < tokens <= cap_tokens for tokens in output_tokens),
    }


def _required_tool_outputs_complete(
    rows: list[dict[str, Any]], *, expected_count: int, cap_tokens: int
) -> bool:
    budget = _output_budget_evidence(rows, cap_tokens)
    return (
        len(rows) == expected_count
        and all(
            int((row.get("effective_request") or {}).get("max_tokens", -1))
            == cap_tokens
            and row.get("finish_reason") == "tool_calls"
            for row in rows
        )
        and budget["all_outputs_positive_and_within_cap"]
    )


def evaluate(
    workflows: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    coordinators: list[dict[str, Any]],
    state_events: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    snapshot: dict[str, Any],
    final_reset: dict[str, Any],
    post_reset_snapshot: dict[str, Any],
    pressure_request_id: str,
    pressure_geometry_observed: dict[str, Any],
) -> dict[str, Any]:
    graph_requests = [row for row in requests if row["node"] != "p4z_pressure"]
    node_mix = Counter(str(row["node"]) for row in graph_requests)
    branch_rows = [row for row in requests if row["node"] == "researcher"]
    rows_by_program: dict[str, list[dict[str, Any]]] = {}
    for row in branch_rows:
        rows_by_program.setdefault(str(row["program_id"]), []).append(row)
    selected = {
        program_id
        for coordinator in coordinators
        for program_id in coordinator["selected_program_ids"]
    }
    all_branches = {
        str(branch["program_id"])
        for coordinator in coordinators
        for branch in coordinator["branches"]
    }
    pruned = all_branches - selected
    raw_pressure_observation = _target_pressure_probe(
        snapshot,
        pressure_request_id,
        required_program_ids=all_branches,
    )
    target_probe = analyze_target_probe(snapshot, pressure_request_id, coordinators)
    scientific = snapshot.get("continuum_hard_scientific_status") or {}
    selected_events = [row for row in state_events if row["source"] == "topk_selected"]
    pruned_events = [row for row in state_events if row["source"] == "topk_pruned"]
    terminal_events = [
        row for row in state_events if row["state"] == "terminal_confirmed"
    ]
    supervisor_pending_events = [
        row for row in state_events if row["source"] == "supervisor_continuation"
    ]
    brief_rows = [row for row in requests if row["node"] == "write_research_brief"]
    supervisor_rows = [row for row in requests if row["node"] == "supervisor"]
    pressure_rows = [row for row in requests if row["node"] == "p4z_pressure"]
    default_adapter_rows = [
        row
        for row in requests
        if row["node"] not in {"write_research_brief", "p4z_pressure"}
    ]
    decision_times = [
        float(row["decision_mono"])
        for row in coordinators
        if row["decision_mono"] is not None
    ]
    researcher_output_budget = _output_budget_evidence(
        branch_rows, RESEARCHER_MAX_TOKENS
    )
    turn2_rows = [
        row for row in branch_rows if int(row["turn_index"]) == PROBE_TURNS - 1
    ]
    benefit_by_program = {
        str(row["program_id"]): float(row["prefix_benefit_ms"]) for row in turn2_rows
    }
    if target_probe is not None:
        v4_programs = set(target_probe["v4_program_ids"])
        v5_programs = set(target_probe["v5_program_ids"])

        def posterior_loss(programs: set[str], winners: set[str]) -> float:
            return sum(
                benefit_by_program.get(program_id, 0.0)
                for program_id in programs & winners
            )

        v4_posterior = posterior_loss(v4_programs, selected)
        v5_posterior = posterior_loss(v5_programs, selected)
        per_workflow = []
        for coordinator in coordinators:
            workflow_winners = set(coordinator["selected_program_ids"])
            per_workflow.append(
                {
                    "workflow_id": coordinator["workflow_id"],
                    "v4_posterior_winner_benefit_loss_ms": posterior_loss(
                        v4_programs, workflow_winners
                    ),
                    "v5_posterior_winner_benefit_loss_ms": posterior_loss(
                        v5_programs, workflow_winners
                    ),
                }
            )
        target_probe.update(
            {
                "v4_posterior_winner_benefit_loss_ms": v4_posterior,
                "v5_posterior_winner_benefit_loss_ms": v5_posterior,
                "posterior_winner_benefit_saved_ms": (v4_posterior - v5_posterior),
                "posterior_loss_by_workflow": per_workflow,
            }
        )
    checks = {
        "two_workflows_completed": len(workflows) == 2
        and all(bool(row.get("final_report")) for row in workflows),
        "no_runtime_errors": not errors,
        "coordinator_protocol_clean": all(
            not row["protocol_errors"] for row in coordinators
        ),
        "planner_ranks_match_frozen_candidate_order": all(
            sorted(int(branch["planner_rank"]) for branch in row["branches"])
            == list(range(BRANCHES_PER_WORKFLOW))
            for row in coordinators
        ),
        "topology_exact": len(all_branches) == 6
        and len(selected) == 2
        and len(pruned) == 4,
        "equal_probe_sequence_exact": all(
            branch["tool_sequence"] == ["frozen_search", "think_tool", "frozen_fetch"]
            for coordinator in coordinators
            for branch in coordinator["branches"]
        ),
        "selected_only_continues": all(
            sorted(int(row["turn_index"]) for row in rows_by_program[program_id])
            == [0, 1, 2, 3]
            for program_id in selected
        )
        and all(
            sorted(int(row["turn_index"]) for row in rows_by_program[program_id])
            == [0, 1, 2]
            for program_id in pruned
        ),
        "node_mix_exact": node_mix
        == {
            "write_research_brief": 2,
            "supervisor": 6,
            "researcher": 20,
            "compress_research": 2,
            "final_report_generation": 2,
        },
        "brief_request_adapter_exact": len(brief_rows) == 2
        and all(
            int(row["effective_request"]["max_tokens"]) == BRIEF_MAX_TOKENS
            and row["effective_request"]["chat_template_kwargs"]
            == {"enable_thinking": False}
            for row in brief_rows
        ),
        "supervisor_cap_and_tool_finish_exact": len(supervisor_rows) == 6
        and all(
            int(row["effective_request"]["max_tokens"]) == SUPERVISOR_MAX_TOKENS
            and row.get("finish_reason") == "tool_calls"
            and 0 < int(row.get("output_tokens", 0)) < SUPERVISOR_MAX_TOKENS
            for row in supervisor_rows
        ),
        "all_model_nodes_no_think_exact": all(
            row["effective_request"]["chat_template_kwargs"]
            == {"enable_thinking": False}
            for row in default_adapter_rows
        ),
        "researcher_cap_and_tool_finish_exact": _required_tool_outputs_complete(
            branch_rows,
            expected_count=20,
            cap_tokens=RESEARCHER_MAX_TOKENS,
        ),
        "researcher_tool_choice_exact": len(branch_rows) == 20
        and all(
            row["effective_request"].get("tool_choice") == RESEARCHER_TOOL_CHOICE
            for row in branch_rows
        ),
        "one_pressure_request": sum(row["node"] == "p4z_pressure" for row in requests)
        == 1,
        "pressure_request_adapter_exact": len(pressure_rows) == 1
        and int(pressure_rows[0]["effective_request"]["max_tokens"] or 0) == 1
        and pressure_rows[0]["effective_request"]["chat_template_kwargs"]
        == {"enable_thinking": False},
        "pressure_submitted_before_topk": len(pressure_rows) == 1
        and len(decision_times) == 2
        and float(pressure_rows[0]["submit_mono"]) <= min(decision_times),
        "scheduler_pressure_decision_precedes_topk": target_probe is not None
        and len(decision_times) == 2
        and float(target_probe["decision_time"]) <= min(decision_times),
        "scheduler_pressure_decision_precedes_fetch_evidence": (
            target_probe is not None
            and all(
                float(target_probe["decision_time"])
                <= float(branch["fetch_observed_mono"])
                for coordinator in coordinators
                for branch in coordinator["branches"]
            )
        ),
        "prompt_token_counts_exact": all(
            int(row["prompt_tokens_local"]) == int(row["input_tokens"])
            for row in requests
        ),
        "online_signal_whitelist": all(
            set(row["online_signal"] or {}) == ONLINE_SIGNAL_FIELDS
            for row in branch_rows
            if int(row["turn_index"]) == 2
        ),
        "signal_precedes_conditional_source": all(
            float(row["online_signal"]["signal_frozen_mono"])
            <= float(row["submit_mono"])
            for row in branch_rows
            if int(row["turn_index"]) == 2
        ),
        "topk_state_updates_exact": len(selected_events) == 2
        and len(pruned_events) == 4
        and all(
            (row["result"] or {}).get("status") == "updated" for row in selected_events
        )
        and all(
            (row["result"] or {}).get("status") == "released" for row in pruned_events
        ),
        "supervisor_pending_updates_exact": len(supervisor_pending_events) == 4
        and all(
            row["state"] == "confirmed_pending"
            and (row["result"] or {}).get("status") == "updated"
            for row in supervisor_pending_events
        ),
        "state_ack_precedes_selected_child": all(
            float(event["ack_mono"])
            <= min(
                float(row["submit_mono"])
                for row in rows_by_program[event["program_id"]]
                if int(row["turn_index"]) == 3
            )
            for event in selected_events
        ),
        "all_branch_leases_terminal": len(
            {
                row["program_id"]
                for row in terminal_events
                if row["program_id"] in all_branches
            }
        )
        == 6,
        "pressure_flip_observed": raw_pressure_observation is not None,
        "causal_pressure_probe_observed": target_probe is not None,
        "six_conditional_branches_in_pressure_probe": target_probe is not None
        and len(target_probe["conditional_candidate_lease_ids"]) == 6
        and len(target_probe["candidate_branch_program_ids"]) == 6
        and len(target_probe["nonconditional_candidate_lease_ids"]) == 2,
        "adaptive_pressure_geometry_exact": target_probe is not None
        and int(pressure_geometry_observed.get("target_reclaim_blocks", -1))
        == TARGET_RECLAIM_BLOCKS
        and int(target_probe["required_reclaim_blocks"]) == TARGET_RECLAIM_BLOCKS
        and int(target_probe["free_blocks_now"])
        == int(pressure_geometry_observed.get("free_blocks_snapshot", -1))
        and int(target_probe["full_available_blocks_now"])
        == int(target_probe["free_blocks_now"])
        and int(target_probe["step_available_blocks_now"])
        == int(target_probe["free_blocks_now"])
        and int(target_probe["full_required_blocks_now"])
        == int(pressure_geometry_observed.get("target_full_blocks", -1))
        and int(target_probe["step_required_blocks_now"])
        == int(target_probe["full_required_blocks_now"])
        and int(target_probe["num_new_local_computed_tokens"]) == 0
        and int(target_probe["num_new_tokens"])
        == int(pressure_geometry_observed.get("prompt_tokens_local", -1))
        and int(target_probe["prefix_hit_blocks"]) == 0
        and int(target_probe["candidate_overlap_blocks"]) == 0
        and int(target_probe["watermark_blocks"]) == 0
        and int(target_probe["reserved_blocks"]) == 0
        and bool(target_probe["full_gate_enabled"])
        and set(target_probe["blocking_gates_now"]) == {"full", "step"},
        "pressure_candidate_set_stable": target_probe is not None
        and set(target_probe["candidate_lease_ids"])
        == set(pressure_geometry_observed.get("active_lease_ids") or ())
        and len(pressure_geometry_observed.get("active_lease_ids") or ()) == 8
        and int(pressure_geometry_observed.get("active_lease_count_snapshot", -1)) == 8
        and float(pressure_geometry_observed.get("geometry_snapshot_mono", math.inf))
        <= float(pressure_geometry_observed.get("submit_mono", -math.inf))
        <= float(target_probe["decision_time"]),
        "topk_documents_causally_aligned": all(
            bool(row["topk_evidence"]["fetch_matches_search_top1"])
            and bool(row["topk_evidence"]["candidate_documents_unique"])
            for row in coordinators
        ),
        "topk_cutoff_has_strict_rubric_margin": all(
            bool(row["topk_evidence"]["topk_cutoff_untied"]) for row in coordinators
        ),
        "winner_and_pruned_release_options_feasible": target_probe is not None
        and bool(target_probe["feasible_winner_victim_subset_exists"])
        and bool(target_probe["feasible_pruned_only_subset_exists"]),
        "v4_v5_selector_divergence": target_probe is not None
        and target_probe["v4_program_ids"] != target_probe["v5_program_ids"],
        "v4_shadow_sacrifices_confirmed_winner": target_probe is not None
        and bool(target_probe["v4_winner_victims"]),
        "v5_shadow_avoids_confirmed_winner": target_probe is not None
        and not target_probe["v5_winner_victims"],
        "v5_realized_winner_loss_strictly_lower": target_probe is not None
        and len(target_probe["v5_winner_victims"])
        < len(target_probe["v4_winner_victims"]),
        "posterior_benefit_inputs_exact": len(turn2_rows) == 6
        and len(benefit_by_program) == 6
        and set(benefit_by_program) == all_branches
        and all(
            math.isfinite(value) and value > 0.0
            for value in benefit_by_program.values()
        ),
        "v5_posterior_winner_benefit_loss_strictly_lower": target_probe is not None
        and float(target_probe["v5_posterior_winner_benefit_loss_ms"])
        < float(target_probe["v4_posterior_winner_benefit_loss_ms"]),
        "v5_posterior_winner_benefit_loss_zero": target_probe is not None
        and float(target_probe["v5_posterior_winner_benefit_loss_ms"]) == 0.0,
        "posterior_noninferior_each_workflow": target_probe is not None
        and all(
            float(row["v5_posterior_winner_benefit_loss_ms"])
            <= float(row["v4_posterior_winner_benefit_loss_ms"])
            for row in target_probe["posterior_loss_by_workflow"]
        ),
        "v5_expected_loss_strictly_lower": target_probe is not None
        and float(target_probe["v5_expected_loss"])
        < float(target_probe["v4_expected_loss"]),
        "selector_victims_are_conditional_branches": target_probe is not None
        and not target_probe["v4_unmapped_lease_ids"]
        and not target_probe["v5_unmapped_lease_ids"],
        "runtime_selectors_match_independent_replay": target_probe is not None
        and bool(target_probe["runtime_v4_matches_replay"])
        and bool(target_probe["runtime_v5_matches_replay"])
        and bool(target_probe["runtime_selected_matches_v5"]),
        "observe_only_policy_and_fence_exact": target_probe is not None
        and target_probe["revocation_policy"] == POLICY
        and int(target_probe["episode_attempt_index"]) < ACTION_FENCE_ATTEMPTS
        and not target_probe["progress_fallback_applied"]
        and not target_probe["revoked_lease_ids"],
        "observe_only_zero_revocation": int(
            p4v.analyze_snapshot(snapshot)["revocations_applied"]
        )
        == 0,
        "subset_enumeration_complete": int(
            p4v.analyze_snapshot(snapshot)["subset_enumeration_incomplete"]
        )
        == 0,
        "scientific_status_valid": bool(scientific.get("valid")),
        "retention_clear_before_reset": _retention_is_clear(snapshot),
        "final_reset_succeeded": bool(final_reset.get("reset")),
        "retention_clear_after_reset": _retention_is_clear(post_reset_snapshot),
        "kv_empty_after_reset": int(post_reset_snapshot.get("used_blocks", 0)) == 0,
    }
    pre_probe_protocol_checks = {
        "two_workflows_completed",
        "no_runtime_errors",
        "coordinator_protocol_clean",
        "planner_ranks_match_frozen_candidate_order",
        "topology_exact",
        "equal_probe_sequence_exact",
        "selected_only_continues",
        "node_mix_exact",
        "brief_request_adapter_exact",
        "supervisor_cap_and_tool_finish_exact",
        "all_model_nodes_no_think_exact",
        "researcher_cap_and_tool_finish_exact",
        "researcher_tool_choice_exact",
        "one_pressure_request",
        "pressure_submitted_before_topk",
        "prompt_token_counts_exact",
        "online_signal_whitelist",
        "signal_precedes_conditional_source",
        "topk_state_updates_exact",
        "supervisor_pending_updates_exact",
        "state_ack_precedes_selected_child",
        "all_branch_leases_terminal",
        "topk_documents_causally_aligned",
        "posterior_benefit_inputs_exact",
        "observe_only_zero_revocation",
        "scientific_status_valid",
        "retention_clear_before_reset",
        "final_reset_succeeded",
        "retention_clear_after_reset",
        "kv_empty_after_reset",
    }
    initial_geometry_checks = {
        "pressure_flip_observed",
    }
    target_protocol_checks = {
        "causal_pressure_probe_observed",
        "pressure_request_adapter_exact",
        "scheduler_pressure_decision_precedes_topk",
        "scheduler_pressure_decision_precedes_fetch_evidence",
        "six_conditional_branches_in_pressure_probe",
        "adaptive_pressure_geometry_exact",
        "pressure_candidate_set_stable",
        "selector_victims_are_conditional_branches",
        "runtime_selectors_match_independent_replay",
        "observe_only_policy_and_fence_exact",
        "subset_enumeration_complete",
    }
    selector_geometry_checks = {
        "winner_and_pruned_release_options_feasible",
    }
    signal_prerequisites = {
        "topk_cutoff_has_strict_rubric_margin",
        "v4_v5_selector_divergence",
        "v5_expected_loss_strictly_lower",
        "v5_posterior_winner_benefit_loss_strictly_lower",
        "posterior_noninferior_each_workflow",
    }
    strong_signal = {
        "v4_shadow_sacrifices_confirmed_winner",
        "v5_shadow_avoids_confirmed_winner",
        "v5_realized_winner_loss_strictly_lower",
        "v5_posterior_winner_benefit_loss_zero",
    }
    if not all(checks[key] for key in pre_probe_protocol_checks):
        status = "HOLD_P4Z_PROTOCOL"
    elif not all(checks[key] for key in initial_geometry_checks):
        status = "HOLD_P4Z_GEOMETRY"
    elif not all(checks[key] for key in target_protocol_checks):
        status = "HOLD_P4Z_PROTOCOL"
    elif not all(checks[key] for key in selector_geometry_checks):
        status = "HOLD_P4Z_GEOMETRY"
    elif not all(checks[key] for key in signal_prerequisites):
        status = "HOLD_P4Z_SIGNAL"
    elif all(checks[key] for key in strong_signal):
        status = "GO_P4Z_PAIRED_TOPK_ACTION"
    else:
        status = "DIRECTIONAL_GO_P4Z_TOPK_VALUE"
    passed = status == "GO_P4Z_PAIRED_TOPK_ACTION"
    return {
        "status": status,
        "passed": passed,
        "evidence_level": (
            "strong"
            if passed
            else "directional"
            if status.startswith("DIRECTIONAL")
            else "hold"
        ),
        "checks": checks,
        "target_probe": target_probe,
        "researcher_output_budget": researcher_output_budget,
        "performance_claim_authorized": False,
        "claim_boundary": (
            "Two controlled ODR workflows with real Qwen researcher turns, a "
            "frozen local corpus, equal probe depth, and deterministic top-1 "
            "pruning. Every researcher turn requires a tool call; Qwen chooses "
            "the tool name and arguments, and the frozen sequence remains an "
            "evaluated protocol condition. "
            "Thinking is disabled for all model nodes; the researcher generation "
            "cap is 224 tokens and the pressure request uses one token. This run "
            "reports zero researcher output headroom as an advisory when required "
            "tool-call completion and parsing are exact; a length finish remains "
            "a hard failure. This run "
            "qualifies causal lease states and v5 shadow "
            "selection under that frozen protocol. End-to-end performance and "
            "broad workflow generalization remain outside this gate. A GO result "
            "authorizes the paired action experiment only."
        ),
    }


def evaluate_natural_run(
    workflows: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    coordinators: list[dict[str, Any]],
    state_events: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    decision_snapshot: dict[str, Any],
    final_snapshot: dict[str, Any],
    final_reset: dict[str, Any],
    post_reset_snapshot: dict[str, Any],
    observation: dict[str, Any] | None,
    mode: ExperimentMode,
) -> dict[str, Any]:
    target = analyze_natural_target(
        decision_snapshot,
        observation,
        coordinators,
        mode,
        requests,
    )
    lifecycle_rows = [
        row
        for row in state_events
        if row.get("dependency_wait_class")
        in {IMMEDIATE_CHILD_PENDING, FANOUT_JOIN_PENDING}
    ]
    common = {
        "workflows_completed": len(workflows) == len(TASK_SPECS)
        and all(
            row.get("outcome") == "completed"
            and row.get("valid") is True
            and bool(row.get("final_report"))
            for row in workflows
        ),
        "no_runtime_errors": not errors,
        "target_observed": target is not None,
        "candidate_set_exact": target is not None
        and bool(target["candidate_set_matches_active"]),
        "candidate_lineage_mapped": target is not None
        and bool(target["all_candidates_mapped"]),
        "candidate_wait_classes_complete": target is not None
        and bool(target["candidate_wait_classes_complete"]),
        "runtime_replay_exact": target is not None
        and bool(target["runtime_v4_matches_replay"])
        and bool(target["runtime_v5_matches_replay"])
        and bool(target["runtime_selected_matches_policy"]),
        "subset_complete": target is not None
        and bool(target["subset_enumeration_complete"]),
        "decision_inputs_causal": target is not None
        and bool(target["candidate_acquisitions_precede_decision"])
        and bool(target["value_signals_precede_acquisition"]),
        "v5_priority_choice_valid": target is not None
        and bool(target["v5_protects_fanout_and_winners_when_feasible"])
        and bool(target["v5_prefers_low_value_branches_when_feasible"])
        and bool(target["v5_expected_loss_noninferior"]),
        "request_telemetry_complete": bool(requests)
        and all(
            bool(row.get("scheduler_request_id"))
            and row.get("scheduler_add_request_mono") is not None
            and row.get("queue_wait_ms") is not None
            and isinstance(row.get("kv_blocked_before_admission"), bool)
            and row.get("cached_prompt_tokens") is not None
            and row.get("computed_prompt_tokens") is not None
            for row in requests
            if not row.get("failure")
        ),
        "lifecycle_auditable": bool(lifecycle_rows),
        "final_clean": _retention_is_clear(final_snapshot)
        and bool(final_reset.get("reset"))
        and _retention_is_clear(post_reset_snapshot)
        and int(post_reset_snapshot.get("used_blocks", -1)) == 0,
    }
    telemetry = p4v.analyze_snapshot(final_snapshot)
    if mode.action_enabled:
        mode_checks = {
            "policy_exact": target is not None
            and target["revocation_policy"] == mode.policy,
            "action_conservation": target is not None
            and bool(target["action_conservation"]),
        }
    else:
        mode_checks = {
            "policy_exact": target is not None
            and target["revocation_policy"] == mode.policy,
            "zero_revocation": int(telemetry["revocations_applied"]) == 0,
            "blocked_observe_target": target is not None
            and target["actual_outcome"] == "kv_blocked",
        }
    checks = {**common, **mode_checks}
    passed = all(checks.values())
    return {
        "status": (
            f"GO_{mode.name.upper().replace('-', '_')}"
            if passed
            else "HOLD_P4Z_PROTOCOL"
        ),
        "passed": passed,
        "checks": checks,
        "target_probe": target,
        "performance_claim_authorized": False,
    }


def continuum_v6_action_rows(
    snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for action in snapshot.get("continuum_v6_pressure_actions") or ():
        victims = list(action.get("victims") or ())
        action_id = str(action.get("action_id") or "")
        owner_request_id = str(action.get("released_owner_request_id") or "")
        owner_generation_ids = (
            [f"{action_id}:{owner_request_id}"]
            if action_id and owner_request_id
            else []
        )
        action_fields = {
            key: action.get(key)
            for key in (
                "action_id",
                "action",
                "reason",
                "decision_time",
                "target_request_id",
                "target_program_id",
                "required_free_blocks",
                "available_blocks_before",
                "available_blocks_after",
                "released_owner_request_id",
                "released_owner_program_id",
                "released_protection_count",
                "capacity_gain_blocks",
            )
        }
        accounting_fields = {
            "owner_victim_generation_kind": "continuum_soft_owner_release",
            "owner_victim_generation_ids": owner_generation_ids,
            "owner_victim_generation_count": len(owner_generation_ids),
            "physical_generation_victim_count": len(victims),
            "actual_reclaimed_blocks": action.get("capacity_gain_blocks"),
        }
        if not victims:
            rows.append(
                {
                    "schema_version": "ml_ttl_continuum_v6_pressure_victim_v1",
                    **action_fields,
                    **accounting_fields,
                    "victim_index": None,
                    "victim_count": 0,
                    "physical_slot": None,
                    "allocation_generation": None,
                    "logical_block_id": None,
                    "physical_generation_victim": None,
                }
            )
            continue
        for victim_index, victim in enumerate(victims):
            physical_generation = {
                "physical_slot": victim.get("physical_slot"),
                "allocation_generation": victim.get("allocation_generation"),
                "logical_block_id": victim.get("logical_block_id"),
            }
            rows.append(
                {
                    "schema_version": "ml_ttl_continuum_v6_pressure_victim_v1",
                    **action_fields,
                    **accounting_fields,
                    "victim_index": victim_index,
                    "victim_count": len(victims),
                    "physical_slot": physical_generation["physical_slot"],
                    "allocation_generation": physical_generation[
                        "allocation_generation"
                    ],
                    "logical_block_id": victim.get("logical_block_id"),
                    "physical_generation_victim": physical_generation,
                }
            )
    return rows


def continuum_v6_action_evidence(snapshot: dict[str, Any]) -> dict[str, Any]:
    actions = list(snapshot.get("continuum_v6_pressure_actions") or ())
    counters = dict(snapshot.get("continuum_v6_snapshot") or {})
    action_ids = [str(action.get("action_id") or "") for action in actions]
    victim_identities: list[tuple[str, str, int, int, int]] = []
    physical_generation_identities: list[tuple[int, int, int]] = []
    action_shapes_exact = True
    for action in actions:
        victims = list(action.get("victims") or ())
        action_shapes_exact = action_shapes_exact and (
            bool(action.get("action_id"))
            and action.get("action") == "release_soft_ttl_owner"
            and action.get("reason") == "continuum_v6_deadlock_victim"
            and bool(action.get("target_request_id"))
            and bool(action.get("target_program_id"))
            and bool(action.get("released_owner_request_id"))
            and bool(action.get("released_owner_program_id"))
            and isinstance(action.get("decision_time"), (int, float))
            and math.isfinite(float(action["decision_time"]))
            and int(action.get("released_protection_count", -1)) == len(victims)
            and int(action.get("available_blocks_after", -1))
            >= int(action.get("available_blocks_before", -1))
            and int(action.get("capacity_gain_blocks", -1))
            == int(action.get("available_blocks_after", -1))
            - int(action.get("available_blocks_before", -1))
        )
        for victim in victims:
            try:
                victim_identities.append(
                    (
                        str(action["action_id"]),
                        str(action["released_owner_request_id"]),
                        int(victim["physical_slot"]),
                        int(victim["allocation_generation"]),
                        int(victim["logical_block_id"]),
                    )
                )
                physical_generation_identities.append(
                    (
                        int(victim["physical_slot"]),
                        int(victim["allocation_generation"]),
                        int(victim["logical_block_id"]),
                    )
                )
            except (KeyError, TypeError, ValueError):
                action_shapes_exact = False
    released_protections = sum(
        int(action.get("released_protection_count", 0)) for action in actions
    )
    capacity_blocks = sum(
        int(action.get("capacity_gain_blocks", 0)) for action in actions
    )
    checks = {
        "action_ids_unique": (
            len(action_ids) == len(set(action_ids)) and all(action_ids)
            if actions
            else True
        ),
        "action_shapes_exact": action_shapes_exact,
        "victim_generations_unique": len(victim_identities)
        == len(set(victim_identities)),
        "actions_not_dropped": int(
            counters.get("continuum_v6_pressure_actions_dropped", -1)
        )
        == 0,
        "action_drain_conserved": int(
            counters.get("continuum_v6_pressure_actions_drained", -1)
        )
        == len(actions),
        "owner_actions_conserved": int(
            counters.get("continuum_v6_pressure_victims", -1)
        )
        == len(actions),
        "released_protections_conserved": int(
            counters.get("continuum_v6_pressure_released_protections", -1)
        )
        == released_protections
        == len(victim_identities),
        "capacity_blocks_conserved": int(
            counters.get("continuum_v6_pressure_capacity_blocks", -1)
        )
        == capacity_blocks,
        "action_buffer_drained": int(
            counters.get("continuum_v6_pressure_actions_buffered", -1)
        )
        == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "action_count": len(actions),
        "victim_generation_count": len(victim_identities),
        "distinct_physical_generation_count": len(set(physical_generation_identities)),
        "physical_protection_generation_edge_count": len(victim_identities),
        "released_protection_count": released_protections,
        "capacity_gain_blocks": capacity_blocks,
    }


def _applied_hard_admission_observations(
    snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    observations = []
    for observation in snapshot.get("continuum_hard_admission_observations") or ():
        probe = dict(observation.get("probe") or {})
        if bool(probe.get("revocation_applied")) or bool(
            probe.get("revoked_lease_ids")
        ):
            observations.append(dict(observation))
    return sorted(
        observations,
        key=lambda row: (
            float((row.get("probe") or {}).get("decision_time", math.inf)),
            str((row.get("probe") or {}).get("attempt_id") or ""),
        ),
    )


def _selected_reclaim_blocks(probe: dict[str, Any]) -> int | None:
    selected = {str(value) for value in probe.get("selected_subset_lease_ids") or ()}
    matching = [
        dict(row)
        for row in probe.get("subset_counterfactuals") or ()
        if {str(value) for value in row.get("lease_ids") or ()} == selected
    ]
    if len(matching) != 1:
        return None
    value = (matching[0].get("counterfactual") or {}).get("marginal_reclaimable_blocks")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _hard_physical_generation_victims(
    terminal_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    generations: dict[tuple[int, int], set[str]] = {}
    for event in terminal_events:
        slot = event.get("physical_slot")
        generation = event.get("allocation_generation")
        if (
            isinstance(slot, bool)
            or not isinstance(slot, int)
            or isinstance(generation, bool)
            or not isinstance(generation, int)
        ):
            continue
        generations.setdefault((slot, generation), set()).add(
            str(event.get("lease_id") or "")
        )
    return [
        {
            "physical_slot": slot,
            "allocation_generation": generation,
            "lease_generation_ids": sorted(lease_ids - {""}),
        }
        for (slot, generation), lease_ids in sorted(generations.items())
    ]


def hard_admission_action_rows(
    snapshot: dict[str, Any],
    mode: ExperimentMode,
    requests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten every applied hard-admission release in the full snapshot."""

    events = list(snapshot.get("continuum_hard_lease_events") or ())
    rows = []
    for observation in _applied_hard_admission_observations(snapshot):
        probe = dict(observation.get("probe") or {})
        source_selected = [
            str(value) for value in probe.get("selected_subset_lease_ids") or ()
        ]
        source_revoked = [str(value) for value in probe.get("revoked_lease_ids") or ()]
        selected = sorted(set(source_selected) - {""})
        revoked = sorted(set(source_revoked) - {""})
        decision_time = float(probe.get("decision_time", math.nan))
        release_reason = _expected_action_release_reason(probe)
        terminal_events = _corresponding_action_terminal_events(
            events,
            revoked,
            decision_time=decision_time,
            release_reason=release_reason,
            run_id=mode.run_id,
            phase=mode.phase,
        )
        operation_ids = sorted(
            {_action_operation_id(event) for event in terminal_events} - {""}
        )
        operation_id = operation_ids[0] if len(operation_ids) == 1 else None
        acknowledgements = {}
        for lease_id in revoked:
            matching_events = [
                event
                for event in terminal_events
                if str(event.get("lease_id") or "") == lease_id
            ]
            acknowledgements[lease_id] = (
                {
                    "acknowledged": True,
                    "ack_mono": min(
                        float(event["timestamp"]) for event in matching_events
                    ),
                    "source": "hard_kv_lease_terminal_event",
                    "reason": str(matching_events[0].get("reason") or ""),
                    "operation_id": _action_operation_id(matching_events[0]),
                }
                if matching_events
                else {
                    "acknowledged": False,
                    "ack_mono": None,
                    "source": None,
                    "reason": None,
                    "operation_id": None,
                }
            )
        required_reclaim = int(probe.get("required_reclaim_blocks", 0))
        probe_reclaim = int(probe.get("revoked_marginal_reclaimable_blocks", 0))
        predicted_reclaim = _selected_reclaim_blocks(probe)
        reclaim_audit = action_reclaim_audit(
            terminal_events,
            predicted_reclaimed_blocks=predicted_reclaim,
            probe_reclaimed_blocks=probe_reclaim,
            required_reclaim_blocks=required_reclaim,
        )
        candidate_ids = sorted(
            {str(value) for value in probe.get("lease_ids") or ()} - {""}
        )
        lease_mapping = lease_program_turn_mapping(
            events,
            candidate_ids,
            run_id=mode.run_id,
            phase=mode.phase,
        )
        scheduler_request_id = str(probe.get("request_id") or "")
        physical_generations = _hard_physical_generation_victims(terminal_events)
        aware_shadow_ids = sorted(
            str(value)
            for value in probe.get("criticality_aware_shadow_subset_lease_ids")
            or ()
        )
        blind_ids = sorted(
            str(value)
            for value in probe.get(
                "criticality_blind_budget_matched_subset_lease_ids"
            )
            or ()
        )

        def subset_summary(lease_ids: list[str]) -> dict[str, Any] | None:
            target_ids = set(lease_ids)
            matches = [
                dict(row)
                for row in probe.get("subset_counterfactuals") or ()
                if {str(value) for value in row.get("lease_ids") or ()}
                == target_ids
            ]
            if len(matches) != 1:
                return None
            row = matches[0]
            counterfactual = dict(row.get("counterfactual") or {})
            return {
                "lease_ids": sorted(target_ids),
                "arrived_lease_count": int(row.get("arrived_lease_count", 0)),
                "confirmed_pending_lease_count": int(
                    row.get("confirmed_pending_lease_count", 0)
                ),
                "critical_pending_lease_count": int(
                    row.get("critical_pending_lease_count", 0)
                ),
                "critical_path_weight": float(row.get("critical_path_weight", 0.0)),
                "remaining_horizon_token_ms": row.get(
                    "remaining_horizon_token_ms"
                ),
                "logical_ttl_token_ms": row.get("logical_ttl_token_ms"),
                "retained_tokens": int(row.get("retained_tokens", 0)),
                "marginal_reclaimable_blocks": int(
                    counterfactual.get("marginal_reclaimable_blocks", 0)
                ),
            }

        aware_shadow_reclaim = int(
            probe.get("criticality_aware_shadow_reclaimable_blocks", 0)
        )
        blind_reclaim = int(
            probe.get("criticality_blind_budget_matched_reclaimable_blocks", 0)
        )
        target = {
            "runtime_selected_lease_ids": selected,
            "revoked_lease_ids": revoked,
            "action_terminal_lease_ids": _distinct_terminal_lease_ids(terminal_events),
            "decision_time": decision_time,
            "action_release_reason": release_reason,
            "action_release_operation_id": operation_id,
            "predicted_marginal_reclaimable_blocks": predicted_reclaim,
            "revoked_marginal_reclaimable_blocks": probe_reclaim,
            "required_reclaim_blocks": required_reclaim,
            "reclaim_conservation_audit": reclaim_audit,
            "release_acknowledgements": acknowledgements,
            "actual_outcome": observation.get("actual_outcome"),
            "prediction_consistent": bool(observation.get("prediction_consistent")),
        }
        acknowledged = sorted(
            lease_id
            for lease_id, acknowledgement in acknowledgements.items()
            if acknowledgement.get("acknowledged") is True
        )
        rows.append(
            {
                "schema_version": "ml_ttl_p4z_hard_admission_action_v2",
                "action_id": str(probe.get("attempt_id") or ""),
                "mode": mode.name,
                "run_id": mode.run_id,
                "phase": mode.phase,
                "policy": mode.policy,
                "request_id": resolve_target_request_id(scheduler_request_id, requests),
                "target_request_id": resolve_target_request_id(
                    scheduler_request_id, requests
                ),
                "scheduler_request_id": scheduler_request_id,
                "decision_mono": decision_time,
                "action_release_reason": release_reason,
                "action_release_operation_id": operation_id,
                "actual_outcome": observation.get("actual_outcome"),
                "prediction_consistent": bool(observation.get("prediction_consistent")),
                "pre_decision_blocked_ms": float(probe.get("episode_blocked_ms", 0.0)),
                "candidate_count": len(candidate_ids),
                "candidate_lease_ids": candidate_ids,
                "selected_subset_lease_ids": selected,
                "immediate_deficit_subset_lease_ids": sorted(
                    str(value)
                    for value in probe.get("expected_loss_selected_subset_lease_ids")
                    or ()
                ),
                "adaptive_headroom_selected_subset_lease_ids": sorted(
                    str(value)
                    for value in probe.get(
                        "adaptive_headroom_selected_subset_lease_ids"
                    )
                    or ()
                ),
                "adaptive_headroom_extra_lease_ids": sorted(
                    str(value)
                    for value in probe.get("adaptive_headroom_extra_lease_ids") or ()
                ),
                "adaptive_headroom_extra_reclaimable_blocks": int(
                    probe.get("adaptive_headroom_extra_reclaimable_blocks", 0)
                ),
                "overlimit_policy": str(
                    probe.get(
                        "overlimit_policy",
                        HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
                    )
                ),
                "progress_fallback_applied": bool(
                    probe.get("progress_fallback_applied")
                ),
                "ranked_fallback_applied": bool(
                    probe.get("ranked_fallback_applied")
                ),
                "ranked_fallback_order": [
                    str(value)
                    for value in probe.get("ranked_fallback_order") or ()
                ],
                "ranked_fallback_evaluations": int(
                    probe.get("ranked_fallback_evaluations", 0)
                ),
                "release_overshoot_blocks": int(
                    probe.get(
                        "release_overshoot_blocks",
                        max(0, probe_reclaim - required_reclaim),
                    )
                ),
                "criticality_aware_shadow_subset_lease_ids": aware_shadow_ids,
                "criticality_blind_budget_matched_subset_lease_ids": blind_ids,
                "criticality_aware_shadow_reclaimable_blocks": aware_shadow_reclaim,
                "criticality_blind_budget_matched_reclaimable_blocks": (
                    blind_reclaim
                ),
                "criticality_blind_budget_matched_candidate_count": int(
                    probe.get("criticality_blind_budget_matched_candidate_count", 0)
                ),
                "criticality_blind_budget_match": bool(
                    probe.get("criticality_blind_budget_match")
                ),
                "criticality_blind_deficit_match": bool(
                    probe.get("criticality_blind_deficit_match")
                ),
                "criticality_blind_capacity_match": bool(
                    probe.get("criticality_blind_capacity_match")
                ),
                "criticality_blind_capacity_tolerance_blocks": int(
                    probe.get("criticality_blind_capacity_tolerance_blocks", 0)
                ),
                "criticality_blind_capacity_block_delta": int(
                    probe.get("criticality_blind_capacity_block_delta", 0)
                ),
                "criticality_blind_alternative_candidate_count": int(
                    probe.get("criticality_blind_alternative_candidate_count", 0)
                ),
                "criticality_blind_forced_alternative": bool(
                    probe.get("criticality_blind_forced_alternative")
                ),
                "criticality_blind_critical_tuple_contrast": bool(
                    probe.get("criticality_blind_critical_tuple_contrast")
                ),
                "criticality_blind_matching_contract": probe.get(
                    "criticality_blind_matching_contract"
                ),
                "criticality_blind_victim_contrast": bool(
                    probe.get("criticality_blind_victim_contrast")
                ),
                "criticality_release_lease_count_delta": (
                    len(blind_ids) - len(aware_shadow_ids)
                ),
                "criticality_release_reclaim_blocks_delta": (
                    blind_reclaim - aware_shadow_reclaim
                ),
                "criticality_aware_shadow_subset": subset_summary(aware_shadow_ids),
                "criticality_blind_selected_subset": subset_summary(blind_ids),
                "source_selected_subset_lease_ids": source_selected,
                "source_selected_lease_ids_unique": len(source_selected)
                == len(set(source_selected)),
                "revoked_lease_ids": revoked,
                "source_revoked_lease_ids": source_revoked,
                "source_revoked_lease_ids_unique": len(source_revoked)
                == len(set(source_revoked)),
                "applied_revoked_lease_ids": revoked,
                "applied_revoked_lease_count": len(revoked),
                "owner_victim_generation_kind": "hard_lease_generation",
                "owner_victim_generation_ids": revoked,
                "owner_victim_generation_count": len(revoked),
                "physical_generation_victims": physical_generations,
                "physical_generation_victim_count": len(physical_generations),
                "required_reclaim_blocks": required_reclaim,
                "predicted_marginal_reclaimable_blocks": predicted_reclaim,
                "revoked_marginal_reclaimable_blocks": probe_reclaim,
                "action_attributed_reclaimed_blocks": reclaim_audit[
                    "action_event_attributed_reclaimed_blocks"
                ],
                "actual_reclaimed_blocks": reclaim_audit[
                    "action_event_attributed_reclaimed_blocks"
                ],
                "runtime_observed_free_delta_blocks": reclaim_audit[
                    "runtime_observed_free_delta_blocks"
                ],
                "runtime_observed_minus_attributed_blocks": reclaim_audit[
                    "runtime_observed_minus_attributed_blocks"
                ],
                "runtime_block_accounting_difference_reason": reclaim_audit[
                    "runtime_block_accounting_difference_reason"
                ],
                "reclaim_conservation_audit": reclaim_audit,
                "release_acknowledgements": acknowledgements,
                "release_acknowledged_lease_ids": acknowledged,
                "release_acknowledged_lease_count": len(acknowledged),
                "lease_program_ids": {
                    lease_id: str(value["program_id"])
                    for lease_id, value in lease_mapping.items()
                },
                "action_accounting_complete": hard_action_accounting_complete(target),
                "action_conservation": action_conservation(target),
            }
        )
    return rows


def _hard_applied_observation_accounting(
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    action_ids = []
    victim_ids = []
    reclaimed_blocks = []
    shapes_valid = True
    for observation in _applied_hard_admission_observations(snapshot):
        probe = dict(observation.get("probe") or {})
        action_id = str(probe.get("attempt_id") or "")
        victims = [str(value) for value in probe.get("revoked_lease_ids") or ()]
        reclaim = probe.get("revoked_marginal_reclaimable_blocks")
        shapes_valid = shapes_valid and (
            bool(action_id)
            and bool(probe.get("revocation_applied")) == bool(victims)
            and all(victims)
            and len(victims) == len(set(victims))
            and isinstance(reclaim, int)
            and not isinstance(reclaim, bool)
            and reclaim >= 0
        )
        action_ids.append(action_id)
        victim_ids.extend(victims)
        if isinstance(reclaim, int) and not isinstance(reclaim, bool) and reclaim >= 0:
            reclaimed_blocks.append(reclaim)
    checks = {
        "observation_shapes_valid": shapes_valid,
        "action_ids_unique": len(action_ids) == len(set(action_ids)),
        "lease_generations_unique": len(victim_ids) == len(set(victim_ids)),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "action_ids": sorted(action_ids),
        "action_count": len(action_ids),
        "actual_victim_generation_ids": sorted(set(victim_ids)),
        "actual_victim_count": len(set(victim_ids)),
        "actual_reclaimed_blocks": sum(reclaimed_blocks),
    }


def baseline_victim_accounting(
    action_rows: list[dict[str, Any]], mode: ExperimentMode
) -> dict[str, Any]:
    action_ids: list[str] = []
    owner_generation_ids: list[str] = []
    physical_generations: list[tuple[int, int, int | None]] = []
    physical_generation_identities: list[tuple[str, str, int, int, int | None]] = []
    reclaimed_by_action: dict[str, int] = {}
    row_shapes_valid = True

    if mode.retention_contract in {
        FIXED_HARD_OBSERVE,
        NO_LEASE_VLLM_EQUIVALENT,
    }:
        row_shapes_valid = not action_rows
    elif mode.retention_contract == ACCL_HARD_V5:
        for row in action_rows:
            action_id = str(row.get("action_id") or "")
            owner_ids = [
                str(value) for value in row.get("owner_victim_generation_ids") or ()
            ]
            physical = list(row.get("physical_generation_victims") or ())
            reclaim = row.get("action_attributed_reclaimed_blocks")
            row_shapes_valid = row_shapes_valid and (
                bool(action_id)
                and all(owner_ids)
                and len(owner_ids) == len(set(owner_ids))
                and owner_ids
                == [str(value) for value in row.get("applied_revoked_lease_ids") or ()]
                and int(row.get("owner_victim_generation_count", -1)) == len(owner_ids)
                and int(row.get("physical_generation_victim_count", -1))
                == len(physical)
                and isinstance(reclaim, int)
                and not isinstance(reclaim, bool)
                and reclaim >= 0
                and row.get("source_selected_lease_ids_unique") is True
                and row.get("source_revoked_lease_ids_unique") is True
                and row.get("action_accounting_complete") is True
            )
            action_ids.append(action_id)
            owner_generation_ids.extend(owner_ids)
            if isinstance(reclaim, int) and not isinstance(reclaim, bool):
                reclaimed_by_action[action_id] = reclaim
            for victim in physical:
                try:
                    physical_generations.append(
                        (
                            int(victim["physical_slot"]),
                            int(victim["allocation_generation"]),
                            None,
                        )
                    )
                    physical_generation_identities.append(
                        (
                            "",
                            "",
                            int(victim["physical_slot"]),
                            int(victim["allocation_generation"]),
                            None,
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    row_shapes_valid = False
    elif mode.retention_contract == CONTINUUM_SOFT_V6:
        action_groups: dict[str, list[dict[str, Any]]] = {}
        for row in action_rows:
            action_id = str(row.get("action_id") or "")
            action_groups.setdefault(action_id, []).append(row)
        for action_id, group in action_groups.items():
            owner_values = {
                str(row.get("released_owner_request_id") or "") for row in group
            }
            owner_ids = {
                str(value)
                for row in group
                for value in row.get("owner_victim_generation_ids") or ()
            }
            capacity_values = {row.get("capacity_gain_blocks") for row in group}
            expected_victims = {row.get("victim_count") for row in group}
            physical_rows = [
                row
                for row in group
                if row.get("physical_slot") is not None
                or row.get("allocation_generation") is not None
                or row.get("logical_block_id") is not None
            ]
            row_shapes_valid = row_shapes_valid and (
                bool(action_id)
                and len(owner_values) == 1
                and "" not in owner_values
                and len(owner_ids) == 1
                and len(capacity_values) == 1
                and all(
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                    for value in capacity_values
                )
                and len(expected_victims) == 1
                and expected_victims == {len(physical_rows)}
                and all(
                    int(row.get("owner_victim_generation_count", -1)) == 1
                    and int(row.get("physical_generation_victim_count", -1))
                    == len(physical_rows)
                    for row in group
                )
            )
            action_ids.append(action_id)
            owner_generation_ids.extend(owner_ids)
            owner_generation_id = next(iter(owner_ids), "")
            if len(capacity_values) == 1:
                capacity = next(iter(capacity_values))
                if isinstance(capacity, int) and not isinstance(capacity, bool):
                    reclaimed_by_action[action_id] = capacity
            for row in physical_rows:
                try:
                    physical_generations.append(
                        (
                            int(row["physical_slot"]),
                            int(row["allocation_generation"]),
                            int(row["logical_block_id"]),
                        )
                    )
                    physical_generation_identities.append(
                        (
                            action_id,
                            owner_generation_id,
                            int(row["physical_slot"]),
                            int(row["allocation_generation"]),
                            int(row["logical_block_id"]),
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    row_shapes_valid = False

    checks = {
        "row_shapes_valid": row_shapes_valid,
        "action_ids_unique": len(action_ids) == len(set(action_ids)),
        "owner_victim_generations_unique": len(owner_generation_ids)
        == len(set(owner_generation_ids)),
        "physical_generations_unique": len(physical_generation_identities)
        == len(set(physical_generation_identities)),
        "reclaimed_blocks_one_value_per_action": len(reclaimed_by_action)
        == len(action_ids),
    }
    validity_check_names = tuple(checks)
    if mode.retention_contract == ACCL_HARD_V5:
        validity_check_names = tuple(
            name for name in checks if name != "physical_generations_unique"
        )
    physical_edge_overlap_count = len(physical_generation_identities) - len(
        set(physical_generation_identities)
    )
    distinct_physical_generations = sorted(
        set(physical_generations),
        key=lambda value: (
            value[0],
            value[1],
            -1 if value[2] is None else value[2],
        ),
    )
    return {
        "schema_version": "ml_ttl_p4z_baseline_victim_accounting_v2",
        "unit_contract": BASELINE_VICTIM_ACCOUNTING,
        "passed": all(checks[name] for name in validity_check_names),
        "checks": checks,
        "validity_check_names": list(validity_check_names),
        "nonblocking_diagnostics": {
            "physical_generation_edge_overlap_count": physical_edge_overlap_count,
            "physical_generations_unique_role": (
                "diagnostic_for_shared_physical_blocks_across_accl_owner_leases"
                if mode.retention_contract == ACCL_HARD_V5
                else "validity_check"
            ),
        },
        "action_ids": sorted(action_ids),
        "action_count": len(action_ids),
        "actual_victim_generation_ids": sorted(owner_generation_ids),
        "actual_victim_count": len(owner_generation_ids),
        "physical_generation_victims": [
            {
                "physical_slot": slot,
                "allocation_generation": generation,
                "logical_block_id": logical_block_id,
            }
            for slot, generation, logical_block_id in distinct_physical_generations
        ],
        "physical_generation_victim_count": len(distinct_physical_generations),
        "physical_protection_generation_edge_count": len(
            physical_generation_identities
        ),
        "actual_reclaimed_blocks": sum(reclaimed_by_action.values()),
    }


def evaluate_baseline_run(
    workflows: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
    state_events: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    final_snapshot: dict[str, Any],
    final_reset: dict[str, Any],
    post_reset_snapshot: dict[str, Any],
    mode: ExperimentMode,
    *,
    coordinators: list[dict[str, Any]],
) -> dict[str, Any]:
    if not mode.matrix_arm:
        raise ValueError("baseline evaluation requires a matrix arm")
    known_outcomes = {
        "completed",
        "failed",
        "truncated",
        "cancelled",
        "timed_out",
        "oom",
    }

    def workflow_row_auditable(row: dict[str, Any]) -> bool:
        try:
            submit = float(row["workflow_submit_mono"])
            frozen_deadline = float(row["frozen_drain_deadline_mono"])
            drain_deadline = float(row["drain_deadline_mono"])
        except (KeyError, TypeError, ValueError):
            return False
        if (
            not all(
                math.isfinite(value)
                for value in (submit, frozen_deadline, drain_deadline)
            )
            or frozen_deadline < submit
        ):
            return False
        outcome = row.get("outcome")
        if outcome not in known_outcomes:
            return False
        if outcome == "completed":
            terminal = row.get("workflow_terminal_mono")
            return (
                row.get("valid") is True
                and terminal is not None
                and math.isfinite(float(terminal))
                and drain_deadline == float(terminal)
                and bool(row.get("final_report"))
            )
        return (
            row.get("valid") is False
            and row.get("workflow_terminal_mono") is None
            and drain_deadline == frozen_deadline
        )

    coordinator_by_workflow = {
        str(row.get("workflow_id")): row
        for row in coordinators
        if row.get("workflow_id")
    }

    def completed_workflow_topology_exact(row: dict[str, Any]) -> bool:
        if row.get("outcome") != "completed":
            return True
        coordinator = coordinator_by_workflow.get(str(row.get("workflow_id")))
        if coordinator is None:
            return False
        branches = list(coordinator.get("branches") or [])
        decision_mono = coordinator.get("decision_mono")
        return (
            len(branches) == BRANCHES_PER_WORKFLOW
            and sorted(int(branch.get("planner_rank", -1)) for branch in branches)
            == list(range(BRANCHES_PER_WORKFLOW))
            and all(
                branch.get("tool_sequence")
                == ["frozen_search", "think_tool", "frozen_fetch"]
                for branch in branches
            )
            and isinstance(decision_mono, (int, float))
            and math.isfinite(float(decision_mono))
            and len(coordinator.get("selected_program_ids") or []) == TOP_K
            and len(coordinator.get("ranking") or []) == BRANCHES_PER_WORKFLOW
            and not coordinator.get("branch_execution_errors")
        )

    request_telemetry_complete = all(
        bool(row.get("scheduler_request_id"))
        and row.get("scheduler_add_request_mono") is not None
        and row.get("queue_wait_ms") is not None
        and isinstance(row.get("kv_blocked_before_admission"), bool)
        and row.get("cached_prompt_tokens") is not None
        and row.get("computed_prompt_tokens") is not None
        for row in requests
        if not row.get("failure")
    )
    hard_counters = dict(
        (final_snapshot.get("continuum_hard_admission_snapshot") or {}).get("counters")
        or {}
    )
    scientific = dict(final_snapshot.get("continuum_hard_scientific_status") or {})
    telemetry = p4v.analyze_snapshot(final_snapshot)
    v6_evidence = continuum_v6_action_evidence(final_snapshot)
    victim_accounting = baseline_victim_accounting(action_rows, mode)
    hard_observation_accounting = _hard_applied_observation_accounting(final_snapshot)
    hard_rows_match_observations = (
        victim_accounting["action_ids"] == hard_observation_accounting["action_ids"]
        and victim_accounting["actual_victim_generation_ids"]
        == hard_observation_accounting["actual_victim_generation_ids"]
        and victim_accounting["actual_reclaimed_blocks"]
        == hard_observation_accounting["actual_reclaimed_blocks"]
    )
    hard_rows_match_counters = (
        int(hard_counters.get("hard_admission_action_events", -1))
        == victim_accounting["action_count"]
        and int(hard_counters.get("hard_admission_action_leases", -1))
        == victim_accounting["actual_victim_count"]
        and int(hard_counters.get("hard_admission_action_reclaimed_blocks", -1))
        == victim_accounting["actual_reclaimed_blocks"]
    )
    checks = {
        "coordinator_protocol_clean": len(coordinators) == len(TASK_SPECS)
        and all(not row.get("protocol_errors") for row in coordinators),
        "completed_workflow_topology_exact": (
            len(coordinator_by_workflow) == len(coordinators)
            and all(completed_workflow_topology_exact(row) for row in workflows)
        ),
        "workflow_rows_failure_inclusive": len(workflows) == len(TASK_SPECS)
        and all(workflow_row_auditable(row) for row in workflows),
        "request_rows_auditable": all(
            bool(row.get("request_id"))
            and isinstance(row.get("failure"), bool)
            and isinstance(row.get("submit_mono"), (int, float))
            and math.isfinite(float(row["submit_mono"]))
            for row in requests
        ),
        "retention_contract_exact": all(
            row.get("retention_contract") == mode.retention_contract for row in requests
        ),
        "runtime_errors_recorded": all(
            bool(row.get("exception_type")) and "message" in row for row in errors
        ),
        "hard_continuation_state_counter_present": isinstance(
            hard_counters.get("hard_continuation_state_missing"), int
        )
        and not isinstance(hard_counters.get("hard_continuation_state_missing"), bool)
        and int(hard_counters["hard_continuation_state_missing"]) >= 0,
        "scientific_status_clean": scientific.get("valid") is True
        and scientific.get("first_failure") is None
        and int(scientific.get("policy_failure_count", -1)) == 0,
        "final_clean": _baseline_pre_reset_is_clean(final_snapshot, mode)
        and bool(final_reset.get("reset"))
        and _retention_is_clear(post_reset_snapshot)
        and int(post_reset_snapshot.get("used_blocks", -1)) == 0,
    }
    if mode.retention_contract == ACCL_HARD_V5:
        checks.update(
            {
                "policy_contract_exact": mode.policy
                in {
                    "selective_episode_v5",
                    "selective_episode_v5_adaptive_headroom",
                    "selective_episode_v5_adaptive_headroom_criticality_blind",
                    (
                        "selective_episode_v5_adaptive_headroom_criticality_"
                        "blind_deficit_matched"
                    ),
                    CAPACITY_MATCHED_POLICY,
                }
                and mode.action_enabled,
                "victim_accounting_valid": victim_accounting["passed"],
                "hard_applied_observations_valid": hard_observation_accounting[
                    "passed"
                ],
                "hard_action_rows_match_observations": hard_rows_match_observations,
                "hard_action_rows_match_counters": hard_rows_match_counters,
                "continuum_v6_actions_absent": not bool(
                    final_snapshot.get("continuum_v6_pressure_actions")
                ),
            }
        )
    elif mode.retention_contract == FIXED_HARD_OBSERVE:
        checks.update(
            {
                "policy_contract_exact": mode.policy == "observe_only"
                and not mode.action_enabled,
                "victim_accounting_valid": victim_accounting["passed"],
                "hard_applied_observations_valid": hard_observation_accounting[
                    "passed"
                ],
                "hard_action_rows_match_observations": hard_rows_match_observations,
                "hard_action_rows_match_counters": hard_rows_match_counters,
                "no_applied_release": int(telemetry["revocations_applied"]) == 0,
                "continuum_v6_actions_absent": not bool(
                    final_snapshot.get("continuum_v6_pressure_actions")
                ),
            }
        )
    elif mode.retention_contract == NO_LEASE_VLLM_EQUIVALENT:
        checks.update(
            {
                "policy_contract_exact": mode.policy == "observe_only"
                and not mode.action_enabled,
                "victim_accounting_valid": victim_accounting["passed"],
                "no_applied_release": int(telemetry["revocations_applied"]) == 0,
                "hard_lease_events_absent": not bool(
                    final_snapshot.get("continuum_hard_lease_events")
                ),
                "hard_admission_observations_absent": not bool(
                    final_snapshot.get("continuum_hard_admission_observations")
                ),
                "continuum_v6_actions_absent": not bool(
                    final_snapshot.get("continuum_v6_pressure_actions")
                ),
                "hard_state_posts_absent": all(
                    row.get("control_posted") is not True for row in state_events
                ),
            }
        )
    else:
        checks.update(
            {
                "policy_contract_exact": mode.policy == "observe_only"
                and not mode.action_enabled,
                "victim_accounting_valid": victim_accounting["passed"],
                "continuum_v6_owner_victims_conserved": victim_accounting[
                    "action_count"
                ]
                == victim_accounting["actual_victim_count"]
                == v6_evidence["action_count"],
                "continuum_v6_physical_generations_conserved": victim_accounting[
                    "physical_generation_victim_count"
                ]
                == v6_evidence["distinct_physical_generation_count"],
                "continuum_v6_physical_protection_edges_conserved": (
                    victim_accounting["physical_protection_generation_edge_count"]
                    == v6_evidence["physical_protection_generation_edge_count"]
                ),
                "continuum_v6_reclaimed_blocks_conserved": victim_accounting[
                    "actual_reclaimed_blocks"
                ]
                == v6_evidence["capacity_gain_blocks"],
                "hard_lease_events_absent": not bool(
                    final_snapshot.get("continuum_hard_lease_events")
                ),
                "hard_admission_observations_absent": not bool(
                    final_snapshot.get("continuum_hard_admission_observations")
                ),
                "continuum_v6_action_telemetry_exact": v6_evidence["passed"],
                "hard_state_posts_absent": all(
                    row.get("control_posted") is not True for row in state_events
                ),
            }
        )
    passed = all(checks.values())
    return {
        "status": "BASELINE_CELL_VALID" if passed else "HOLD_P4Z_BASELINE_CELL",
        "passed": passed,
        "checks": checks,
        "victim_accounting": victim_accounting,
        "hard_applied_observation_accounting": hard_observation_accounting,
        "continuum_v6_action_evidence": v6_evidence,
        "request_primary_telemetry_complete": request_telemetry_complete,
        "request_primary_telemetry_missing_count": sum(
            not (
                bool(row.get("scheduler_request_id"))
                and row.get("scheduler_add_request_mono") is not None
                and row.get("queue_wait_ms") is not None
                and row.get("cached_prompt_tokens") is not None
                and row.get("computed_prompt_tokens") is not None
            )
            for row in requests
        ),
        "failure_inclusive": True,
        "failure_count": sum(row.get("outcome") != "completed" for row in workflows),
        "runtime_error_count": len(errors),
        "nonblocking_diagnostics": {
            "hard_continuation_state_missing": int(
                hard_counters.get("hard_continuation_state_missing", 0)
            ),
            "interpretation": (
                "idempotent terminal continuation update count; retained for "
                "audit and excluded from system-utility validity gates"
            ),
        },
        "target_probe": None,
        "performance_claim_authorized": False,
    }


def resolve_target_request_id(
    scheduler_request_id: str,
    requests: list[dict[str, Any]],
) -> str:
    exact = sorted(
        {
            str(row.get("request_id") or "")
            for row in requests
            if row.get("request_id")
            and row.get("scheduler_request_id") == scheduler_request_id
        }
    )
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(
            f"scheduler request {scheduler_request_id} maps to {len(exact)} "
            "logical request ids"
        )
    matches = sorted(
        {
            str(row.get("request_id") or "")
            for row in requests
            if row.get("request_id")
            and _request_matches(
                str(row["request_id"]),
                scheduler_request_id,
            )
        }
    )
    if len(matches) != 1:
        raise ValueError(
            f"scheduler request {scheduler_request_id} maps to {len(matches)} "
            "logical request ids"
        )
    return matches[0]


def natural_action_rows(
    target: dict[str, Any] | None,
    mode: ExperimentMode,
    requests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if target is None or not mode.action_enabled or not target["revocation_applied"]:
        return []
    lease_program = {
        lease_id: str(value["program_id"])
        for lease_id, value in target["lease_program_turn"].items()
    }
    scheduler_request_id = str(target["request_id"])
    target_request_id = resolve_target_request_id(
        scheduler_request_id,
        requests,
    )
    revoked_lease_ids = list(target["revoked_lease_ids"])
    acknowledged_lease_ids = sorted(
        lease_id
        for lease_id, acknowledgement in target["release_acknowledgements"].items()
        if acknowledgement.get("acknowledged") is True
    )
    return [
        {
            "action_id": target["attempt_id"],
            "mode": mode.name,
            "run_id": mode.run_id,
            "phase": mode.phase,
            "policy": mode.policy,
            "request_id": target_request_id,
            "target_request_id": target_request_id,
            "scheduler_request_id": scheduler_request_id,
            "decision_mono": target["decision_time"],
            "action_release_reason": target["action_release_reason"],
            "action_release_operation_id": target["action_release_operation_id"],
            "actual_outcome": target["actual_outcome"],
            "prediction_consistent": target["prediction_consistent"],
            "pre_decision_blocked_ms": target["episode_blocked_ms"],
            "selected_subset_lease_ids": target["runtime_selected_lease_ids"],
            "revoked_lease_ids": revoked_lease_ids,
            "applied_revoked_lease_ids": revoked_lease_ids,
            "applied_revoked_lease_count": len(revoked_lease_ids),
            "revoked_marginal_reclaimable_blocks": target[
                "revoked_marginal_reclaimable_blocks"
            ],
            "lease_program_ids": lease_program,
            "candidate_count": target["candidate_count"],
            "candidate_lease_ids": target["candidate_lease_ids"],
            "required_reclaim_blocks": target["required_reclaim_blocks"],
            "predicted_marginal_reclaimable_blocks": target[
                "predicted_marginal_reclaimable_blocks"
            ],
            "action_attributed_reclaimed_blocks": target["reclaim_conservation_audit"][
                "action_event_attributed_reclaimed_blocks"
            ],
            "runtime_observed_free_delta_blocks": target["reclaim_conservation_audit"][
                "runtime_observed_free_delta_blocks"
            ],
            "runtime_observed_minus_attributed_blocks": target[
                "reclaim_conservation_audit"
            ]["runtime_observed_minus_attributed_blocks"],
            "runtime_block_accounting_difference_reason": target[
                "reclaim_conservation_audit"
            ]["runtime_block_accounting_difference_reason"],
            "reclaim_conservation_audit": target["reclaim_conservation_audit"],
            "release_acknowledgements": target["release_acknowledgements"],
            "release_acknowledged_lease_ids": acknowledged_lease_ids,
            "release_acknowledged_lease_count": len(acknowledged_lease_ids),
        }
    ]


def normalize_repeat_block_id(repeat_block_id: str | None) -> str:
    value = DEFAULT_REPEAT_BLOCK_ID if repeat_block_id is None else repeat_block_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError(
            "repeat_block_id must use 1-128 path-safe letters, digits, dot, dash, "
            "or underscore characters"
        )
    return value


def baseline_matrix_cells() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for repeat_block_id, order in BASELINE_MATRIX_ORDERS.items():
        order_id = ">".join(order)
        for arm_position, mode_name in enumerate(order, start=1):
            mode = EXPERIMENT_MODES[mode_name]
            cells.append(
                {
                    "matrix_id": BASELINE_MATRIX_ID,
                    "repeat_block_id": repeat_block_id,
                    "order_id": order_id,
                    "arm_position": arm_position,
                    "mode": mode.name,
                    "arm_key": mode.arm_key,
                    "retention_contract": mode.retention_contract,
                }
            )
    return cells


def _baseline_source_hashes() -> dict[str, str]:
    paths = (
        Path(__file__).with_name("p4z_workflow_metrics.py"),
        BASELINE_SLO_ARTIFACT_PATH,
    )
    return {
        **_source_hashes(),
        **{p4v.source_hash_key(path): p4v._sha256(path) for path in paths},
    }


def baseline_matrix_manifest() -> dict[str, Any]:
    manifest = {
        "schema_version": BASELINE_MATRIX_SCHEMA,
        "matrix_id": BASELINE_MATRIX_ID,
        "workload_profile": WORKLOAD_PROFILE,
        "planned_repeat_count": BASELINE_PLANNED_REPEAT_COUNT,
        "bootstrap_draws": BASELINE_BOOTSTRAP_DRAWS,
        "bootstrap_seed": BASELINE_BOOTSTRAP_SEED,
        "primary_metric": "failure_inclusive_mean_workflow_jct",
        "failure_rule": BASELINE_FAILURE_RULE,
        "victim_accounting": BASELINE_VICTIM_ACCOUNTING,
        "model": "Qwen3-8B",
        "tokenizer": "Qwen3-8B",
        "arrival_trace_sha256": BASELINE_ARRIVAL_TRACE_SHA256,
        "slo_calibration_sha256": BASELINE_SLO_ARTIFACT_SHA256,
        "slo_jct_ms": BASELINE_SLO_JCT_MS,
        "server_num_gpu_blocks_override": (BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE),
        "runtime_usable_blocks": BASELINE_RUNTIME_USABLE_BLOCKS,
        "scheduler_policy": "priority",
        "researcher_max_tokens": RESEARCHER_MAX_TOKENS,
        "compression_max_tokens": REMEDIATION_COMPRESSION_MAX_TOKENS,
        "supervisor_ttl_ms": SUPERVISOR_TTL_MS,
        "researcher_ttl_ms": RESEARCHER_TTL_MS,
        "hard_arrival_cap_ms": ARRIVAL_CAP_MS,
        "workflow_administrative_deadline_s": PRESSURE_TIMEOUT_S,
        "supervisor_orchestration_contract": (
            None
            if SUPERVISOR_ORCHESTRATION_CONTRACT is None
            else dict(SUPERVISOR_ORCHESTRATION_CONTRACT)
        ),
        "continuum_queue_claim_ms": CONTINUUM_QUEUE_CLAIM_MS,
        "server_launch_contract": BASELINE_SERVER_LAUNCH_CONTRACT,
        "source_hashes": _baseline_source_hashes(),
        "cells": baseline_matrix_cells(),
    }
    if BASELINE_MATRIX_CLAIM_BOUNDARY is not None:
        manifest.update(
            {
                "claim_boundary": BASELINE_MATRIX_CLAIM_BOUNDARY,
                "workflow_count_per_cell": len(TASK_SPECS),
                "task_specs_sha256": _sha256_json(list(TASK_SPECS)),
                "candidate_arm_key": BASELINE_CANDIDATE_ARM_KEY,
                "baseline_arm_keys": list(BASELINE_BASELINE_ARM_KEYS),
                "arm_roles": (
                    None
                    if BASELINE_ARM_ROLES is None
                    else dict(BASELINE_ARM_ROLES)
                ),
                "arm_role_order": (
                    None
                    if BASELINE_ARM_ROLES is None
                    else list(BASELINE_ARM_ROLES)
                ),
                "criticality_treatment_role": (
                    BASELINE_CRITICALITY_TREATMENT_ROLE
                ),
                "summary_schema_version": BASELINE_SUMMARY_SCHEMA_VERSION,
                "selector_score_frozen": True,
                "adaptive_headroom_budget": {
                    "max_extra_leases_per_action": (ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES),
                    "max_extra_reclaimable_blocks_per_action": (
                        ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS
                    ),
                    "arrived_extra_leases_allowed": False,
                    "confirmed_pending_extra_leases_allowed": True,
                },
                "exposure_requirements": list(BASELINE_EXPOSURE_REQUIREMENTS),
                "computed_token_success_direction": (
                    BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION
                ),
                "resource_budgets": {
                    "compute_amplification_max": 0.60,
                    "energy_per_workflow_relative_to_fixed_max": 1.5,
                    "gpu_seconds_per_workflow_relative_to_fixed_max": 1.5,
                    "total_energy_kwh_max": 0.75,
                    "total_gpu_hours_max": 1.5,
                },
                "slo_threshold_transfer": {
                    "threshold_ms": BASELINE_SLO_JCT_MS,
                    "source_artifact": p4v.source_hash_key(
                        BASELINE_SLO_ARTIFACT_PATH
                    ),
                    "arrival_trace_match_required": False,
                },
            }
        )
        if CONTINUUM_ADAPTIVE_CALIBRATION_PATH is not None:
            manifest["continuum_baseline_provenance"] = {
                "implementation": (
                    "paper-derived adaptive-TTL scheduling/retention reproduction"
                ),
                "author_source_code_used": False,
                "calibration_path": p4v.source_hash_key(
                    CONTINUUM_ADAPTIVE_CALIBRATION_PATH
                ),
                "calibration_sha256": p4v._sha256(
                    CONTINUUM_ADAPTIVE_CALIBRATION_PATH
                ),
                "ttl_strategy": "per-request ECDF expected-net-benefit selection",
            }
            manifest["fixed_baseline_provenance"] = {
                "implementation": "internal fixed hard-retention control",
                "external_sota_claim": False,
            }
    return manifest


def development_block_spec(matrix_id: str) -> dict[str, Any]:
    if matrix_id == DEVELOPMENT_BLOCK_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_BLOCK_REPEAT_ID
        order = DEVELOPMENT_BLOCK_ORDER
    elif matrix_id == DEVELOPMENT_ADAPTIVE_HEADROOM_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_ADAPTIVE_HEADROOM_REPEAT_ID
        order = DEVELOPMENT_ADAPTIVE_HEADROOM_ORDER
    elif matrix_id == DEVELOPMENT_CAPACITY_MATCHED_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_CAPACITY_MATCHED_REPEAT_ID
        order = DEVELOPMENT_CAPACITY_MATCHED_ORDER
    elif matrix_id == DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_P4AD_CAPACITY_MATCHED_REPEAT_ID
        order = DEVELOPMENT_CAPACITY_MATCHED_ORDER
    elif matrix_id == DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_REPEAT_ID
        order = DEVELOPMENT_CAPACITY_MATCHED_ORDER
    elif matrix_id == DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_REPEAT_ID
        order = DEVELOPMENT_CAPACITY_MATCHED_ORDER
    elif matrix_id == DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID:
        repeat_block_id = DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_REPEAT_ID
        order = DEVELOPMENT_CAPACITY_MATCHED_REVERSE_ORDER
    else:
        raise ValueError(f"unsupported development matrix: {matrix_id}")
    return {
        "matrix_id": matrix_id,
        "repeat_block_id": repeat_block_id,
        "order": order,
        "order_id": ">".join(order),
    }


def development_block_cells(
    matrix_id: str = DEVELOPMENT_BLOCK_MATRIX_ID,
) -> list[dict[str, Any]]:
    spec = development_block_spec(matrix_id)
    return [
        {
            "matrix_id": matrix_id,
            "repeat_block_id": spec["repeat_block_id"],
            "order_id": spec["order_id"],
            "arm_position": arm_position,
            "mode": mode.name,
            "arm_key": mode.arm_key,
            "retention_contract": mode.retention_contract,
        }
        for arm_position, mode_name in enumerate(spec["order"], start=1)
        for mode in (EXPERIMENT_MODES[mode_name],)
    ]


def development_block_manifest(
    matrix_id: str = DEVELOPMENT_BLOCK_MATRIX_ID,
) -> dict[str, Any]:
    if (
        matrix_id
        in {
            DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID,
            DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_MATRIX_ID,
            DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID,
        }
        and WORKLOAD_PROFILE
        != "p4ad-heldout-four-way-branching-exposure-v1-c512"
    ):
        raise ValueError(
            "P4ad capacity-matched development requires the frozen c512 profile"
        )
    if (
        matrix_id == DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID
        and WORKLOAD_PROFILE
        != "p4ad-heldout-four-way-branching-exposure-v1-c480"
    ):
        raise ValueError(
            "P4ad c480 capacity-matched development requires the frozen c480 profile"
        )
    if (
        matrix_id
        in {
            DEVELOPMENT_CAPACITY_MATCHED_MATRIX_ID,
            DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID,
            DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_MATRIX_ID,
            DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID,
        }
        and BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE != 512
    ):
        raise ValueError("capacity-matched development is frozen to c512")
    if (
        matrix_id == DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID
        and BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE != 480
    ):
        raise ValueError("P4ad c480 capacity-matched development is frozen to c480")
    spec = development_block_spec(matrix_id)
    manifest = baseline_matrix_manifest()
    manifest.pop("bootstrap_draws")
    manifest.pop("bootstrap_seed")
    manifest.update(
        {
            "schema_version": DEVELOPMENT_BLOCK_SCHEMA,
            "matrix_id": matrix_id,
            "study_role": DEVELOPMENT_BLOCK_STUDY_ROLE,
            "claim_boundary": DEVELOPMENT_BLOCK_CLAIM_BOUNDARY,
            "planned_repeat_count": 1,
            "repeat_block_id": spec["repeat_block_id"],
            "order_id": spec["order_id"],
            "workflow_count_per_cell": len(TASK_SPECS),
            "branches_per_workflow": BRANCHES_PER_WORKFLOW,
            "top_k": TOP_K,
            "task_specs_sha256": _sha256_json(list(TASK_SPECS)),
            "fresh_server_per_cell": True,
            "cells": development_block_cells(matrix_id),
        }
    )
    if matrix_id == DEVELOPMENT_ADAPTIVE_HEADROOM_MATRIX_ID:
        manifest.update(
            {
                "research_question": (
                    "Does bounded extra release under frozen v5 ranking translate "
                    "online criticality into end-to-end serving utility?"
                ),
                "selector_score_frozen": True,
                "adaptive_headroom_budget": {
                    "max_extra_leases_per_action": (ADAPTIVE_HEADROOM_MAX_EXTRA_LEASES),
                    "max_extra_reclaimable_blocks_per_action": (
                        ADAPTIVE_HEADROOM_MAX_EXTRA_BLOCKS
                    ),
                    "arrived_extra_leases_allowed": False,
                    "confirmed_pending_extra_leases_allowed": True,
                },
                "computed_token_success_direction": None,
                "resource_budgets": {
                    "total_gpu_hours_max": 0.5,
                    "total_energy_kwh_max": 0.25,
                    "compute_amplification_max": 0.60,
                    "gpu_seconds_per_workflow_relative_to_current_accl_max": 1.5,
                    "energy_per_workflow_relative_to_current_accl_max": 1.5,
                },
                "required_telemetry": [
                    "critical_and_off_critical_computed_tokens",
                    "retained_block_ms",
                    "ttft_and_tpot",
                    "active_sequences_and_batch_occupancy",
                    "gpu_utilization_and_gpu_seconds_per_workflow",
                    "workflow_stage_times",
                ],
            }
        )
    elif matrix_id in {
        DEVELOPMENT_CAPACITY_MATCHED_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_E2_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID,
        DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID,
    }:
        manifest.update(
            {
                "research_question": (
                    "With frozen v5 ranking and equal trigger/headroom, does a "
                    "victim-identity intervention within two KV blocks change "
                    "critical progress and workflow endpoints?"
                ),
                "selector_score_frozen": True,
                "comparator_arm_key": (
                    "accl_v5_adaptive_headroom_criticality_"
                    "capacity_matched_c768"
                ),
                "arm_roles": {
                    "aware": "accl_v5_adaptive_headroom_c768",
                    "capacity_matched_blind": (
                        "accl_v5_adaptive_headroom_criticality_"
                        "capacity_matched_c768"
                    ),
                },
                "capacity_matching_contract": {
                    "same_admission_flip": True,
                    "same_arrived_lease_count": True,
                    "same_victim_count": True,
                    "max_absolute_reclaimed_block_delta": 2,
                    "force_alternative_identity_when_available": True,
                    "fallback_to_aware_when_unavailable": True,
                },
                "promotion_requirements": [
                    "at least one applied victim identity contrast",
                    "the frozen-v5 critical tuple differs for the contrasted action",
                    "absolute reclaimed-block delta is at most two",
                    "endpoint and mechanism directions are co-reported",
                ],
                "computed_token_success_direction": None,
                "resource_budgets": {
                    "total_gpu_hours_max": 0.5,
                    "total_energy_kwh_max": 0.25,
                    "compute_amplification_max": 0.60,
                },
                "required_telemetry": [
                    "actual_victim_identity_and_reclaimed_blocks",
                    "criticality_tuple_contrast",
                    "critical_and_off_critical_computed_tokens",
                    "retained_block_ms",
                    "admission_wait_ttft_tpot_and_decode",
                    "active_sequences_and_batch_occupancy",
                    "gpu_utilization_and_gpu_seconds_per_workflow",
                    "workflow_stage_times",
                    "failure_inclusive_jct_throughput_and_slo_goodput",
                ],
            }
        )
    return manifest


def _load_matrix_manifest(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _selected_matrix_cell(
    mode: ExperimentMode,
    *,
    matrix_id: str | None,
    repeat_block_id: str | None,
    arm_position: int | None,
    order_id: str | None,
    cells: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not mode.matrix_arm:
        return None
    repeat_key = normalize_repeat_block_id(repeat_block_id)
    if matrix_id is None or arm_position is None or order_id is None:
        return None
    candidate = {
        "matrix_id": matrix_id,
        "repeat_block_id": repeat_key,
        "order_id": order_id,
        "arm_position": arm_position,
        "mode": mode.name,
        "arm_key": mode.arm_key,
        "retention_contract": mode.retention_contract,
    }
    if cells is None:
        cells = (
            development_block_cells(matrix_id)
            if matrix_id in DEVELOPMENT_MATRIX_IDS
            else baseline_matrix_cells()
        )
    return candidate if sum(cell == candidate for cell in cells) == 1 else None


def experiment_run_dir(
    output_root: Path,
    mode: ExperimentMode,
    repeat_block_id: str | None = None,
) -> Path:
    if repeat_block_id is None:
        return output_root / mode.run_id
    return output_root / f"{mode.run_id}__{normalize_repeat_block_id(repeat_block_id)}"


def new_session_identity(
    mode: ExperimentMode,
    repeat_block_id: str | None = None,
    *,
    matrix_id: str | None = None,
    arm_position: int | None = None,
    order_id: str | None = None,
) -> dict[str, Any]:
    repeat_key = normalize_repeat_block_id(repeat_block_id)
    identity: dict[str, Any] = {
        "session_id": f"{mode.run_id}:{repeat_key}:{uuid.uuid4().hex[:12]}",
        "arm_key": mode.arm_key,
        "repeat_block_id": repeat_key,
    }
    if mode.matrix_arm:
        cell = _selected_matrix_cell(
            mode,
            matrix_id=matrix_id,
            repeat_block_id=repeat_block_id,
            arm_position=arm_position,
            order_id=order_id,
        )
        if cell is None:
            raise ValueError("baseline session identity does not match a matrix cell")
        identity.update(
            {
                "matrix_id": matrix_id,
                "arm_position": arm_position,
                "order_id": order_id,
            }
        )
    return identity


def workflow_observation_end(workflows: list[dict[str, Any]]) -> float:
    deadlines = [float(row["drain_deadline_mono"]) for row in workflows]
    if not deadlines or not all(math.isfinite(value) for value in deadlines):
        raise ValueError("workflow drain deadlines must be finite and non-empty")
    return max(deadlines)


def workflow_primary_elapsed_s(record: dict[str, Any]) -> float:
    terminal = record.get("workflow_terminal_mono")
    if terminal is None:
        terminal = record.get("execution_terminal_mono")
    if terminal is None:
        raise ValueError("workflow has no graph or execution terminal timestamp")
    submit = float(record["workflow_submit_mono"])
    elapsed = float(terminal) - submit
    if elapsed < 0.0 or not math.isfinite(elapsed):
        raise ValueError(
            "workflow primary elapsed time must be finite and non-negative"
        )
    return round(elapsed, 6)


def _request_node_name(request: dict[str, Any]) -> str:
    node = request.get("node")
    if node:
        return str(node)
    metadata = request.get("metadata")
    if isinstance(metadata, dict) and metadata.get("langgraph_node"):
        return str(metadata["langgraph_node"])
    program_id = str(request.get("program_id") or "")
    for candidate in (
        "final_report_generation",
        "compress_research",
        "write_research_brief",
        "supervisor",
        "researcher",
    ):
        if candidate in program_id:
            return candidate
    return "unknown"


def finalize_workflow_record(
    record: dict[str, Any],
    workflow_requests: list[dict[str, Any]],
) -> None:
    """Apply the frozen failure-inclusive terminal/deadline contract in place."""

    truncated_requests = [
        request
        for request in workflow_requests
        if bool(request.get("truncated"))
        or request.get("finish_reason") == "length"
        or request.get("request_outcome") == "truncated"
    ]
    terminal_truncations = [
        request
        for request in truncated_requests
        if _request_node_name(request) == "final_report_generation"
    ]
    intermediate_truncations = [
        request for request in truncated_requests if request not in terminal_truncations
    ]
    record.update(
        {
            "truncated_request_count": len(truncated_requests),
            "truncated_request_nodes": sorted(
                {_request_node_name(request) for request in truncated_requests}
            ),
            "intermediate_truncated_request_count": len(intermediate_truncations),
            "intermediate_truncated_request_nodes": sorted(
                {_request_node_name(request) for request in intermediate_truncations}
            ),
            "terminal_truncated_request_count": len(terminal_truncations),
        }
    )
    if record.get("outcome") == "completed":
        if record.get("workflow_terminal_mono") is None or any(
            bool(request.get("failure"))
            or request.get("request_outcome") == "failed"
            for request in workflow_requests
        ):
            record["outcome"] = "failed"
        elif any(
            bool(request.get("timed_out"))
            or request.get("request_outcome") == "timed_out"
            for request in workflow_requests
        ):
            record["outcome"] = "timed_out"
        elif terminal_truncations:
            record["outcome"] = "truncated"
        elif not record.get("final_report"):
            record["outcome"] = "failed"
        elif float(record["workflow_terminal_mono"]) > float(
            record["frozen_drain_deadline_mono"]
        ):
            record["outcome"] = "timed_out"
    if record.get("outcome") == "completed":
        record["drain_deadline_mono"] = float(record["workflow_terminal_mono"])
        record["valid"] = True
    else:
        record["workflow_terminal_mono"] = None
        record["drain_deadline_mono"] = float(record["frozen_drain_deadline_mono"])
        record["valid"] = False
    record["effective_prompt_tokens"] = sum(
        int(request.get("prompt_tokens_local") or 0) for request in workflow_requests
    )


async def run_canary(
    server_url: str,
    run_dir: Path,
    mode: ExperimentMode = LEGACY_MODE,
    arrival_trace: dict[str, Any] | None = None,
    *,
    repeat_block_id: str | None = None,
    matrix_id: str | None = None,
    arm_position: int | None = None,
    order_id: str | None = None,
) -> dict[str, Any]:
    from langchain.chat_models import init_chat_model
    from langchain_core.callbacks import AsyncCallbackHandler
    from langchain_core.messages import HumanMessage

    sys.path.insert(0, str(p4v.ODR_ROOT / "src"))
    import open_deep_research.deep_researcher as dr

    class Callback(p4v.ToolTrace, AsyncCallbackHandler):
        pass

    if not mode.synthetic_pressure and arrival_trace is None:
        arrival_trace = load_arrival_trace()

    async with p4v.ControlClient(server_url) as control:
        await control.get("/accl-control/health")
        reset = await control.post("/accl-control/reset-prefix-cache")
        if not reset.get("reset"):
            raise RuntimeError("prefix-cache reset failed")
        initial_snapshot = await control.get("/accl-control/snapshot")
        initial_counters = dict(
            (initial_snapshot.get("continuum_hard_admission_snapshot") or {}).get(
                "counters"
            )
            or {}
        )
        initial_admission = dict(
            initial_snapshot.get("continuum_hard_admission_snapshot") or {}
        )
        initial_scientific = dict(
            initial_snapshot.get("continuum_hard_scientific_status") or {}
        )
        initial_v6 = dict(initial_snapshot.get("continuum_v6_snapshot") or {})
        initial_checks = {
            "used_blocks_zero": int(initial_snapshot.get("used_blocks", -1)) == 0,
            "free_blocks_equal_total": int(initial_snapshot.get("free_blocks", -1))
            == int(initial_snapshot.get("total_blocks", -2)),
            "retention_clear": _retention_is_clear(initial_snapshot),
            "lease_events_empty": not bool(
                initial_snapshot.get("continuum_hard_lease_events")
            ),
            "admission_observations_empty": not bool(
                initial_snapshot.get("continuum_hard_admission_observations")
            ),
            "admission_counters_present": bool(initial_counters),
            "admission_counters_zero": all(
                int(value) == 0 for value in initial_counters.values()
            ),
            "admission_last_flip_empty": initial_admission.get("last_flip") is None,
            "scientific_status_clean": initial_scientific.get("valid") is True
            and initial_scientific.get("first_failure") is None
            and int(initial_scientific.get("policy_failure_count", -1)) == 0,
        }
        if mode.matrix_arm:
            initial_checks.update(
                {
                    "runtime_usable_blocks_exact": int(
                        initial_snapshot.get("total_blocks", -1)
                    )
                    == BASELINE_RUNTIME_USABLE_BLOCKS,
                    "v6_pressure_actions_empty": not bool(
                        initial_snapshot.get("continuum_v6_pressure_actions")
                    ),
                    "v6_counters_present": bool(initial_v6),
                    "v6_counters_fresh": all(
                        int(value) == 0
                        for key, value in initial_v6.items()
                        if key != "continuum_v6_pressure_action_limit"
                    ),
                }
            )
        p4v._write_json(run_dir / "initial_snapshot.json", initial_snapshot)
        if not all(initial_checks.values()):
            raise RuntimeError(f"P4z fresh-server gate failed: {initial_checks}")
        workflow_ids = [
            f"p4z-odr-{index}-{uuid.uuid4().hex[:12]}"
            for index in range(len(TASK_SPECS))
        ]
        session_identity = new_session_identity(
            mode,
            repeat_block_id,
            matrix_id=matrix_id,
            arm_position=arm_position,
            order_id=order_id,
        )
        pressure_window = PressureWindow(
            expected_programs=len(TASK_SPECS) * BRANCHES_PER_WORKFLOW
        )
        continuum_controller = None
        continuum_calibration: dict[str, Any] = {}
        if mode.adaptive_continuum_enabled:
            if CONTINUUM_ADAPTIVE_CALIBRATION_PATH is None:
                raise RuntimeError("adaptive Continuum calibration path is unset")
            from ml_ttl.p4ab_continuum_calibration import load_frozen_controller

            continuum_controller, continuum_calibration = load_frozen_controller(
                CONTINUUM_ADAPTIVE_CALIBRATION_PATH
            )
            continuum_calibration = {
                **continuum_calibration,
                "sha256": p4v._sha256(CONTINUUM_ADAPTIVE_CALIBRATION_PATH),
            }
        coordinators = [
            WorkflowCoordinator(
                workflow_id,
                dict(task_spec),
                top_k=TOP_K,
                expected_branches=BRANCHES_PER_WORKFLOW,
            )
            for workflow_id, task_spec in zip(workflow_ids, TASK_SPECS, strict=True)
        ]
        trackers = [
            TopKLeaseTracker(
                control,
                run_dir / f"accl_runtime_w{index}.jsonl",
                workflow_id,
                coordinators[index],
                pressure_window,
                request_prefix=f"p4z-w{index}",
                mode=mode,
                continuum_controller=continuum_controller,
                continuum_calibration=continuum_calibration,
            )
            for index, workflow_id in enumerate(workflow_ids)
        ]
        callbacks = [Callback() for _ in workflow_ids]
        restore_supervisor_fanout = _install_p4ab_supervisor_fanout_patch()
        restore = p4w.install_chat_router_patch(NODE_REQUEST_OVERRIDES)
        restore_tool_choice = _install_researcher_tool_choice_patch()
        original_subgraph = dr.researcher_subgraph
        probe_graph = _build_probe_graph(dr, mode)
        dr.researcher_subgraph = StagedResearcherProxy(probe_graph, original_subgraph)
        restore_brief_prompt = _install_brief_prompt_suffix(dr)
        original_date = dr.get_today_str
        original_lead = dr.lead_researcher_prompt
        original_final = dr.final_report_generation_prompt
        dr.get_today_str = lambda: "Sun Aug 3, 2026"
        dr.lead_researcher_prompt += TOPK_SUPERVISOR_SUFFIX
        dr.final_report_generation_prompt += (
            "\nHard output constraint: write 500 to 700 words using the selected "
            "branch evidence and do not invent evidence for pruned branches."
        )
        dr.configurable_model = init_chat_model(
            "openai:qwen3-8b",
            temperature=0.0,
            seed=SEED,
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="local-accl",
            configurable_fields=("model", "max_tokens", "api_key"),
        )
        pressure_model = init_chat_model(
            "openai:qwen3-8b",
            temperature=0.0,
            seed=SEED,
            max_tokens=1,
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="local-accl",
        )
        pressure_request_id = PRESSURE_REQUEST_ID
        pressure_times: dict[str, Any] = {
            "block_size_tokens": KV_BLOCK_SIZE_TOKENS,
            "max_tokens": 1,
            "target_reclaim_blocks": TARGET_RECLAIM_BLOCKS,
            "completed": False,
        }
        pressure_captures: list[dict[str, Any]] = []
        arrival_rows = (
            [
                {
                    "arrival_index": index,
                    "offset_ms": 0.0,
                    "task_id": str(task["task_id"]),
                }
                for index, task in enumerate(TASK_SPECS)
            ]
            if mode.synthetic_pressure
            else list((arrival_trace or {})["arrivals"])
        )
        workflows_done = asyncio.Event()
        natural_capture: dict[str, Any] = {}
        workflow_records: list[dict[str, Any] | None] = [None] * len(arrival_rows)
        workflow_errors: list[dict[str, Any]] = []

        async def invoke_one(index: int, arrival: dict[str, Any]) -> dict[str, Any]:
            scheduled_mono = started + float(arrival["offset_ms"]) / 1000.0
            await asyncio.sleep(max(0.0, scheduled_mono - time.monotonic()))
            dispatch_mono = time.monotonic()
            coordinators[index].set_dispatch_mono(dispatch_mono)
            token_tracker = p4w._ACTIVE_TRACKER.set(trackers[index])
            token_coordinator = _ACTIVE_COORDINATOR.set(coordinators[index])
            workflow_started = dispatch_mono
            cleanup_cause = "workflow_terminal"
            graph_result: dict[str, Any] = {}
            record = {
                "workflow_id": workflow_ids[index],
                "task_id": TASK_SPECS[index]["task_id"],
                "arrival_index": int(arrival["arrival_index"]),
                "scheduled_offset_ms": float(arrival["offset_ms"]),
                "scheduled_arrival_mono": scheduled_mono,
                "workflow_submit_mono": dispatch_mono,
                "realized_arrival_lag_ms": round(
                    (dispatch_mono - scheduled_mono) * 1000.0,
                    6,
                ),
                "workflow_terminal_mono": None,
                "execution_terminal_mono": None,
                "cleanup_terminal_mono": None,
                "cleanup_wall_time_s": None,
                "drain_deadline_mono": scheduled_mono + PRESSURE_TIMEOUT_S,
                "frozen_drain_deadline_mono": scheduled_mono + PRESSURE_TIMEOUT_S,
                "wall_time_s": None,
                "outcome": "failed",
                "valid": False,
                "final_report": "",
                "exception_type": None,
                "exception_message": None,
            }
            workflow_records[index] = record
            try:
                remaining_s = max(
                    0.0,
                    float(record["frozen_drain_deadline_mono"]) - time.monotonic(),
                )
                graph_result = await asyncio.wait_for(
                    dr.deep_researcher.ainvoke(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": TASK_SPECS[index]["task"],
                                }
                            ]
                        },
                        _workflow_config(
                            workflow_ids[index],
                            callbacks[index],
                            compression_max_tokens=mode.compression_max_tokens,
                        ),
                    ),
                    timeout=remaining_s,
                )
                graph_terminal_mono = time.monotonic()
                record["execution_terminal_mono"] = graph_terminal_mono
                if graph_terminal_mono > float(record["frozen_drain_deadline_mono"]):
                    raise TimeoutError("workflow crossed its frozen drain deadline")
                record.update(
                    {
                        "outcome": "completed",
                        "workflow_terminal_mono": graph_terminal_mono,
                        "drain_deadline_mono": graph_terminal_mono,
                        "final_report": str(graph_result.get("final_report", "")),
                    }
                )
            except asyncio.CancelledError as error:
                cleanup_cause = "cancel"
                record["execution_terminal_mono"] = (
                    record.get("execution_terminal_mono") or time.monotonic()
                )
                record.update(
                    {
                        "outcome": "cancelled",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    }
                )
                workflow_errors.append(
                    {
                        "workflow_id": workflow_ids[index],
                        "exception_type": type(error).__name__,
                        "message": str(error),
                    }
                )
                raise
            except BaseException as error:
                cleanup_cause = "error"
                record["execution_terminal_mono"] = (
                    record.get("execution_terminal_mono") or time.monotonic()
                )
                record.update(
                    {
                        "outcome": (
                            "timed_out" if isinstance(error, TimeoutError) else "failed"
                        ),
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    }
                )
                workflow_errors.append(
                    {
                        "workflow_id": workflow_ids[index],
                        "exception_type": type(error).__name__,
                        "message": str(error),
                    }
                )
            finally:
                cleanup_started_mono = time.monotonic()
                try:
                    await trackers[index].cleanup(
                        cause=cleanup_cause,
                        source="workflow_finally",
                    )
                except BaseException as error:
                    record.update(
                        {
                            "outcome": "failed",
                            "exception_type": type(error).__name__,
                            "exception_message": str(error),
                        }
                    )
                    workflow_errors.append(
                        {
                            "workflow_id": workflow_ids[index],
                            "exception_type": type(error).__name__,
                            "message": str(error),
                        }
                    )
                _ACTIVE_COORDINATOR.reset(token_coordinator)
                p4w._ACTIVE_TRACKER.reset(token_tracker)
                finished = time.monotonic()
                record["cleanup_terminal_mono"] = finished
                record["cleanup_wall_time_s"] = round(
                    finished - cleanup_started_mono,
                    6,
                )
                record["total_wall_time_s"] = round(finished - workflow_started, 6)
                record["wall_time_s"] = workflow_primary_elapsed_s(record)
            return record

        async def run_pressure() -> None:
            await asyncio.wait_for(
                pressure_window.ready.wait(), timeout=PRESSURE_TIMEOUT_S
            )
            expected_program_ids = {
                str(program_id)
                for coordinator in coordinators
                for program_id in coordinator.branches
            }
            if len(expected_program_ids) != pressure_window.expected_programs:
                raise RuntimeError("pressure window does not contain all branches")
            geometry_snapshot = await control.get("/accl-control/snapshot")
            geometry_snapshot_mono = time.monotonic()
            pressure_captures.append(geometry_snapshot)
            geometry = pressure_geometry(int(geometry_snapshot["free_blocks"]))
            pressure_text, pressure_tokens = await _build_pressure_text(
                control, geometry["target_prompt_tokens"]
            )
            pressure_times.update(
                {
                    **geometry,
                    "geometry_snapshot_mono": geometry_snapshot_mono,
                    "total_blocks_snapshot": int(geometry_snapshot["total_blocks"]),
                    "active_lease_ids": _active_lease_ids(geometry_snapshot),
                    "active_lease_count_snapshot": int(
                        (
                            geometry_snapshot.get("continuum_hard_retention_snapshot")
                            or {}
                        ).get("active_leases", 0)
                    ),
                    "prompt_tokens_local": pressure_tokens,
                }
            )
            token_tracker = p4w._ACTIVE_TRACKER.set(trackers[0])
            pressure_times["submit_mono"] = time.monotonic()
            try:
                pressure_call = asyncio.create_task(
                    pressure_model.ainvoke(
                        [HumanMessage(content=pressure_text)],
                        config={
                            "metadata": {"langgraph_node": "p4z_pressure"},
                            "run_name": pressure_request_id,
                        },
                    )
                )
            finally:
                p4w._ACTIVE_TRACKER.reset(token_tracker)
            try:
                deadline = time.monotonic() + PRESSURE_TIMEOUT_S
                while True:
                    probe_snapshot = await control.get("/accl-control/snapshot")
                    pressure_captures.append(probe_snapshot)
                    accumulated_snapshot = _merge_scheduler_snapshots(pressure_captures)
                    observation = _target_pressure_probe(
                        accumulated_snapshot,
                        pressure_request_id,
                        required_program_ids=expected_program_ids,
                    )
                    if observation is not None:
                        probe = dict(observation["probe"])
                        pressure_window.probe_decision_mono = float(
                            probe["decision_time"]
                        )
                        pressure_window.probe_observed_mono = time.monotonic()
                        pressure_times["probe_decision_mono"] = (
                            pressure_window.probe_decision_mono
                        )
                        pressure_times["probe_observed_mono"] = (
                            pressure_window.probe_observed_mono
                        )
                        pressure_window.probe_observed.set()
                        break
                    if pressure_call.done():
                        await pressure_call
                        raise RuntimeError(
                            "pressure request completed without a six-branch "
                            "scheduler flip"
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "scheduler did not expose the causal pressure probe"
                        )
                    await asyncio.sleep(PRESSURE_POLL_S)
                await pressure_call
            except BaseException:
                if not pressure_call.done():
                    pressure_call.cancel()
                    await asyncio.gather(pressure_call, return_exceptions=True)
                raise
            pressure_times["finish_mono"] = time.monotonic()
            pressure_times["completed"] = True

        async def run_natural_monitor() -> None:
            request_prefixes = tuple(
                f"p4z-w{index}" for index in range(len(workflow_ids))
            )
            await _run_natural_snapshot_monitor(
                control,
                mode,
                request_prefixes,
                pressure_window,
                natural_capture,
                pressure_captures,
                workflows_done,
                started=started,
                target_deadline=started + PRESSURE_TIMEOUT_S,
            )

        started = time.monotonic()
        try:
            pressure_task = asyncio.create_task(
                run_pressure() if mode.synthetic_pressure else run_natural_monitor()
            )
            outcomes = await asyncio.gather(
                *(
                    invoke_one(index, arrival)
                    for index, arrival in enumerate(arrival_rows)
                ),
                return_exceptions=True,
            )
            workflows_done.set()
            failures = [row for row in outcomes if isinstance(row, BaseException)]
            if failures and mode.synthetic_pressure:
                raise RuntimeError("concurrent top-k ODR failed") from failures[0]
            workflows = [
                dict(record) for record in workflow_records if record is not None
            ]
            await asyncio.wait_for(pressure_task, timeout=PRESSURE_TIMEOUT_S)
        finally:
            if "pressure_task" in locals() and not pressure_task.done():
                pressure_task.cancel()
                await asyncio.gather(pressure_task, return_exceptions=True)
            restore_tool_choice()
            restore()
            restore_supervisor_fanout()
            restore_brief_prompt()
            dr.researcher_subgraph = original_subgraph
            dr.get_today_str = original_date
            dr.lead_researcher_prompt = original_lead
            dr.final_report_generation_prompt = original_final
        finished = time.monotonic()
        requests = sorted(
            [row for tracker in trackers for row in tracker.rows],
            key=lambda row: float(row["submit_mono"]),
        )
        for tracker, workflow_id in zip(trackers, workflow_ids, strict=True):
            for row in tracker.rows:
                row["workflow_id"] = workflow_id
        state_events = sorted(
            [row for tracker in trackers for row in tracker.state_events],
            key=lambda row: float(row["event_mono"]),
        )
        for row in state_events:
            row.update(session_identity)
        tool_events = []
        for callback, workflow_id in zip(callbacks, workflow_ids, strict=True):
            tool_events.extend(
                {**event, "workflow_id": workflow_id} for event in callback.events
            )
        for row in tool_events:
            row.update(session_identity)
        errors = [
            *[error for tracker in trackers for error in tracker.errors],
            *workflow_errors,
        ]
        coordinator_rows = [row.summary() for row in coordinators]
        for row in coordinator_rows:
            row.update(session_identity)
        final_snapshot = await control.get("/accl-control/snapshot")
        snapshot = _merge_scheduler_snapshots([*pressure_captures, final_snapshot])
        final_reset = await control.post("/accl-control/reset-prefix-cache")
        post_reset_snapshot = await control.get("/accl-control/snapshot")
        control_cleanup_end_mono = time.monotonic()
        for row in workflows:
            workflow_requests = [
                request
                for request in requests
                if request.get("workflow_id") == row["workflow_id"]
            ]
            finalize_workflow_record(row, workflow_requests)
            row.update(
                {
                    **session_identity,
                    "mode": mode.name,
                }
            )
        observation_end_mono = workflow_observation_end(workflows)
        for row in requests:
            row.update(
                {
                    **session_identity,
                    "mode": mode.name,
                    "drain_deadline_mono": observation_end_mono,
                    "first_admission_mono": (
                        float(row["scheduler_add_request_mono"])
                        + float(row["queue_wait_ms"]) / 1000.0
                        if row.get("scheduler_add_request_mono") is not None
                        and row.get("queue_wait_ms") is not None
                        else None
                    ),
                    "is_continuation": bool(row.get("continuing")),
                    "prompt_tokens": (
                        None
                        if row.get("input_tokens") is None
                        else int(row["input_tokens"])
                    ),
                }
            )
        if mode.synthetic_pressure:
            decision = evaluate(
                workflows,
                requests,
                coordinator_rows,
                state_events,
                errors,
                snapshot,
                final_reset,
                post_reset_snapshot,
                pressure_request_id,
                pressure_times,
            )
            action_rows: list[dict[str, Any]] = []
        elif mode.matrix_arm:
            observation = natural_capture.get("observation")
            target = (
                analyze_natural_target(
                    dict(natural_capture.get("decision_snapshot") or snapshot),
                    observation,
                    coordinator_rows,
                    mode,
                    requests,
                )
                if observation is not None
                else None
            )
            if mode.retention_contract == CONTINUUM_SOFT_V6:
                action_rows = continuum_v6_action_rows(snapshot)
            elif mode.retention_contract == ACCL_HARD_V5:
                action_rows = hard_admission_action_rows(snapshot, mode, requests)
            else:
                action_rows = []
            decision = evaluate_baseline_run(
                workflows,
                requests,
                action_rows,
                state_events,
                errors,
                snapshot,
                final_reset,
                post_reset_snapshot,
                mode,
                coordinators=coordinator_rows,
            )
            decision["target_probe"] = target
        else:
            decision = evaluate_natural_run(
                workflows,
                requests,
                coordinator_rows,
                state_events,
                errors,
                dict(natural_capture.get("decision_snapshot") or snapshot),
                snapshot,
                final_reset,
                post_reset_snapshot,
                natural_capture.get("observation"),
                mode,
            )
            action_rows = natural_action_rows(
                decision.get("target_probe"),
                mode,
                requests,
            )
        for row in action_rows:
            row.update(session_identity)
        compact_workflows = [
            {
                **{key: value for key, value in row.items() if key != "final_report"},
                "final_report_chars": len(row["final_report"]),
                "final_report_preview": row["final_report"][:400],
            }
            for row in workflows
        ]
        return {
            "wall_time_s": round(finished - started, 6),
            "workload_observation_end_mono": observation_end_mono,
            "control_cleanup_end_mono": control_cleanup_end_mono,
            "mode": mode.name,
            "mode_config": {
                "run_id": mode.run_id,
                "phase": mode.phase,
                "policy": mode.policy,
                "action_fence_attempts": mode.action_fence_attempts,
                "retention_contract": mode.retention_contract,
                "adaptive_headroom_max_extra_leases": (
                    mode.adaptive_headroom_max_extra_leases
                ),
                "adaptive_headroom_max_extra_blocks": (
                    mode.adaptive_headroom_max_extra_blocks
                ),
                "adaptive_headroom_off_critical_non_confirmed_only": (
                    mode.adaptive_headroom_off_critical_non_confirmed_only
                ),
                "dependency_lifecycle_enabled": (
                    mode.dependency_lifecycle_enabled
                ),
                "hard_admission_overlimit_policy": (
                    mode.hard_admission_overlimit_policy
                ),
                "continuum_ttl_strategy": mode.continuum_ttl_strategy,
                "criticality_source": mode.criticality_source,
                "continuum_adaptive_calibration_sha256": (
                    continuum_calibration.get("sha256")
                    if mode.adaptive_continuum_enabled
                    else None
                ),
                "continuum_adaptive_final_history_summary": (
                    continuum_controller.history_summary()
                    if mode.adaptive_continuum_enabled
                    and continuum_controller is not None
                    else None
                ),
                "program_priority_enabled": mode.program_priority_enabled,
                "arm_key": session_identity["arm_key"],
                "repeat_block_id": session_identity["repeat_block_id"],
                **{
                    key: session_identity[key]
                    for key in ("matrix_id", "arm_position", "order_id")
                    if key in session_identity
                },
            },
            "arrival_trace": arrival_trace,
            "workflows": compact_workflows,
            "workflow_rows": workflows,
            "action_rows": action_rows,
            "session_rows": [
                {
                    **session_identity,
                    "mode": mode.name,
                    "observation_start_mono": started,
                    "observation_end_mono": observation_end_mono,
                }
            ],
            "coordinators": coordinator_rows,
            "pressure": {
                **pressure_times,
                **(
                    {}
                    if mode.synthetic_pressure
                    else {
                        key: value
                        for key, value in natural_capture.items()
                        if key not in {"observation", "decision_snapshot"}
                    }
                ),
                "request_id": pressure_request_id,
                "trigger_mono": pressure_window.trigger_mono,
                "probe_decision_mono": pressure_window.probe_decision_mono,
                "probe_observed_mono": pressure_window.probe_observed_mono,
                "scheduler_drain_captures": len(pressure_captures) + 1,
                "fetch_issued": pressure_window.issued,
            },
            "requests": requests,
            "state_events": state_events,
            "tool_events": tool_events,
            "errors": errors,
            "telemetry": p4v.analyze_snapshot(snapshot),
            "decision": decision,
            "initial_reset": reset,
            "initial_checks": initial_checks,
            "final_reset": final_reset,
            "snapshot": snapshot,
            "post_reset_snapshot": post_reset_snapshot,
        }


def _source_hashes() -> dict[str, str]:
    paths = [
        Path(__file__),
        ARRIVAL_TRACE_PATH,
        Path(p4v.__file__),
        Path(p4w.__file__),
        Path(p4y.__file__),
        Path(__file__).with_name("accl_control_middleware.py"),
        PROJECT_ROOT.parent / "offload/integrations/vllm_current_continuum.py",
        p4v.VLLM_ROOT / "vllm/v1/core/block_pool.py",
        p4v.VLLM_ROOT / "vllm/entrypoints/openai/chat_completion/serving.py",
        p4v.VLLM_ROOT / "vllm/v1/request.py",
        p4v.ODR_ROOT / "src/open_deep_research/deep_researcher.py",
        FROZEN_MCP_SCRIPT_PATH,
    ]
    if WORKLOAD_CONFIG_SOURCE_PATH is not None:
        paths.append(WORKLOAD_CONFIG_SOURCE_PATH)
    if CONTINUUM_ADAPTIVE_CALIBRATION_PATH is not None:
        paths.extend(
            (
                CONTINUUM_ADAPTIVE_CALIBRATION_PATH,
                Path(__file__).with_name("p4ab_continuum_calibration.py"),
            )
        )
    return {p4v.source_hash_key(path): p4v._sha256(path) for path in paths}


def _experiment_config(
    server_url: str,
    mode: ExperimentMode = LEGACY_MODE,
    arrival_trace: dict[str, Any] | None = None,
    *,
    repeat_block_id: str | None = None,
    matrix_id: str | None = None,
    arm_position: int | None = None,
    order_id: str | None = None,
) -> dict[str, Any]:
    config = {
        "server_url": server_url,
        "mode": mode.name,
        "arm_key": mode.arm_key,
        "repeat_block_id": normalize_repeat_block_id(repeat_block_id),
        "run_id": mode.run_id,
        "phase": mode.phase,
        "model_path": str(p4v.MODEL_PATH),
        "odr_root": str(p4v.ODR_ROOT),
        "odr_commit": p4v.ODR_COMMIT,
        "policy": mode.policy,
        "retention_contract": mode.retention_contract,
        "adaptive_headroom_max_extra_leases": (mode.adaptive_headroom_max_extra_leases),
        "adaptive_headroom_max_extra_blocks": (mode.adaptive_headroom_max_extra_blocks),
        "adaptive_headroom_off_critical_non_confirmed_only": (
            mode.adaptive_headroom_off_critical_non_confirmed_only
        ),
        "dependency_lifecycle_enabled": mode.dependency_lifecycle_enabled,
        "hard_admission_overlimit_policy": mode.hard_admission_overlimit_policy,
        "continuum_ttl_strategy": mode.continuum_ttl_strategy,
        "criticality_source": mode.criticality_source,
        "continuum_adaptive_calibration": (
            None
            if not mode.adaptive_continuum_enabled
            or CONTINUUM_ADAPTIVE_CALIBRATION_PATH is None
            else {
                "path": str(CONTINUUM_ADAPTIVE_CALIBRATION_PATH),
                "sha256": p4v._sha256(CONTINUUM_ADAPTIVE_CALIBRATION_PATH),
            }
        ),
        "hard_lease_enabled": mode.hard_retention_enabled,
        "hard_admission_enabled": mode.hard_retention_enabled,
        "continuum_v6_mode_enabled": (mode.retention_contract == CONTINUUM_SOFT_V6),
        "program_priority_enabled": mode.program_priority_enabled,
        "continuum_queue_claim_ms": (
            CONTINUUM_QUEUE_CLAIM_MS
            if mode.retention_contract == CONTINUUM_SOFT_V6
            else None
        ),
        "scorer_version": SCORER_VERSION,
        "ranker_version": RANKER_VERSION,
        "action_fence_attempts": mode.action_fence_attempts,
        "arrival_trace": (
            None
            if arrival_trace is None
            else {
                "source_path": arrival_trace["source_path"],
                "sha256": arrival_trace["sha256"],
                "trace_id": arrival_trace["trace_id"],
                "dispatch_mode": arrival_trace["dispatch_mode"],
                "arrivals": arrival_trace["arrivals"],
            }
        ),
        "top_k": TOP_K,
        "branches_per_workflow": BRANCHES_PER_WORKFLOW,
        "probe_turns": PROBE_TURNS,
        "subset_limit": SUBSET_LIMIT,
        "kv_block_size_tokens": KV_BLOCK_SIZE_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "target_reclaim_blocks": TARGET_RECLAIM_BLOCKS,
        "pressure_geometry_source": (
            "realtime_free_blocks" if mode.synthetic_pressure else None
        ),
        "brief_max_tokens": BRIEF_MAX_TOKENS,
        "supervisor_max_tokens": SUPERVISOR_MAX_TOKENS,
        "researcher_max_tokens": RESEARCHER_MAX_TOKENS,
        "compression_max_tokens": mode.compression_max_tokens,
        "supervisor_ttl_ms": SUPERVISOR_TTL_MS,
        "researcher_ttl_ms": RESEARCHER_TTL_MS,
        "arrival_cap_ms": ARRIVAL_CAP_MS,
        "frozen_mcp_snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
        "frozen_mcp_search_scorer_version": (FROZEN_MCP_SEARCH_SCORER_VERSION),
        "minimum_search_top1_margin": MIN_SEARCH_TOP1_MARGIN,
        "researcher_tool_sequence": list(RESEARCHER_TOOL_SEQUENCE),
        "researcher_tool_choice": RESEARCHER_TOOL_CHOICE,
        "researcher_tool_choice_mode": RESEARCHER_TOOL_CHOICE_MODE,
        "researcher_explicit_tool_choice_sequence": list(
            (SUPERVISOR_ORCHESTRATION_CONTRACT or {}).get(
                "researcher_tool_choice_sequence"
            )
            or ()
        ),
        "supervisor_orchestration_contract": (
            None
            if SUPERVISOR_ORCHESTRATION_CONTRACT is None
            else dict(SUPERVISOR_ORCHESTRATION_CONTRACT)
        ),
        "protocol_concurrency_levels": list(PROTOCOL_CONCURRENCY_LEVELS),
        "protocol_prefill_reuse_min_fraction": PREFILL_REUSE_MIN_FRACTION,
        "protocol_staging_path": (
            "two_formal_probe_graph_reinvocations_then_prefetch_model_turn"
        ),
        "node_request_overrides": NODE_REQUEST_OVERRIDES,
        "server_protocol": {
            "tool_call_parser": "hermes",
            "reasoning_parser": "qwen3",
            "structured_output_backend": "xgrammar",
            "default_enable_thinking": False,
            "enable_prompt_tokens_details": True,
        },
        "tasks": list(TASK_SPECS),
        "seed": SEED,
    }
    if mode.matrix_arm:
        cell = _selected_matrix_cell(
            mode,
            matrix_id=matrix_id,
            repeat_block_id=repeat_block_id,
            arm_position=arm_position,
            order_id=order_id,
        )
        if cell is None:
            raise ValueError("baseline config does not match a frozen matrix cell")
        config.update(
            {
                "matrix_id": matrix_id,
                "arm_position": arm_position,
                "order_id": order_id,
                "slo_jct_ms": BASELINE_SLO_JCT_MS,
                "primary_metric": "failure_inclusive_mean_workflow_jct",
                "failure_rule": BASELINE_FAILURE_RULE,
                "server_launch_contract": BASELINE_SERVER_LAUNCH_CONTRACT,
            }
        )
        if matrix_id in DEVELOPMENT_MATRIX_IDS:
            config.update(
                {
                    "study_role": DEVELOPMENT_BLOCK_STUDY_ROLE,
                    "workflow_count_per_cell": len(TASK_SPECS),
                    "fresh_server_per_cell": True,
                }
            )
        else:
            config.update(
                {
                    "bootstrap_draws": BASELINE_BOOTSTRAP_DRAWS,
                    "bootstrap_seed": BASELINE_BOOTSTRAP_SEED,
                }
            )
    return config


class ProtocolConformanceTracker(p4v.LeaseTracker):
    """Record the request settings exercised by the protocol gate."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.state_events: list[dict[str, Any]] = []

    async def prepare(
        self,
        model: Any,
        messages: list[Any],
        stop: list[str] | None,
        run_manager: Any,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        call = await super().prepare(model, messages, stop, run_manager, kwargs)
        node = str(call["node"])
        if node in {"research_supervisor", "supervisor", "researcher"}:
            ttl_ms = (
                SUPERVISOR_TTL_MS
                if node in {"research_supervisor", "supervisor"}
                else RESEARCHER_TTL_MS
            )
            benefit_ms = prefix_benefit_ms(int(call["prompt_tokens_local"]))
            params = build_topk_kv_params(
                program_id=str(call["program_id"]),
                program_order=int(call["program_order"]),
                turn_index=int(call["turn_index"]),
                continuing=bool(call["continuing"]),
                node=node,
                ttl_ms=ttl_ms,
                prompt_tokens=int(call["prompt_tokens_local"]),
                trace_file=str(self.trace_file),
                critical_weight=benefit_ms,
                initial_latched=node in {"research_supervisor", "supervisor"},
                online_signal=None,
                run_id=self.run_id,
                phase=self.phase,
            )
            params["continuum_client_submit_mono"] = call["submit_mono"]
            call.update(
                {
                    "ttl_ms": ttl_ms,
                    "critical_path_weight": benefit_ms,
                    "prefix_benefit_ms": benefit_ms,
                    "online_signal": None,
                    "trace_id": params["offload_trace_id"],
                    "kv_transfer_params": params,
                    "lease_contract": {
                        "arrival_max_ms": params["continuum_hard_lease_arrival_max_ms"],
                        "logical_ttl_ms": params["continuum_hard_lease_logical_ttl_ms"],
                        "initial_state": params[
                            "continuum_hard_lease_initial_continuation_state"
                        ],
                        "initial_latched": params[
                            "continuum_hard_lease_initial_continuation_latched"
                        ],
                        "critical_path_weight": params[
                            "continuum_hard_lease_critical_path_weight"
                        ],
                        "policy": params["continuum_hard_admission_policy"],
                        "episode_min_attempts": params[
                            "continuum_hard_admission_episode_min_attempts"
                        ],
                        "subset_limit": params["continuum_hard_admission_subset_limit"],
                        "adaptive_headroom_max_extra_leases": params[
                            "continuum_hard_admission_adaptive_headroom_"
                            "max_extra_leases"
                        ],
                        "adaptive_headroom_max_extra_blocks": params[
                            "continuum_hard_admission_adaptive_headroom_"
                            "max_extra_blocks"
                        ],
                        "hard_admission_overlimit_policy": params[
                            "continuum_hard_admission_overlimit_policy"
                        ],
                        "run_id": params["offload_run_id"],
                        "phase": params["offload_phase"],
                    },
                }
            )
        extra_body = dict(kwargs.get("extra_body") or {})
        effective_max_tokens = kwargs.get(
            "max_tokens", getattr(model, "max_tokens", None)
        )
        call["effective_request"] = {
            "max_tokens": (
                None if effective_max_tokens is None else int(effective_max_tokens)
            ),
            "chat_template_kwargs": dict(extra_body.get("chat_template_kwargs") or {}),
            "tool_choice": kwargs.get("tool_choice"),
        }
        return call

    async def finish(self, call: dict[str, Any], result: Any) -> None:
        generation = result.generations[0]
        tool_names = [str(row.get("name")) for row in generation.message.tool_calls]
        terminal = p4v.terminal_after_response(
            str(call["node"]), int(call["turn_index"]), tool_names
        )
        await super().finish(call, result)
        if not bool(call["continuing"]) or terminal:
            return
        event_mono = time.monotonic()
        state_result = await self.control.post(
            "/accl-control/continuation-state",
            {
                "run_id": self.run_id,
                "phase": self.phase,
                "workflow_id": str(call["program_id"]),
                "expected_child_turn_index": int(call["turn_index"]) + 1,
                "state": "confirmed_pending",
                "event_mono": event_mono,
                "critical_path_weight": float(call["prefix_benefit_ms"]),
            },
        )
        state_event = {
            "sequence": int(call["sequence"]),
            "program_id": str(call["program_id"]),
            "source_turn_index": int(call["turn_index"]),
            "expected_child_turn_index": int(call["turn_index"]) + 1,
            "state": "confirmed_pending",
            "critical_path_weight": float(call["prefix_benefit_ms"]),
            "event_mono": event_mono,
            "ack_mono": time.monotonic(),
            "source": (
                "equal_probe_budget"
                if call["node"] == "researcher"
                else "supervisor_continuation"
            ),
            "result": state_result,
        }
        self.state_events.append(state_event)
        row = next(
            row
            for row in self.rows
            if int(row["sequence"]) == int(call["sequence"])
            and row["program_id"] == call["program_id"]
            and int(row["turn_index"]) == int(call["turn_index"])
        )
        row["confirmed_pending_event"] = state_event


def _build_protocol_conformance_graphs(dr: Any) -> tuple[Any, Any, Any]:
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command

    async def write_research_brief(
        state: dict[str, Any], config: RunnableConfig
    ) -> Command:
        command = await dr.write_research_brief(state, config)
        return Command(goto=END, update=dict(command.update or {}))

    async def supervisor(state: dict[str, Any], config: RunnableConfig) -> Command:
        command = await dr.supervisor(state, config)
        current_iteration = int(state.get("research_iterations", 0) or 0)
        return Command(
            goto="supervisor_tools" if current_iteration == 0 else END,
            update=dict(command.update or {}),
        )

    async def supervisor_tools(
        state: dict[str, Any], config: RunnableConfig
    ) -> Command:
        latest = list(state.get("supervisor_messages") or ())[-1]
        tool_names = [
            str(call.get("name"))
            for call in (getattr(latest, "tool_calls", None) or ())
        ]
        if tool_names != ["think_tool"]:
            raise RuntimeError(
                f"protocol supervisor turn 0 must call think_tool only: {tool_names}"
            )
        command = await dr.supervisor_tools(state, config)
        return Command(goto="supervisor", update=dict(command.update or {}))

    async def researcher(state: dict[str, Any], config: RunnableConfig) -> Command:
        turn_index = int(state.get("tool_call_iterations", 0) or 0)
        if turn_index >= len(RESEARCHER_TOOL_SEQUENCE):
            raise RuntimeError(
                f"protocol researcher exceeded staged turns: {turn_index}"
            )
        command = await dr.researcher(state, config)
        update = dict(command.update or {})
        messages = list(update.get("researcher_messages") or ())
        tool_names = (
            [str(call.get("name")) for call in _tool_calls(messages[-1])]
            if messages
            else []
        )
        expected_tool = RESEARCHER_TOOL_SEQUENCE[turn_index]
        if tool_names != [expected_tool]:
            raise RuntimeError(
                f"protocol researcher turn {turn_index} expected "
                f"{expected_tool}, observed {tool_names}"
            )
        return Command(
            goto=END if expected_tool == "frozen_fetch" else "researcher_tools",
            update=update,
        )

    async def researcher_tools(
        state: dict[str, Any], config: RunnableConfig
    ) -> Command:
        tool_names = _latest_ai_tool_names(state)
        if tool_names not in [["frozen_search"], ["think_tool"]]:
            raise RuntimeError(
                f"protocol tool execution crossed the pre-fetch boundary: {tool_names}"
            )
        command = await dr.researcher_tools(state, config)
        update = dict(command.update or {})
        tool_messages = list(update.get("researcher_messages") or ())
        observed_names = [
            str(getattr(message, "name", "")) for message in tool_messages
        ]
        if observed_names != tool_names:
            raise RuntimeError(
                "protocol tool result did not match request: "
                f"expected {tool_names}, observed {observed_names}"
            )
        return Command(goto="researcher", update=update)

    brief_builder = StateGraph(dr.AgentState, config_schema=dr.Configuration)
    brief_builder.add_node("write_research_brief", write_research_brief)
    brief_builder.add_edge(START, "write_research_brief")

    supervisor_builder = StateGraph(dr.SupervisorState, config_schema=dr.Configuration)
    supervisor_builder.add_node("supervisor", supervisor)
    supervisor_builder.add_node("supervisor_tools", supervisor_tools)
    supervisor_builder.add_edge(START, "supervisor")

    researcher_builder = StateGraph(dr.ResearcherState, config_schema=dr.Configuration)
    researcher_builder.add_node("researcher", researcher)
    researcher_builder.add_node("researcher_tools", researcher_tools)
    researcher_builder.add_edge(START, "researcher")
    return (
        brief_builder.compile(),
        supervisor_builder.compile(),
        researcher_builder.compile(),
    )


def _ai_messages(messages: list[Any]) -> list[Any]:
    return [message for message in messages if getattr(message, "type", "") == "ai"]


def _tool_calls(message: Any) -> list[dict[str, Any]]:
    return [dict(call) for call in (getattr(message, "tool_calls", None) or ())]


def _hard_event_physical_identity(
    event: dict[str, Any],
) -> tuple[str, int, int] | None:
    lease_id = event.get("lease_id")
    physical_slot = event.get("physical_slot")
    allocation_generation = event.get("allocation_generation")
    if (
        not isinstance(lease_id, str)
        or not lease_id
        or isinstance(physical_slot, bool)
        or not isinstance(physical_slot, int)
        or physical_slot < 0
        or isinstance(allocation_generation, bool)
        or not isinstance(allocation_generation, int)
        or allocation_generation <= 0
    ):
        return None
    return lease_id, physical_slot, allocation_generation


def _finite_range(values: list[Any]) -> list[float] | None:
    if not values or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in values
    ):
        return None
    numbers = [float(value) for value in values]
    return [min(numbers), max(numbers)]


def _protocol_parent_lease_evidence(
    tracker: ProtocolConformanceTracker,
    program_id: str,
    source_request: dict[str, Any],
    child_request: dict[str, Any],
    admission_probe: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    source_turn_index = int(source_request["turn_index"])
    child_turn_index = int(child_request["turn_index"])
    pending_event = dict(source_request.get("confirmed_pending_event") or {})
    pending_result = dict(pending_event.get("result") or {})
    expected_lease_id = (
        str(pending_result["lease_id"])
        if isinstance(pending_result.get("lease_id"), str)
        else ""
    )
    lineage_events = [
        dict(event)
        for event in events
        if event.get("run_id") == tracker.run_id
        and event.get("phase") == tracker.phase
        and event.get("workflow_id") == program_id
        and event.get("source_turn_index") == source_turn_index
        and event.get("expected_child_turn_index") == child_turn_index
    ]
    lineage_lease_ids = {
        str(event.get("lease_id"))
        for event in lineage_events
        if isinstance(event.get("lease_id"), str) and event.get("lease_id")
    }
    lease_events = [
        event for event in lineage_events if event.get("lease_id") == expected_lease_id
    ]
    transition_rows = {
        event_type: [
            event for event in lease_events if event.get("event_type") == event_type
        ]
        for event_type in ("acquired", "renewed", "terminal")
    }
    transition_counters = {
        event_type: Counter(_hard_event_physical_identity(event) for event in rows)
        for event_type, rows in transition_rows.items()
    }
    physical_identities = {
        event_type: set(counter) for event_type, counter in transition_counters.items()
    }
    content_handles = {
        event_type: {
            _hard_event_physical_identity(event): tuple(
                event.get("content_handles") or ()
            )
            for event in rows
            if _hard_event_physical_identity(event) is not None
        }
        for event_type, rows in transition_rows.items()
    }
    acquired_operations = {
        str(event.get("operation_id") or "") for event in transition_rows["acquired"]
    }
    terminal_dispositions = sorted(
        {
            (
                str(event.get("lease_id") or ""),
                str(event.get("reason") or ""),
                str(event.get("terminal_status") or ""),
            )
            for event in transition_rows["terminal"]
        }
    )
    disposition_reason = (
        terminal_dispositions[0][1] if len(terminal_dispositions) == 1 else ""
    )
    disposition_status = (
        terminal_dispositions[0][2] if len(terminal_dispositions) == 1 else ""
    )
    terminal_pair_allowed = (
        disposition_reason == "arrival_admitted" and disposition_status == "cancelled"
    ) or (
        disposition_reason == "deadline_expired" and disposition_status == "completed"
    )
    deadline_raw = pending_result.get("physical_deadline_mono")
    physical_deadline = (
        float(deadline_raw)
        if isinstance(deadline_raw, (int, float))
        and not isinstance(deadline_raw, bool)
        and math.isfinite(float(deadline_raw))
        else None
    )
    renewed_and_terminal = [
        *transition_rows["renewed"],
        *transition_rows["terminal"],
    ]
    deadline_values = [event.get("deadline") for event in renewed_and_terminal]
    deadlines_exact = physical_deadline is not None and all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and math.isclose(float(value), physical_deadline, rel_tol=0.0, abs_tol=1e-9)
        for value in deadline_values
    )
    renewal_window_s = ARRIVAL_CAP_MS / 1000.0
    renewal_window_exact = physical_deadline is not None and all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and math.isclose(
            physical_deadline - float(value),
            renewal_window_s,
            rel_tol=0.0,
            abs_tol=1e-6,
        )
        for value in (event.get("timestamp") for event in transition_rows["renewed"])
    )
    admission_decision_raw = admission_probe.get("decision_time")
    admission_decision_time = (
        float(admission_decision_raw)
        if isinstance(admission_decision_raw, (int, float))
        and not isinstance(admission_decision_raw, bool)
        and math.isfinite(float(admission_decision_raw))
        else None
    )
    timestamps = {
        event_type: [event.get("timestamp") for event in rows]
        for event_type, rows in transition_rows.items()
    }
    timestamps_valid = all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for values in timestamps.values()
        for value in values
    )
    transition_order_exact = (
        timestamps_valid
        and all(timestamps.values())
        and max(float(value) for value in timestamps["acquired"])
        <= min(float(value) for value in timestamps["renewed"])
        <= min(float(value) for value in timestamps["terminal"])
    )
    terminal_deadline_relation_exact = False
    if physical_deadline is not None and timestamps["terminal"] and timestamps_valid:
        terminal_times = [float(value) for value in timestamps["terminal"]]
        terminal_deadline_relation_exact = (
            disposition_reason == "arrival_admitted"
            and admission_decision_time is not None
            and admission_decision_time < physical_deadline
        ) or (
            disposition_reason == "deadline_expired"
            and min(terminal_times) >= physical_deadline
        )
    checks = {
        "confirmed_pending_exact_lease": pending_result.get("status") == "updated"
        and bool(expected_lease_id)
        and lineage_lease_ids == {expected_lease_id},
        "event_ids_unique": bool(lease_events)
        and all(event.get("event_id") for event in lease_events)
        and len({str(event["event_id"]) for event in lease_events})
        == len(lease_events),
        "event_lineage_owner_exact": bool(lease_events)
        and all(
            _request_matches(
                str(source_request["request_id"]),
                str(event.get("owner_request_id") or ""),
            )
            for event in lease_events
        ),
        "physical_transition_coverage_exact": bool(physical_identities["acquired"])
        and None not in physical_identities["acquired"]
        and physical_identities["acquired"]
        == physical_identities["renewed"]
        == physical_identities["terminal"]
        and all(
            count == 1
            for counter in transition_counters.values()
            for count in counter.values()
        ),
        "physical_content_handles_exact": bool(content_handles["acquired"])
        and all(content_handles["acquired"].values())
        and content_handles["acquired"]
        == content_handles["renewed"]
        == content_handles["terminal"],
        "event_graph_exact": len(acquired_operations) == 1
        and "" not in acquired_operations
        and all(
            event.get("parent_event_id") is None
            for event in transition_rows["acquired"]
        )
        and all(
            event.get("parent_event_id") in acquired_operations
            for event in (
                *transition_rows["renewed"],
                *transition_rows["terminal"],
            )
        )
        and all(event.get("aggregate_scope") == "lease_set" for event in lease_events)
        and all(
            len(
                {
                    str(event.get("aggregate_event_id") or "")
                    for event in transition_rows[event_type]
                }
            )
            == 1
            and all(
                event.get("aggregate_event_id") for event in transition_rows[event_type]
            )
            for event_type in ("acquired", "renewed", "terminal")
        ),
        "renewal_reason_exact": bool(transition_rows["renewed"])
        and all(
            event.get("reason") == "continuation_pending_confirmed"
            and event.get("terminal_status") is None
            for event in transition_rows["renewed"]
        ),
        "terminal_disposition_exact": len(terminal_dispositions) == 1
        and terminal_dispositions[0][0] == expected_lease_id
        and disposition_reason in PROTOCOL_PARENT_TERMINAL_REASONS
        and terminal_pair_allowed,
        "renewed_deadline_exact": bool(renewed_and_terminal) and deadlines_exact,
        "renewal_window_exact": bool(transition_rows["renewed"])
        and renewal_window_exact,
        "transition_order_exact": transition_order_exact,
        "terminal_deadline_relation_exact": (terminal_deadline_relation_exact),
    }
    passed = all(checks.values())
    return {
        "source_request_id": str(source_request["request_id"]),
        "child_request_id": str(child_request["request_id"]),
        "source_turn_index": source_turn_index,
        "expected_child_turn_index": child_turn_index,
        "expected_lease_id": expected_lease_id,
        "lineage_lease_ids": sorted(lineage_lease_ids),
        "confirmed_pending": {
            "status": pending_result.get("status"),
            "event_mono": pending_event.get("event_mono"),
            "ack_mono": pending_event.get("ack_mono"),
            "physical_deadline_mono": physical_deadline,
        },
        "admission_decision_mono": admission_decision_time,
        "lineage_event_count": len(lineage_events),
        "lease_event_count": len(lease_events),
        "transition_event_counts": {
            event_type: len(rows) for event_type, rows in transition_rows.items()
        },
        "transition_timestamp_ranges": {
            event_type: _finite_range(values)
            for event_type, values in timestamps.items()
        },
        "renewed_and_terminal_deadline_range": _finite_range(deadline_values),
        "acquisition_operation_ids": sorted(acquired_operations),
        "aggregate_event_ids": {
            event_type: sorted(
                {str(event.get("aggregate_event_id") or "") for event in rows}
            )
            for event_type, rows in transition_rows.items()
        },
        "event_stream_sha256": _sha256_json(lease_events),
        "physical_block_count": len(physical_identities["acquired"]),
        "terminal_dispositions": [
            {
                "lease_id": lease_id,
                "reason": reason,
                "terminal_status": status,
            }
            for lease_id, reason, status in terminal_dispositions
        ],
        "outcome": disposition_reason if passed else "invalid",
        "checks": checks,
        "passed": passed,
    }


def _protocol_continuation_evidence(
    tracker: ProtocolConformanceTracker,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    observations = list(snapshot.get("continuum_hard_admission_observations") or ())
    events = list(snapshot.get("continuum_hard_lease_events") or ())
    branch_rows: list[dict[str, Any]] = []
    program_ids = sorted(
        {
            str(row["program_id"])
            for row in tracker.rows
            if row.get("node") == "researcher"
        }
    )
    for program_id in program_ids:
        requests = sorted(
            [row for row in tracker.rows if row["program_id"] == program_id],
            key=lambda row: int(row["turn_index"]),
        )
        continuation_turns: list[dict[str, Any]] = []
        for source_request, request in zip(requests, requests[1:], strict=False):
            admitted = [
                row
                for row in observations
                if row.get("actual_outcome") == "admitted"
                and _request_matches(
                    str(request["request_id"]),
                    str((row.get("probe") or {}).get("request_id") or ""),
                )
            ]
            probe = dict(admitted[-1].get("probe") or {}) if admitted else {}
            reused_tokens = int(probe.get("num_new_local_computed_tokens", 0) or 0)
            new_tokens = int(probe.get("num_new_tokens", 0) or 0)
            denominator = reused_tokens + new_tokens
            reuse_fraction = reused_tokens / denominator if denominator > 0 else 0.0
            parent_lease = _protocol_parent_lease_evidence(
                tracker,
                program_id,
                source_request,
                request,
                probe,
                events,
            )
            arrival_lease_ids = (
                [parent_lease["expected_lease_id"]]
                if parent_lease["outcome"] == "arrival_admitted"
                else []
            )
            bounded_expiry_lease_ids = (
                [parent_lease["expected_lease_id"]]
                if parent_lease["outcome"] == "deadline_expired"
                else []
            )
            continuation_turns.append(
                {
                    "turn_index": int(request["turn_index"]),
                    "request_id": str(request["request_id"]),
                    "admission_matches": len(admitted),
                    "reused_tokens": reused_tokens,
                    "new_tokens": new_tokens,
                    "reuse_fraction": round(reuse_fraction, 6),
                    "arrival_lease_ids": arrival_lease_ids,
                    "bounded_expiry_lease_ids": bounded_expiry_lease_ids,
                    "parent_lease": parent_lease,
                }
            )
        branch_rows.append(
            {
                "program_id": program_id,
                "continuation_turns": continuation_turns,
            }
        )
    continuation_rows = [
        turn for branch in branch_rows for turn in branch["continuation_turns"]
    ]
    arrival_admitted_edges = sum(
        bool(turn["arrival_lease_ids"]) for turn in continuation_rows
    )
    bounded_expiry_edges = sum(
        bool(turn["bounded_expiry_lease_ids"]) for turn in continuation_rows
    )
    checks = {
        "three_programs_exact": len(branch_rows) == BRANCHES_PER_WORKFLOW,
        "two_continuations_per_program": len(continuation_rows)
        == BRANCHES_PER_WORKFLOW * 2
        and all(
            [turn["turn_index"] for turn in branch["continuation_turns"]] == [1, 2]
            for branch in branch_rows
        ),
        "continuations_admitted_once": bool(continuation_rows)
        and all(turn["admission_matches"] == 1 for turn in continuation_rows),
        "continuation_prefix_majority_reused": bool(continuation_rows)
        and all(
            float(turn["reuse_fraction"]) >= PREFILL_REUSE_MIN_FRACTION
            for turn in continuation_rows
        ),
        "parent_leases_have_exact_bounded_disposition": bool(continuation_rows)
        and all(turn["parent_lease"]["passed"] for turn in continuation_rows),
    }
    return {
        "minimum_reuse_fraction": PREFILL_REUSE_MIN_FRACTION,
        "allowed_parent_terminal_reasons": list(PROTOCOL_PARENT_TERMINAL_REASONS),
        "arrival_admitted_edge_count": arrival_admitted_edges,
        "bounded_expiry_edge_count": bounded_expiry_edges,
        "all_parent_leases_released_at_admission": bool(continuation_rows)
        and arrival_admitted_edges == len(continuation_rows),
        "branches": branch_rows,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _researcher_protocol_run_evidence(
    task_spec: dict[str, Any],
    tracker: ProtocolConformanceTracker,
    research_topics: list[str],
    researcher_results: list[dict[str, Any]],
    *,
    concurrency: int,
    observed_peak: int,
    request_interval_peak: int,
    wall_ms: float,
    runtime_snapshot: dict[str, Any],
) -> dict[str, Any]:
    branches: list[dict[str, Any]] = []
    for topic, result in zip(research_topics, researcher_results, strict=False):
        messages = list(result.get("researcher_messages") or ())
        ai_messages = _ai_messages(messages)
        ai_tool_sequence = [
            [str(call.get("name")) for call in _tool_calls(message)]
            for message in ai_messages
        ]
        tool_messages = [
            message for message in messages if getattr(message, "type", "") == "tool"
        ]
        executed_tool_sequence = [
            str(getattr(message, "name", "")) for message in tool_messages
        ]
        search_top_doc_id = ""
        fetch_doc_id = ""
        expected_doc_id = ""
        search_query = ""
        search_query_planner_rank = -1
        search_ranking: list[dict[str, Any]] = []
        search_scorer_version = ""
        search_snapshot_id = ""
        search_top1_margin = -1.0
        planner_rank = -1
        parse_error: str | None = None
        try:
            planner_rank = _planner_rank(topic, tuple(task_spec["candidate_phrases"]))
            search_message = next(
                message
                for message in tool_messages
                if getattr(message, "name", None) == "frozen_search"
            )
            search_calls = _tool_calls(ai_messages[0]) if ai_messages else []
            if len(search_calls) != 1:
                raise ValueError("search turn did not contain one tool call")
            search_query = str((search_calls[0].get("args") or {}).get("query") or "")
            if not search_query:
                raise ValueError("frozen_search did not identify a query")
            search_query_planner_rank = _planner_rank(
                search_query, tuple(task_spec["candidate_phrases"])
            )
            search_payload = _parse_json_payload(getattr(search_message, "content", ""))
            if not isinstance(search_payload, list) or not search_payload:
                raise ValueError("frozen_search returned no ranked rows")
            search_ranking = [
                {
                    "doc_id": str(row["doc_id"]),
                    "score": float(row["score"]),
                }
                for row in search_payload[:3]
            ]
            search_scorer_version = str(search_payload[0].get("scorer_version") or "")
            search_snapshot_id = str(search_payload[0].get("snapshot_id") or "")
            if len(search_ranking) < 2:
                raise ValueError("frozen_search returned fewer than two rows")
            search_top1_margin = float(search_ranking[0]["score"]) - float(
                search_ranking[1]["score"]
            )
            search_top_doc_id = search_ranking[0]["doc_id"]
            expected_doc_id = str(task_spec["candidate_doc_ids"][planner_rank])
            fetch_calls = _tool_calls(ai_messages[-1]) if ai_messages else []
            if len(fetch_calls) != 1:
                raise ValueError("fetch turn did not contain one tool call")
            fetch_doc_id = str((fetch_calls[0].get("args") or {}).get("doc_id") or "")
            if not fetch_doc_id:
                raise ValueError("frozen_fetch did not identify a document")
        except (StopIteration, TypeError, ValueError) as error:
            parse_error = str(error)
        program_id = branch_program_id(tracker.workflow_id, topic)
        request_rows = sorted(
            [row for row in tracker.rows if row["program_id"] == program_id],
            key=lambda row: int(row["turn_index"]),
        )
        branches.append(
            {
                "planner_rank": planner_rank,
                "program_id": program_id,
                "ai_tool_sequence": ai_tool_sequence,
                "executed_tool_sequence": executed_tool_sequence,
                "fetch_call_emitted": ai_tool_sequence
                == [[name] for name in RESEARCHER_TOOL_SEQUENCE],
                "fetch_tool_executed": "frozen_fetch" in executed_tool_sequence,
                "expected_doc_id": expected_doc_id,
                "search_query": search_query,
                "search_query_planner_rank": search_query_planner_rank,
                "search_ranking": search_ranking,
                "search_scorer_version": search_scorer_version,
                "search_snapshot_id": search_snapshot_id,
                "search_top1_margin": round(search_top1_margin, 6),
                "search_top_doc_id": search_top_doc_id,
                "fetch_doc_id": fetch_doc_id,
                "fetch_target_matches_search_top1": bool(search_top_doc_id)
                and fetch_doc_id == search_top_doc_id,
                "request_turn_indices": [
                    int(row["turn_index"]) for row in request_rows
                ],
                "request_tool_sequence": [
                    list(row.get("tool_names") or ()) for row in request_rows
                ],
                "request_tool_choices": [
                    (row.get("effective_request") or {}).get("tool_choice")
                    for row in request_rows
                ],
                "parse_error": parse_error,
            }
        )
    request_rows = sorted(tracker.rows, key=lambda row: int(row["sequence"]))
    request_nodes = Counter(str(row["node"]) for row in request_rows)
    source_rows = [row for row in request_rows if int(row["turn_index"]) in {0, 1}]
    rows_by_program = {
        program_id: sorted(
            [row for row in request_rows if row["program_id"] == program_id],
            key=lambda row: int(row["turn_index"]),
        )
        for program_id in {str(row["program_id"]) for row in request_rows}
    }
    output_budget = _output_budget_evidence(request_rows, RESEARCHER_MAX_TOKENS)
    continuation = _protocol_continuation_evidence(tracker, runtime_snapshot)
    checks = {
        "three_branches_exact": len(branches) == BRANCHES_PER_WORKFLOW,
        "planner_ranks_exact": [row["planner_rank"] for row in branches] == [0, 1, 2],
        "model_tool_sequence_exact": all(
            row["ai_tool_sequence"] == [[name] for name in RESEARCHER_TOOL_SEQUENCE]
            for row in branches
        ),
        "executed_tool_sequence_exact": all(
            row["executed_tool_sequence"] == ["frozen_search", "think_tool"]
            for row in branches
        ),
        "fetch_targets_search_top1": all(
            row["fetch_target_matches_search_top1"] for row in branches
        ),
        "search_queries_candidate_exact": all(
            row["search_query_planner_rank"] == row["planner_rank"] for row in branches
        ),
        "search_top1_expected_candidate_docs": all(
            row["search_top_doc_id"] == row["expected_doc_id"] for row in branches
        ),
        "search_provenance_exact": all(
            row["search_scorer_version"] == FROZEN_MCP_SEARCH_SCORER_VERSION
            and row["search_snapshot_id"] == FROZEN_MCP_SNAPSHOT_ID
            for row in branches
        ),
        "search_top1_margin_sufficient": all(
            float(row["search_top1_margin"]) >= MIN_SEARCH_TOP1_MARGIN
            for row in branches
        ),
        "fetch_tools_not_executed": all(
            row["fetch_tool_executed"] is False for row in branches
        ),
        "branch_transcripts_parse": all(row["parse_error"] is None for row in branches),
        "request_topology_exact": request_nodes == {"researcher": 9},
        "request_turns_exact": all(
            row["request_turn_indices"] == [0, 1, 2]
            and row["request_tool_sequence"]
            == [[name] for name in RESEARCHER_TOOL_SEQUENCE]
            for row in branches
        ),
        "finish_reasons_tool_calls": len(request_rows) == 9
        and all(row.get("finish_reason") == "tool_calls" for row in request_rows),
        "researcher_cap_exact": len(request_rows) == 9
        and all(
            (row.get("effective_request") or {}).get("max_tokens")
            == RESEARCHER_MAX_TOKENS
            for row in request_rows
        ),
        "researcher_tool_choice_exact": len(request_rows) == 9
        and all(
            (row.get("effective_request") or {}).get("tool_choice")
            == RESEARCHER_TOOL_CHOICE
            for row in request_rows
        ),
        "formal_lease_contract_exact": len(request_rows) == 9
        and all(
            (row.get("lease_contract") or {}).get("arrival_max_ms") == ARRIVAL_CAP_MS
            and (row.get("lease_contract") or {}).get("logical_ttl_ms")
            == RESEARCHER_TTL_MS
            and (row.get("lease_contract") or {}).get("initial_state")
            == "critical_pending"
            and (row.get("lease_contract") or {}).get("initial_latched") is False
            and float(
                (row.get("lease_contract") or {}).get("critical_path_weight", -1.0)
            )
            == float(row.get("prefix_benefit_ms", -2.0))
            and (row.get("lease_contract") or {}).get("policy") == POLICY
            and (row.get("lease_contract") or {}).get("episode_min_attempts")
            == ACTION_FENCE_ATTEMPTS
            and (row.get("lease_contract") or {}).get("subset_limit") == SUBSET_LIMIT
            and (row.get("lease_contract") or {}).get("run_id") == tracker.run_id
            and (row.get("lease_contract") or {}).get("phase") == tracker.phase
            for row in request_rows
        ),
        "confirmed_pending_updates_exact": len(source_rows) == 6
        and all(
            (row.get("confirmed_pending_event") or {}).get("state")
            == "confirmed_pending"
            and (row.get("confirmed_pending_event") or {}).get("source")
            == "equal_probe_budget"
            and ((row.get("confirmed_pending_event") or {}).get("result") or {}).get(
                "status"
            )
            == "updated"
            and int(
                (row.get("confirmed_pending_event") or {}).get(
                    "expected_child_turn_index", -1
                )
            )
            == int(row["turn_index"]) + 1
            for row in source_rows
        ),
        "pending_ack_precedes_child_submit": len(source_rows) == 6
        and all(
            row.get("confirmed_pending_event") is not None
            and any(
                int(child["turn_index"]) == int(row["turn_index"]) + 1
                and float(row["confirmed_pending_event"]["ack_mono"])
                <= float(child["submit_mono"])
                for child in rows_by_program.get(str(row["program_id"]), ())
            )
            for row in source_rows
        ),
        "outputs_positive_and_within_cap": len(request_rows) == 9
        and output_budget["all_outputs_positive_and_within_cap"],
        "configured_client_concurrency_realized": observed_peak == concurrency,
        "configured_request_overlap_realized": request_interval_peak == concurrency,
        "continuation_identity_and_reuse_passed": continuation["passed"] is True,
        "no_llm_errors": not tracker.errors,
    }
    return {
        "concurrency": concurrency,
        "observed_peak_live_branches": observed_peak,
        "request_interval_peak": request_interval_peak,
        "max_output_tokens": output_budget["max_output_tokens"],
        "min_output_headroom_tokens": output_budget["min_output_headroom_tokens"],
        "boundary_hit_count": output_budget["boundary_hit_count"],
        "output_budget": output_budget,
        "confirmed_pending_update_count": sum(
            row.get("confirmed_pending_event") is not None for row in request_rows
        ),
        "missing_confirmed_pending_rows": [
            {
                "sequence": int(row["sequence"]),
                "request_id": str(row["request_id"]),
                "node": str(row["node"]),
                "program_id": str(row["program_id"]),
                "turn_index": int(row["turn_index"]),
                "continuing": bool(row.get("continuing")),
                "tool_names": list(row.get("tool_names") or ()),
                "finish_reason": row.get("finish_reason"),
                "online_terminal": bool(row.get("online_terminal")),
                "state_result_status": ((row.get("state_result") or {}).get("status")),
                "state_event_mono": row.get("state_event_mono"),
            }
            for row in source_rows
            if row.get("confirmed_pending_event") is None
        ],
        "continuation_evidence": continuation,
        "wall_ms": wall_ms,
        "stop_boundary": "before_frozen_fetch_tool_execution",
        "request_nodes": dict(request_nodes),
        "request_count": len(request_rows),
        "branches": branches,
        "errors": list(tracker.errors),
        "checks": checks,
        "passed": all(checks.values()),
    }


def _protocol_workflow_evidence(
    task_spec: dict[str, Any],
    tracker: ProtocolConformanceTracker,
    supervisor_result: dict[str, Any],
    researcher_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    task_id = str(task_spec["task_id"])
    brief = str(supervisor_result.get("research_brief") or "")
    supervisor_ai = _ai_messages(
        list(supervisor_result.get("supervisor_messages") or ())
    )
    supervisor_calls = [_tool_calls(message) for message in supervisor_ai]
    supervisor_tool_names = [
        [str(call.get("name")) for call in calls] for calls in supervisor_calls
    ]
    conduct_calls = supervisor_calls[1] if len(supervisor_calls) >= 2 else []
    research_topics = [
        str((call.get("args") or {}).get("research_topic") or "")
        for call in conduct_calls
        if str(call.get("name")) == "ConductResearch"
    ]
    planner_ranks: list[int] = []
    rank_error: str | None = None
    try:
        planner_ranks = [
            _planner_rank(topic, tuple(task_spec["candidate_phrases"]))
            for topic in research_topics
        ]
    except ValueError as error:
        rank_error = str(error)
    branch_ids = [
        branch_program_id(f"protocol:{task_id}", topic) for topic in research_topics
    ]
    run_request_rows = [
        row for run in researcher_runs for row in list(run.get("request_rows") or ())
    ]
    request_rows = sorted(
        [*tracker.rows, *run_request_rows],
        key=lambda row: (str(row["node"]), float(row["submit_mono"])),
    )
    request_nodes = Counter(str(row["node"]) for row in request_rows)
    brief_rows = [row for row in request_rows if row["node"] == "write_research_brief"]
    supervisor_rows = [row for row in request_rows if row["node"] == "supervisor"]
    compact_runs = [
        {key: value for key, value in run.items() if key != "request_rows"}
        for run in researcher_runs
    ]
    checks = {
        "request_topology_exact": request_nodes
        == {
            "write_research_brief": 1,
            "supervisor": 2,
            "researcher": (
                BRANCHES_PER_WORKFLOW
                * len(RESEARCHER_TOOL_SEQUENCE)
                * len(PROTOCOL_CONCURRENCY_LEVELS)
            ),
        },
        "brief_nonempty": bool(brief),
        "brief_finish_stop": len(brief_rows) == 1
        and brief_rows[0].get("finish_reason") == "stop",
        "brief_within_cap": len(brief_rows) == 1
        and 0 < int(brief_rows[0].get("output_tokens", 0)) < BRIEF_MAX_TOKENS,
        "supervisor_sequence_exact": supervisor_tool_names
        == [
            ["think_tool"],
            ["ConductResearch", "ConductResearch", "ConductResearch"],
        ],
        "supervisor_finish_tool_calls": len(supervisor_rows) == 2
        and all(row.get("finish_reason") == "tool_calls" for row in supervisor_rows),
        "supervisor_cap_exact": len(supervisor_rows) == 2
        and all(
            int((row.get("effective_request") or {}).get("max_tokens", -1))
            == SUPERVISOR_MAX_TOKENS
            for row in supervisor_rows
        ),
        "candidate_order_exact": planner_ranks == [0, 1, 2],
        "candidate_identity_unique": len(branch_ids) == 3 and len(set(branch_ids)) == 3,
        "candidate_mapping_clean": rank_error is None,
        "researcher_concurrency_levels_exact": [
            int(run.get("concurrency", -1)) for run in compact_runs
        ]
        == list(PROTOCOL_CONCURRENCY_LEVELS),
        "researcher_full_sequence_passed": len(compact_runs)
        == len(PROTOCOL_CONCURRENCY_LEVELS)
        and all(run.get("passed") is True for run in compact_runs),
        "request_no_think_exact": bool(request_rows)
        and all(
            (row.get("effective_request") or {}).get("chat_template_kwargs")
            == {"enable_thinking": False}
            for row in request_rows
        ),
        "prompt_tokens_exact": bool(request_rows)
        and all(
            int(row.get("prompt_tokens_local", -1)) == int(row.get("input_tokens", -2))
            for row in request_rows
        ),
        "no_llm_errors": not tracker.errors
        and all(not run.get("errors") for run in compact_runs),
        "pressure_untouched": "p4z_pressure" not in request_nodes,
    }
    return {
        "task_id": task_id,
        "research_brief_chars": len(brief),
        "research_brief_sha256": hashlib.sha256(brief.encode()).hexdigest(),
        "supervisor_turns": [
            {
                "turn_index": index,
                "tool_names": names,
                "finish_reason": (
                    supervisor_rows[index].get("finish_reason")
                    if index < len(supervisor_rows)
                    else None
                ),
                "output_tokens": (
                    int(supervisor_rows[index].get("output_tokens", 0))
                    if index < len(supervisor_rows)
                    else 0
                ),
            }
            for index, names in enumerate(supervisor_tool_names)
        ],
        "research_topics": research_topics,
        "planner_ranks": planner_ranks,
        "branch_program_ids": branch_ids,
        "researcher_runs": compact_runs,
        "request_nodes": dict(request_nodes),
        "request_count": len(request_rows),
        "errors": list(tracker.errors),
        "rank_error": rank_error,
        "checks": checks,
        "passed": all(checks.values()),
    }


async def _run_protocol_conformance(
    server_url: str,
    compression_max_tokens: int = COMPRESSION_MAX_TOKENS,
) -> dict[str, Any]:
    from langchain.chat_models import init_chat_model
    from langchain_core.callbacks import AsyncCallbackHandler

    sys.path.insert(0, str(p4v.ODR_ROOT / "src"))
    import open_deep_research.deep_researcher as dr

    async with p4v.ControlClient(server_url) as control:
        initial_reset = await control.post("/accl-control/reset-prefix-cache")
        initial_snapshot = await control.get("/accl-control/snapshot")
        planning_trackers = [
            ProtocolConformanceTracker(
                control,
                Path(f"/tmp/p4z-v6-protocol-plan-w{index}.jsonl"),
                f"p4z-v6-protocol-plan-{task_spec['task_id']}",
                run_id=f"{RUN_ID}:protocol-conformance",
                phase=f"{PHASE}:protocol-conformance",
                request_prefix=f"p4z-v6-protocol-plan-w{index}",
            )
            for index, task_spec in enumerate(TASK_SPECS)
        ]
        researcher_trackers = {
            concurrency: [
                ProtocolConformanceTracker(
                    control,
                    Path(f"/tmp/p4z-v6-protocol-c{concurrency}-w{index}.jsonl"),
                    (f"p4z-v6-protocol-c{concurrency}-{task_spec['task_id']}"),
                    run_id=f"{RUN_ID}:protocol-conformance",
                    phase=f"{PHASE}:protocol-conformance",
                    request_prefix=f"p4z-v6-protocol-c{concurrency}-w{index}",
                )
                for index, task_spec in enumerate(TASK_SPECS)
            ]
            for concurrency in PROTOCOL_CONCURRENCY_LEVELS
        }
        planning_callbacks = [AsyncCallbackHandler() for _ in TASK_SPECS]
        researcher_callbacks = {
            concurrency: [AsyncCallbackHandler() for _ in TASK_SPECS]
            for concurrency in PROTOCOL_CONCURRENCY_LEVELS
        }
        brief_graph, supervisor_graph, researcher_graph = (
            _build_protocol_conformance_graphs(dr)
        )
        exact_probe_graph = _build_probe_graph(dr, LEGACY_MODE)
        restore_router = p4w.install_chat_router_patch(NODE_REQUEST_OVERRIDES)
        restore_tool_choice = _install_researcher_tool_choice_patch()
        restore_brief_prompt = _install_brief_prompt_suffix(dr)
        original_date = dr.get_today_str
        original_lead = dr.lead_researcher_prompt
        original_model = dr.configurable_model
        dr.get_today_str = lambda: "Sun Aug 3, 2026"
        dr.lead_researcher_prompt += TOPK_SUPERVISOR_SUFFIX
        dr.configurable_model = init_chat_model(
            "openai:qwen3-8b",
            temperature=0.0,
            seed=SEED,
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="local-accl",
            configurable_fields=("model", "max_tokens", "api_key"),
        )

        async def invoke_plan(index: int) -> dict[str, Any]:
            task_spec = dict(TASK_SPECS[index])
            token = p4w._ACTIVE_TRACKER.set(planning_trackers[index])
            started = time.monotonic()
            try:
                config = _workflow_config(
                    f"p4z-v6-protocol-plan-{task_spec['task_id']}",
                    planning_callbacks[index],
                    compression_max_tokens=compression_max_tokens,
                )
                brief_result = await brief_graph.ainvoke(
                    {"messages": [{"role": "user", "content": task_spec["task"]}]},
                    config,
                )
                supervisor_result = await supervisor_graph.ainvoke(
                    {
                        "research_brief": brief_result.get("research_brief", ""),
                        "supervisor_messages": brief_result.get(
                            "supervisor_messages", []
                        ),
                        "research_iterations": 0,
                    },
                    config,
                )
                supervisor_result = {
                    **dict(supervisor_result),
                    "research_brief": brief_result.get("research_brief", ""),
                }
                supervisor_ai = _ai_messages(
                    list(supervisor_result.get("supervisor_messages") or ())
                )
                supervisor_calls = (
                    _tool_calls(supervisor_ai[1]) if len(supervisor_ai) >= 2 else []
                )
                research_topics = [
                    str((call.get("args") or {}).get("research_topic") or "")
                    for call in supervisor_calls
                    if str(call.get("name")) == "ConductResearch"
                ]
                return {
                    "task_spec": task_spec,
                    "supervisor_result": dict(supervisor_result),
                    "research_topics": research_topics,
                    "wall_ms": round((time.monotonic() - started) * 1000.0, 6),
                    "error": None,
                }
            except BaseException as error:
                return {
                    "task_spec": task_spec,
                    "supervisor_result": {},
                    "research_topics": [],
                    "wall_ms": round((time.monotonic() - started) * 1000.0, 6),
                    "error": {
                        "exception_type": type(error).__name__,
                        "message": str(error),
                    },
                }
            finally:
                p4w._ACTIVE_TRACKER.reset(token)

        try:
            plans = list(
                await asyncio.gather(
                    *(invoke_plan(index) for index in range(len(TASK_SPECS)))
                )
            )
            concurrency_summaries: list[dict[str, Any]] = []
            task_runs: list[list[dict[str, Any]]] = [[] for _ in TASK_SPECS]
            for concurrency in PROTOCOL_CONCURRENCY_LEVELS:
                level_reset = await control.post("/accl-control/reset-prefix-cache")
                level_snapshot = await control.get("/accl-control/snapshot")
                semaphore = asyncio.Semaphore(concurrency)
                active_lock = asyncio.Lock()
                active = 0
                observed_peak = 0

                async def invoke_branch(
                    task_index: int,
                    rank: int,
                    topic: str,
                    *,
                    branch_semaphore: asyncio.Semaphore = semaphore,
                    branch_lock: asyncio.Lock = active_lock,
                    level: int = concurrency,
                ) -> dict[str, Any]:
                    nonlocal active, observed_peak
                    async with branch_semaphore:
                        async with branch_lock:
                            active += 1
                            observed_peak = max(observed_peak, active)
                        tracker = researcher_trackers[level][task_index]
                        token = p4w._ACTIVE_TRACKER.set(tracker)
                        try:
                            config = _workflow_config(
                                (
                                    f"p4z-v6-protocol-c{level}-"
                                    f"{TASK_SPECS[task_index]['task_id']}"
                                ),
                                researcher_callbacks[level][task_index],
                                compression_max_tokens=compression_max_tokens,
                            )
                            state: dict[str, Any] = {
                                "researcher_messages": [
                                    {"role": "user", "content": topic}
                                ],
                                "research_topic": topic,
                            }
                            for expected_tool in RESEARCHER_TOOL_SEQUENCE[:2]:
                                state = dict(
                                    await exact_probe_graph.ainvoke(state, config)
                                )
                                state.pop("__interrupt__", None)
                                if _latest_ai_tool_names(state) != [expected_tool]:
                                    raise RuntimeError(
                                        "exact staged protocol expected "
                                        f"{expected_tool}, observed "
                                        f"{_latest_ai_tool_names(state)}"
                                    )
                                _latest_tool_payload(state, expected_tool)
                            result = await researcher_graph.ainvoke(state, config)
                            return {
                                "task_index": task_index,
                                "rank": rank,
                                "result": dict(result),
                                "error": None,
                            }
                        except BaseException as error:
                            return {
                                "task_index": task_index,
                                "rank": rank,
                                "result": {},
                                "error": {
                                    "exception_type": type(error).__name__,
                                    "message": str(error),
                                },
                            }
                        finally:
                            p4w._ACTIVE_TRACKER.reset(token)
                            async with branch_lock:
                                active -= 1

                branch_specs = [
                    (task_index, rank, topic)
                    for task_index, plan in enumerate(plans)
                    for rank, topic in enumerate(plan["research_topics"])
                ]
                level_started = time.monotonic()
                outcomes = list(
                    await asyncio.gather(
                        *(
                            invoke_branch(task_index, rank, topic)
                            for task_index, rank, topic in branch_specs
                        )
                    )
                )
                level_wall_ms = round((time.monotonic() - level_started) * 1000.0, 6)
                level_runtime_snapshot = await control.get("/accl-control/snapshot")
                continuation_accounting = _protocol_continuation_counter_evidence(
                    level_snapshot,
                    level_runtime_snapshot,
                )
                level_request_rows = [
                    row
                    for tracker in researcher_trackers[concurrency]
                    for row in tracker.rows
                ]
                request_interval_peak = p4v._max_overlap(level_request_rows)
                for task_index, plan in enumerate(plans):
                    task_outcomes = sorted(
                        [
                            row
                            for row in outcomes
                            if int(row["task_index"]) == task_index
                        ],
                        key=lambda row: int(row["rank"]),
                    )
                    branch_errors = [
                        row["error"]
                        for row in task_outcomes
                        if row["error"] is not None
                    ]
                    run = _researcher_protocol_run_evidence(
                        dict(plan["task_spec"]),
                        researcher_trackers[concurrency][task_index],
                        list(plan["research_topics"]),
                        [dict(row["result"]) for row in task_outcomes],
                        concurrency=concurrency,
                        observed_peak=observed_peak,
                        request_interval_peak=request_interval_peak,
                        wall_ms=level_wall_ms,
                        runtime_snapshot=level_runtime_snapshot,
                    )
                    run["branch_errors"] = branch_errors
                    run["checks"]["no_branch_errors"] = not branch_errors
                    run["passed"] = all(run["checks"].values())
                    run["request_rows"] = list(
                        researcher_trackers[concurrency][task_index].rows
                    )
                    task_runs[task_index].append(run)
                concurrency_summaries.append(
                    {
                        "concurrency": concurrency,
                        "observed_peak_live_branches": observed_peak,
                        "request_interval_peak": request_interval_peak,
                        "wall_ms": level_wall_ms,
                        "branch_count": len(branch_specs),
                        "reset_succeeded": level_reset.get("reset") is True,
                        "reset_state_clean": int(level_snapshot.get("used_blocks", -1))
                        == 0
                        and _retention_is_clear(level_snapshot),
                        "continuation_accounting": (continuation_accounting),
                        "continuation_accounting_exact": (
                            continuation_accounting["passed"] is True
                        ),
                    }
                )
            rows = []
            for index, plan in enumerate(plans):
                row = _protocol_workflow_evidence(
                    dict(plan["task_spec"]),
                    planning_trackers[index],
                    dict(plan["supervisor_result"]),
                    task_runs[index],
                )
                row["wall_ms"] = round(
                    float(plan["wall_ms"])
                    + sum(float(run["wall_ms"]) for run in task_runs[index]),
                    6,
                )
                row["error"] = plan["error"]
                row["passed"] = row["passed"] and plan["error"] is None
                rows.append(row)
        finally:
            restore_tool_choice()
            restore_router()
            restore_brief_prompt()
            dr.get_today_str = original_date
            dr.lead_researcher_prompt = original_lead
            dr.configurable_model = original_model
            final_reset = await control.post("/accl-control/reset-prefix-cache")
            final_snapshot = await control.get("/accl-control/snapshot")

    all_branch_ids = [
        branch_id for row in rows for branch_id in (row.get("branch_program_ids") or ())
    ]
    researcher_boundary_hits = [
        {
            "task_id": str(row["task_id"]),
            "concurrency": int(run["concurrency"]),
            **dict(hit),
        }
        for row in rows
        for run in row.get("researcher_runs") or ()
        for hit in (run.get("output_budget") or {}).get("boundary_hits") or ()
    ]
    researcher_min_headroom = min(
        (
            int(run.get("min_output_headroom_tokens", RESEARCHER_MAX_TOKENS))
            for row in rows
            for run in row.get("researcher_runs") or ()
        ),
        default=RESEARCHER_MAX_TOKENS,
    )
    final_scientific = final_snapshot.get("continuum_hard_scientific_status") or {}
    checks = {
        "two_tasks_exact": len(rows) == len(TASK_SPECS) == 2,
        "task_ids_exact": [row.get("task_id") for row in rows]
        == [str(task["task_id"]) for task in TASK_SPECS],
        "workflow_protocols_passed": all(row.get("passed") is True for row in rows),
        "no_workflow_errors": all(row.get("error") is None for row in rows),
        "six_branch_identities_exact": len(all_branch_ids) == 6
        and len(set(all_branch_ids)) == 6,
        "concurrency_levels_exact": [
            int(row["concurrency"]) for row in concurrency_summaries
        ]
        == list(PROTOCOL_CONCURRENCY_LEVELS),
        "all_concurrency_levels_realized": all(
            int(row["observed_peak_live_branches"]) == int(row["concurrency"])
            and int(row["request_interval_peak"]) == int(row["concurrency"])
            for row in concurrency_summaries
        ),
        "six_branches_each_level": all(
            int(row["branch_count"]) == len(TASK_SPECS) * BRANCHES_PER_WORKFLOW
            for row in concurrency_summaries
        ),
        "level_resets_clean": all(
            row["reset_succeeded"] is True and row["reset_state_clean"] is True
            for row in concurrency_summaries
        ),
        "level_continuation_accounting_exact": all(
            row["continuation_accounting_exact"] is True
            for row in concurrency_summaries
        ),
        "initial_reset_succeeded": initial_reset.get("reset") is True,
        "final_reset_succeeded": final_reset.get("reset") is True,
        "retention_clear_after_reset": _retention_is_clear(final_snapshot),
        "kv_empty_after_reset": int(final_snapshot.get("used_blocks", -1)) == 0,
        "scientific_status_clean": final_scientific.get("valid") is True
        and final_scientific.get("first_failure") is None,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "rows": rows,
        "concurrency_runs": concurrency_summaries,
        "researcher_output_budget": {
            "status": (
                "ADVISORY_ZERO_HEADROOM" if researcher_boundary_hits else "CLEAR"
            ),
            "cap_tokens": RESEARCHER_MAX_TOKENS,
            "min_output_headroom_tokens": researcher_min_headroom,
            "boundary_hit_count": len(researcher_boundary_hits),
            "boundary_hits": researcher_boundary_hits,
        },
        "initial_state": {
            "used_blocks": int(initial_snapshot.get("used_blocks", -1)),
            "free_blocks": int(initial_snapshot.get("free_blocks", -1)),
            "total_blocks": int(initial_snapshot.get("total_blocks", -1)),
        },
        "final_state": {
            "used_blocks": int(final_snapshot.get("used_blocks", -1)),
            "free_blocks": int(final_snapshot.get("free_blocks", -1)),
            "total_blocks": int(final_snapshot.get("total_blocks", -1)),
        },
    }


def _protocol_conformance_identity(mode: ExperimentMode) -> tuple[str, str]:
    if mode.compression_max_tokens == COMPRESSION_MAX_TOKENS:
        return (
            f"{RUN_ID}:protocol-conformance",
            f"{PHASE}:protocol-conformance",
        )
    return (
        f"{mode.run_id}:protocol-conformance",
        f"{mode.phase}:protocol-conformance",
    )


def execute_protocol_conformance(
    server_url: str,
    output_path: Path,
    command: str,
    mode: ExperimentMode = LEGACY_MODE,
) -> dict[str, Any]:
    if output_path.exists():
        raise RuntimeError(f"conformance output already exists: {output_path}")
    started = datetime.now(UTC)
    source_hashes = _source_hashes()
    result = asyncio.run(
        _run_protocol_conformance(server_url, mode.compression_max_tokens)
    )
    finished = datetime.now(UTC)
    conformance_run_id, conformance_phase = _protocol_conformance_identity(mode)
    payload = {
        "schema_version": PROTOCOL_CONFORMANCE_SCHEMA,
        "run_id": conformance_run_id,
        "phase": conformance_phase,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "command": command,
        "config": {
            "server_url": server_url,
            "model_path": str(p4v.MODEL_PATH),
            "odr_commit": p4v.ODR_COMMIT,
            "brief_max_tokens": BRIEF_MAX_TOKENS,
            "supervisor_max_tokens": SUPERVISOR_MAX_TOKENS,
            "researcher_max_tokens": RESEARCHER_MAX_TOKENS,
            "compression_max_tokens": mode.compression_max_tokens,
            "supervisor_ttl_ms": SUPERVISOR_TTL_MS,
            "researcher_ttl_ms": RESEARCHER_TTL_MS,
            "arrival_cap_ms": ARRIVAL_CAP_MS,
            "frozen_mcp_snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
            "frozen_mcp_search_scorer_version": (FROZEN_MCP_SEARCH_SCORER_VERSION),
            "minimum_search_top1_margin": MIN_SEARCH_TOP1_MARGIN,
            "node_request_overrides": NODE_REQUEST_OVERRIDES,
            "task_ids": [str(task["task_id"]) for task in TASK_SPECS],
            "task_specs_sha256": _sha256_json(list(TASK_SPECS)),
            "supervisor_suffix_sha256": hashlib.sha256(
                TOPK_SUPERVISOR_SUFFIX.encode()
            ).hexdigest(),
            "expected_supervisor_sequence": [
                ["think_tool"],
                [
                    "ConductResearch",
                    "ConductResearch",
                    "ConductResearch",
                ],
            ],
            "expected_researcher_model_sequence": [
                [name] for name in RESEARCHER_TOOL_SEQUENCE
            ],
            "researcher_tool_choice": RESEARCHER_TOOL_CHOICE,
            "researcher_tool_choice_mode": RESEARCHER_TOOL_CHOICE_MODE,
            "expected_executed_tool_sequence": [
                "frozen_search",
                "think_tool",
            ],
            "stop_boundary": "before_frozen_fetch_tool_execution",
            "protocol_concurrency_levels": list(PROTOCOL_CONCURRENCY_LEVELS),
            "prefill_reuse_min_fraction": PREFILL_REUSE_MIN_FRACTION,
            "allowed_parent_terminal_reasons": list(PROTOCOL_PARENT_TERMINAL_REASONS),
            "expected_level_continuation_counter_deltas": dict(
                PROTOCOL_CONTINUATION_COUNTER_EXPECTED
            ),
            "staging_path": (
                "two_formal_probe_graph_reinvocations_then_prefetch_model_turn"
            ),
            "server_protocol": {
                "tool_call_parser": "hermes",
                "reasoning_parser": "qwen3",
                "structured_output_backend": "xgrammar",
                "default_enable_thinking": False,
            },
            "seed": SEED,
        },
        "source_hashes": source_hashes,
        **result,
    }
    p4v._write_json(output_path, payload)
    return payload


def _load_conformance(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _baseline_matrix_checks(
    manifest_path: Path | None,
    mode: ExperimentMode,
    *,
    matrix_id: str | None,
    repeat_block_id: str | None,
    arm_position: int | None,
    order_id: str | None,
) -> dict[str, bool]:
    manifest = _load_matrix_manifest(manifest_path)
    selected = _selected_matrix_cell(
        mode,
        matrix_id=matrix_id,
        repeat_block_id=repeat_block_id,
        arm_position=arm_position,
        order_id=order_id,
    )
    cells = list(manifest.get("cells") or ())
    current_hashes = _baseline_source_hashes()
    calibration: dict[str, Any] = {}
    with contextlib.suppress(
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        calibration = dict(
            json.loads(BASELINE_SLO_ARTIFACT_PATH.read_text(encoding="utf-8"))
        )
    calibration_source = dict(calibration.get("source_protocol") or {})
    calibration_slo = dict(calibration.get("primary_workflow_jct_slo") or {})
    return {
        "matrix_manifest_file_exists": bool(manifest_path and manifest_path.is_file()),
        "matrix_schema_exact": manifest.get("schema_version") == BASELINE_MATRIX_SCHEMA,
        "matrix_id_exact": matrix_id == BASELINE_MATRIX_ID
        and manifest.get("matrix_id") == BASELINE_MATRIX_ID,
        "matrix_repeat_count_exact": int(manifest.get("planned_repeat_count", -1))
        == BASELINE_PLANNED_REPEAT_COUNT,
        "matrix_bootstrap_contract_exact": int(manifest.get("bootstrap_draws", -1))
        == BASELINE_BOOTSTRAP_DRAWS
        and int(manifest.get("bootstrap_seed", -1)) == BASELINE_BOOTSTRAP_SEED,
        "matrix_primary_metric_exact": manifest.get("primary_metric")
        == "failure_inclusive_mean_workflow_jct"
        and manifest.get("failure_rule") == BASELINE_FAILURE_RULE,
        "matrix_victim_accounting_exact": manifest.get("victim_accounting")
        == BASELINE_VICTIM_ACCOUNTING,
        "matrix_workload_contract_exact": manifest.get("model") == "Qwen3-8B"
        and manifest.get("tokenizer") == "Qwen3-8B"
        and int(manifest.get("researcher_max_tokens", -1)) == RESEARCHER_MAX_TOKENS
        and int(manifest.get("compression_max_tokens", -1))
        == REMEDIATION_COMPRESSION_MAX_TOKENS
        and float(manifest.get("supervisor_ttl_ms", -1.0)) == SUPERVISOR_TTL_MS
        and float(manifest.get("researcher_ttl_ms", -1.0)) == RESEARCHER_TTL_MS
        and float(manifest.get("hard_arrival_cap_ms", -1.0)) == ARRIVAL_CAP_MS
        and float(manifest.get("continuum_queue_claim_ms", -1.0))
        == CONTINUUM_QUEUE_CLAIM_MS,
        "matrix_server_launch_contract_exact": manifest.get("server_launch_contract")
        == BASELINE_SERVER_LAUNCH_CONTRACT,
        "matrix_geometry_exact": int(manifest.get("server_num_gpu_blocks_override", -1))
        == BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE
        and int(manifest.get("runtime_usable_blocks", -1))
        == BASELINE_RUNTIME_USABLE_BLOCKS
        and manifest.get("scheduler_policy") == "priority",
        "matrix_arrival_trace_identity_exact": manifest.get("arrival_trace_sha256")
        == BASELINE_ARRIVAL_TRACE_SHA256
        == p4v._sha256(ARRIVAL_TRACE_PATH),
        "matrix_slo_identity_exact": manifest.get("slo_calibration_sha256")
        == BASELINE_SLO_ARTIFACT_SHA256
        == p4v._sha256(BASELINE_SLO_ARTIFACT_PATH)
        and int(manifest.get("slo_jct_ms", -1)) == BASELINE_SLO_JCT_MS
        and int(calibration_slo.get("threshold_ms", -1)) == BASELINE_SLO_JCT_MS
        and (
            not BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH
            or calibration_source.get("arrival_trace_sha256")
            == BASELINE_ARRIVAL_TRACE_SHA256
        ),
        "matrix_source_hashes_exact": dict(manifest.get("source_hashes") or {})
        == current_hashes,
        "matrix_cells_exact": cells == baseline_matrix_cells(),
        "matrix_selected_cell_exact": selected is not None
        and sum(cell == selected for cell in cells) == 1,
    }


def _development_block_checks(
    manifest_path: Path | None,
    mode: ExperimentMode,
    *,
    matrix_id: str | None,
    repeat_block_id: str | None,
    arm_position: int | None,
    order_id: str | None,
) -> dict[str, bool]:
    manifest = _load_matrix_manifest(manifest_path)
    expected_matrix_id = str(manifest.get("matrix_id") or "")
    try:
        spec = development_block_spec(expected_matrix_id)
        expected_cells = development_block_cells(expected_matrix_id)
    except ValueError:
        spec = {
            "repeat_block_id": None,
            "order_id": None,
        }
        expected_cells = []
    cells = list(manifest.get("cells") or ())
    selected = _selected_matrix_cell(
        mode,
        matrix_id=matrix_id,
        repeat_block_id=repeat_block_id,
        arm_position=arm_position,
        order_id=order_id,
        cells=cells,
    )
    checks = _baseline_matrix_checks(
        manifest_path,
        mode,
        matrix_id=matrix_id,
        repeat_block_id=repeat_block_id,
        arm_position=arm_position,
        order_id=order_id,
    )
    checks.pop("matrix_bootstrap_contract_exact")
    checks.update(
        {
            "matrix_schema_exact": manifest.get("schema_version")
            == DEVELOPMENT_BLOCK_SCHEMA,
            "matrix_id_exact": matrix_id == expected_matrix_id
            and expected_matrix_id in DEVELOPMENT_MATRIX_IDS,
            "matrix_repeat_id_exact": normalize_repeat_block_id(repeat_block_id)
            == spec["repeat_block_id"]
            and manifest.get("repeat_block_id") == spec["repeat_block_id"],
            "matrix_order_id_exact": order_id == spec["order_id"]
            and manifest.get("order_id") == spec["order_id"],
            "matrix_repeat_count_exact": int(manifest.get("planned_repeat_count", -1))
            == 1,
            "matrix_cells_exact": cells == expected_cells,
            "matrix_selected_cell_exact": selected is not None,
            "development_study_role_exact": manifest.get("study_role")
            == DEVELOPMENT_BLOCK_STUDY_ROLE,
            "development_claim_boundary_exact": manifest.get("claim_boundary")
            == DEVELOPMENT_BLOCK_CLAIM_BOUNDARY,
            "development_workflow_count_exact": int(
                manifest.get("workflow_count_per_cell", -1)
            )
            == len(TASK_SPECS),
            "development_workload_profile_exact": manifest.get(
                "workload_profile"
            )
            == WORKLOAD_PROFILE,
            "development_branch_count_exact": int(
                manifest.get("branches_per_workflow", -1)
            )
            == BRANCHES_PER_WORKFLOW,
            "development_top_k_exact": int(manifest.get("top_k", -1)) == TOP_K,
            "development_task_specs_exact": manifest.get("task_specs_sha256")
            == _sha256_json(list(TASK_SPECS)),
            "development_fresh_server_exact": manifest.get("fresh_server_per_cell")
            is True,
        }
    )
    return checks


def frozen_mcp_reachable(
    host: str = "127.0.0.1",
    port: int = 18_765,
    timeout_s: float = 0.5,
) -> bool:
    """Confirm that the frozen-corpus workload dependency is accepting TCP."""

    try:
        connection = socket.create_connection((host, port), timeout=timeout_s)
    except OSError:
        return False
    connection.close()
    return True


def preflight(
    server_url: str,
    output_root: Path,
    conformance_path: Path | None = None,
    *,
    require_conformance: bool = False,
    mode: ExperimentMode = LEGACY_MODE,
    repeat_block_id: str | None = None,
    matrix_manifest_path: Path | None = None,
    matrix_id: str | None = None,
    arm_position: int | None = None,
    order_id: str | None = None,
) -> dict[str, Any]:
    commit = p4v.odr_commit()
    conformance = _load_conformance(conformance_path)
    current_hashes = _source_hashes()
    conformance_hashes = dict(conformance.get("source_hashes") or {})
    arrival_trace_valid = True
    if not mode.synthetic_pressure:
        try:
            load_arrival_trace()
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            arrival_trace_valid = False
    checks = {
        "run_dir_absent": not experiment_run_dir(
            output_root,
            mode,
            repeat_block_id,
        ).exists(),
        "model_exists": p4v.MODEL_PATH.is_dir(),
        "odr_source_exists": (
            p4v.ODR_ROOT / "src/open_deep_research/deep_researcher.py"
        ).is_file(),
        "odr_commit_exact": commit == p4v.ODR_COMMIT,
        "frozen_mcp_exists": FROZEN_MCP_SCRIPT_PATH.is_file(),
        "frozen_mcp_reachable": frozen_mcp_reachable(),
        "server_url_loopback": server_url.startswith("http://127.0.0.1:"),
        "task_shape_exact": len(TASK_SPECS) >= 2
        and all(TOP_K < BRANCHES_PER_WORKFLOW for _ in TASK_SPECS),
        "candidate_identity_shape_exact": all(
            len(task["candidate_phrases"]) == BRANCHES_PER_WORKFLOW
            and len(set(task["candidate_phrases"])) == BRANCHES_PER_WORKFLOW
            and len(task["candidate_doc_ids"]) == BRANCHES_PER_WORKFLOW
            and len(set(task["candidate_doc_ids"])) == BRANCHES_PER_WORKFLOW
            for task in TASK_SPECS
        ),
        "protocol_identity_exact": mode == LEGACY_MODE
        or mode in EXPERIMENT_MODES.values(),
        "arrival_trace_valid": arrival_trace_valid,
        "adaptive_continuum_calibration_ready": (
            not mode.adaptive_continuum_enabled
            or (
                CONTINUUM_ADAPTIVE_CALIBRATION_PATH is not None
                and CONTINUUM_ADAPTIVE_CALIBRATION_PATH.is_file()
            )
        ),
    }
    if mode.matrix_arm:
        matrix_manifest = _load_matrix_manifest(matrix_manifest_path)
        matrix_check = (
            _development_block_checks
            if matrix_manifest.get("schema_version") == DEVELOPMENT_BLOCK_SCHEMA
            else _baseline_matrix_checks
        )
        checks.update(
            matrix_check(
                matrix_manifest_path,
                mode,
                matrix_id=matrix_id,
                repeat_block_id=repeat_block_id,
                arm_position=arm_position,
                order_id=order_id,
            )
        )
    elif require_conformance or conformance_path is not None:
        conformance_config = dict(conformance.get("config") or {})
        conformance_run_id, conformance_phase = _protocol_conformance_identity(mode)
        checks.update(
            {
                "conformance_file_exists": bool(
                    conformance_path and conformance_path.is_file()
                ),
                "conformance_passed": conformance.get("passed") is True,
                "conformance_identity_exact": conformance.get("run_id")
                == conformance_run_id
                and conformance.get("phase") == conformance_phase,
                "conformance_schema_exact": conformance.get("schema_version")
                == PROTOCOL_CONFORMANCE_SCHEMA,
                "conformance_config_exact": (
                    conformance_config.get("brief_max_tokens") == BRIEF_MAX_TOKENS
                    and conformance_config.get("supervisor_max_tokens")
                    == SUPERVISOR_MAX_TOKENS
                    and conformance_config.get("researcher_max_tokens")
                    == RESEARCHER_MAX_TOKENS
                    and conformance_config.get("compression_max_tokens")
                    == mode.compression_max_tokens
                    and conformance_config.get("supervisor_ttl_ms") == SUPERVISOR_TTL_MS
                    and conformance_config.get("researcher_ttl_ms") == RESEARCHER_TTL_MS
                    and conformance_config.get("arrival_cap_ms") == ARRIVAL_CAP_MS
                    and conformance_config.get("frozen_mcp_snapshot_id")
                    == FROZEN_MCP_SNAPSHOT_ID
                    and conformance_config.get("frozen_mcp_search_scorer_version")
                    == FROZEN_MCP_SEARCH_SCORER_VERSION
                    and float(
                        conformance_config.get("minimum_search_top1_margin", -1.0)
                    )
                    == MIN_SEARCH_TOP1_MARGIN
                    and conformance_config.get("node_request_overrides")
                    == NODE_REQUEST_OVERRIDES
                    and conformance_config.get("expected_researcher_model_sequence")
                    == [[name] for name in RESEARCHER_TOOL_SEQUENCE]
                    and conformance_config.get("researcher_tool_choice")
                    == RESEARCHER_TOOL_CHOICE
                    and conformance_config.get("researcher_tool_choice_mode")
                    == RESEARCHER_TOOL_CHOICE_MODE
                    and conformance_config.get("expected_executed_tool_sequence")
                    == ["frozen_search", "think_tool"]
                    and conformance_config.get("stop_boundary")
                    == "before_frozen_fetch_tool_execution"
                    and conformance_config.get("protocol_concurrency_levels")
                    == list(PROTOCOL_CONCURRENCY_LEVELS)
                    and float(
                        conformance_config.get("prefill_reuse_min_fraction", -1.0)
                    )
                    == PREFILL_REUSE_MIN_FRACTION
                    and conformance_config.get("allowed_parent_terminal_reasons")
                    == list(PROTOCOL_PARENT_TERMINAL_REASONS)
                    and conformance_config.get(
                        "expected_level_continuation_counter_deltas"
                    )
                    == PROTOCOL_CONTINUATION_COUNTER_EXPECTED
                    and conformance_config.get("staging_path")
                    == ("two_formal_probe_graph_reinvocations_then_prefetch_model_turn")
                    and conformance_config.get("task_specs_sha256")
                    == _sha256_json(list(TASK_SPECS))
                    and conformance_config.get("supervisor_suffix_sha256")
                    == hashlib.sha256(TOPK_SUPERVISOR_SUFFIX.encode()).hexdigest()
                    and conformance_config.get("server_protocol")
                    == {
                        "tool_call_parser": "hermes",
                        "reasoning_parser": "qwen3",
                        "structured_output_backend": "xgrammar",
                        "default_enable_thinking": False,
                    }
                    and conformance_config.get("odr_commit") == p4v.ODR_COMMIT
                    and int(conformance_config.get("seed", -1)) == SEED
                ),
                "conformance_required_checks_passed": all(
                    (conformance.get("checks") or {}).get(name) is True
                    for name in (
                        "workflow_protocols_passed",
                        "six_branch_identities_exact",
                        "concurrency_levels_exact",
                        "all_concurrency_levels_realized",
                        "six_branches_each_level",
                        "level_resets_clean",
                        "level_continuation_accounting_exact",
                    )
                ),
                "conformance_task_ids_exact": conformance_config.get("task_ids")
                == [str(task["task_id"]) for task in TASK_SPECS],
                "conformance_source_hashes_exact": conformance_hashes == current_hashes,
            }
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "odr_commit": commit,
        "conformance_sha256": (
            p4v._sha256(conformance_path)
            if conformance_path and conformance_path.is_file()
            else None
        ),
        "matrix_manifest_sha256": (
            p4v._sha256(matrix_manifest_path)
            if matrix_manifest_path and matrix_manifest_path.is_file()
            else None
        ),
    }


def execute(
    server_url: str,
    output_root: Path,
    command: str,
    conformance_path: Path | None,
    mode: ExperimentMode | None = None,
    *,
    repeat_block_id: str | None = None,
    matrix_manifest_path: Path | None = None,
    matrix_id: str | None = None,
    arm_position: int | None = None,
    order_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    if mode is None:
        mode = ExperimentMode(
            name="legacy-synthetic",
            run_id=RUN_ID,
            phase=PHASE,
            policy=POLICY,
            action_fence_attempts=ACTION_FENCE_ATTEMPTS,
            synthetic_pressure=True,
        )
    arrival_trace = None if mode.synthetic_pressure else load_arrival_trace()
    check = preflight(
        server_url,
        output_root,
        conformance_path,
        require_conformance=True,
        mode=mode,
        repeat_block_id=repeat_block_id,
        matrix_manifest_path=matrix_manifest_path,
        matrix_id=matrix_id,
        arm_position=arm_position,
        order_id=order_id,
    )
    if not check["passed"]:
        raise RuntimeError(f"P4z preflight failed: {check}")
    run_dir = experiment_run_dir(output_root, mode, repeat_block_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC)
    source_hashes = _baseline_source_hashes() if mode.matrix_arm else _source_hashes()
    conformance = _load_conformance(conformance_path)
    conformance_copy_path = None
    if not mode.matrix_arm:
        conformance_copy_path = run_dir / "protocol_conformance.json"
        p4v._write_json(conformance_copy_path, conformance)
    matrix_manifest = _load_matrix_manifest(matrix_manifest_path)
    development_block = (
        matrix_manifest.get("schema_version") == DEVELOPMENT_BLOCK_SCHEMA
    )
    matrix_manifest_copy_path = None
    if mode.matrix_arm:
        matrix_manifest_copy_path = run_dir / "baseline_matrix_manifest.json"
        p4v._write_json(matrix_manifest_copy_path, matrix_manifest)
    matrix_identity = (
        {
            "matrix_id": matrix_id,
            "arm_position": arm_position,
            "order_id": order_id,
        }
        if mode.matrix_arm
        else {}
    )
    manifest = {
        "schema_version": (
            "ml_ttl_p4z_development_cell_manifest_v1"
            if development_block
            else "ml_ttl_p4z_baseline_cell_manifest_v1"
            if mode.matrix_arm
            else "ml_ttl_p4z_manifest_v6"
        ),
        "run_id": mode.run_id,
        "phase": mode.phase,
        "arm_key": mode.arm_key,
        "repeat_block_id": normalize_repeat_block_id(repeat_block_id),
        **matrix_identity,
        "created_at": started.isoformat(),
        "command": command,
        "preflight": check,
        "config": _experiment_config(
            server_url,
            mode,
            arrival_trace,
            repeat_block_id=repeat_block_id,
            matrix_id=matrix_id,
            arm_position=arm_position,
            order_id=order_id,
        ),
        "source_hashes": source_hashes,
        "protocol_conformance": {
            "source_path": (
                str(conformance_path.resolve()) if conformance_path else None
            ),
            "artifact_path": (
                str(conformance_copy_path.resolve()) if conformance_copy_path else None
            ),
            "sha256": check["conformance_sha256"],
            "schema_version": conformance.get("schema_version"),
            "passed": conformance.get("passed"),
            "checks": conformance.get("checks"),
        },
        "baseline_matrix": (
            {
                "source_path": str(matrix_manifest_path.resolve()),
                "artifact_path": str(matrix_manifest_copy_path.resolve()),
                "sha256": check["matrix_manifest_sha256"],
                "schema_version": matrix_manifest.get("schema_version"),
                "selected_cell": _selected_matrix_cell(
                    mode,
                    matrix_id=matrix_id,
                    repeat_block_id=repeat_block_id,
                    arm_position=arm_position,
                    order_id=order_id,
                    cells=list(matrix_manifest.get("cells") or ()),
                ),
            }
            if matrix_manifest_path and matrix_manifest_copy_path
            else None
        ),
        "claim_boundary": (
            "Observe-only causal lease and shadow-selector qualification on "
            "two controlled ODR workflows whose structured brief, supervisor "
            "branching topology, full pre-fetch researcher sequence, and "
            "formal staged graph reinvocation, continuation-prefix reuse, "
            "exact admission-or-bounded-expiry parent disposition, and global "
            "branch concurrency levels 1, 2, 3, and 6 passed a source-bound "
            "v6.4 protocol gate. Every researcher turn requires a tool call; "
            "Qwen chooses the tool name and arguments, and the frozen sequence "
            "is evaluated by the gate. Any bounded expiry "
            "remains reported as a mechanism outcome. The frozen corpus, 224-token "
            "researcher cap, "
            "equal probe depth, deterministic top-1 ranker, and no-think "
            "generation mode constrain this run. Zero researcher output "
            "headroom is reported as an advisory when required tool-call "
            "completion and parsing are exact; a length finish remains a hard "
            "failure. No eviction is applied; "
            "performance, signal calibration, and broad workflow "
            "generalization remain outside the claim. A GO only authorizes "
            "paired fixed/action/oracle evaluation."
        ),
    }
    if not mode.synthetic_pressure:
        manifest["claim_boundary"] = (
            f"{mode.name} qualification on the frozen two-workflow open-loop "
            "arrival trace. The first complete natural scheduler flip is audited "
            "with decision-time candidates and independent v4/v5 replay. "
            + (
                "Applied revocations and admission progress are required for this "
                "action canary. "
                if mode.action_enabled
                else "The observe canary requires zero applied revocations. "
            )
            + "Workflow completion and final cleanup are required. This single "
            "canary does not authorize a performance claim."
        )
    if mode.matrix_arm:
        manifest["claim_boundary"] = (
            str(matrix_manifest.get("claim_boundary"))
            if matrix_manifest.get("claim_boundary")
            else (
                "One frozen P4z three-arm workflow-baseline matrix cell. Workflow "
                "failures remain in the failure-inclusive JCT, throughput, and SLO "
                "goodput estimands. Victim contrast, subset flip, and v4/v5 "
                "divergence do not gate this system-performance cell."
            )
        )
    (run_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    p4v._write_json(run_dir / "source_hashes.json", source_hashes)
    p4v._write_json(run_dir / "manifest.json", manifest)
    manifest_sha256 = p4v._sha256(run_dir / "manifest.json")
    try:
        canary_kwargs: dict[str, Any] = {}
        if repeat_block_id is not None:
            canary_kwargs["repeat_block_id"] = repeat_block_id
        if mode.matrix_arm:
            canary_kwargs.update(matrix_identity)
        raw = (
            asyncio.run(run_canary(server_url, run_dir, **canary_kwargs))
            if mode.synthetic_pressure
            else asyncio.run(
                run_canary(
                    server_url,
                    run_dir,
                    mode,
                    arrival_trace,
                    **canary_kwargs,
                )
            )
        )
    except BaseException as error:
        p4v._write_json(
            run_dir / "failure.json",
            {
                "exception_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
                "failed_at": datetime.now(UTC).isoformat(),
                "manifest_sha256": manifest_sha256,
                **matrix_identity,
            },
        )
        raise
    finished = datetime.now(UTC)
    snapshot = raw.pop("snapshot")
    post_reset_snapshot = raw.pop("post_reset_snapshot")
    requests = raw.pop("requests")
    state_events = raw.pop("state_events")
    tool_events = raw.pop("tool_events")
    workflow_rows = raw.pop("workflow_rows", [])
    action_rows = raw.pop("action_rows", [])
    session_rows = raw.pop("session_rows", [])
    result = {
        "schema_version": "ml_ttl_p4z_odr_topk_online_value_v9",
        "run_id": mode.run_id,
        "phase": mode.phase,
        "mode": mode.name,
        "arm_key": mode.arm_key,
        "repeat_block_id": normalize_repeat_block_id(repeat_block_id),
        **matrix_identity,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "command": command,
        "preflight": check,
        "manifest_sha256": manifest_sha256,
        "config": _experiment_config(
            server_url,
            mode,
            arrival_trace,
            repeat_block_id=repeat_block_id,
            matrix_id=matrix_id,
            arm_position=arm_position,
            order_id=order_id,
        ),
        "protocol_conformance": conformance,
        "baseline_matrix": matrix_manifest if mode.matrix_arm else None,
        **raw,
    }
    p4v._write_json(run_dir / "result.json", result)
    p4v._write_jsonl(run_dir / "requests.jsonl", requests)
    p4v._write_jsonl(run_dir / "state_events.jsonl", state_events)
    p4v._write_jsonl(run_dir / "tool_events.jsonl", tool_events)
    p4v._write_jsonl(run_dir / "workflows.jsonl", workflow_rows)
    p4v._write_jsonl(run_dir / "actions.jsonl", action_rows)
    p4v._write_jsonl(run_dir / "sessions.jsonl", session_rows)
    p4v._write_json(run_dir / "scheduler_snapshot.json", snapshot)
    p4v._write_json(run_dir / "post_reset_snapshot.json", post_reset_snapshot)
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workload-profile",
        choices=(
            "p4z-two-workflow-v4",
            "p4aa-three-workflow-prospective-v1",
            "p4ab-heldout-branching-pressure-v1-c512",
            "p4ab-heldout-branching-pressure-v1-c480",
            "p4ad-heldout-four-way-branching-exposure-v1-c512",
            "p4ad-heldout-four-way-branching-exposure-v1-c480",
            "p4ae-heldout-six-workflow-five-arm-v1-c512",
        ),
        default="p4z-two-workflow-v4",
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8100")
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results/e1u"
    )
    parser.add_argument(
        "--mode",
        choices=("legacy-synthetic", *sorted(EXPERIMENT_MODES)),
        default="legacy-synthetic",
    )
    parser.add_argument(
        "--repeat-block-id",
        help="Stable pairing key shared by all arms in one matched repeat",
    )
    parser.add_argument("--matrix-manifest-input", type=Path)
    parser.add_argument("--matrix-id")
    parser.add_argument("--arm-position", type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--order-id")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--protocol-conformance-output", type=Path)
    modes.add_argument("--matrix-manifest-output", type=Path)
    modes.add_argument("--development-manifest-output", type=Path)
    parser.add_argument(
        "--development-matrix-id",
        choices=sorted(DEVELOPMENT_MATRIX_IDS),
        default=DEVELOPMENT_BLOCK_MATRIX_ID,
    )
    parser.add_argument("--conformance-input", type=Path)
    args = parser.parse_args()
    configure_workload_profile(args.workload_profile)
    mode = (
        LEGACY_MODE if args.mode == "legacy-synthetic" else EXPERIMENT_MODES[args.mode]
    )
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    if args.matrix_manifest_output is not None:
        if args.matrix_manifest_output.exists():
            parser.error("--matrix-manifest-output must not already exist")
        payload = baseline_matrix_manifest()
        p4v._write_json(args.matrix_manifest_output, payload)
        print(
            json.dumps(
                {
                    "output": str(args.matrix_manifest_output),
                    "sha256": p4v._sha256(args.matrix_manifest_output),
                    "matrix_id": payload["matrix_id"],
                    "cell_count": len(payload["cells"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise SystemExit(0)
    if args.development_manifest_output is not None:
        if args.development_manifest_output.exists():
            parser.error("--development-manifest-output must not already exist")
        payload = development_block_manifest(args.development_matrix_id)
        p4v._write_json(args.development_manifest_output, payload)
        print(
            json.dumps(
                {
                    "output": str(args.development_manifest_output),
                    "sha256": p4v._sha256(args.development_manifest_output),
                    "matrix_id": payload["matrix_id"],
                    "study_role": payload["study_role"],
                    "cell_count": len(payload["cells"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise SystemExit(0)
    if args.protocol_conformance_output is not None:
        payload = execute_protocol_conformance(
            args.server_url,
            args.protocol_conformance_output,
            command,
            mode,
        )
        print(
            json.dumps(
                {
                    "output": str(args.protocol_conformance_output),
                    "passed": payload["passed"],
                    "checks": payload["checks"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise SystemExit(0 if payload["passed"] else 2)
    check = preflight(
        args.server_url,
        args.output_root,
        args.conformance_input,
        require_conformance=args.execute,
        mode=mode,
        repeat_block_id=args.repeat_block_id,
        matrix_manifest_path=args.matrix_manifest_input,
        matrix_id=args.matrix_id,
        arm_position=args.arm_position,
        order_id=args.order_id,
    )
    if not args.execute:
        print(json.dumps(check, indent=2, sort_keys=True))
        raise SystemExit(0 if check["passed"] else 2)
    if mode.matrix_arm:
        missing = [
            flag
            for flag, value in (
                ("--matrix-manifest-input", args.matrix_manifest_input),
                ("--matrix-id", args.matrix_id),
                ("--repeat-block-id", args.repeat_block_id),
                ("--arm-position", args.arm_position),
                ("--order-id", args.order_id),
            )
            if value is None
        ]
        if missing:
            parser.error("baseline --execute requires " + ", ".join(missing))
    elif args.conformance_input is None:
        parser.error("historical --execute requires --conformance-input")
    run_dir, result = execute(
        args.server_url,
        args.output_root,
        command,
        args.conformance_input,
        mode,
        repeat_block_id=args.repeat_block_id,
        matrix_manifest_path=args.matrix_manifest_input,
        matrix_id=args.matrix_id,
        arm_position=args.arm_position,
        order_id=args.order_id,
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
