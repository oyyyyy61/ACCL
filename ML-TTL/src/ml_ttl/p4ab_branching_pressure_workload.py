"""Frozen configuration for the P4ab branching/pressure replication matrix."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PREFIX = "p4ab-heldout-branching-pressure-v1"
PROFILE_IDS = {
    "established": f"{PROFILE_PREFIX}-c512",
    "tight": f"{PROFILE_PREFIX}-c480",
}
MATRIX_SCHEMA = "ml_ttl_p4ab_branching_pressure_matrix_v1"
MATRIX_IDS = {
    "established": "p4ab_four_arm_c512_q1_q4_v1",
    "tight": "p4ab_four_arm_c480_q1_q4_v1",
}
ARRIVAL_TRACE_PATH = PROJECT_ROOT / "data/e1u/p4ab_odr_arrival_trace_v1.json"
FROZEN_MCP_SCRIPT_PATH = PROJECT_ROOT / "tools/p4ab_frozen_mcp.py"
FROZEN_MCP_SNAPSHOT_ID = "p4ab-heldout-odr-20260807-v1"
FROZEN_MCP_SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
CONTINUUM_CALIBRATION_PATH = (
    PROJECT_ROOT
    / "results/e1u/p4ab_continuum_adaptive_calibration_v1_20260807.json"
)
PLANNED_REPEAT_COUNT = 4
BOOTSTRAP_SEEDS = {
    "established": 20_260_807_31,
    "tight": 20_260_807_41,
}
CAPACITY_BLOCKS = {"established": 512, "tight": 480}
USABLE_BLOCKS = {"established": 511, "tight": 479}
WORKFLOW_DEADLINE_S = 120.0
SUPERVISOR_ORCHESTRATION_CONTRACT = {
    "schema_version": "p4ab_deterministic_three_way_fanout_v1",
    "planner_turn": ("think_tool",),
    "fanout_turn": ("ConductResearch", "ConductResearch", "ConductResearch"),
    "topic_source": "task_specs.candidate_phrases",
    "model_request_executed": True,
    "applies_identically_to_all_arms": True,
}

AWARE_MODE = "accl-v5-adaptive-headroom-c768"
BLIND_MODE = "accl-v5-adaptive-headroom-criticality-blind-c768"
FIXED_MODE = "fixed-observe-c768"
CONTINUUM_MODE = "continuum-v6-adaptive-c768"
BASELINE_MODES = (BLIND_MODE, FIXED_MODE, CONTINUUM_MODE)

ORDERS = {
    "Q1": (AWARE_MODE, BLIND_MODE, FIXED_MODE, CONTINUUM_MODE),
    "Q2": (BLIND_MODE, FIXED_MODE, CONTINUUM_MODE, AWARE_MODE),
    "Q3": (FIXED_MODE, CONTINUUM_MODE, AWARE_MODE, BLIND_MODE),
    "Q4": (CONTINUUM_MODE, AWARE_MODE, BLIND_MODE, FIXED_MODE),
}

TASK_SPECS = (
    {
        "task_id": "municipal-water-resilience",
        "task": (
            "Use an equal-budget probe of exactly three candidates in this order: "
            "potable water reuse, seawater desalination, and distribution leak "
            "reduction. Then select only the strongest option for a drought-prone "
            "coastal city's 10-year water-supply plan, considering drought "
            "reliability, deployable volume, energy demand, lifecycle cost, and "
            "implementation risk. Issue exactly one ConductResearch call for each "
            "named option; each call must cover only that option. Dispatch all "
            "three calls together. Do not create separate branches for the "
            "evaluation criteria."
        ),
        "rank_terms": {
            "drought": 3.0,
            "reliability": 3.0,
            "volume": 2.0,
            "energy": 2.0,
            "lifecycle": 2.0,
            "cost": 2.0,
            "implementation": 1.0,
        },
        "candidate_phrases": (
            "potable water reuse",
            "seawater desalination",
            "distribution leak reduction",
        ),
        "candidate_doc_ids": (
            "water-reuse-2025",
            "seawater-desal-2025",
            "leak-reduction-2025",
        ),
    },
    {
        "task_id": "industrial-process-heat",
        "task": (
            "Use an equal-budget probe of exactly three candidates in this order: "
            "industrial heat pumps, electric boilers, and green hydrogen. Then "
            "select only the strongest option for medium-temperature heat in a "
            "food or chemical plant, considering efficiency, technical readiness, "
            "infrastructure, operating cost, emissions, and integration risk. "
            "Issue exactly one ConductResearch call for each named option; each "
            "call must cover only that option. Dispatch all three calls together. "
            "Do not create separate branches for the evaluation criteria."
        ),
        "rank_terms": {
            "efficiency": 3.0,
            "readiness": 2.0,
            "infrastructure": 2.0,
            "operating": 2.0,
            "cost": 2.0,
            "emissions": 2.0,
            "integration": 1.0,
        },
        "candidate_phrases": (
            "industrial heat pumps",
            "electric boilers",
            "green hydrogen",
        ),
        "candidate_doc_ids": (
            "heat-pump-2025",
            "electric-boiler-2025",
            "green-hydrogen-2025",
        ),
    },
    {
        "task_id": "coastal-flood-adaptation",
        "task": (
            "Use an equal-budget probe of exactly three candidates in this order: "
            "seawalls, living shorelines, and managed retreat. Then select only "
            "the strongest option for a dense estuary's 20-year flood-adaptation "
            "plan, considering near-term protection, lifecycle cost, ecological "
            "benefit, equity, implementation risk, and maintenance. Issue exactly "
            "one ConductResearch call for each named option; each call must cover "
            "only that option. Dispatch all three calls together. Do not create "
            "separate branches for the evaluation criteria."
        ),
        "rank_terms": {
            "protection": 3.0,
            "lifecycle": 2.0,
            "cost": 2.0,
            "ecological": 3.0,
            "equity": 2.0,
            "implementation": 2.0,
            "maintenance": 1.0,
        },
        "candidate_phrases": (
            "seawalls",
            "living shorelines",
            "managed retreat",
        ),
        "candidate_doc_ids": (
            "seawall-2025",
            "living-shoreline-2025",
            "managed-retreat-2025",
        ),
    },
)

EXPOSURE_REQUIREMENTS = (
    "at least two feasible release subsets close the same admission deficit",
    "the aware and blind selectors choose different victim identities when exposed",
    "a winner or fan-in critical lease competes with a lower-value live lease",
)

CLAIM_BOUNDARY = (
    "Prospective real-GPU replication on three held-out three-way Open Deep "
    "Research branching workflows backed by a repo-owned immutable local corpus. "
    "The established and tight profiles share the same open-loop arrivals and "
    "differ only in 512 versus 480 KV blocks. ACCL-aware and the criticality-blind "
    "ablation share trigger, eligibility, release count, admission-flip success, "
    "and bounded headroom; reclaimed-block deltas are reported, and the applied "
    "victim ranking is the treatment contrast. The "
    "three-way supervisor fanout is a shared deterministic orchestration control; "
    "the real GPU model request is retained and raw/effective calls are audited. "
    "Fixed retention is an internal hard-retention control. Continuum is a "
    "paper-derived adaptive-TTL scheduling/retention reproduction, not author "
    "source code. Failures remain in workflow endpoints and exposure is diagnostic."
)


def pressure_level(profile_id: str) -> str:
    for level, candidate in PROFILE_IDS.items():
        if profile_id == candidate:
            return level
    raise ValueError(f"unsupported P4ab profile: {profile_id}")
