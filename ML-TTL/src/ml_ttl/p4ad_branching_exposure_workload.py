"""Frozen configuration for the P4ad four-way branching exposure."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PREFIX = "p4ad-heldout-four-way-branching-exposure-v1"
PROFILE_IDS = {
    "established": f"{PROFILE_PREFIX}-c512",
    "tight": f"{PROFILE_PREFIX}-c480",
}
PROFILE_ID = PROFILE_IDS["established"]
MATRIX_SCHEMA = "ml_ttl_p4ad_branching_exposure_matrix_v1"
MATRIX_IDS = {
    "established": "p4ad_four_arm_c512_q1_q4_v1",
    "tight": "p4ad_four_arm_c480_q1_q4_v1",
}
MATRIX_ID = MATRIX_IDS["established"]
ARRIVAL_TRACE_PATH = PROJECT_ROOT / "data/e1u/p4ad_odr_arrival_trace_v1.json"
FROZEN_MCP_SCRIPT_PATH = PROJECT_ROOT / "tools/p4ad_frozen_mcp.py"
FROZEN_MCP_SNAPSHOT_ID = "p4ad-heldout-odr-20260809-v1"
FROZEN_MCP_SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
CONTINUUM_CALIBRATION_PATH = (
    PROJECT_ROOT
    / "results/e1u/p4ab_continuum_adaptive_calibration_v1_20260807.json"
)
PLANNED_REPEAT_COUNT = 4
BOOTSTRAP_SEEDS = {
    "established": 20_260_809_51,
    "tight": 20_260_809_61,
}
CAPACITY_BLOCKS = {"established": 512, "tight": 480}
USABLE_BLOCKS = {"established": 511, "tight": 479}
WORKFLOW_DEADLINE_S = 120.0
BRANCHES_PER_WORKFLOW = 4
TOP_K = 1
SUPERVISOR_ORCHESTRATION_CONTRACT = {
    "schema_version": "p4ad_deterministic_four_way_fanout_v1",
    "planner_turn": ("think_tool",),
    "fanout_turn": (
        "ConductResearch",
        "ConductResearch",
        "ConductResearch",
        "ConductResearch",
    ),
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
        "task_id": "municipal-water-resilience-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "potable water reuse, seawater desalination, distribution leak "
            "reduction, and aquifer storage and recovery. Then select only the "
            "strongest option for a drought-prone coastal city's 10-year "
            "water-supply plan, considering drought reliability, deployable "
            "volume, energy demand, lifecycle cost, and implementation risk. "
            "Issue exactly one ConductResearch call for each named option; each "
            "call must cover only that option. Dispatch all four calls together. "
            "Do not create separate branches for the evaluation criteria."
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
            "aquifer storage and recovery",
        ),
        "candidate_doc_ids": (
            "water-reuse-2025",
            "seawater-desal-2025",
            "leak-reduction-2025",
            "aquifer-storage-2025",
        ),
    },
    {
        "task_id": "industrial-process-heat-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "industrial heat pumps, electric boilers, green hydrogen, and thermal "
            "energy storage. Then select only the strongest option for "
            "medium-temperature heat in a food or chemical plant, considering "
            "efficiency, technical readiness, infrastructure, operating cost, "
            "emissions, and integration risk. Issue exactly one ConductResearch "
            "call for each named option; each call must cover only that option. "
            "Dispatch all four calls together. Do not create separate branches "
            "for the evaluation criteria."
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
            "thermal energy storage",
        ),
        "candidate_doc_ids": (
            "heat-pump-2025",
            "electric-boiler-2025",
            "green-hydrogen-2025",
            "thermal-storage-2025",
        ),
    },
    {
        "task_id": "coastal-flood-adaptation-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "seawalls, living shorelines, managed retreat, and floodable parks. "
            "Then select only the strongest option for a dense estuary's 20-year "
            "flood-adaptation plan, considering near-term protection, lifecycle "
            "cost, ecological benefit, equity, implementation risk, and "
            "maintenance. Issue exactly one ConductResearch call for each named "
            "option; each call must cover only that option. Dispatch all four "
            "calls together. Do not create separate branches for the evaluation "
            "criteria."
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
            "floodable parks",
        ),
        "candidate_doc_ids": (
            "seawall-2025",
            "living-shoreline-2025",
            "managed-retreat-2025",
            "floodable-park-2025",
        ),
    },
)

EXPOSURE_REQUIREMENTS = (
    "one hindsight-dead lease alone cannot close the observed admission deficit",
    "a lower-value live lease is consumed by a future continuation",
    "a confirmed winner or fan-in lease is simultaneously release-eligible",
    "aware and capacity-matched blind subsets preserve admission success and victim count",
    "matched subsets differ by no more than two reclaimed KV blocks",
    "victim identity and frozen-v5 critical tuple differ when the exposure occurs",
)

CLAIM_BOUNDARY = (
    "Prospective real-GPU development exposure on three held-out four-way Open "
    "Deep Research branching workflows backed by a repo-owned immutable local "
    "corpus. Open-loop staggering creates overlap between a later workflow's "
    "pre-decision branch leases and an earlier workflow's confirmed winner or "
    "fan-in continuation. The model, server geometry, frozen v5 ranking, adaptive "
    "headroom budget, fixed-retention baseline, and paper-derived Continuum "
    "baseline remain unchanged. Exposure qualification is diagnostic; endpoint "
    "direction is reported without serving as an asset-validation gate."
)


def pressure_level(profile_id: str) -> str:
    for level, candidate in PROFILE_IDS.items():
        if profile_id == candidate:
            return level
    raise ValueError(f"unsupported P4ad profile: {profile_id}")
