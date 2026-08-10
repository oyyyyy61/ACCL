"""Frozen configuration for the P4ae five-arm external-validity matrix."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PREFIX = "p4ae-heldout-six-workflow-five-arm-v1"
PROFILE_IDS = {
    "established": f"{PROFILE_PREFIX}-c512",
}
PROFILE_ID = PROFILE_IDS["established"]
MATRIX_SCHEMA = "ml_ttl_p4ae_five_arm_matrix_v1"
SUMMARY_SCHEMA_VERSION = "ml_ttl_p4ae_five_arm_summary_v1"
MATRIX_IDS = {
    "established": "p4ae_five_arm_c512_q1_q5_v1",
}
MATRIX_ID = MATRIX_IDS["established"]
ARRIVAL_TRACE_PATH = PROJECT_ROOT / "data/e1u/p4ae_odr_arrival_trace_v1.json"
FROZEN_MCP_SCRIPT_PATH = PROJECT_ROOT / "tools/p4ae_frozen_mcp.py"
FROZEN_MCP_SNAPSHOT_ID = "p4ae-heldout-odr-20260809-v1"
FROZEN_MCP_SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
CONTINUUM_CALIBRATION_PATH = (
    PROJECT_ROOT
    / "results/e1u/p4ab_continuum_adaptive_calibration_v1_20260807.json"
)
PLANNED_REPEAT_COUNT = 5
BOOTSTRAP_SEEDS = {
    "established": 20_260_809_71,
}
CAPACITY_BLOCKS = {"established": 512}
USABLE_BLOCKS = {"established": 511}
WORKFLOW_DEADLINE_S = 120.0
BRANCHES_PER_WORKFLOW = 4
TOP_K = 1
SUPERVISOR_ORCHESTRATION_CONTRACT = {
    "schema_version": "p4ae_deterministic_four_way_fanout_v1",
    "planner_turn": ("think_tool",),
    "fanout_turn": ("ConductResearch",) * BRANCHES_PER_WORKFLOW,
    "topic_source": "task_specs.candidate_phrases",
    "model_request_executed": True,
    "applies_identically_to_all_arms": True,
}

AWARE_MODE = "accl-v5-adaptive-headroom-c768"
STATIC_DAG_MODE = "accl-v5-static-dag-c768"
BLIND_MODE = "accl-v5-adaptive-headroom-criticality-capacity-matched-c768"
CONTINUUM_MODE = "continuum-v6-adaptive-c768"
LEASES_OFF_MODE = "leases-off-vllm-equivalent"
BASELINE_MODES = (
    STATIC_DAG_MODE,
    BLIND_MODE,
    CONTINUUM_MODE,
    LEASES_OFF_MODE,
)
ARM_ROLES = {
    "aware": "accl_v5_adaptive_headroom_c768",
    "static_dag": "accl_v5_static_dag_c768",
    "capacity_matched_blind": (
        "accl_v5_adaptive_headroom_criticality_capacity_matched_c768"
    ),
    "adaptive_continuum": "continuum_v6_adaptive_c768",
    "leases_off": "leases_off_vllm_equivalent",
}
CRITICALITY_TREATMENT_ROLE = "capacity_matched_blind"
ARM_SEQUENCE = (AWARE_MODE, *BASELINE_MODES)
ORDERS = {
    f"Q{index + 1}": ARM_SEQUENCE[index:] + ARM_SEQUENCE[:index]
    for index in range(len(ARM_SEQUENCE))
}
MATRIX_CELL_COUNT = sum(len(order) for order in ORDERS.values())

TASK_SPECS = (
    {
        "task_id": "island-microgrid-resilience-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "solar battery microgrids, wind battery microgrids, diesel hybrid "
            "microgrids, and geothermal microgrids. Then select only the strongest "
            "option for an island community's ten-year resilience plan, considering "
            "multi-day outage reliability, imported fuel exposure, lifecycle cost, "
            "emissions, deployability, and maintenance. Issue exactly one "
            "ConductResearch call for each named option; each call must cover only "
            "that option. Dispatch all four calls together. Do not create separate "
            "branches for the evaluation criteria."
        ),
        "rank_terms": {
            "outage": 3.0,
            "reliability": 3.0,
            "fuel": 2.0,
            "lifecycle": 2.0,
            "cost": 2.0,
            "emissions": 2.0,
            "deployability": 1.0,
            "maintenance": 1.0,
        },
        "candidate_phrases": (
            "solar battery microgrids",
            "wind battery microgrids",
            "diesel hybrid microgrids",
            "geothermal microgrids",
        ),
        "candidate_doc_ids": (
            "island-solar-battery-2026",
            "island-wind-battery-2026",
            "island-diesel-hybrid-2026",
            "island-geothermal-2026",
        ),
    },
    {
        "task_id": "hospital-cooling-resilience-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "ice thermal storage, phase change storage, battery backed chillers, "
            "and absorption chillers. Then select only the strongest option for a "
            "regional hospital's resilient cooling upgrade, considering outage "
            "duration, cooling reliability, efficiency, infrastructure, lifecycle "
            "cost, deployability, and maintenance. Issue exactly one "
            "ConductResearch call for each named option; each call must cover only "
            "that option. Dispatch all four calls together. Do not create separate "
            "branches for the evaluation criteria."
        ),
        "rank_terms": {
            "outage": 3.0,
            "duration": 2.0,
            "cooling": 3.0,
            "reliability": 3.0,
            "efficiency": 2.0,
            "infrastructure": 2.0,
            "lifecycle": 2.0,
            "cost": 2.0,
            "maintenance": 1.0,
        },
        "candidate_phrases": (
            "ice thermal storage",
            "phase change storage",
            "battery backed chillers",
            "absorption chillers",
        ),
        "candidate_doc_ids": (
            "hospital-ice-storage-2026",
            "hospital-phase-change-2026",
            "hospital-battery-chiller-2026",
            "hospital-absorption-chiller-2026",
        ),
    },
    {
        "task_id": "port-drayage-decarbonization-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "battery electric trucks, hydrogen fuel cell trucks, overhead catenary "
            "trucks, and rail modal shift. Then select only the strongest option "
            "for a high-volume port's drayage decarbonization program, considering "
            "lifecycle emissions, infrastructure readiness, operating cost, cargo "
            "throughput, deployability, and implementation risk. Issue exactly one "
            "ConductResearch call for each named option; each call must cover only "
            "that option. Dispatch all four calls together. Do not create separate "
            "branches for the evaluation criteria."
        ),
        "rank_terms": {
            "lifecycle": 2.0,
            "emissions": 3.0,
            "infrastructure": 2.0,
            "readiness": 2.0,
            "operating": 2.0,
            "cost": 2.0,
            "throughput": 2.0,
            "deployability": 1.0,
            "implementation": 1.0,
        },
        "candidate_phrases": (
            "battery electric trucks",
            "hydrogen fuel cell trucks",
            "overhead catenary trucks",
            "rail modal shift",
        ),
        "candidate_doc_ids": (
            "port-battery-truck-2026",
            "port-hydrogen-truck-2026",
            "port-catenary-truck-2026",
            "port-rail-shift-2026",
        ),
    },
    {
        "task_id": "wildfire-interface-protection-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "prescribed burning, mechanical thinning, targeted grazing, and home "
            "hardening. Then select only the strongest option for a mountain "
            "community's five-year wildfire protection program, considering "
            "near-term risk reduction, ecological effect, lifecycle cost, equity, "
            "deployable scale, implementation risk, and maintenance. Issue exactly "
            "one ConductResearch call for each named option; each call must cover "
            "only that option. Dispatch all four calls together. Do not create "
            "separate branches for the evaluation criteria."
        ),
        "rank_terms": {
            "risk": 3.0,
            "reduction": 3.0,
            "ecological": 2.0,
            "lifecycle": 2.0,
            "cost": 2.0,
            "equity": 2.0,
            "scale": 2.0,
            "implementation": 1.0,
            "maintenance": 1.0,
        },
        "candidate_phrases": (
            "prescribed burning",
            "mechanical thinning",
            "targeted grazing",
            "home hardening",
        ),
        "candidate_doc_ids": (
            "wildfire-prescribed-burn-2026",
            "wildfire-mechanical-thin-2026",
            "wildfire-targeted-grazing-2026",
            "wildfire-home-hardening-2026",
        ),
    },
    {
        "task_id": "aviation-fuel-pathway-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "HEFA sustainable aviation fuel, alcohol to jet fuel, power to liquid "
            "fuel, and gasification Fischer Tropsch fuel. Then select only the "
            "strongest option for a regional airline's 2035 fuel strategy, "
            "considering lifecycle emissions, feedstock scale, technical readiness, "
            "airport infrastructure, operating cost, and implementation risk. "
            "Issue exactly one ConductResearch call for each named option; each "
            "call must cover only that option. Dispatch all four calls together. "
            "Do not create separate branches for the evaluation criteria."
        ),
        "rank_terms": {
            "lifecycle": 3.0,
            "emissions": 3.0,
            "feedstock": 2.0,
            "scale": 2.0,
            "readiness": 2.0,
            "infrastructure": 2.0,
            "operating": 2.0,
            "cost": 2.0,
            "implementation": 1.0,
        },
        "candidate_phrases": (
            "HEFA sustainable aviation fuel",
            "alcohol to jet fuel",
            "power to liquid fuel",
            "gasification Fischer Tropsch fuel",
        ),
        "candidate_doc_ids": (
            "aviation-hefa-2026",
            "aviation-alcohol-jet-2026",
            "aviation-power-liquid-2026",
            "aviation-gasification-ft-2026",
        ),
    },
    {
        "task_id": "food-waste-circularity-four-way",
        "task": (
            "Use an equal-budget probe of exactly four candidates in this order: "
            "anaerobic digestion, aerated composting, black soldier fly processing, "
            "and source reduction programs. Then select only the strongest option "
            "for a metropolitan food-waste strategy, considering landfill diversion, "
            "lifecycle emissions, energy or nutrient recovery, contamination risk, "
            "operating cost, deployability, and implementation risk. Issue exactly "
            "one ConductResearch call for each named option; each call must cover "
            "only that option. Dispatch all four calls together. Do not create "
            "separate branches for the evaluation criteria."
        ),
        "rank_terms": {
            "landfill": 2.0,
            "diversion": 3.0,
            "lifecycle": 2.0,
            "emissions": 3.0,
            "energy": 2.0,
            "nutrient": 2.0,
            "contamination": 2.0,
            "operating": 2.0,
            "cost": 2.0,
            "deployability": 1.0,
            "implementation": 1.0,
        },
        "candidate_phrases": (
            "anaerobic digestion",
            "aerated composting",
            "black soldier fly processing",
            "source reduction programs",
        ),
        "candidate_doc_ids": (
            "food-anaerobic-digestion-2026",
            "food-aerated-composting-2026",
            "food-soldier-fly-2026",
            "food-source-reduction-2026",
        ),
    },
)

EXPOSURE_REQUIREMENTS = (
    "all five arms execute the same six-workflow open-loop arrival trace",
    "the online-aware and static-DAG arms differ only in criticality source",
    "the criticality-blind control is matched to the candidate's release capacity",
    "adaptive Continuum and leases-off retain their frozen baseline contracts",
    "every workflow exposes four independently audited candidate branches",
)

CLAIM_BOUNDARY = (
    "Prospective real-GPU external-validity matrix on six held-out four-way Open "
    "Deep Research branching workflows backed by a repo-owned immutable local "
    "corpus. Five c512 arms compare online-value-aware ACCL, static-DAG ACCL, a "
    "capacity-matched criticality-blind control, paper-derived adaptive Continuum, "
    "and a leases-off vLLM-equivalent reference. The Q1-Q5 cyclic schedule contains "
    "25 cells and balances each arm across every ordinal position. Model, serving "
    "geometry, arrivals, deterministic supervisor fanout, researcher tool program, "
    "and evidence snapshot remain fixed across arms. Exposure is reported as a "
    "mechanism diagnostic; every complete cell remains in the failure-inclusive "
    "endpoint and resource analysis."
)


def pressure_level(profile_id: str) -> str:
    for level, candidate in PROFILE_IDS.items():
        if profile_id == candidate:
            return level
    raise ValueError(f"unsupported P4ae profile: {profile_id}")


assert len(ARM_SEQUENCE) == 5
assert set(ORDERS) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
assert MATRIX_CELL_COUNT == 25
