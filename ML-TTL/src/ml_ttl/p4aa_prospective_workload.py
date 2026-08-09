"""Frozen configuration for the post-D2 ACCL prospective workflow matrix."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_ID = "p4aa-three-workflow-prospective-v1"
MATRIX_SCHEMA = "ml_ttl_p4aa_prospective_matrix_v1"
MATRIX_ID = "p4aa_three_arm_c768_p1_p3_v1"
ARRIVAL_TRACE_PATH = PROJECT_ROOT / "data/e1u/p4aa_odr_arrival_trace_v1.json"
PLANNED_REPEAT_COUNT = 3
BOOTSTRAP_SEED = 20_260_806_31
CANDIDATE_MODE = "accl-v5-adaptive-headroom-c768"
BASELINE_MODES = ("fixed-observe-c768", "continuum-v6-c768")
ORDERS = {
    "P1": (
        CANDIDATE_MODE,
        "fixed-observe-c768",
        "continuum-v6-c768",
    ),
    "P2": (
        "fixed-observe-c768",
        "continuum-v6-c768",
        CANDIDATE_MODE,
    ),
    "P3": (
        "continuum-v6-c768",
        CANDIDATE_MODE,
        "fixed-observe-c768",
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
    {
        "task_id": "urban-heat-interventions",
        "task": (
            "Use an equal-budget probe of exactly three candidates in this order: "
            "cool roofs, urban trees, and reflective pavements. Then select only "
            "the strongest intervention for a city heat-mitigation program focused "
            "on pedestrian cooling, distributional benefit, implementation risk, "
            "water and maintenance constraints, and deployment economics. Issue "
            "exactly one ConductResearch call for each named intervention; each call "
            "must cover only that intervention. Dispatch all three calls together. "
            "Do not create separate branches for the evaluation criteria."
        ),
        "rank_terms": {
            "cool": 3.0,
            "pedestrian": 3.0,
            "distributional": 2.0,
            "implementation": 2.0,
            "water": 2.0,
            "maintenance": 2.0,
            "economics": 1.0,
            "durability": 1.0,
        },
        "candidate_phrases": (
            "cool roofs",
            "urban trees",
            "reflective pavements",
        ),
        "candidate_doc_ids": (
            "cool-roof-2024",
            "urban-tree-2024",
            "reflective-pavement-2024",
        ),
    },
)
EXPOSURE_REQUIREMENTS = (
    "hindsight-dead candidate leases cannot cover the complete admission deficit",
    "at least one low-value live lease would require recomputation if released",
    "a winner or fan-in critical lease is simultaneously a release candidate",
)
CLAIM_BOUNDARY = (
    "Prospective real-GPU comparison on three two-wave open-loop Open Deep "
    "Research workflows backed by the frozen local corpus. The 25-second second "
    "wave overlaps the first workflow continuation without a runtime barrier. "
    "ACCL uses the frozen v5 ranking "
    "and the frozen one-extra-lease/128-block adaptive release budget. Fixed "
    "retention and exact Continuum use the same workload, arrival trace, capacity, "
    "and model-serving configuration. Workflow failures remain in mean/P95 JCT, "
    "throughput, and SLO goodput. Computed-token direction is descriptive; only "
    "the preregistered resource budgets bound acceptable cost."
)
