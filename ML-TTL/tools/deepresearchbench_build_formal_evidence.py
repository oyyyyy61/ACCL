#!/usr/bin/env python3
"""Build the deterministic 24-task DeepResearch-Bench formal evidence fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERY_PATH = PROJECT_ROOT / "data/e1u/deepresearchbench_query_469cce54.jsonl"
SELECTION_PATH = PROJECT_ROOT / "data/e1u/deepresearchbench_odr_selection_v1.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data/e1u/deepresearchbench_odr_formal_evidence_v1.json"
)
SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_formal_evidence_v1"
SNAPSHOT_ID = "deepresearchbench-odr-formal-20260810-v1"
SEARCH_SCORER_VERSION = "candidate_phrase_lexical_v1"
CARD_CHAR_COUNT = 768


FORMAL_PLANS: dict[int, dict[str, tuple[str, ...]]] = {
    53: {
        "angles": (
            "sovereign wealth fund governance",
            "public pension reserve investment",
            "central bank foreign reserves",
            "state development bank capital",
        ),
        "rank_terms": (
            "governance", "allocation", "risk", "liquidity",
            "mandate", "transparency", "horizon", "accountability",
        ),
    },
    66: {
        "angles": (
            "Dataview multi-view workflows",
            "Projects plugin database views",
            "Obsidian Bases database views",
            "DB Folder spreadsheet workflows",
        ),
        "rank_terms": (
            "table", "kanban", "calendar", "list",
            "query", "editing", "maintenance", "compatibility",
        ),
    },
    57: {
        "angles": (
            "Big Four AI platforms",
            "Accenture AI investments",
            "MBB AI strategy initiatives",
            "IBM and Capgemini AI delivery",
        ),
        "rank_terms": (
            "investment", "platform", "client", "deployment",
            "strategy", "talent", "governance", "outcome",
        ),
    },
    92: {
        "angles": (
            "badminton object detection and tracking",
            "badminton technical action recognition",
            "badminton tactical intent recognition",
            "badminton subsequent action prediction",
        ),
        "rank_terms": (
            "tracking", "action", "intent", "prediction",
            "annotation", "temporal", "evaluation", "generalization",
        ),
    },
    63: {
        "angles": (
            "optimized lithium niobate plasma etch chemistry",
            "lithium niobate sidewall passivation",
            "lithium niobate post-etch annealing",
            "lithium niobate wet cleanup and surface repair",
        ),
        "rank_terms": (
            "damage", "roughness", "defect", "loss",
            "selectivity", "residue", "surface", "measurement",
        ),
    },
    84: {
        "angles": (
            "gate-all-around SRAM variability control",
            "high-k metal-gate SRAM stability",
            "FD-SOI body-bias SRAM assist",
            "FinFET process and assist co-design",
        ),
        "rank_terms": (
            "margin", "variation", "mismatch", "voltage",
            "leakage", "yield", "stability", "scaling",
        ),
    },
    65: {
        "angles": (
            "state-space crop grain reconstruction",
            "model-predictive view planning",
            "Kalman multi-sensor fusion",
            "robust phenotyping control design",
        ),
        "rank_terms": (
            "model", "state", "sensor", "geometry",
            "uncertainty", "control", "validation", "phenotype",
        ),
    },
    91: {
        "angles": (
            "Athena Cloth hierarchy",
            "Poseidon Scale hierarchy",
            "Hades Surplice hierarchy",
            "Asgard God Robe hierarchy",
        ),
        "rank_terms": (
            "character", "armor", "technique", "power",
            "arc", "appearance", "fate", "continuity",
        ),
    },
    98: {
        "angles": (
            "aroma distillation and extraction",
            "clarified juice and acid balance",
            "tea spice and fermentation bases",
            "texture carbonation and layering",
        ),
        "rank_terms": (
            "aroma", "balance", "texture", "dilution",
            "temperature", "sweetness", "acidity", "presentation",
        ),
    },
    99: {
        "angles": (
            "fractional laser skin remodeling",
            "IPL pigment targeting",
            "LED photobiomodulation",
            "picosecond laser melasma treatment",
        ),
        "rank_terms": (
            "wavelength", "fluence", "pigment", "safety",
            "evidence", "protocol", "response", "adverse",
        ),
    },
    95: {
        "angles": (
            "Diamond Sutra non-attachment teaching",
            "Diamond Sutra workplace ethics",
            "Diamond Sutra family relationships",
            "Diamond Sutra emotional wellbeing",
        ),
        "rank_terms": (
            "emptiness", "attachment", "compassion", "practice",
            "interpretation", "ethics", "relationship", "reflection",
        ),
    },
    68: {
        "angles": (
            "Karpenter event-driven node provisioning",
            "KEDA external-metric forecasting",
            "scheduled Kubernetes node-pool scaling",
            "custom predictive Kubernetes autoscaler",
        ),
        "rank_terms": (
            "forecast", "capacity", "latency", "provisioning",
            "node", "metric", "rollback", "cost",
        ),
    },
    87: {
        "angles": (
            "training-data style convergence",
            "independent designer authorship evidence",
            "fashion model licensing and compensation",
            "design provenance and watermark governance",
        ),
        "rank_terms": (
            "creativity", "homogenization", "authorship", "license",
            "consent", "provenance", "remedy", "competition",
        ),
    },
    79: {
        "angles": (
            "trans theory and screen representation",
            "MENA film production context",
            "comparative close reading of three films",
            "distribution censorship and reception",
        ),
        "rank_terms": (
            "representation", "identity", "film", "theory",
            "region", "narrative", "reception", "context",
        ),
    },
    72: {
        "angles": (
            "AI task displacement exposure",
            "AI productivity augmentation",
            "AI wage polarization and inequality",
            "AI reskilling and institutional response",
        ),
        "rank_terms": (
            "employment", "task", "wage", "productivity",
            "inequality", "skill", "industry", "transition",
        ),
    },
    83: {
        "angles": (
            "payment tablet device landscape",
            "SaaS kiosk hardware configurations",
            "regional deployment and pricing",
            "installed-base and channel estimation",
        ),
        "rank_terms": (
            "device", "configuration", "payment", "deployment",
            "price", "region", "installed", "scenario",
        ),
    },
    56: {
        "angles": (
            "asymmetric auction equilibrium ODE",
            "inverse bidding strategy method",
            "numerical boundary shooting",
            "distribution-specific comparative statics",
        ),
        "rank_terms": (
            "equilibrium", "bidder", "distribution", "strategy",
            "boundary", "monotonicity", "numerical", "existence",
        ),
    },
    93: {
        "angles": (
            "professional nonlinear video editors",
            "social mobile video creation tools",
            "creator-economy production workflows",
            "regional video software competition",
        ),
        "rank_terms": (
            "market", "product", "workflow", "creator",
            "pricing", "platform", "region", "adoption",
        ),
    },
    85: {
        "angles": (
            "vibration sensor noise hardware",
            "piezo actuator structural optimization",
            "precision manufacturing tolerances",
            "robust adaptive vibration control",
        ),
        "rank_terms": (
            "accuracy", "sensor", "actuator", "controller",
            "tolerance", "calibration", "repeatability", "robustness",
        ),
    },
    76: {
        "angles": (
            "probiotic strain functions",
            "prebiotic fermentation pathways",
            "gut pathogens and toxic metabolites",
            "diet and microbiome translation",
        ),
        "rank_terms": (
            "microbiota", "inflammation", "probiotic", "prebiotic",
            "pathogen", "metabolite", "diet", "evidence",
        ),
    },
    74: {
        "angles": (
            "multimodal learner sensing",
            "knowledge-tracing learner modeling",
            "adaptive tutoring intervention",
            "learning-system deployment evaluation",
        ),
        "rank_terms": (
            "multimodal", "learner", "fusion", "tutoring",
            "feedback", "adaptation", "evaluation", "privacy",
        ),
    },
    96: {
        "angles": (
            "ambient smart-home interoperability",
            "residential energy management products",
            "eldercare and health monitoring",
            "privacy-preserving edge automation",
        ),
        "rank_terms": (
            "product", "interoperability", "energy", "privacy",
            "automation", "health", "edge", "adoption",
        ),
    },
    81: {
        "angles": (
            "ideology and historical narrative framing",
            "commemoration and public memory",
            "recovery of silenced archives",
            "political uses of historical analogy",
        ),
        "rank_terms": (
            "memory", "narrative", "ideology", "commemoration",
            "archive", "silenced", "political", "historiography",
        ),
    },
    54: {
        "angles": (
            "mean-variance risk allocation",
            "Black-Litterman Bayesian views",
            "deep-learning return prediction",
            "hybrid interpretable allocation ensemble",
        ),
        "rank_terms": (
            "risk", "return", "allocation", "uncertainty",
            "interpretability", "robustness", "regime", "validation",
        ),
    },
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _weight_terms(terms: tuple[str, ...]) -> dict[str, float]:
    weights = (3.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0)
    return dict(zip(terms, weights, strict=True))


def _fixed_card_content(
    *, dataset_id: int, planner_rank: int, phrase: str, terms: tuple[str, ...], winner: bool
) -> str:
    visible_count = len(terms) if winner else 2 + (planner_rank % 3)
    tags = " ".join(terms[:visible_count])
    base = (
        f"Authored local systems-fixture card for DeepResearch-Bench task {dataset_id}. "
        f"Research angle: {phrase}. The branch records a task-focused analysis plan "
        "covering scope, assumptions, measurable indicators, tradeoffs, uncertainty, "
        "implementation constraints, and validation. It supplies deterministic semantic "
        f"signals for the frozen fan-out and fan-in path. Evidence tags: {tags}. "
        "The text is a controlled experiment fixture and makes no external factual, "
        "RACE, FACT, or answer-quality claim. "
    )
    filler = (
        "Neutral padding keeps every branch at the same character budget so scheduling "
        "and cache behavior are not driven by evidence-card length. "
    )
    content = base
    while len(content) < CARD_CHAR_COUNT:
        content += filler
    return content[:CARD_CHAR_COUNT]


def build_payload() -> dict[str, Any]:
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from ml_ttl import deepresearchbench_odr_workload as workload

    specs = workload.load_task_specs(
        workload.FORMAL_SPLIT,
        source_path=QUERY_PATH,
        manifest_path=SELECTION_PATH,
    )
    if [int(spec["dataset_id"]) for spec in specs] != list(FORMAL_PLANS):
        raise ValueError("formal fixture plans do not follow the frozen selection order")

    tasks: list[dict[str, Any]] = []
    winner_counts = {str(index): 0 for index in range(4)}
    for selection_order, spec in enumerate(specs):
        dataset_id = int(spec["dataset_id"])
        plan = FORMAL_PLANS[dataset_id]
        angles = tuple(plan["angles"])
        terms = tuple(plan["rank_terms"])
        if len(angles) != 4 or len(set(angles)) != 4 or len(terms) != 8:
            raise ValueError(f"invalid formal plan for dataset id {dataset_id}")
        winner_rank = selection_order % 4
        winner_counts[str(winner_rank)] += 1
        branches: list[dict[str, Any]] = []
        for planner_rank, phrase in enumerate(angles):
            content = _fixed_card_content(
                dataset_id=dataset_id,
                planner_rank=planner_rank,
                phrase=phrase,
                terms=terms,
                winner=planner_rank == winner_rank,
            )
            slug = f"drb{dataset_id:03d}-formal-{planner_rank + 1}"
            branches.append(
                {
                    "planner_rank": planner_rank,
                    "doc_id": slug,
                    "candidate_phrase": phrase,
                    "title": f"Formal systems fixture: {phrase}",
                    "canonical_url": f"https://fixture.invalid/accl/{slug}",
                    "publisher": "ACCL authored local systems fixture",
                    "source_type": "authored_local_systems_fixture",
                    "content": content,
                    "content_char_count": len(content),
                    "content_sha256": _sha256_bytes(content.encode("utf-8")),
                }
            )
        tasks.append(
            {
                "task_id": str(spec["task_id"]),
                "dataset_id": dataset_id,
                "topic": str(spec["topic"]),
                "winner_planner_rank": winner_rank,
                "rank_terms": _weight_terms(terms),
                "branches": branches,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "snapshot": {
            "snapshot_id": SNAPSHOT_ID,
            "created_date": "2026-08-10",
            "scope": "twenty_four_task_prospective_formal_systems_workload",
            "arm_invariant": True,
            "task_count": 24,
            "branches_per_task": 4,
            "document_count": 96,
            "card_char_count": CARD_CHAR_COUNT,
            "winner_planner_rank_counts": winner_counts,
            "search_scorer_version": SEARCH_SCORER_VERSION,
            "selection_manifest_sha256": _sha256(SELECTION_PATH),
            "dataset": {
                "name": "DeepResearch Bench",
                "official_repository": (
                    "https://github.com/Ayanami0730/deep_research_bench"
                ),
                "official_commit": workload.DATASET_COMMIT,
                "query_artifact_sha256": _sha256(QUERY_PATH),
                "license": "Apache-2.0",
            },
            "rights_boundary": {
                "query_prompts": (
                    "Loaded from the pinned Apache-2.0 DeepResearch Bench artifact."
                ),
                "evidence_cards": (
                    "Deterministic authored local systems fixtures; no third-party "
                    "page text or external factual claims are included."
                ),
                "fixture_urls": (
                    "Reserved .invalid locators identify local cards and are not "
                    "external sources."
                ),
                "claim_boundary": (
                    "This snapshot supports a frozen ODR systems workload and makes "
                    "no RACE, FACT, content-quality, or official benchmark claim."
                ),
            },
            "replay_contract": {
                "same_snapshot_for_all_arms": True,
                "same_document_order_for_all_arms": True,
                "same_search_scorer_for_all_arms": True,
                "live_network_during_run": False,
                "top_k": 1,
            },
        },
        "tasks": tasks,
    }


def encoded_payload() -> bytes:
    return (json.dumps(build_payload(), indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    payload = encoded_payload()
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != payload:
            raise SystemExit("formal evidence artifact differs from deterministic build")
    else:
        if args.output.exists():
            raise SystemExit(f"refusing to replace existing artifact: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _sha256_bytes(payload),
                "task_count": 24,
                "document_count": 96,
                "card_char_count": CARD_CHAR_COUNT,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
