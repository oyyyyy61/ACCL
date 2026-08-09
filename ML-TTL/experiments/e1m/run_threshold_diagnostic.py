"""Audit fixed-threshold robustness on frozen scenario-held-out probabilities."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(rows, threshold, event_denominator):
    harmful = [row for row in rows if row["harmful_conditional"]]
    beneficial = [row for row in rows if float(row["fallback_gain_ms"]) < 0]
    fallbacks = [row for row in rows if float(row["harm_probability"]) >= threshold]
    gain = sum(float(row["fallback_gain_ms"]) for row in fallbacks)
    return {
        "fallbacks": len(fallbacks),
        "fallback_gain_ms_total": gain,
        "fallback_gain_ms_per_event": gain / event_denominator,
        "harmful_recall": sum(
            float(row["harm_probability"]) >= threshold for row in harmful
        ) / len(harmful),
        "beneficial_retention": sum(
            float(row["harm_probability"]) < threshold for row in beneficial
        ) / len(beneficial),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    input_path = Path(config["input"]["path"])
    checks = {
        "input_exists": input_path.is_file(),
        "input_hash": input_path.is_file() and sha256(input_path) == config["input"]["sha256"],
    }
    output_dir = PROJECT_ROOT / "results" / "e1m" / config["run_id"]
    checks["output_absent"] = not output_dir.exists()
    print(json.dumps({"passed": all(checks.values()), "checks": checks}, indent=2))
    if not all(checks.values()):
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    rows = [json.loads(line) for line in input_path.read_text().splitlines()]
    scenarios = sorted({row["cv_group"] for row in rows})
    sweep = []
    for threshold in config["thresholds"]:
        per_scenario = {
            scenario: metrics(
                [row for row in rows if row["cv_group"] == scenario],
                float(threshold), int(config["events_per_scenario"]),
            )
            for scenario in scenarios
        }
        overall = metrics(rows, float(threshold), int(config["event_denominator"]))
        sweep.append({
            "threshold": float(threshold), "overall": overall,
            "per_scenario": per_scenario,
            "worst_scenario_gain_ms": min(
                value["fallback_gain_ms_total"] for value in per_scenario.values()
            ),
        })
    feasible = [
        row for row in sweep
        if row["overall"]["harmful_recall"] >= config["min_harmful_recall"]
        and row["overall"]["beneficial_retention"] >= config["min_beneficial_retention"]
    ]
    selected = max(
        feasible,
        key=lambda row: (
            row["worst_scenario_gain_ms"],
            row["overall"]["fallback_gain_ms_total"], row["threshold"],
        ),
    )
    result = {
        "schema_version": "ml_ttl_e1m_threshold_diagnostic_v1",
        "run_id": config["run_id"], "sweep": sweep, "selected": selected,
        "decision": {
            "status": "PROSPECTIVE_CANDIDATE_ONLY",
            "freeze_allowed": False,
            "reason": "threshold grid inspected after exploratory E1m outcomes",
        },
        "claim_boundary": config["claim_boundary"],
    }
    (output_dir / "summary").mkdir(parents=True)
    (output_dir / "hashes").mkdir()
    (output_dir / "summary" / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    sources = {str(args.config): sha256(args.config), str(input_path): sha256(input_path)}
    (output_dir / "hashes" / "source_manifest.json").write_text(
        json.dumps(sources, indent=2, sort_keys=True) + "\n"
    )
    print(f"run_dir={output_dir}")
    print("status=PROSPECTIVE_CANDIDATE_ONLY")


if __name__ == "__main__":
    main()
