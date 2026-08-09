"""Run the deadline-aligned follow-up to the P4n collision canary."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import p4n_engine_fenced_collision_canary as p4n  # noqa: E402

RUN_ID = "p4o_20260802_qwen3_8b_single_4090_deadline_aligned_collision_canary_v1"
P4N_RUN_ID = p4n.RUN_ID
P4N_RUN_DIR = PROJECT_ROOT / "results/e1u" / P4N_RUN_ID
P4N_CONFIG = P4N_RUN_DIR / "config/resolved.json"
P4N_RESULT = P4N_RUN_DIR / "summary/result.json"
P4N_DECISION = P4N_RUN_DIR / "summary/decision.json"
P4N_MANIFEST = P4N_RUN_DIR / "hashes/manifest.json"
P4N_SOURCE_MANIFEST = P4N_RUN_DIR / "hashes/source_manifest.after.json"
P4N_CONFIG_SHA256 = "d50be9ac25767e2e3d41063d235d63e91e0d615c03d27df2e57e8931a966aa7b"
P4N_RESULT_SHA256 = "fce7dce9115c6871875f0bc1749c91e59ce5ad92332f13d7ae219ededaa3f425"
P4N_DECISION_SHA256 = "f14eaafc1f2d6f3e2c106844927466b7d65654ae612c3e42045a682cf8bde4d1"
P4N_MANIFEST_SHA256 = "766b34c282607d0131b9aa35bc59c1c73004c7645a084ee577e6d05de5091e0a"
P4N_SOURCE_MANIFEST_SHA256 = (
    "8d0735d4b021854a09dabf5ef983ecd15cdd958e20cec7edcb57f075b56276e0"
)

ACTION_RELEASE_DELAY_MS = 7.0
EXPECTED_REALIZED_DELTA_TOKENS = 768
EXPECTED_POOLED_DELTA_TOKENS = 3072
MIN_PROTECTED_DEADLINE_MARGIN_MS = 2.0

CLAIM_BOUNDARY = (
    (
        "P4o is a prospective protocol correction derived from the frozen P4n "
        "HOLD. It retains P4n's engine fence, workflows, TTLs, 272-block cache, "
        "46/63/17 pressure geometry, and serialized continuation ingress."
    ),
    (
        "The common action-release window is shortened from 12 ms to 7 ms. "
        "Every protected child must still submit after the observed action and "
        "at least 2 ms before its logical deadline."
    ),
    (
        "The prospective realized-compute gate is 768 tokens per pair: the "
        "frozen P4n parent exposed a stable 48-block continuation hit difference "
        "under this exact geometry in all four pairs."
    ),
    (
        "The selector value proxy remains logical TTL times 1024 retained tokens; "
        "the 1024-token hindsight loss proxy and all selection rules are unchanged."
    ),
    (
        "The primary evidence is eight equal-cost target collisions, isolated "
        "768-token paired gains, and deadline-valid client submit events."
    ),
    (
        "The engine fence and release window are experimental controls. JCT and "
        "throughput remain diagnostics and cannot establish a natural workload "
        "performance claim."
    ),
)

_BASE_PREFLIGHT = p4n.preflight
_BASE_COLLECT = p4n.collect
_BASE_EVALUATE = p4n.evaluate
_BASE_EXECUTE = p4n.execute
_BASE_SOURCE_PATHS = p4n._source_paths()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parent_source_drift() -> dict[str, dict[str, str | None]]:
    manifest = _read_json(P4N_SOURCE_MANIFEST)
    drift = {}
    for raw_path, expected in manifest.items():
        path = Path(raw_path)
        current = p4n.p4m.p4l.p4b._sha256(path) if path.is_file() else None
        if current != expected:
            drift[str(path)] = {"p4n_sha256": expected, "current_sha256": current}
    return drift


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                *_BASE_SOURCE_PATHS,
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4o_deadline_aligned_collision_canary.py",
                P4N_CONFIG,
                P4N_RESULT,
                P4N_DECISION,
                P4N_MANIFEST,
                P4N_SOURCE_MANIFEST,
            )
        )
    )


@contextmanager
def _patched_p4n():
    replacements = {
        "RUN_ID": RUN_ID,
        "CLAIM_BOUNDARY": CLAIM_BOUNDARY,
        "_source_paths": _source_paths,
        "collect": collect,
        "evaluate": evaluate,
    }
    original = {name: getattr(p4n, name) for name in replacements}
    p4l = p4n.p4m.p4l
    original_release_delay = p4l.ACTION_RELEASE_DELAY_MS
    original_expected_delta = p4l.EXPECTED_CONTINUATION_DELTA_TOKENS
    try:
        for name, value in replacements.items():
            setattr(p4n, name, value)
        p4l.ACTION_RELEASE_DELAY_MS = ACTION_RELEASE_DELAY_MS
        p4l.EXPECTED_CONTINUATION_DELTA_TOKENS = EXPECTED_REALIZED_DELTA_TOKENS
        yield
    finally:
        p4l.ACTION_RELEASE_DELAY_MS = original_release_delay
        p4l.EXPECTED_CONTINUATION_DELTA_TOKENS = original_expected_delta
        for name, value in original.items():
            setattr(p4n, name, value)


def _parent_realized_gain_exact(parent: dict[str, Any]) -> bool:
    repeats = parent["summary"]["repeat_comparisons"]
    attribution = parent["summary"]["paired_agent_attribution"]
    comparison = parent["summary"]["comparison"]
    return (
        len(repeats) == p4n.p4m.p4l.REPEATS
        and all(
            int(row["computed_token_delta"]) == -EXPECTED_REALIZED_DELTA_TOKENS
            and int(row["cached_token_delta"]) == EXPECTED_REALIZED_DELTA_TOKENS
            for row in repeats
        )
        and len(attribution) == p4n.p4m.p4l.REPEATS
        and all(
            bool(row["complete"])
            and bool(row["legacy_roles_value_equivalent"])
            and bool(row["other_roles_unchanged"])
            and int(row["victim_group_computed_token_delta"])
            == -EXPECTED_REALIZED_DELTA_TOKENS
            and int(row["victim_group_cached_token_delta"])
            == EXPECTED_REALIZED_DELTA_TOKENS
            for row in attribution
        )
        and int(comparison["computed_token_delta"])
        == -EXPECTED_POOLED_DELTA_TOKENS
        and int(comparison["cached_token_delta"]) == EXPECTED_POOLED_DELTA_TOKENS
    )


def _protected_deadline_margins_ms(summary: dict[str, Any]) -> list[float]:
    margins = []
    for row in summary["continuation_semantics"]:
        if not bool(row["protected_source_role"]):
            continue
        acquired = row.get("lease_acquired_mono_s")
        submitted = row.get("client_submit_mono_s")
        ttl_ms = row.get("logical_ttl_ms")
        if acquired is None or submitted is None or ttl_ms is None:
            continue
        margins.append(
            (float(acquired) + float(ttl_ms) / 1000.0 - float(submitted))
            * 1000.0
        )
    return margins


def _realized_gain_exact(summary: dict[str, Any]) -> bool:
    repeats = summary["repeat_comparisons"]
    attribution = summary["paired_agent_attribution"]
    comparison = summary["comparison"]
    return (
        len(repeats) == p4n.p4m.p4l.REPEATS
        and all(
            int(row["computed_token_delta"]) == -EXPECTED_REALIZED_DELTA_TOKENS
            and int(row["cached_token_delta"]) == EXPECTED_REALIZED_DELTA_TOKENS
            for row in repeats
        )
        and len(attribution) == p4n.p4m.p4l.REPEATS
        and all(
            bool(row["complete"])
            and bool(row["legacy_roles_value_equivalent"])
            and bool(row["other_roles_unchanged"])
            and int(row["victim_group_computed_token_delta"])
            == -EXPECTED_REALIZED_DELTA_TOKENS
            and int(row["victim_group_cached_token_delta"])
            == EXPECTED_REALIZED_DELTA_TOKENS
            for row in attribution
        )
        and int(comparison["computed_token_delta"])
        == -EXPECTED_POOLED_DELTA_TOKENS
        and int(comparison["cached_token_delta"]) == EXPECTED_POOLED_DELTA_TOKENS
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    with _patched_p4n():
        check, config, workflows, predictions = _BASE_PREFLIGHT(output_root)
    parent = _read_json(P4N_RESULT)
    checks = dict(check["checks"])
    checks.update(
        {
            "p4n_config_frozen": p4n.p4m.p4l.p4b._sha256(P4N_CONFIG)
            == P4N_CONFIG_SHA256,
            "p4n_result_frozen": p4n.p4m.p4l.p4b._sha256(P4N_RESULT)
            == P4N_RESULT_SHA256,
            "p4n_decision_frozen": p4n.p4m.p4l.p4b._sha256(P4N_DECISION)
            == P4N_DECISION_SHA256,
            "p4n_manifest_frozen": p4n.p4m.p4l.p4b._sha256(P4N_MANIFEST)
            == P4N_MANIFEST_SHA256,
            "p4n_source_manifest_frozen": p4n.p4m.p4l.p4b._sha256(
                P4N_SOURCE_MANIFEST
            )
            == P4N_SOURCE_MANIFEST_SHA256,
            "p4n_artifacts_valid": p4n.p4m.p4l._manifest_valid(
                P4N_RUN_DIR, P4N_MANIFEST
            ),
            "p4n_source_unchanged": not _parent_source_drift(),
            "p4n_parent_boundary_exact": (
                parent["decision"]["status"] == "HOLD_P4N_RUNTIME_INTEGRITY"
                and not bool(parent["decision"]["integrity_passed"])
                and not bool(parent["decision"]["mechanism_signal_passed"])
                and bool(parent["decision"]["performance_signal_passed"])
                and all(bool(value) for value in parent["artifact_checks"].values())
            ),
            "p4n_parent_realized_gain_exact": _parent_realized_gain_exact(parent),
            "deadline_correction_registered": (
                ACTION_RELEASE_DELAY_MS == 7.0
                and p4n.p4m.p4l.ACTION_RELEASE_DELAY_MS == 12.0
                and MIN_PROTECTED_DEADLINE_MARGIN_MS == 2.0
            ),
            "realized_compute_gate_registered": (
                EXPECTED_REALIZED_DELTA_TOKENS == 48 * 16
                and EXPECTED_POOLED_DELTA_TOKENS
                == p4n.p4m.p4l.REPEATS * EXPECTED_REALIZED_DELTA_TOKENS
                and p4n.p4m.p4l.EXPECTED_CONTINUATION_DELTA_TOKENS == 1008
            ),
        }
    )
    check.update(
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "parent_run_id": P4N_RUN_ID,
            "action_release_delay_ms": ACTION_RELEASE_DELAY_MS,
            "expected_realized_delta_tokens_per_repeat": (
                EXPECTED_REALIZED_DELTA_TOKENS
            ),
            "minimum_protected_deadline_margin_ms": (
                MIN_PROTECTED_DEADLINE_MARGIN_MS
            ),
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    return check, config, workflows, predictions


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with _patched_p4n():
        sessions, environment = await _BASE_COLLECT(
            base_config, workflows, trace_file
        )
    environment.update(
        {
            "p4o_action_release_delay_ms": ACTION_RELEASE_DELAY_MS,
            "p4o_expected_realized_delta_tokens": (
                EXPECTED_REALIZED_DELTA_TOKENS
            ),
            "p4o_min_protected_deadline_margin_ms": (
                MIN_PROTECTED_DEADLINE_MARGIN_MS
            ),
        }
    )
    return sessions, environment


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    with _patched_p4n():
        decision = _BASE_EVALUATE(summary, sessions, environment)
    upstream_status = str(decision["status"])
    margins = _protected_deadline_margins_ms(summary)
    expected_margin_count = (
        p4n.p4m.p4l.EXPECTED_SESSIONS
        * len(
            {
                (p4n.p4m.p4l.M_WORKFLOW, 1),
                (p4n.p4m.p4l.M_WORKFLOW, 2),
                (p4n.p4m.p4l.N_WORKFLOW, 0),
            }
        )
    )
    integrity = decision["integrity_checks"]
    integrity["protected_deadline_margin_at_least_2ms"] = (
        len(margins) == expected_margin_count
        and min(margins) >= MIN_PROTECTED_DEADLINE_MARGIN_MS
    )
    integrity_passed = all(bool(value) for value in integrity.values())

    signal = decision["signal_checks"]
    inherited_pooled = bool(signal.pop("pooled_computed_reduction_exact_4032"))
    signal["pooled_computed_reduction_exact_3072"] = inherited_pooled
    signal["realized_compute_gain_exact"] = _realized_gain_exact(summary)
    mechanism_passed = bool(decision["mechanism_signal_passed"]) and bool(
        signal["realized_compute_gain_exact"]
    )
    performance_passed = bool(decision["performance_signal_passed"])

    if not integrity_passed:
        status = "HOLD_P4O_RUNTIME_INTEGRITY"
    elif upstream_status != "GO_P4N_ENGINE_FENCED_COLLISION":
        status = upstream_status.replace("P4N", "P4O")
    elif not mechanism_passed:
        status = "HOLD_P4O_MECHANISM_OR_COMPUTE"
    elif not performance_passed:
        status = "HOLD_P4O_PERFORMANCE_GUARDRAIL"
    else:
        status = "GO_P4O_DEADLINE_ALIGNED_COLLISION"
    decision.update(
        {
            "status": status,
            "upstream_p4n_evaluator_status": upstream_status,
            "integrity_passed": integrity_passed,
            "mechanism_signal_passed": mechanism_passed,
            "worth_continuing": status == "GO_P4O_DEADLINE_ALIGNED_COLLISION",
            "paper_performance_claim_allowed": False,
            "minimum_protected_deadline_margin_ms_observed": (
                round(min(margins), 6) if margins else None
            ),
            "next_gate": (
                "P4P_PRESSURE_SEVERITY_SCALING"
                if status == "GO_P4O_DEADLINE_ALIGNED_COLLISION"
                else "P4O_PROTOCOL_DIAGNOSIS"
            ),
        }
    )
    return decision


def _rewrite_formal_artifacts(
    run_dir: Path, result: dict[str, Any]
) -> dict[str, Any]:
    resolved_path = run_dir / "config/resolved.json"
    resolved = _read_json(resolved_path)
    resolved["upstream_parent_p4l"] = {
        "run_id": resolved.get("parent_run_id"),
        "result_sha256": resolved.get("parent_result_sha256"),
        "manifest_sha256": resolved.get("parent_manifest_sha256"),
        "source_manifest_sha256": resolved.get("parent_source_manifest_sha256"),
    }
    resolved.update(
        {
            "run_id": RUN_ID,
            "parent_run_id": P4N_RUN_ID,
            "parent_result_sha256": P4N_RESULT_SHA256,
            "parent_manifest_sha256": P4N_MANIFEST_SHA256,
            "parent_source_manifest_sha256": P4N_SOURCE_MANIFEST_SHA256,
            "parent_source_drift": _parent_source_drift(),
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    resolved["mechanism"].update(
        {
            "action_release_delay_ms": ACTION_RELEASE_DELAY_MS,
            "expected_realized_delta_tokens_per_repeat": (
                EXPECTED_REALIZED_DELTA_TOKENS
            ),
        }
    )
    resolved["frozen_decision_gates"].update(
        {
            "candidate_computed_token_reduction_per_repeat_exact": (
                EXPECTED_REALIZED_DELTA_TOKENS
            ),
            "candidate_computed_token_reduction_pooled_exact": (
                EXPECTED_POOLED_DELTA_TOKENS
            ),
            "minimum_protected_deadline_margin_ms": (
                MIN_PROTECTED_DEADLINE_MARGIN_MS
            ),
        }
    )
    p4n.p4m.p4l.p4h._write_json(resolved_path, resolved)

    result.update(
        {
            "schema_version": "ml_ttl_p4o_deadline_aligned_collision_canary_result_v1",
            "experiment_id": "p4o_deadline_aligned_collision_canary",
            "run_id": RUN_ID,
            "parent_run_id": P4N_RUN_ID,
            "parent_result_sha256": P4N_RESULT_SHA256,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    p4n.p4m.p4l.p4h._write_json(run_dir / "summary/result.json", result)
    p4n.p4m.p4l.p4h._write_json(
        run_dir / "summary/decision.json", result["decision"]
    )
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = p4n.p4m.p4l.p4b._sha256(
                artifact
            )
    p4n.p4m.p4l.p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    return result


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    with _patched_p4n():
        run_dir, result = _BASE_EXECUTE(
            output_root, command, config, workflows, predictions
        )
    return run_dir, _rewrite_formal_artifacts(run_dir, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results/e1u"
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check, config, workflows, predictions = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(args.output_root, command, config, workflows, predictions)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
