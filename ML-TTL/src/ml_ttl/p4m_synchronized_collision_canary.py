"""Run the synchronized follow-up to the P4l collision canary."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shlex
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import p4l_deterministic_collision_canary as p4l  # noqa: E402

RUN_ID = "p4m_20260802_qwen3_8b_single_4090_synchronized_collision_canary_v1"
P4L_RUN_ID = p4l.RUN_ID
P4L_RUN_DIR = PROJECT_ROOT / "results/e1u" / P4L_RUN_ID
P4L_RESULT = P4L_RUN_DIR / "summary/result.json"
P4L_MANIFEST = P4L_RUN_DIR / "hashes/manifest.json"
P4L_SOURCE_MANIFEST = P4L_RUN_DIR / "hashes/source_manifest.after.json"
P4L_RESULT_SHA256 = "b4cdd484a5f1adf452fb38f33e6d0c8de445ad49c4f3058145d3f3e1e7bce425"
P4L_MANIFEST_SHA256 = "f7138deebc5cb297eba8305fa55726c178a154b51716934eac7d7268a8e28d9b"
P4L_SOURCE_MANIFEST_SHA256 = (
    "ae611c22363a5940dcb67d11ba93ec5d4605d8906046c8ef45141412d7d010cd"
)

ENGINE_BLOCKS = 272
EXPECTED_REQUIRED_RECLAIM_BLOCKS = 46
EXPECTED_RECLAIMED_BLOCKS = 63
EXPECTED_POST_ACTION_SLACK_BLOCKS = 17
SOURCE_COMPLETION_SPREAD_MAX_MS = 3.0
RELEASE_JITTER_TOLERANCE_MS = 2.0
PHYSICAL_INGRESS_GRACE_MS = 1000.0
CONTINUATION_ORDER = (
    (p4l.N_WORKFLOW, 0),
    (p4l.M_WORKFLOW, 1),
    (p4l.M_WORKFLOW, 2),
    p4l.PREREQUISITE_ROLE,
)

CLAIM_BOUNDARY = (
    (
        "P4m is a controlled mechanism canary derived from P4l. It changes the "
        "common cache geometry from 256 to 272 physical blocks so four real "
        "1024-token source requests can complete in one cohort."
    ),
    (
        "Both arms retain the same frozen workflows, logical TTLs, 12 ms action "
        "window, selector shadows, and client-side continuation submit events."
    ),
    (
        "Pressure is rejected before scheduler ingress unless all four source "
        "completions are within 3 ms."
    ),
    (
        "After concurrent client submission, continuation scheduler ingress is "
        "serialized in the common order N-a0, M-a1, M-a2, M-a0."
    ),
    (
        "Both arms use a common 1000 ms physical ingress grace while logical "
        "deadlines remain fixed at 10, 20, 20, and 40 ms."
    ),
    (
        "The primary evidence is eight equal-cost target collisions and exactly "
        "one 1008-token continuation recomputation avoided per paired repeat."
    ),
    (
        "JCT and throughput remain safety diagnostics; P4m cannot establish a "
        "workload-distribution performance claim."
    ),
)

_BASE_COLLECT = p4l.collect
_BASE_EVALUATE = p4l.evaluate
_BASE_EXECUTE = p4l.execute
_BASE_PREFLIGHT = p4l.preflight
_BASE_SOURCE_PATHS = p4l._source_paths()


def _role_name(role: tuple[str, int]) -> str:
    return f"{role[0]}|a{role[1]}"


EXPECTED_CONTINUATION_ORDER = tuple(_role_name(role) for role in CONTINUATION_ORDER)


class SynchronizedCollisionCoordinator(p4l.CollisionCoordinator):
    """Validate one source cohort and serialize post-pressure scheduler ingress."""

    def _state(self, session_id: str) -> dict[str, Any]:
        state = super()._state(session_id)
        state.setdefault("p4m_source_completion_spread_ms", None)
        state.setdefault("p4m_source_cohort_validated", False)
        state.setdefault(
            "p4m_continuation_complete_events",
            {role: asyncio.Event() for role in CONTINUATION_ORDER},
        )
        state.setdefault("p4m_continuation_started_roles", [])
        state.setdefault("p4m_continuation_completed_roles", [])
        return state

    async def timed_generate(
        self,
        original: Any,
        engine: Any,
        sampling: Any,
        token_ids: list[int],
        request_id: str,
    ) -> Any:
        session_id = p4l._request_session_id(request_id)
        role = p4l._request_role(request_id)
        if session_id is None or role is None:
            return await original(engine, sampling, token_ids, request_id)
        state = self._state(session_id)

        if role == p4l.PRESSURE_ROLE and request_id.startswith("e1t-load-"):
            await asyncio.wait_for(
                asyncio.gather(
                    *[state["source_events"][item].wait() for item in p4l.SOURCE_ROLES]
                ),
                timeout=p4l.BARRIER_TIMEOUT_S,
            )
            if state["source_errors"]:
                raise RuntimeError(f"P4m source failures: {state['source_errors']}")
            completed = state["source_completed_ns"]
            if len(completed) != len(p4l.SOURCE_ROLES):
                raise RuntimeError("P4m source cohort is incomplete")
            spread_ms = (max(completed.values()) - min(completed.values())) / 1e6
            state["p4m_source_completion_spread_ms"] = round(spread_ms, 6)
            if spread_ms > SOURCE_COMPLETION_SPREAD_MAX_MS:
                state["pressure_error"] = (
                    "RuntimeError: P4m source completion spread exceeded "
                    f"{SOURCE_COMPLETION_SPREAD_MAX_MS} ms: {spread_ms:.6f}"
                )
                raise RuntimeError(state["pressure_error"])
            state["p4m_source_cohort_validated"] = True
            return await super().timed_generate(
                original, engine, sampling, token_ids, request_id
            )

        if role in CONTINUATION_ORDER and request_id.startswith("e1t-continue-"):
            role_index = CONTINUATION_ORDER.index(role)

            async def serial_original(*args: Any, **kwargs: Any) -> Any:
                if role_index > 0:
                    predecessor = CONTINUATION_ORDER[role_index - 1]
                    await asyncio.wait_for(
                        state["p4m_continuation_complete_events"][predecessor].wait(),
                        timeout=p4l.BARRIER_TIMEOUT_S,
                    )
                role_label = _role_name(role)
                state["p4m_continuation_started_roles"].append(role_label)
                try:
                    return await original(*args, **kwargs)
                finally:
                    state["p4m_continuation_completed_roles"].append(role_label)
                    state["p4m_continuation_complete_events"][role].set()

            return await super().timed_generate(
                serial_original, engine, sampling, token_ids, request_id
            )

        return await super().timed_generate(
            original, engine, sampling, token_ids, request_id
        )

    def snapshot(self, session_id: str) -> dict[str, Any]:
        row = super().snapshot(session_id)
        state = self._states.get(session_id)
        if state is None:
            return row
        row.update(
            {
                "p4m_source_completion_spread_ms": state[
                    "p4m_source_completion_spread_ms"
                ],
                "p4m_source_cohort_validated": bool(
                    state["p4m_source_cohort_validated"]
                ),
                "p4m_continuation_started_roles": list(
                    state["p4m_continuation_started_roles"]
                ),
                "p4m_continuation_completed_roles": list(
                    state["p4m_continuation_completed_roles"]
                ),
            }
        )
        return row


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                *_BASE_SOURCE_PATHS,
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4m_synchronized_collision_canary.py",
                P4L_RESULT,
                P4L_MANIFEST,
                P4L_SOURCE_MANIFEST,
            )
        )
    )


@contextmanager
def _patched_p4l():
    replacements = {
        "RUN_ID": RUN_ID,
        "CLAIM_BOUNDARY": CLAIM_BOUNDARY,
        "CollisionCoordinator": SynchronizedCollisionCoordinator,
        "EXPECTED_REQUIRED_RECLAIM_BLOCKS": EXPECTED_REQUIRED_RECLAIM_BLOCKS,
        "EXPECTED_RECLAIMED_BLOCKS": EXPECTED_RECLAIMED_BLOCKS,
        "EXPECTED_POST_ACTION_SLACK_BLOCKS": EXPECTED_POST_ACTION_SLACK_BLOCKS,
        "_source_paths": _source_paths,
        "collect": collect,
        "evaluate": evaluate,
    }
    original = {name: getattr(p4l, name) for name in replacements}
    original_ingress_grace_ms = p4l.p4e.INGRESS_GRACE_MS
    try:
        for name, value in replacements.items():
            setattr(p4l, name, value)
        p4l.p4e.INGRESS_GRACE_MS = PHYSICAL_INGRESS_GRACE_MS
        yield
    finally:
        p4l.p4e.INGRESS_GRACE_MS = original_ingress_grace_ms
        for name, value in original.items():
            setattr(p4l, name, value)


def _parent_source_drift() -> dict[str, dict[str, str | None]]:
    manifest = json.loads(P4L_SOURCE_MANIFEST.read_text(encoding="utf-8"))
    drift = {}
    for raw_path, expected in manifest.items():
        path = Path(raw_path)
        current = p4l.p4b._sha256(path) if path.is_file() else None
        if current != expected:
            drift[str(path)] = {"parent_sha256": expected, "current_sha256": current}
    return drift


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    with _patched_p4l():
        check, config, workflows, predictions = _BASE_PREFLIGHT(output_root)
    config = copy.deepcopy(config)
    config["engine"]["num_gpu_blocks_override"] = ENGINE_BLOCKS
    parent = json.loads(P4L_RESULT.read_text(encoding="utf-8"))
    checks = dict(check["checks"])
    checks["engine_geometry_frozen"] = (
        int(config["engine"]["num_gpu_blocks_override"]) == ENGINE_BLOCKS
        and int(config["engine"]["block_size"]) == 16
        and int(config["engine"]["max_num_seqs"]) == 4
    )
    checks.update(
        {
            "p4l_result_frozen": p4l.p4b._sha256(P4L_RESULT) == P4L_RESULT_SHA256,
            "p4l_manifest_frozen": p4l.p4b._sha256(P4L_MANIFEST) == P4L_MANIFEST_SHA256,
            "p4l_source_manifest_frozen": p4l.p4b._sha256(P4L_SOURCE_MANIFEST)
            == P4L_SOURCE_MANIFEST_SHA256,
            "p4l_artifacts_valid": p4l._manifest_valid(P4L_RUN_DIR, P4L_MANIFEST),
            "p4l_parent_boundary_exact": (
                parent["decision"]["status"] == "HOLD_P4L_RUNTIME_INTEGRITY"
                and all(bool(value) for value in parent["artifact_checks"].values())
                and bool(parent["decision"]["performance_signal_passed"])
            ),
            "p4l_parent_source_unchanged": not _parent_source_drift(),
            "p4m_geometry_registered": (
                EXPECTED_REQUIRED_RECLAIM_BLOCKS == 46
                and EXPECTED_RECLAIMED_BLOCKS == 63
                and EXPECTED_POST_ACTION_SLACK_BLOCKS == 17
                and SOURCE_COMPLETION_SPREAD_MAX_MS == 3.0
            ),
            "physical_ingress_grace_registered": (
                PHYSICAL_INGRESS_GRACE_MS == 1000.0
                and p4l.p4e.INGRESS_GRACE_MS == 250.0
            ),
            "continuation_order_frozen": EXPECTED_CONTINUATION_ORDER
            == (
                f"{p4l.N_WORKFLOW}|a0",
                f"{p4l.M_WORKFLOW}|a1",
                f"{p4l.M_WORKFLOW}|a2",
                f"{p4l.M_WORKFLOW}|a0",
            ),
        }
    )
    check.update(
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "parent_run_id": P4L_RUN_ID,
            "engine_blocks": ENGINE_BLOCKS,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    return check, config, workflows, predictions


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = copy.deepcopy(base_config)
    config["engine"]["num_gpu_blocks_override"] = ENGINE_BLOCKS
    with _patched_p4l():
        sessions, environment = await _BASE_COLLECT(config, workflows, trace_file)
    environment["p4m_engine_blocks"] = ENGINE_BLOCKS
    environment["p4m_expected_continuation_order"] = list(EXPECTED_CONTINUATION_ORDER)
    return sessions, environment


def _barriers_complete(barriers: list[dict[str, Any]]) -> bool:
    return len(barriers) == p4l.EXPECTED_SESSIONS and all(
        bool(row["present"])
        and bool(row["prerequisite_completed"])
        and row["prerequisite_error"] is None
        and int(row["source_role_count"]) == len(p4l.SOURCE_ROLES)
        and int(row["source_lease_count"]) == len(p4l.SOURCE_ROLES)
        and not row["source_errors"]
        and row["pressure_error"] is None
        and bool(row["pressure_waited_for_all_sources"])
        and float(row["post_source_delay_ms"]) >= p4l.SOURCE_READY_DELAY_MS
        and bool(row["pressure_completed"])
        and row["tool_release_reason"]
        in {"action_window_elapsed", "pressure_completed"}
        and 0.0
        <= float(row["tool_release_after_pressure_invoke_ms"])
        <= p4l.ACTION_RELEASE_DELAY_MS + RELEASE_JITTER_TOLERANCE_MS
        and int(row["held_tool_result_count"]) == len(p4l.HELD_TOOL_PATTERNS)
        and row["held_tool_patterns"] == sorted(p4l.HELD_TOOL_PATTERNS)
        and bool(row["held_tools_released"])
        and bool(row["held_tools_returned_after_release"])
        and int(row["continuation_transport_wait_count"]) == len(p4l.CONTINUATION_ROLES)
        and row["continuation_transport_roles"]
        == sorted(_role_name(role) for role in p4l.CONTINUATION_ROLES)
        and bool(row["continuations_enter_after_pressure"])
        for row in barriers
    )


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    with _patched_p4l():
        decision = _BASE_EVALUATE(summary, sessions, environment)
    barriers = summary["barriers"]
    integrity = decision["integrity_checks"]
    integrity["barriers_complete"] = _barriers_complete(barriers)
    integrity["source_cohort_synchronized"] = len(
        barriers
    ) == p4l.EXPECTED_SESSIONS and all(
        bool(row.get("p4m_source_cohort_validated"))
        and row.get("p4m_source_completion_spread_ms") is not None
        and float(row["p4m_source_completion_spread_ms"])
        <= SOURCE_COMPLETION_SPREAD_MAX_MS
        for row in barriers
    )
    integrity["continuation_scheduler_order_exact"] = len(
        barriers
    ) == p4l.EXPECTED_SESSIONS and all(
        tuple(row.get("p4m_continuation_started_roles", ()))
        == EXPECTED_CONTINUATION_ORDER
        and tuple(row.get("p4m_continuation_completed_roles", ()))
        == EXPECTED_CONTINUATION_ORDER
        for row in barriers
    )
    cells = summary["cells"]
    integrity["no_unintended_physical_expiry_before_classification"] = (
        int(
            cells[p4l.LEGACY_ARM]["event_time"][
                "physical_expiry_before_classification_edges"
            ]
        )
        == p4l.REPEATS
        and int(
            cells[p4l.VALUE_ARM]["event_time"][
                "physical_expiry_before_classification_edges"
            ]
        )
        == 0
    )
    integrity_passed = all(bool(value) for value in integrity.values())
    signal = decision["signal_checks"]
    mechanism_passed = bool(decision["mechanism_signal_passed"])
    performance_passed = bool(decision["performance_signal_passed"])
    if not integrity_passed:
        status = "HOLD_P4M_RUNTIME_INTEGRITY"
    elif not bool(signal["collision_action_every_session"]):
        status = "HOLD_P4M_PARTIAL_COLLISION_EXPOSURE"
    elif not bool(signal["collision_shape_exact"]):
        status = "HOLD_P4M_COLLISION_SHAPE"
    elif not bool(signal["value_executes_lowest_ttl_victim"]):
        status = "NO_GO_P4M_VALUE_SELECTION"
    elif not mechanism_passed:
        status = "HOLD_P4M_MECHANISM_OR_COMPUTE"
    elif not performance_passed:
        status = "HOLD_P4M_PERFORMANCE_GUARDRAIL"
    else:
        status = "GO_P4M_SYNCHRONIZED_COLLISION"
    decision.update(
        {
            "status": status,
            "integrity_passed": integrity_passed,
            "worth_continuing": status == "GO_P4M_SYNCHRONIZED_COLLISION",
            "paper_performance_claim_allowed": False,
            "next_gate": (
                "P4N_NATURAL_PRESSURE_REPLICATION"
                if status == "GO_P4M_SYNCHRONIZED_COLLISION"
                else "P4M_PROTOCOL_DIAGNOSIS"
            ),
        }
    )
    return decision


def _rewrite_formal_artifacts(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    resolved_path = run_dir / "config/resolved.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    resolved["grandparent_p4k"] = {
        "run_id": resolved.pop("parent_run_id"),
        "result_sha256": resolved.pop("parent_result_sha256"),
        "manifest_sha256": resolved.pop("parent_manifest_sha256"),
        "source_manifest_sha256": resolved.pop("parent_source_manifest_sha256"),
    }
    resolved.update(
        {
            "parent_run_id": P4L_RUN_ID,
            "parent_result_sha256": P4L_RESULT_SHA256,
            "parent_manifest_sha256": P4L_MANIFEST_SHA256,
            "parent_source_manifest_sha256": P4L_SOURCE_MANIFEST_SHA256,
            "parent_source_drift": _parent_source_drift(),
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    resolved["mechanism"].update(
        {
            "engine_blocks": ENGINE_BLOCKS,
            "source_completion_spread_ms_max": SOURCE_COMPLETION_SPREAD_MAX_MS,
            "continuation_scheduler_order": list(EXPECTED_CONTINUATION_ORDER),
            "continuation_scheduler_serial_completion": True,
            "physical_ingress_grace_ms": PHYSICAL_INGRESS_GRACE_MS,
        }
    )
    p4l.p4h._write_json(resolved_path, resolved)

    result.update(
        {
            "schema_version": "ml_ttl_p4m_synchronized_collision_canary_result_v1",
            "experiment_id": "p4m_synchronized_collision_canary",
            "parent_run_id": P4L_RUN_ID,
            "parent_result_sha256": P4L_RESULT_SHA256,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    p4l.p4h._write_json(run_dir / "summary/result.json", result)
    p4l.p4h._write_json(run_dir / "summary/decision.json", result["decision"])
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = p4l.p4b._sha256(artifact)
    p4l.p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    return result


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    with _patched_p4l():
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
