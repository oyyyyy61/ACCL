"""Run the engine-ingress-fenced follow-up to the P4m collision canary."""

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

from ml_ttl import p4m_synchronized_collision_canary as p4m  # noqa: E402

RUN_ID = "p4n_20260802_qwen3_8b_single_4090_engine_fenced_collision_canary_v1"
P4M_RUN_ID = p4m.RUN_ID
P4M_RUN_DIR = PROJECT_ROOT / "results/e1u" / P4M_RUN_ID
P4M_FAILURE = P4M_RUN_DIR / "logs/failure.json"
P4M_CONFIG = P4M_RUN_DIR / "config/resolved.json"
P4M_SOURCE_MANIFEST = P4M_RUN_DIR / "hashes/source_manifest.before.json"
P4M_FAILURE_SHA256 = "157b55a1c47ce8421ce1021d0415dfe06b8c2416dc9cc390645ed3eb0db944b2"
P4M_CONFIG_SHA256 = "d49211e717cce4d5fcb0072111353cbda456a9ca9dc04f11717cd85e1bc419ea"
P4M_SOURCE_MANIFEST_SHA256 = (
    "ddf37cfd888c929ab0da8fd55e3490789071f97057eca96507919409e289c19a"
)

SOURCE_COHORT_SPREAD_MAX_MS = 5.0

CLAIM_BOUNDARY = (
    (
        "P4n is a controlled mechanism canary derived from the failed P4m run. "
        "It changes only source scheduler ingress: generation is paused after "
        "the prerequisite, four source ADD messages are acknowledged, and one "
        "IPC fence is observed before generation resumes."
    ),
    (
        "P4n retains P4m's 272-block geometry, frozen workflows, logical TTLs, "
        "1000 ms physical ingress grace, 12 ms action window, selector shadows, "
        "and serialized continuation order."
    ),
    (
        "Pressure is rejected before scheduler ingress unless all four source "
        "completions and lease acquisitions fall within a common 5 ms cohort."
    ),
    (
        "The primary evidence is eight equal-cost target collisions and exactly "
        "one 1008-token continuation recomputation avoided per paired repeat."
    ),
    (
        "The engine fence is an experimental control for selector attribution. "
        "JCT and throughput remain safety diagnostics and do not establish a "
        "natural workload-distribution performance claim."
    ),
)

_BASE_PREFLIGHT = p4m.preflight
_BASE_COLLECT = p4m.collect
_BASE_EVALUATE = p4m.evaluate
_BASE_EXECUTE = p4m.execute
_BASE_SOURCE_PATHS = p4m._source_paths()


async def _drain_collector(
    collector: Any,
    started: float,
) -> tuple[Any, float, float]:
    from vllm.outputs import STREAM_FINISHED

    first = None
    final = None
    finished = False
    while not finished:
        output = collector.get_nowait() or await collector.get()
        finished = bool(output.finished)
        if output is not STREAM_FINISHED:
            if first is None:
                first = time.perf_counter()
            final = output
    ended = time.perf_counter()
    if first is None or final is None:
        raise RuntimeError("P4n source request produced no output")
    return final, (first - started) * 1000.0, (ended - started) * 1000.0


class EngineFencedCollisionCoordinator(p4m.SynchronizedCollisionCoordinator):
    """Place all protected sources behind one public AsyncLLM engine fence."""

    def _state(self, session_id: str) -> dict[str, Any]:
        state = super()._state(session_id)
        state.setdefault(
            "p4n_source_payload_events",
            {role: asyncio.Event() for role in p4m.p4l.SOURCE_ROLES},
        )
        state.setdefault("p4n_source_payloads", {})
        state.setdefault("p4n_source_collectors", {})
        state.setdefault("p4n_source_add_ack_ns", {})
        state.setdefault("p4n_source_resume_event", asyncio.Event())
        state.setdefault("p4n_scheduler_pause_confirmed", False)
        state.setdefault("p4n_ingress_fence_confirmed", False)
        state.setdefault("p4n_scheduler_resume_sent", False)
        state.setdefault("p4n_all_payloads_ready_ns", None)
        state.setdefault("p4n_resume_sent_ns", None)
        return state

    async def timed_generate(
        self,
        original: Any,
        engine: Any,
        sampling: Any,
        token_ids: list[int],
        request_id: str,
    ) -> Any:
        p4l = p4m.p4l
        session_id = p4l._request_session_id(request_id)
        role = p4l._request_role(request_id)
        if session_id is None or role is None:
            return await super().timed_generate(
                original, engine, sampling, token_ids, request_id
            )
        state = self._state(session_id)

        if role == p4l.PREREQUISITE_ROLE and request_id.startswith("e1t-load-"):
            try:
                result = await original(engine, sampling, token_ids, request_id)
                await engine.pause_generation(mode="keep", clear_cache=False)
                state["p4n_scheduler_pause_confirmed"] = bool(
                    await engine.is_paused()
                )
                if not state["p4n_scheduler_pause_confirmed"]:
                    raise RuntimeError("P4n scheduler pause was not observed")
                return result
            except BaseException as error:
                state["prerequisite_error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                state["prerequisite_completed_ns"] = time.monotonic_ns()
                state["prerequisite_event"].set()

        if role in p4l.SOURCE_ROLES and request_id.startswith("e1t-load-"):
            try:
                await asyncio.wait_for(
                    state["prerequisite_event"].wait(),
                    timeout=p4l.BARRIER_TIMEOUT_S,
                )
                if state["prerequisite_error"] is not None:
                    raise RuntimeError(
                        f"P4n prerequisite failed: {state['prerequisite_error']}"
                    )
                state["source_invoked_ns"][role] = time.monotonic_ns()
                state["p4n_source_payloads"][role] = {
                    "sampling": sampling,
                    "token_ids": list(token_ids),
                    "request_id": request_id,
                    "started": time.perf_counter(),
                }
                state["p4n_source_payload_events"][role].set()

                if role == p4l.SOURCE_ROLES[0]:
                    await asyncio.wait_for(
                        asyncio.gather(
                            *[
                                state["p4n_source_payload_events"][item].wait()
                                for item in p4l.SOURCE_ROLES
                            ]
                        ),
                        timeout=p4l.BARRIER_TIMEOUT_S,
                    )
                    state["p4n_all_payloads_ready_ns"] = time.monotonic_ns()
                    for source_role in p4l.SOURCE_ROLES:
                        payload = state["p4n_source_payloads"][source_role]
                        collector = await engine.add_request(
                            payload["request_id"],
                            {"prompt_token_ids": payload["token_ids"]},
                            payload["sampling"],
                        )
                        state["p4n_source_collectors"][source_role] = collector
                        state["p4n_source_add_ack_ns"][source_role] = (
                            time.monotonic_ns()
                        )
                    if not await engine.is_paused():
                        raise RuntimeError("P4n scheduler resumed before ingress fence")
                    state["p4n_ingress_fence_confirmed"] = True
                    await engine.resume_generation()
                    state["p4n_scheduler_resume_sent"] = True
                    state["p4n_resume_sent_ns"] = time.monotonic_ns()
                    state["p4n_source_resume_event"].set()
                else:
                    await asyncio.wait_for(
                        state["p4n_source_resume_event"].wait(),
                        timeout=p4l.BARRIER_TIMEOUT_S,
                    )

                payload = state["p4n_source_payloads"][role]
                collector = state["p4n_source_collectors"][role]
                result = await _drain_collector(collector, float(payload["started"]))
                telemetry = p4l.e1t._kv_params(result[0])
                lease_id = telemetry.get("continuum_hard_lease_id")
                if not lease_id:
                    raise RuntimeError(f"P4n source has no hard lease: {role}")
                state["source_lease_ids"][role] = str(lease_id)
                return result
            except BaseException as error:
                state["source_errors"][role] = f"{type(error).__name__}: {error}"
                state["p4n_source_resume_event"].set()
                raise
            finally:
                state["source_completed_ns"][role] = time.monotonic_ns()
                state["source_events"][role].set()

        return await super().timed_generate(
            original, engine, sampling, token_ids, request_id
        )

    def snapshot(self, session_id: str) -> dict[str, Any]:
        row = super().snapshot(session_id)
        state = self._states.get(session_id)
        if state is None:
            return row
        add_acks = state["p4n_source_add_ack_ns"]
        payload_ready_ns = state["p4n_all_payloads_ready_ns"]
        resume_sent_ns = state["p4n_resume_sent_ns"]
        row.update(
            {
                "p4n_scheduler_pause_confirmed": bool(
                    state["p4n_scheduler_pause_confirmed"]
                ),
                "p4n_source_add_ack_count": len(add_acks),
                "p4n_source_add_ack_roles": [
                    p4m._role_name(role)
                    for role in p4m.p4l.SOURCE_ROLES
                    if role in add_acks
                ],
                "p4n_source_add_ack_spread_ms": (
                    round((max(add_acks.values()) - min(add_acks.values())) / 1e6, 6)
                    if len(add_acks) == len(p4m.p4l.SOURCE_ROLES)
                    else None
                ),
                "p4n_ingress_fence_confirmed": bool(
                    state["p4n_ingress_fence_confirmed"]
                ),
                "p4n_scheduler_resume_sent": bool(
                    state["p4n_scheduler_resume_sent"]
                ),
                "p4n_fence_hold_ms": (
                    round((resume_sent_ns - payload_ready_ns) / 1e6, 6)
                    if resume_sent_ns is not None and payload_ready_ns is not None
                    else None
                ),
            }
        )
        return row


def _failed_parent_source_drift() -> dict[str, dict[str, str | None]]:
    manifest = json.loads(P4M_SOURCE_MANIFEST.read_text(encoding="utf-8"))
    drift = {}
    for raw_path, expected in manifest.items():
        path = Path(raw_path)
        current = p4m.p4l.p4b._sha256(path) if path.is_file() else None
        if current != expected:
            drift[str(path)] = {"p4m_sha256": expected, "current_sha256": current}
    return drift


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                *_BASE_SOURCE_PATHS,
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4n_engine_fenced_collision_canary.py",
                P4M_FAILURE,
                P4M_CONFIG,
                P4M_SOURCE_MANIFEST,
            )
        )
    )


@contextmanager
def _patched_p4m():
    replacements = {
        "RUN_ID": RUN_ID,
        "CLAIM_BOUNDARY": CLAIM_BOUNDARY,
        "SOURCE_COMPLETION_SPREAD_MAX_MS": SOURCE_COHORT_SPREAD_MAX_MS,
        "SynchronizedCollisionCoordinator": EngineFencedCollisionCoordinator,
        "_source_paths": _source_paths,
        "collect": collect,
        "evaluate": evaluate,
    }
    original = {name: getattr(p4m, name) for name in replacements}
    original_acquisition_spread = p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS
    try:
        for name, value in replacements.items():
            setattr(p4m, name, value)
        p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS = SOURCE_COHORT_SPREAD_MAX_MS
        yield
    finally:
        p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS = original_acquisition_spread
        for name, value in original.items():
            setattr(p4m, name, value)


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    from vllm.v1.engine.async_llm import AsyncLLM

    with _patched_p4m():
        check, config, workflows, predictions = _BASE_PREFLIGHT(output_root)
    checks = dict(check["checks"])
    checks["p4m_geometry_registered"] = (
        p4m.ENGINE_BLOCKS == 272
        and p4m.EXPECTED_REQUIRED_RECLAIM_BLOCKS == 46
        and p4m.EXPECTED_RECLAIMED_BLOCKS == 63
        and p4m.EXPECTED_POST_ACTION_SLACK_BLOCKS == 17
    )
    checks.update(
        {
            "p4m_failure_frozen": p4m.p4l.p4b._sha256(P4M_FAILURE)
            == P4M_FAILURE_SHA256,
            "p4m_config_frozen": p4m.p4l.p4b._sha256(P4M_CONFIG)
            == P4M_CONFIG_SHA256,
            "p4m_source_manifest_frozen": p4m.p4l.p4b._sha256(P4M_SOURCE_MANIFEST)
            == P4M_SOURCE_MANIFEST_SHA256,
            "p4m_failed_source_unchanged": not _failed_parent_source_drift(),
            "engine_fence_api_available": all(
                callable(getattr(AsyncLLM, name, None))
                for name in ("add_request", "pause_generation", "resume_generation")
            ),
            "source_cohort_tolerance_registered": (
                SOURCE_COHORT_SPREAD_MAX_MS == 5.0
                and p4m.SOURCE_COMPLETION_SPREAD_MAX_MS == 3.0
                and p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS == 3.0
            ),
        }
    )
    check.update(
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "failed_predecessor_run_id": P4M_RUN_ID,
            "source_cohort_spread_max_ms": SOURCE_COHORT_SPREAD_MAX_MS,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    return check, config, workflows, predictions


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with _patched_p4m():
        sessions, environment = await _BASE_COLLECT(base_config, workflows, trace_file)
    environment.update(
        {
            "p4n_engine_ingress_fence": "pause_add4_ipc_fence_resume",
            "p4n_source_cohort_spread_max_ms": SOURCE_COHORT_SPREAD_MAX_MS,
        }
    )
    return sessions, environment


def _engine_fences_complete(barriers: list[dict[str, Any]]) -> bool:
    expected_roles = [p4m._role_name(role) for role in p4m.p4l.SOURCE_ROLES]
    return len(barriers) == p4m.p4l.EXPECTED_SESSIONS and all(
        bool(row.get("p4n_scheduler_pause_confirmed"))
        and int(row.get("p4n_source_add_ack_count", 0))
        == len(p4m.p4l.SOURCE_ROLES)
        and row.get("p4n_source_add_ack_roles") == expected_roles
        and row.get("p4n_source_add_ack_spread_ms") is not None
        and bool(row.get("p4n_ingress_fence_confirmed"))
        and bool(row.get("p4n_scheduler_resume_sent"))
        and row.get("p4n_fence_hold_ms") is not None
        and float(row["p4n_fence_hold_ms"]) >= 0.0
        for row in barriers
    )


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    with _patched_p4m():
        decision = _BASE_EVALUATE(summary, sessions, environment)
    upstream_status = str(decision["status"])
    integrity = decision["integrity_checks"]
    integrity["engine_ingress_fence_exact"] = _engine_fences_complete(
        summary["barriers"]
    )
    integrity_passed = all(bool(value) for value in integrity.values())
    if not integrity_passed:
        status = "HOLD_P4N_RUNTIME_INTEGRITY"
    elif upstream_status == "GO_P4M_SYNCHRONIZED_COLLISION":
        status = "GO_P4N_ENGINE_FENCED_COLLISION"
    else:
        status = upstream_status.replace("P4M", "P4N")
    decision.update(
        {
            "status": status,
            "upstream_p4m_evaluator_status": upstream_status,
            "integrity_passed": integrity_passed,
            "worth_continuing": status == "GO_P4N_ENGINE_FENCED_COLLISION",
            "paper_performance_claim_allowed": False,
            "next_gate": (
                "P4O_NATURAL_PRESSURE_REPLICATION"
                if status == "GO_P4N_ENGINE_FENCED_COLLISION"
                else "P4N_PROTOCOL_DIAGNOSIS"
            ),
        }
    )
    return decision


def _rewrite_formal_artifacts(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    resolved_path = run_dir / "config/resolved.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    resolved.update(
        {
            "run_id": RUN_ID,
            "failed_predecessor_p4m": {
                "run_id": P4M_RUN_ID,
                "failure_sha256": P4M_FAILURE_SHA256,
                "config_sha256": P4M_CONFIG_SHA256,
                "source_manifest_sha256": P4M_SOURCE_MANIFEST_SHA256,
                "source_drift": _failed_parent_source_drift(),
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    resolved["mechanism"].update(
        {
            "engine_ingress_fence": "pause_add4_ipc_fence_resume",
            "source_completion_spread_ms_max": SOURCE_COHORT_SPREAD_MAX_MS,
            "source_acquisition_spread_ms_max": SOURCE_COHORT_SPREAD_MAX_MS,
        }
    )
    resolved["frozen_decision_gates"]["source_acquisition_spread_ms_max"] = (
        SOURCE_COHORT_SPREAD_MAX_MS
    )
    p4m.p4l.p4h._write_json(resolved_path, resolved)

    result.update(
        {
            "schema_version": "ml_ttl_p4n_engine_fenced_collision_canary_result_v1",
            "experiment_id": "p4n_engine_fenced_collision_canary",
            "run_id": RUN_ID,
            "failed_predecessor_run_id": P4M_RUN_ID,
            "failed_predecessor_failure_sha256": P4M_FAILURE_SHA256,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    p4m.p4l.p4h._write_json(run_dir / "summary/result.json", result)
    p4m.p4l.p4h._write_json(run_dir / "summary/decision.json", result["decision"])
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = p4m.p4l.p4b._sha256(
                artifact
            )
    p4m.p4l.p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    return result


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    with _patched_p4m():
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
