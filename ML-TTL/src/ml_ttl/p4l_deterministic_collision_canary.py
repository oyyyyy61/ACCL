"""Run a deterministic real-workflow collision canary for the TTL tie-break."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shlex
import sys
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
VLLM_ROOT = WORKSPACE_ROOT / "third_party/vllm"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import e1t_online_load_canary as e1t  # noqa: E402
from ml_ttl import p4b_factorized_headroom as p4b  # noqa: E402
from ml_ttl import p4e_event_time_selective_canary as p4e  # noqa: E402
from ml_ttl import p4h_fresh_three_load_continuum as p4h  # noqa: E402
from ml_ttl import p4k_value_tiebreak_canary as p4k  # noqa: E402

RUN_ID = "p4l_20260802_qwen3_8b_single_4090_deterministic_collision_canary_v1"
P4K_RUN_DIR = (
    PROJECT_ROOT
    / "results/e1u/p4k_20260802_qwen3_8b_single_4090_value_tiebreak_canary_v1"
)
P4K_RESULT = P4K_RUN_DIR / "summary/result.json"
P4K_MANIFEST = P4K_RUN_DIR / "hashes/manifest.json"
P4K_SOURCE_MANIFEST = P4K_RUN_DIR / "hashes/source_manifest.after.json"
P4K_RESULT_SHA256 = "a206ba3f50fc924147536bb1adf613de511ad13d0c26c8f57377ca27e2e65221"
P4K_MANIFEST_SHA256 = "1b251405a04a3810e8f202981af9ccb5a5455dd66a95975c0e29b5181811bece"
P4K_SOURCE_MANIFEST_SHA256 = (
    "d1c48424ce6cea66d44e81efe8d4ba6c23b55da859d51cd5309fa229b18b0c17"
)

LEGACY_ARM = p4k.LEGACY_ARM
VALUE_ARM = p4k.VALUE_ARM
ARMS = (LEGACY_ARM, VALUE_ARM)
ARM_POLICIES = dict(p4k.ARM_POLICIES)
ARM_SUBSET_LIMITS = {arm: 4 for arm in ARMS}
LOAD_LEVELS = ({"name": "collision_1ms", "interarrival_ms": 1.0},)
REPEATS = 4
EXPECTED_SESSIONS = len(ARMS) * REPEATS
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 2
EXPECTED_HARD_SOURCES_PER_SESSION = 4
COLLECTION_SEED = 2026080291
SOURCE_READY_DELAY_MS = 2.0
ACTION_RELEASE_DELAY_MS = 12.0
BARRIER_TIMEOUT_S = 30.0
MAX_SOURCE_ACQUISITION_SPREAD_MS = 3.0
EXPECTED_REQUIRED_RECLAIM_BLOCKS = 62
EXPECTED_RECLAIMED_BLOCKS = 63
EXPECTED_POST_ACTION_SLACK_BLOCKS = 1
EXPECTED_CONTINUATION_DELTA_TOKENS = 1008

M_WORKFLOW = "scenario_m::e1h-workflow-0127"
N_WORKFLOW = "scenario_n::e1h-workflow-0059"
TARGET_WORKFLOW_IDS = (M_WORKFLOW, N_WORKFLOW)
PREREQUISITE_ROLE = (M_WORKFLOW, 0)
PRESSURE_ROLE = (N_WORKFLOW, 2)
SOURCE_ROLES = (
    (M_WORKFLOW, 1),
    (M_WORKFLOW, 2),
    (N_WORKFLOW, 0),
    (N_WORKFLOW, 1),
)
CONTINUATION_ROLES = (
    PREREQUISITE_ROLE,
    (M_WORKFLOW, 1),
    (M_WORKFLOW, 2),
    (N_WORKFLOW, 0),
)
EXPECTED_SOURCE_TTLS_MS = {
    (M_WORKFLOW, 1): 20.0,
    (M_WORKFLOW, 2): 20.0,
    (N_WORKFLOW, 0): 40.0,
    (N_WORKFLOW, 1): 10.0,
}
HELD_TOOL_PATTERNS = {
    "P4H_M_COMMON_3",
    "P4H_M_SPARSE_1",
    "P4H_N_COMMON_3",
}
TOOL_POST_RELEASE_DELAYS_MS = {
    "P4H_N_COMMON_3": 0.0,
    "P4H_M_COMMON_3": 0.5,
    "P4H_M_SPARSE_1": 0.5,
}
EXPECTED_VALUE_VICTIM_SUFFIX = f"-{N_WORKFLOW}-agent-1"
EXPECTED_LEGACY_VICTIM_SUFFIXES = {
    f"-{M_WORKFLOW}-agent-1",
    f"-{M_WORKFLOW}-agent-2",
}

CLAIM_BOUNDARY = (
    (
        "P4l is a trace-anchored deterministic mechanism canary using two real "
        "frozen workflows under a 256-block cache overcommit."
    ),
    (
        "A common client-side barrier makes four protected 1024-token sources "
        "visible before the real N-0059 agent-2 pressure load."
    ),
    (
        "The unprotected M-0127 agent-0 load completes before four protected "
        "sources enter together; their tools use a common action-release window."
    ),
    (
        "Every child submit must be observed after the pressure action and before "
        "its logical event-time deadline or the canary is held."
    ),
    (
        "After client submission, a common transport gate delays child scheduler "
        "ingress until the pressure load completes; the 250 ms ingress grace is frozen."
    ),
    (
        "The only scheduler intervention is selective_episode_v2 versus "
        "selective_episode_v3; both arms compute both selector shadows."
    ),
    (
        "The primary evidence is equal-cost victim divergence and continuation "
        "recomputation. JCT and throughput are safety diagnostics in this canary."
    ),
    (
        "The primary independent units are four paired session blocks. A pass "
        "does not establish a paper-level workload-distribution performance claim."
    ),
)


def arm_order(_load_index: int, repeat_index: int) -> tuple[str, ...]:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4l matrix")
    return ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))


def workflow_order(
    workflows: list[dict[str, Any]],
    _load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4l matrix")
    lookup = {str(row["workflow_id"]): row for row in workflows}
    if set(lookup) != set(TARGET_WORKFLOW_IDS):
        raise ValueError("P4l workflow population drifted")
    return [lookup[workflow_id] for workflow_id in TARGET_WORKFLOW_IDS]


def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
    if arm not in ARMS:
        raise ValueError(f"unsupported P4l arm: {arm}")
    return [float(value) for value in spec["gated_conditional_ttls_ms"]]


def _request_session_id(request_id: str) -> str | None:
    for request_kind in ("load", "continue"):
        prefix = f"e1t-{request_kind}-"
        if request_id.startswith(prefix) and "-scenario_" in request_id:
            return request_id[len(prefix) :].split("-scenario_", 1)[0]
    return None


def _request_role(request_id: str) -> tuple[str, int] | None:
    for workflow_id, agent_index in (
        PREREQUISITE_ROLE,
        *SOURCE_ROLES,
        PRESSURE_ROLE,
    ):
        marker = f"-{workflow_id}-a{agent_index}-"
        if marker in request_id:
            return workflow_id, agent_index
    return None


class CollisionCoordinator:
    """Coordinate source visibility, pressure admission, and tool release."""

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}
        self._current_session_id: str | None = None
        self._lock = threading.Lock()

    def _state(self, session_id: str) -> dict[str, Any]:
        state = self._states.get(session_id)
        if state is None:
            state = {
                "session_id": session_id,
                "prerequisite_event": asyncio.Event(),
                "prerequisite_completed_ns": None,
                "prerequisite_error": None,
                "source_events": {role: asyncio.Event() for role in SOURCE_ROLES},
                "source_invoked_ns": {},
                "source_completed_ns": {},
                "source_lease_ids": {},
                "source_errors": {},
                "pressure_gate_started_ns": None,
                "pressure_invoked_ns": None,
                "pressure_completed_ns": None,
                "pressure_error": None,
                "pressure_complete_event": asyncio.Event(),
                "tool_release": threading.Event(),
                "tool_release_ns": None,
                "tool_release_reason": None,
                "tool_waits": [],
                "continuation_transport_waits": [],
            }
            self._states[session_id] = state
        self._current_session_id = session_id
        return state

    async def timed_generate(
        self,
        original: Callable[..., Awaitable[Any]],
        engine: Any,
        sampling: Any,
        token_ids: list[int],
        request_id: str,
    ) -> Any:
        session_id = _request_session_id(request_id)
        role = _request_role(request_id)
        if session_id is None or role is None:
            return await original(engine, sampling, token_ids, request_id)
        state = self._state(session_id)
        if role == PREREQUISITE_ROLE and request_id.startswith("e1t-load-"):
            try:
                return await original(engine, sampling, token_ids, request_id)
            except BaseException as error:
                state["prerequisite_error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                state["prerequisite_completed_ns"] = time.monotonic_ns()
                state["prerequisite_event"].set()
        if role in SOURCE_ROLES and request_id.startswith("e1t-load-"):
            try:
                await asyncio.wait_for(
                    state["prerequisite_event"].wait(),
                    timeout=BARRIER_TIMEOUT_S,
                )
                if state["prerequisite_error"] is not None:
                    raise RuntimeError(
                        f"P4l prerequisite failed: {state['prerequisite_error']}"
                    )
                state["source_invoked_ns"][role] = time.monotonic_ns()
                result = await original(engine, sampling, token_ids, request_id)
                telemetry = e1t._kv_params(result[0])
                lease_id = telemetry.get("continuum_hard_lease_id")
                if not lease_id:
                    raise RuntimeError(f"P4l source has no hard lease: {role}")
                state["source_lease_ids"][role] = str(lease_id)
                return result
            except BaseException as error:
                state["source_errors"][role] = f"{type(error).__name__}: {error}"
                raise
            finally:
                state["source_completed_ns"][role] = time.monotonic_ns()
                state["source_events"][role].set()
        if role == PRESSURE_ROLE and request_id.startswith("e1t-load-"):
            state["pressure_gate_started_ns"] = time.monotonic_ns()
            pressure_task: asyncio.Task[Any] | None = None
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *[state["source_events"][item].wait() for item in SOURCE_ROLES]
                    ),
                    timeout=BARRIER_TIMEOUT_S,
                )
                if state["source_errors"]:
                    raise RuntimeError(f"P4l source failures: {state['source_errors']}")
                missing = set(SOURCE_ROLES) - set(state["source_lease_ids"])
                if missing:
                    raise RuntimeError(f"P4l missing source leases: {sorted(missing)}")
                last_source_ns = max(state["source_completed_ns"].values())
                delay_s = max(
                    0.0,
                    (
                        last_source_ns
                        + int(SOURCE_READY_DELAY_MS * 1_000_000)
                        - time.monotonic_ns()
                    )
                    / 1e9,
                )
                if delay_s:
                    await asyncio.sleep(delay_s)
                state["pressure_invoked_ns"] = time.monotonic_ns()
                pressure_task = asyncio.create_task(
                    original(engine, sampling, token_ids, request_id)
                )
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(pressure_task),
                        timeout=ACTION_RELEASE_DELAY_MS / 1000.0,
                    )
                    state["tool_release_reason"] = "pressure_completed"
                except TimeoutError:
                    state["tool_release_reason"] = "action_window_elapsed"
                    state["tool_release_ns"] = time.monotonic_ns()
                    state["tool_release"].set()
                    result = await pressure_task
                return result
            except BaseException as error:
                state["pressure_error"] = f"{type(error).__name__}: {error}"
                if pressure_task is not None and not pressure_task.done():
                    pressure_task.cancel()
                    await asyncio.gather(pressure_task, return_exceptions=True)
                raise
            finally:
                state["pressure_completed_ns"] = time.monotonic_ns()
                state["pressure_complete_event"].set()
                if state["tool_release_ns"] is None:
                    state["tool_release_ns"] = time.monotonic_ns()
                state["tool_release"].set()
        if role in CONTINUATION_ROLES and request_id.startswith("e1t-continue-"):
            wait_started_ns = time.monotonic_ns()
            await asyncio.wait_for(
                state["pressure_complete_event"].wait(),
                timeout=BARRIER_TIMEOUT_S,
            )
            wait_finished_ns = time.monotonic_ns()
            state["continuation_transport_waits"].append(
                {
                    "role": f"{role[0]}|a{role[1]}",
                    "wait_started_ns": wait_started_ns,
                    "wait_finished_ns": wait_finished_ns,
                }
            )
            return await original(engine, sampling, token_ids, request_id)
        return await original(engine, sampling, token_ids, request_id)

    def run_search(
        self,
        original: Callable[..., dict[str, Any]],
        executable: str,
        targets: list[str],
        query_pattern: str,
        threads: int,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        result = original(
            executable,
            targets,
            query_pattern,
            threads,
            timeout_seconds,
        )
        if query_pattern not in HELD_TOOL_PATTERNS:
            return result
        with self._lock:
            session_id = self._current_session_id
            state = self._states.get(session_id or "")
        if state is None:
            raise RuntimeError("P4l held tool has no active session barrier")
        wait_started_ns = time.monotonic_ns()
        released = state["tool_release"].wait(timeout=BARRIER_TIMEOUT_S)
        if released:
            post_release_delay_ms = TOOL_POST_RELEASE_DELAYS_MS[query_pattern]
            if post_release_delay_ms > 0.0:
                time.sleep(post_release_delay_ms / 1000.0)
        wait_finished_ns = time.monotonic_ns()
        with self._lock:
            state["tool_waits"].append(
                {
                    "query_pattern": query_pattern,
                    "wait_started_ns": wait_started_ns,
                    "wait_finished_ns": wait_finished_ns,
                    "released": released,
                    "post_release_delay_ms": TOOL_POST_RELEASE_DELAYS_MS[query_pattern],
                }
            )
        if not released:
            raise TimeoutError(f"P4l tool release timed out: {query_pattern}")
        return result

    def snapshot(self, session_id: str) -> dict[str, Any]:
        state = self._states.get(session_id)
        if state is None:
            return {"session_id": session_id, "present": False}
        completed = state["source_completed_ns"]
        invoked = state["source_invoked_ns"]
        pressure_invoked_ns = state["pressure_invoked_ns"]
        pressure_completed_ns = state["pressure_completed_ns"]
        last_source_ns = max(completed.values()) if completed else None
        waits = list(state["tool_waits"])
        transport_waits = list(state["continuation_transport_waits"])
        return {
            "session_id": session_id,
            "present": True,
            "prerequisite_completed": state["prerequisite_completed_ns"] is not None,
            "prerequisite_error": state["prerequisite_error"],
            "source_role_count": len(completed),
            "source_lease_count": len(state["source_lease_ids"]),
            "source_lease_ids": {
                f"{role[0]}|a{role[1]}": lease_id
                for role, lease_id in sorted(state["source_lease_ids"].items())
            },
            "source_errors": {
                f"{role[0]}|a{role[1]}": value
                for role, value in sorted(state["source_errors"].items())
            },
            "source_invoke_spread_ms": (
                round(
                    (max(invoked.values()) - min(invoked.values())) / 1_000_000.0,
                    6,
                )
                if len(invoked) == len(SOURCE_ROLES)
                else None
            ),
            "source_completion_spread_ms": (
                round(
                    (max(completed.values()) - min(completed.values())) / 1_000_000.0,
                    6,
                )
                if len(completed) == len(SOURCE_ROLES)
                else None
            ),
            "pressure_error": state["pressure_error"],
            "pressure_waited_for_all_sources": (
                pressure_invoked_ns is not None
                and len(completed) == len(SOURCE_ROLES)
                and all(value <= pressure_invoked_ns for value in completed.values())
            ),
            "post_source_delay_ms": (
                round((pressure_invoked_ns - last_source_ns) / 1_000_000.0, 6)
                if pressure_invoked_ns is not None and last_source_ns is not None
                else None
            ),
            "pressure_gate_wait_ms": (
                round(
                    (pressure_invoked_ns - state["pressure_gate_started_ns"])
                    / 1_000_000.0,
                    6,
                )
                if pressure_invoked_ns is not None
                and state["pressure_gate_started_ns"] is not None
                else None
            ),
            "pressure_completed": pressure_completed_ns is not None,
            "pressure_completed_mono_s": (
                pressure_completed_ns / 1_000_000_000.0
                if pressure_completed_ns is not None
                else None
            ),
            "tool_release_reason": state["tool_release_reason"],
            "tool_release_after_pressure_invoke_ms": (
                round(
                    (state["tool_release_ns"] - pressure_invoked_ns) / 1_000_000.0,
                    6,
                )
                if state["tool_release_ns"] is not None
                and pressure_invoked_ns is not None
                else None
            ),
            "held_tool_result_count": len(waits),
            "held_tool_patterns": sorted(str(row["query_pattern"]) for row in waits),
            "held_tools_released": all(bool(row["released"]) for row in waits),
            "held_tools_returned_after_release": (
                state["tool_release_ns"] is not None
                and len(waits) == len(HELD_TOOL_PATTERNS)
                and all(
                    int(row["wait_finished_ns"]) >= state["tool_release_ns"]
                    for row in waits
                )
            ),
            "continuation_transport_wait_count": len(transport_waits),
            "continuation_transport_roles": sorted(
                str(row["role"]) for row in transport_waits
            ),
            "continuations_enter_after_pressure": (
                pressure_completed_ns is not None
                and len(transport_waits) == len(CONTINUATION_ROLES)
                and all(
                    int(row["wait_finished_ns"]) >= pressure_completed_ns
                    for row in transport_waits
                )
            ),
        }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_valid(run_dir: Path, manifest_path: Path) -> bool:
    manifest = _read_json(manifest_path)
    return len(manifest) == 11 and all(
        (run_dir / relative_path).is_file()
        and p4b._sha256(run_dir / relative_path) == digest
        for relative_path, digest in manifest.items()
    )


def _parent_source_drift() -> dict[str, dict[str, str | None]]:
    manifest = _read_json(P4K_SOURCE_MANIFEST)
    drift: dict[str, dict[str, str | None]] = {}
    for raw_path, expected in manifest.items():
        path = Path(raw_path)
        current = p4b._sha256(path) if path.is_file() else None
        if current != expected:
            drift[str(path)] = {"parent_sha256": expected, "current_sha256": current}
    return drift


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4l_deterministic_collision_canary.py",
                P4K_RESULT,
                P4K_MANIFEST,
                P4K_SOURCE_MANIFEST,
                *p4k._source_paths(),
            )
        )
    )


def selected_workflows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions, event_denominator = p4h.frozen_gate_population()
    if event_denominator != 1944:
        raise RuntimeError("P4l event denominator drifted")
    population = p4h.select_workflows(p4h.prospective_config(), predictions)
    lookup = {str(row["workflow_id"]): row for row in population}
    return [copy.deepcopy(lookup[item]) for item in TARGET_WORKFLOW_IDS], predictions


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    import vllm

    config = p4h.prospective_config()
    workflows, predictions = selected_workflows()
    parent = _read_json(P4K_RESULT)
    expected_vllm = (VLLM_ROOT / "vllm/__init__.py").resolve()
    ttl_map = {
        (str(spec["workflow_id"]), agent): float(value)
        for spec in workflows
        for agent, value in enumerate(spec["gated_conditional_ttls_ms"])
    }
    workflow_map = {str(spec["workflow_id"]): spec for spec in workflows}
    source_paths = _source_paths()
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "runtime_vllm_matches": Path(vllm.__file__).resolve() == expected_vllm,
        "p4k_result_frozen": p4b._sha256(P4K_RESULT) == P4K_RESULT_SHA256,
        "p4k_manifest_frozen": p4b._sha256(P4K_MANIFEST) == P4K_MANIFEST_SHA256,
        "p4k_source_manifest_frozen": (
            p4b._sha256(P4K_SOURCE_MANIFEST) == P4K_SOURCE_MANIFEST_SHA256
        ),
        "p4k_artifacts_valid": _manifest_valid(P4K_RUN_DIR, P4K_MANIFEST),
        "p4k_integrity_boundary": (
            parent["decision"]["status"] == "INCONCLUSIVE_P4K_NO_TIEBREAK_EXPOSURE"
            and bool(parent["decision"]["integrity_passed"])
            and not bool(parent["decision"]["mechanism_signal_passed"])
        ),
        "parent_source_unchanged": not _parent_source_drift(),
        "p4j_trace_conformance_frozen": bool(p4k._parent_conformance()["passed"]),
        "adapter_v3_available": p4k._adapter_accepts_v3(),
        "target_workflows_exact": tuple(str(row["workflow_id"]) for row in workflows)
        == TARGET_WORKFLOW_IDS,
        "source_ttls_exact": all(
            ttl_map.get(role) == expected
            for role, expected in EXPECTED_SOURCE_TTLS_MS.items()
        ),
        "source_prefixes_exact": all(
            int(
                next(row for row in workflows if row["workflow_id"] == role[0])[
                    "prefix_tokens"
                ][role[1]]
            )
            == 1024
            for role in SOURCE_ROLES
        ),
        "prerequisite_and_pressure_prefixes_exact": all(
            int(workflow_map[role[0]]["prefix_tokens"][role[1]]) == 1024
            for role in (PREREQUISITE_ROLE, PRESSURE_ROLE)
        ),
        "pressure_is_real_unprotected_load": ttl_map.get(PRESSURE_ROLE) == 0.0,
        "workflow_semantics_exact": (
            workflow_map[M_WORKFLOW]["query_patterns"]
            == ["P4H_M_ABSENT_2", "P4H_M_COMMON_3", "P4H_M_SPARSE_1"]
            and workflow_map[M_WORKFLOW]["raw_outcomes"] == ["reuse", "reuse", "reuse"]
            and workflow_map[N_WORKFLOW]["query_patterns"]
            == ["P4H_N_COMMON_3", "P4H_N_SPARSE_1", "P4H_N_ABSENT_2"]
            and workflow_map[N_WORKFLOW]["raw_outcomes"]
            == ["reuse", "terminal", "terminal"]
            and {
                workflow_map[role[0]]["query_patterns"][role[1]]
                for role in SOURCE_ROLES
                if workflow_map[role[0]]["raw_outcomes"][role[1]] == "reuse"
            }
            == HELD_TOOL_PATTERNS
        ),
        "engine_geometry_frozen": (
            int(config["engine"]["num_gpu_blocks_override"]) == 256
            and int(config["engine"]["block_size"]) == 16
            and int(config["engine"]["max_num_seqs"]) == 4
        ),
        "source_manifest_hashable": bool(source_paths)
        and all(
            path.is_file() and len(p4b._sha256(path)) == 64 for path in source_paths
        ),
    }
    return (
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "arms": list(ARMS),
            "load_levels": [dict(row) for row in LOAD_LEVELS],
            "repeats": REPEATS,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "selected_workflow_ids": list(TARGET_WORKFLOW_IDS),
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
        predictions,
    )


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = copy.deepcopy(base_config)
    config["measurement"] = {
        **config["measurement"],
        "arms": list(ARMS),
        "load_levels": [dict(row) for row in LOAD_LEVELS],
        "repeats": REPEATS,
        "expected_sessions": EXPECTED_SESSIONS,
        "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
        "session_timeout_s": 90,
        "seed": COLLECTION_SEED,
    }
    coordinator = CollisionCoordinator()
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_workflow_order = e1t.workflow_order
    original_timed_generate = e1t._timed_generate
    original_run_search = e1t._run_search
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}
    program_orders: dict[str, int] = {}

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter,
        **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        if arm not in ARMS:
            raise ValueError(f"unsupported P4l arm: {arm}")
        if program_id not in program_orders:
            program_orders[program_id] = len(program_orders)
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4l_deterministic_collision_canary",
                "controller_arm": arm,
                "program_order": program_orders[program_id],
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "admission_scope": "all_requests",
                "arrival_process": "prospective_open_loop_with_common_barrier",
                "continuum_v6_mode_enabled": False,
                "physical_ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "hard_admission_policy": ARM_POLICIES[arm],
                "hard_admission_subset_limit": 4,
                "overflow_progress_fallback": True,
                "event_time_enabled": True,
            }
        )
        kwargs.update(
            {
                "program_order": program_orders[program_id],
                "continuum_program_priority_enabled": True,
                "arrival_claim_enabled": False,
                "continuum_v6_mode_enabled": False,
                "hard_admission_enabled": True,
                "hard_admission_policy": ARM_POLICIES[arm],
                "hard_admission_episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "hard_admission_subset_limit": 4,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4l_deterministic_collision_canary",
            }
        )
        logical_ttl = float(kwargs["ttl_ms"])
        if turn_index == 0 and logical_ttl > 0.0:
            protected_program_ttls[program_id] = logical_ttl
        retained_ttl = protected_program_ttls.get(program_id)
        if retained_ttl is not None:
            decision.update(
                {
                    "source_model_ttl_ms": retained_ttl,
                    "physical_source_ttl_ms": p4e.INGRESS_GRACE_MS,
                }
            )
            kwargs.update(
                {
                    "ttl_ms": p4e.INGRESS_GRACE_MS,
                    "ttl_decision": decision,
                    "hard_lease_enabled": True,
                    "hard_lease_arrival_max_ms": p4e.POST_ARRIVAL_CAP_MS,
                    "hard_lease_logical_ttl_ms": retained_ttl,
                    "hard_lease_event_time_enabled": True,
                }
            )
        return original_build(self, **kwargs)

    async def timed_generate(*args: Any, **kwargs: Any) -> Any:
        return await coordinator.timed_generate(
            original_timed_generate, *args, **kwargs
        )

    def run_search(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return coordinator.run_search(original_run_search, *args, **kwargs)

    e1t.ARMS = ARMS
    e1t.ttl_values = ttl_values
    e1t.arm_order = arm_order
    e1t.workflow_order = workflow_order
    e1t._timed_generate = timed_generate
    e1t._run_search = run_search
    CurrentVLLMContinuumAdapter.build_kv_params = build_kv_params
    try:
        sessions, environment = await e1t.collect_gpu_sessions(config, workflows)
    finally:
        CurrentVLLMContinuumAdapter.build_kv_params = original_build
        e1t._run_search = original_run_search
        e1t._timed_generate = original_timed_generate
        e1t.workflow_order = original_workflow_order
        e1t.arm_order = original_arm_order
        e1t.ttl_values = original_ttl_values
        e1t.ARMS = original_arms

    for session in sessions:
        session.update(
            {
                "p4l_arm_order_id": ">".join(
                    arm_order(0, int(session["repeat_index"]))
                ),
                "p4l_admission_policy": ARM_POLICIES[str(session["arm"])],
                "p4l_subset_limit": 4,
                "p4l_barrier": coordinator.snapshot(str(session["session_id"])),
            }
        )
    environment.update(
        {
            "p4l_arms": list(ARMS),
            "p4l_arm_policies": ARM_POLICIES,
            "p4l_load_levels": [dict(row) for row in LOAD_LEVELS],
            "p4l_repeats": REPEATS,
            "p4l_collection_seed": COLLECTION_SEED,
            "p4l_program_count": len(program_orders),
            "p4l_program_order_unique": len(program_orders)
            == len(set(program_orders.values())),
        }
    )
    return sessions, environment


def _order_integrity(
    sessions: list[dict[str, Any]], workflows: list[dict[str, Any]]
) -> dict[str, bool]:
    keys = {(int(session["repeat_index"]), str(session["arm"])) for session in sessions}
    expected_keys = {
        (repeat_index, arm) for repeat_index in range(REPEATS) for arm in ARMS
    }
    positions = {arm: Counter() for arm in ARMS}
    paired = True
    for repeat_index in range(REPEATS):
        selected = [
            session
            for session in sessions
            if int(session["repeat_index"]) == repeat_index
        ]
        paired = (
            paired
            and len({tuple(session["workflow_order"]) for session in selected}) == 1
        )
        for session in selected:
            positions[str(session["arm"])][int(session["arm_order_index"])] += 1
    expected_workflows = list(TARGET_WORKFLOW_IDS)
    return {
        "matrix_complete_and_unique": keys == expected_keys,
        "workflow_population_complete": all(
            len(session["workflow_rows"]) == len(TARGET_WORKFLOW_IDS)
            and list(session["workflow_order"]) == expected_workflows
            for session in sessions
        ),
        "paired_workflow_order_matched": paired,
        "arm_orders_exact": all(
            tuple(session["arm_order"]) == arm_order(0, int(session["repeat_index"]))
            for session in sessions
        ),
        "arm_positions_exact": all(
            int(session["arm_order_index"])
            == arm_order(0, int(session["repeat_index"])).index(str(session["arm"]))
            for session in sessions
        ),
        "arm_position_balanced": all(
            positions[arm] == Counter({0: 2, 1: 2}) for arm in ARMS
        ),
        "selected_workflows_exact": tuple(str(row["workflow_id"]) for row in workflows)
        == TARGET_WORKFLOW_IDS,
    }


def _runtime_maps(
    sessions: list[dict[str, Any]], lease_rows: list[dict[str, Any]]
) -> tuple[dict[str, str], dict[str, float], dict[str, int], dict[str, float]]:
    lease_program: dict[str, str] = {}
    lease_acquired: dict[str, float] = {}
    lease_slots: dict[str, set[int]] = {}
    lease_ttl: dict[str, float] = {}
    for row in lease_rows:
        if row.get("event_type") != "acquired":
            continue
        lease_id = str(row["lease_id"])
        lease_program.setdefault(lease_id, str(row["workflow_id"]))
        lease_acquired.setdefault(lease_id, float(row["acquired_at"]))
        lease_slots.setdefault(lease_id, set()).add(int(row["physical_slot"]))
    for session in sessions:
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                lease_id = agent.get("load_hard_lease_id")
                if lease_id:
                    lease_ttl[str(lease_id)] = float(agent["model_ttl_ms"])
    lease_tokens = {
        lease_id: 16 * len(slots) for lease_id, slots in lease_slots.items()
    }
    return lease_program, lease_ttl, lease_tokens, lease_acquired


def _normalized_role(program_id: str | None) -> str | None:
    if program_id is None:
        return None
    for workflow_id in TARGET_WORKFLOW_IDS:
        for agent_index in range(3):
            if program_id.endswith(f"-{workflow_id}-agent-{agent_index}"):
                return f"{workflow_id}|a{agent_index}"
    return None


def _continuation_semantics(
    sessions: list[dict[str, Any]], lease_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    _, _, _, lease_acquired = _runtime_maps(sessions, lease_rows)
    rows: list[dict[str, Any]] = []
    for session in sessions:
        for workflow in session["workflow_rows"]:
            workflow_id = str(workflow["workflow_id"])
            for agent in workflow["agents"]:
                agent_index = int(agent["agent_index"])
                role = (workflow_id, agent_index)
                if not bool(agent["continuation_requested"]):
                    continue
                lease_id = agent.get("load_hard_lease_id")
                acquired_at = lease_acquired.get(str(lease_id)) if lease_id else None
                logical_ttl_ms = float(agent["model_ttl_ms"])
                submit_mono = float(agent["continuation_submit_mono_s"])
                event = agent.get("hard_prior_arrival_event")
                rows.append(
                    {
                        "repeat_index": int(session["repeat_index"]),
                        "arm": str(session["arm"]),
                        "session_id": str(session["session_id"]),
                        "role": f"{workflow_id}|a{agent_index}",
                        "protected_source_role": role in SOURCE_ROLES,
                        "lease_id": lease_id,
                        "lease_acquired_mono_s": acquired_at,
                        "logical_ttl_ms": logical_ttl_ms,
                        "client_submit_mono_s": submit_mono,
                        "scheduler_add_request_mono_s": float(
                            agent["scheduler_add_request_mono_s"]
                        ),
                        "client_submit_before_logical_deadline": (
                            acquired_at is not None
                            and submit_mono < acquired_at + logical_ttl_ms / 1000.0
                        )
                        if logical_ttl_ms > 0.0
                        else None,
                        "event_mode": event.get("mode")
                        if isinstance(event, dict)
                        else None,
                        "event_eligible": bool(event.get("eligible"))
                        if isinstance(event, dict)
                        else None,
                        "event_logical_lateness_ms": float(event["logical_lateness_ms"])
                        if isinstance(event, dict)
                        and event.get("logical_lateness_ms") is not None
                        else None,
                        "computed_tokens": int(agent["computed_tokens"]),
                        "cached_tokens": int(agent["cached_tokens"]),
                    }
                )
    return rows


def _child_orders(
    sessions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    equivalent_roles = {
        f"{M_WORKFLOW}|a1": f"{M_WORKFLOW}|ttl20",
        f"{M_WORKFLOW}|a2": f"{M_WORKFLOW}|ttl20",
    }

    def normalize(values: list[str]) -> list[str]:
        return [equivalent_roles.get(value, value) for value in values]

    rows: list[dict[str, Any]] = []
    for session in sessions:
        children = []
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                if not bool(agent["continuation_requested"]):
                    continue
                role = f"{workflow['workflow_id']}|a{int(agent['agent_index'])}"
                children.append(
                    {
                        "role": role,
                        "client_submit_mono_s": float(
                            agent["continuation_submit_mono_s"]
                        ),
                        "scheduler_add_request_mono_s": float(
                            agent["scheduler_add_request_mono_s"]
                        ),
                    }
                )
        client_order = [
            row["role"]
            for row in sorted(children, key=lambda row: row["client_submit_mono_s"])
        ]
        scheduler_order = [
            row["role"]
            for row in sorted(
                children,
                key=lambda row: row["scheduler_add_request_mono_s"],
            )
        ]
        rows.append(
            {
                "repeat_index": int(session["repeat_index"]),
                "arm": str(session["arm"]),
                "client_submit_role_order": client_order,
                "scheduler_add_role_order": scheduler_order,
                "client_submit_equivalence_order": normalize(client_order),
                "scheduler_add_equivalence_order": normalize(scheduler_order),
            }
        )
    return rows


def _collision_actions(
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    lease_program, lease_ttl, lease_tokens, lease_acquired = _runtime_maps(
        sessions, lease_rows
    )
    rows: list[dict[str, Any]] = []
    for row in admission_rows:
        probe = row["probe"]
        if not bool(probe["revocation_applied"]):
            continue
        if f"-{N_WORKFLOW}-a2-" not in str(probe["attempt_id"]):
            continue
        feasible = [
            subset
            for subset in probe["subset_counterfactuals"]
            if bool(subset["counterfactual"]["kv_admission_flip"])
        ]
        if not feasible:
            continue
        legacy = min(feasible, key=p4k._legacy_subset_key)
        value = min(feasible, key=p4k._ttl_subset_key)
        legacy_ids = tuple(str(item) for item in legacy["lease_ids"])
        value_ids = tuple(str(item) for item in value["lease_ids"])
        selected_ids = tuple(str(item) for item in probe["selected_subset_lease_ids"])
        revoked_ids = tuple(str(item) for item in probe["revoked_lease_ids"])
        active_ids = tuple(str(item) for item in probe["lease_ids"])
        group_key = min(
            (
                int(subset["arrived_lease_count"]),
                int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
                int(subset["retained_tokens"]),
            )
            for subset in feasible
        )
        lowest_group = [
            subset
            for subset in feasible
            if (
                int(subset["arrived_lease_count"]),
                int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
                int(subset["retained_tokens"]),
            )
            == group_key
        ]
        selected_subset = next(
            (
                subset
                for subset in feasible
                if tuple(str(item) for item in subset["lease_ids"]) == selected_ids
            ),
            None,
        )
        selected_counterfactual = (
            selected_subset["counterfactual"] if selected_subset is not None else None
        )
        selected_post_action_slack_blocks = (
            min(
                int(selected_counterfactual["full_available_blocks_after"])
                - int(selected_counterfactual["full_required_blocks_after"]),
                int(selected_counterfactual["step_available_blocks_after"])
                - int(selected_counterfactual["step_required_blocks_after"]),
            )
            if selected_counterfactual is not None
            else None
        )
        decision_time = float(probe["decision_time"])
        child_submit_times = []
        session = next(
            item for item in sessions if item["session_id"] == row["capture_session_id"]
        )
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                role = (str(workflow["workflow_id"]), int(agent["agent_index"]))
                if role in SOURCE_ROLES and bool(agent["continuation_requested"]):
                    child_submit_times.append(
                        float(agent["continuation_submit_mono_s"])
                    )
        active_acquired = [lease_acquired[item] for item in active_ids]
        legacy_programs = [lease_program.get(item) for item in legacy_ids]
        value_programs = [lease_program.get(item) for item in value_ids]
        rows.append(
            {
                "arm": str(row["capture_arm"]),
                "repeat_index": int(row["capture_repeat_index"]),
                "session_id": str(row["capture_session_id"]),
                "attempt_id": str(probe["attempt_id"]),
                "active_lease_count": len(active_ids),
                "active_programs": [lease_program.get(item) for item in active_ids],
                "active_ttls_ms": [lease_ttl.get(item) for item in active_ids],
                "active_tokens": [lease_tokens.get(item) for item in active_ids],
                "minimum_cost_group_size": len(lowest_group),
                "minimum_cost_group_ttls_ms": sorted(
                    float(subset["logical_ttl_token_ms"])
                    / int(subset["retained_tokens"])
                    for subset in lowest_group
                ),
                "legacy_lease_ids": list(legacy_ids),
                "value_lease_ids": list(value_ids),
                "selected_lease_ids": list(selected_ids),
                "revoked_lease_ids": list(revoked_ids),
                "legacy_programs": legacy_programs,
                "value_programs": value_programs,
                "legacy_roles": [_normalized_role(item) for item in legacy_programs],
                "value_roles": [_normalized_role(item) for item in value_programs],
                "legacy_logical_ttl_token_ms": float(legacy["logical_ttl_token_ms"]),
                "value_logical_ttl_token_ms": float(value["logical_ttl_token_ms"]),
                "same_arrival_reclaim_and_tokens": (
                    int(legacy["arrived_lease_count"])
                    == int(value["arrived_lease_count"])
                    and int(legacy["counterfactual"]["marginal_reclaimable_blocks"])
                    == int(value["counterfactual"]["marginal_reclaimable_blocks"])
                    and int(legacy["retained_tokens"]) == int(value["retained_tokens"])
                ),
                "arrived_lease_count": int(legacy["arrived_lease_count"]),
                "required_reclaim_blocks": int(probe["required_reclaim_blocks"]),
                "reclaimed_blocks": int(
                    legacy["counterfactual"]["marginal_reclaimable_blocks"]
                ),
                "revoked_reclaimable_blocks": int(
                    probe["revoked_marginal_reclaimable_blocks"]
                ),
                "selected_post_action_slack_blocks": (
                    int(selected_post_action_slack_blocks)
                    if selected_post_action_slack_blocks is not None
                    else None
                ),
                "retained_tokens": int(legacy["retained_tokens"]),
                "subset_counterfactual_count": len(probe["subset_counterfactuals"]),
                "subset_enumeration_complete": bool(
                    probe["subset_enumeration_complete"]
                ),
                "progress_fallback_applied": bool(
                    probe.get("progress_fallback_applied")
                ),
                "selected_matches_revoked": selected_ids == revoked_ids,
                "actual_outcome": str(row["actual_outcome"]),
                "prediction_consistent": bool(row["prediction_consistent"]),
                "min_acquisition_lead_ms": round(
                    (decision_time - max(active_acquired)) * 1000.0, 6
                )
                if active_acquired
                else None,
                "acquisition_spread_ms": round(
                    (max(active_acquired) - min(active_acquired)) * 1000.0,
                    6,
                )
                if active_acquired
                else None,
                "decision_time_mono_s": decision_time,
                "children_submitted_after_action": bool(child_submit_times)
                and min(child_submit_times) > decision_time,
            }
        )
    return rows


def _comparison_rows(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (int(session["repeat_index"]), str(session["arm"])): session
        for session in sessions
    }
    return [
        {
            "repeat_index": repeat_index,
            **p4b._comparison(
                p4e._cell([lookup[(repeat_index, VALUE_ARM)]]),
                p4e._cell([lookup[(repeat_index, LEGACY_ARM)]]),
            ),
        }
        for repeat_index in range(REPEATS)
    ]


def _paired_agent_attribution(
    sessions: list[dict[str, Any]], collision_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    session_lookup = {
        (int(session["repeat_index"]), str(session["arm"])): session
        for session in sessions
    }
    collision_lookup = {
        (int(row["repeat_index"]), str(row["arm"])): row for row in collision_rows
    }

    def metrics(session: dict[str, Any]) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                if not bool(agent["continuation_requested"]):
                    continue
                role = f"{workflow['workflow_id']}|a{int(agent['agent_index'])}"
                result[role] = {
                    "computed_tokens": int(agent["computed_tokens"]),
                    "cached_tokens": int(agent["cached_tokens"]),
                }
        return result

    rows: list[dict[str, Any]] = []
    legacy_equivalence_roles = {
        f"{M_WORKFLOW}|a1",
        f"{M_WORKFLOW}|a2",
    }
    for repeat_index in range(REPEATS):
        baseline_collision = collision_lookup.get((repeat_index, LEGACY_ARM))
        candidate_collision = collision_lookup.get((repeat_index, VALUE_ARM))
        if baseline_collision is None or candidate_collision is None:
            rows.append(
                {
                    "repeat_index": repeat_index,
                    "complete": False,
                }
            )
            continue
        baseline = metrics(session_lookup[(repeat_index, LEGACY_ARM)])
        candidate = metrics(session_lookup[(repeat_index, VALUE_ARM)])
        baseline_roles = baseline_collision["legacy_roles"]
        candidate_roles = candidate_collision["legacy_roles"]
        baseline_victim_roles = set(baseline_roles)
        role_deltas = {
            role: {
                "computed_token_delta": (
                    candidate[role]["computed_tokens"]
                    - baseline[role]["computed_tokens"]
                ),
                "cached_token_delta": (
                    candidate[role]["cached_tokens"] - baseline[role]["cached_tokens"]
                ),
            }
            for role in sorted(set(baseline) & set(candidate))
        }
        rows.append(
            {
                "repeat_index": repeat_index,
                "complete": set(baseline) == set(candidate),
                "baseline_legacy_roles": baseline_roles,
                "candidate_legacy_roles": candidate_roles,
                "legacy_role_matched": baseline_roles == candidate_roles,
                "legacy_roles_value_equivalent": (
                    len(baseline_roles) == 1
                    and len(candidate_roles) == 1
                    and baseline_roles[0] in legacy_equivalence_roles
                    and candidate_roles[0] in legacy_equivalence_roles
                ),
                "victim_equivalence_roles": sorted(legacy_equivalence_roles),
                "role_deltas": role_deltas,
                "victim_group_computed_token_delta": sum(
                    int(role_deltas[role]["computed_token_delta"])
                    for role in legacy_equivalence_roles
                    if role in role_deltas
                ),
                "victim_group_cached_token_delta": sum(
                    int(role_deltas[role]["cached_token_delta"])
                    for role in legacy_equivalence_roles
                    if role in role_deltas
                ),
                "other_roles_unchanged": all(
                    int(delta["computed_token_delta"]) == 0
                    and int(delta["cached_token_delta"]) == 0
                    for role, delta in role_deltas.items()
                    if role not in baseline_victim_roles
                ),
            }
        )
    return rows


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped = {
        arm: [session for session in sessions if session["arm"] == arm] for arm in ARMS
    }
    cells = {arm: p4e._cell(grouped[arm]) for arm in ARMS}
    admission_by_arm = {
        arm: [row for row in admission_rows if row.get("capture_arm") == arm]
        for arm in ARMS
    }
    telemetry_checks = p4b._telemetry_integrity(lease_rows, admission_rows, environment)
    final_counters = (
        environment.get("final_kv_cache_snapshot", {})
        .get("continuum_hard_admission_snapshot", {})
        .get("counters", {})
    )
    derived = p4e.extended_admission_counters(admission_rows)
    telemetry_checks["extended_counter_conservation"] = all(
        int(final_counters.get(key, -1)) == int(derived[key])
        for key in (
            "hard_admission_subset_counterfactuals",
            "hard_admission_probe_duration_ns",
            "hard_admission_episodes",
        )
    )
    efficiency = {arm: p4k._action_efficiency(admission_by_arm[arm]) for arm in ARMS}
    traces = {
        arm: p4k._shadow_trace(admission_by_arm[arm], sessions, lease_rows, arm)
        for arm in ARMS
    }
    telemetry_checks["progress_fallback_counter_conservation"] = int(
        final_counters.get("hard_admission_progress_fallback_events", -1)
    ) == sum(int(efficiency[arm]["fallback_action_count"]) for arm in ARMS)
    collision_actions = _collision_actions(sessions, lease_rows, admission_rows)
    return {
        "selection": {
            "workflow_ids": [str(row["workflow_id"]) for row in workflows],
            "event_denominator": 1944,
            "selection_conflict_count": 208,
        },
        "cells": cells,
        "comparison": p4b._comparison(cells[VALUE_ARM], cells[LEGACY_ARM]),
        "repeat_comparisons": _comparison_rows(sessions),
        "order_integrity": _order_integrity(sessions, workflows),
        "barriers": [
            {
                "repeat_index": int(session["repeat_index"]),
                "arm": str(session["arm"]),
                **session["p4l_barrier"],
            }
            for session in sessions
        ],
        "collision_actions": collision_actions,
        "continuation_semantics": _continuation_semantics(sessions, lease_rows),
        "child_orders": _child_orders(sessions),
        "paired_agent_attribution": _paired_agent_attribution(
            sessions, collision_actions
        ),
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "integrity_checks": telemetry_checks,
            "shadow_trace_by_arm": traces,
            "action_efficiency_by_arm": efficiency,
        },
        "parent_conformance": p4k._parent_conformance(),
        "runtime_provenance": {
            "vllm_module_file": environment.get("vllm_module_file"),
            "vllm_module_matches": Path(
                str(environment.get("vllm_module_file", ""))
            ).resolve()
            == (VLLM_ROOT / "vllm/__init__.py").resolve(),
        },
    }


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    cells = summary["cells"]
    comparison = summary["comparison"]
    repeats = summary["repeat_comparisons"]
    collisions = summary["collision_actions"]
    traces = summary["telemetry"]["shadow_trace_by_arm"]
    efficiency = summary["telemetry"]["action_efficiency_by_arm"]
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    all_workflows = [
        workflow for session in sessions for workflow in session["workflow_rows"]
    ]
    all_agents = [agent for workflow in all_workflows for agent in workflow["agents"]]
    collision_by_arm = {
        arm: [row for row in collisions if row["arm"] == arm] for arm in ARMS
    }
    barriers = summary["barriers"]
    continuation_rows = summary["continuation_semantics"]
    child_orders = summary["child_orders"]
    attribution = summary["paired_agent_attribution"]
    protected_child_roles = {
        f"{M_WORKFLOW}|a1",
        f"{M_WORKFLOW}|a2",
        f"{N_WORKFLOW}|a0",
    }
    pressure_completed_by_session = {
        str(row["session_id"]): float(row["pressure_completed_mono_s"])
        for row in barriers
        if row.get("pressure_completed_mono_s") is not None
    }
    integrity = {
        "balanced_collision_matrix": all(
            int(cells[arm]["sessions"]) == REPEATS
            and int(cells[arm]["workflow_runs"]) == REPEATS * 2
            for arm in ARMS
        ),
        "target_selection_exact": tuple(summary["selection"]["workflow_ids"])
        == TARGET_WORKFLOW_IDS,
        "matched_hard_source_counts": all(
            int(cells[arm]["hard_lease_sources"])
            == REPEATS * EXPECTED_HARD_SOURCES_PER_SESSION
            for arm in ARMS
        ),
        "hard_scientific_status_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "hard_telemetry_exact": all(
            bool(value) for value in summary["telemetry"]["integrity_checks"].values()
        ),
        "arm_policies_exact": all(bool(traces[arm]["policy_exact"]) for arm in ARMS),
        "shadow_replay_exact": all(
            bool(traces[arm]["shadow_replay_exact"]) for arm in ARMS
        ),
        "executed_policy_exact": all(
            bool(traces[arm]["executed_policy_exact"]) for arm in ARMS
        ),
        "action_selection_exact": all(
            bool(traces[arm]["action_selection_exact"]) for arm in ARMS
        ),
        "logical_ttl_values_complete": all(
            bool(traces[arm]["subset_values_complete"]) for arm in ARMS
        ),
        "order_matrix_exact": all(summary["order_integrity"].values()),
        "barriers_complete": len(barriers) == EXPECTED_SESSIONS
        and all(
            bool(row["present"])
            and bool(row["prerequisite_completed"])
            and row["prerequisite_error"] is None
            and int(row["source_role_count"]) == len(SOURCE_ROLES)
            and int(row["source_lease_count"]) == len(SOURCE_ROLES)
            and not row["source_errors"]
            and row["pressure_error"] is None
            and bool(row["pressure_waited_for_all_sources"])
            and float(row["post_source_delay_ms"]) >= SOURCE_READY_DELAY_MS
            and bool(row["pressure_completed"])
            and row["tool_release_reason"]
            in {"action_window_elapsed", "pressure_completed"}
            and 0.0
            <= float(row["tool_release_after_pressure_invoke_ms"])
            <= ACTION_RELEASE_DELAY_MS + 1.0
            and int(row["held_tool_result_count"]) == len(HELD_TOOL_PATTERNS)
            and row["held_tool_patterns"] == sorted(HELD_TOOL_PATTERNS)
            and bool(row["held_tools_released"])
            and bool(row["held_tools_returned_after_release"])
            and int(row["continuation_transport_wait_count"]) == len(CONTINUATION_ROLES)
            and row["continuation_transport_roles"]
            == sorted(f"{role[0]}|a{role[1]}" for role in CONTINUATION_ROLES)
            and bool(row["continuations_enter_after_pressure"])
            for row in barriers
        ),
        "protected_children_before_logical_deadline": (
            len(
                [row for row in continuation_rows if bool(row["protected_source_role"])]
            )
            == EXPECTED_SESSIONS * len(protected_child_roles)
            and all(
                bool(row["client_submit_before_logical_deadline"])
                for row in continuation_rows
                if bool(row["protected_source_role"])
            )
        ),
        "value_children_event_time_eligible": (
            len(
                [
                    row
                    for row in continuation_rows
                    if row["arm"] == VALUE_ARM and row["role"] in protected_child_roles
                ]
            )
            == REPEATS * len(protected_child_roles)
            and all(
                row["event_mode"] == "client_submit_event_time"
                and bool(row["event_eligible"])
                and float(row["event_logical_lateness_ms"]) < 0.0
                for row in continuation_rows
                if row["arm"] == VALUE_ARM and row["role"] in protected_child_roles
            )
        ),
        "continuation_scheduler_ingress_after_pressure": (
            len(pressure_completed_by_session) == EXPECTED_SESSIONS
            and all(
                float(row["scheduler_add_request_mono_s"])
                >= pressure_completed_by_session[str(row["session_id"])]
                for row in continuation_rows
            )
        ),
        "paired_child_submit_and_ingress_order": all(
            next(
                row
                for row in child_orders
                if int(row["repeat_index"]) == repeat_index and row["arm"] == VALUE_ARM
            )["client_submit_equivalence_order"]
            == next(
                row
                for row in child_orders
                if int(row["repeat_index"]) == repeat_index and row["arm"] == LEGACY_ARM
            )["client_submit_equivalence_order"]
            and next(
                row
                for row in child_orders
                if int(row["repeat_index"]) == repeat_index and row["arm"] == VALUE_ARM
            )["scheduler_add_equivalence_order"]
            == next(
                row
                for row in child_orders
                if int(row["repeat_index"]) == repeat_index and row["arm"] == LEGACY_ARM
            )["scheduler_add_equivalence_order"]
            for repeat_index in range(REPEATS)
        ),
        "tool_results_reproduced": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for agent in all_agents
        ),
        "open_loop_arrival_lag": e1t._percentile(
            [float(workflow["arrival_lag_ms"]) for workflow in all_workflows], 0.95
        )
        <= 25.0,
        "immediate_tool_start": e1t._percentile(
            [float(agent["load_to_tool_start_ms"]) for agent in all_agents], 0.95
        )
        <= 5.0,
        "no_synthetic_pressure": all(
            int(session["synthetic_pressure_requests"]) == 0 for session in sessions
        ),
        "final_soft_protections_cleared": int(
            (final_snapshot.get("ttl_retention") or {}).get("active_protections", -1)
        )
        == 0,
        "runtime_vllm_matches": bool(
            summary["runtime_provenance"]["vllm_module_matches"]
        ),
        "program_order_unique": bool(environment.get("p4l_program_order_unique")),
        "parent_conformance_frozen": bool(summary["parent_conformance"]["passed"]),
    }
    expected_collision_rows = all(len(collision_by_arm[arm]) == REPEATS for arm in ARMS)
    collision_shape = expected_collision_rows and all(
        int(row["active_lease_count"]) == 4
        and set(row["active_ttls_ms"]) == {10.0, 20.0, 40.0}
        and row["active_tokens"] == [1024, 1024, 1024, 1024]
        and int(row["minimum_cost_group_size"]) == 4
        and row["minimum_cost_group_ttls_ms"] == [10.0, 20.0, 20.0, 40.0]
        and int(row["arrived_lease_count"]) == 0
        and int(row["required_reclaim_blocks"]) == EXPECTED_REQUIRED_RECLAIM_BLOCKS
        and int(row["reclaimed_blocks"]) == EXPECTED_RECLAIMED_BLOCKS
        and int(row["revoked_reclaimable_blocks"]) == EXPECTED_RECLAIMED_BLOCKS
        and int(row["selected_post_action_slack_blocks"])
        == EXPECTED_POST_ACTION_SLACK_BLOCKS
        and int(row["retained_tokens"]) == 1024
        and int(row["subset_counterfactual_count"]) == 15
        and bool(row["subset_enumeration_complete"])
        and not bool(row["progress_fallback_applied"])
        and bool(row["same_arrival_reclaim_and_tokens"])
        and bool(row["selected_matches_revoked"])
        and row["actual_outcome"] == "admitted"
        and bool(row["prediction_consistent"])
        and float(row["min_acquisition_lead_ms"]) >= SOURCE_READY_DELAY_MS
        and float(row["acquisition_spread_ms"]) <= MAX_SOURCE_ACQUISITION_SPREAD_MS
        and bool(row["children_submitted_after_action"])
        for row in collisions
    )
    legacy_execution = expected_collision_rows and all(
        row["selected_lease_ids"] == row["legacy_lease_ids"]
        and row["legacy_lease_ids"] != row["value_lease_ids"]
        and len(row["legacy_programs"]) == 1
        and any(
            str(row["legacy_programs"][0]).endswith(suffix)
            for suffix in EXPECTED_LEGACY_VICTIM_SUFFIXES
        )
        for row in collision_by_arm[LEGACY_ARM]
    )
    value_execution = expected_collision_rows and all(
        row["selected_lease_ids"] == row["value_lease_ids"]
        and row["legacy_lease_ids"] != row["value_lease_ids"]
        and len(row["value_programs"]) == 1
        and str(row["value_programs"][0]).endswith(EXPECTED_VALUE_VICTIM_SUFFIX)
        and float(row["value_logical_ttl_token_ms"])
        < float(row["legacy_logical_ttl_token_ms"])
        for row in collision_by_arm[VALUE_ARM]
    )
    signal = {
        "collision_action_every_session": expected_collision_rows,
        "target_action_is_only_revocation": expected_collision_rows
        and all(int(traces[arm]["action_count"]) == REPEATS for arm in ARMS),
        "total_action_count_by_arm": {
            arm: int(traces[arm]["action_count"]) for arm in ARMS
        },
        "collision_shape_exact": collision_shape,
        "legacy_executes_legacy_victim": legacy_execution,
        "value_executes_lowest_ttl_victim": value_execution,
        "both_arms_fallback_free": all(
            int(efficiency[arm]["fallback_action_count"]) == 0 for arm in ARMS
        ),
        "both_arms_same_step_admission": all(
            bool(efficiency[arm]["all_actions_admit_same_step"]) for arm in ARMS
        ),
        "candidate_hindsight_gain_exact": (
            int(traces[VALUE_ARM]["changed_action_count"]) == REPEATS
            and int(traces[VALUE_ARM]["changed_action_legacy_reuse_loss_tokens"])
            == 4096
            and int(traces[VALUE_ARM]["changed_action_value_reuse_loss_tokens"]) == 0
            and bool(traces[VALUE_ARM]["changed_actions_hindsight_strict_total_gain"])
        ),
        "paired_agent_gain_isolated": len(attribution) == REPEATS
        and all(
            bool(row["complete"])
            and bool(row["legacy_roles_value_equivalent"])
            and int(row["victim_group_computed_token_delta"])
            == -EXPECTED_CONTINUATION_DELTA_TOKENS
            and int(row["victim_group_cached_token_delta"])
            == EXPECTED_CONTINUATION_DELTA_TOKENS
            and bool(row["other_roles_unchanged"])
            for row in attribution
        ),
        "paired_computed_reduction_every_repeat": all(
            int(row["computed_token_delta"]) == -EXPECTED_CONTINUATION_DELTA_TOKENS
            for row in repeats
        ),
        "pooled_computed_reduction_exact_4032": int(comparison["computed_token_delta"])
        == -(REPEATS * EXPECTED_CONTINUATION_DELTA_TOKENS),
        "paired_reclaim_equal": all(
            int(collision_by_arm[VALUE_ARM][index]["reclaimed_blocks"])
            == int(collision_by_arm[LEGACY_ARM][index]["reclaimed_blocks"])
            for index in range(REPEATS)
        )
        if expected_collision_rows
        else False,
        "mean_jct_noninferior_5pct": float(comparison["mean_jct_improvement_pct"])
        >= -5.0,
        "throughput_noninferior_5pct": float(comparison["throughput_change_pct"])
        >= -5.0,
        "p95_jct_noninferior_5pct": float(comparison["p95_jct_change_pct"]) <= 5.0,
        "three_of_four_repeats_avoid_5pct_jct_harm": sum(
            float(row["mean_jct_improvement_pct"]) >= -5.0 for row in repeats
        )
        >= 3,
        "computed_token_delta": int(comparison["computed_token_delta"]),
        "mean_jct_improvement_pct": float(comparison["mean_jct_improvement_pct"]),
        "throughput_change_pct": float(comparison["throughput_change_pct"]),
        "p95_jct_change_pct": float(comparison["p95_jct_change_pct"]),
    }
    integrity_passed = all(integrity.values())
    mechanism_keys = (
        "collision_action_every_session",
        "target_action_is_only_revocation",
        "collision_shape_exact",
        "legacy_executes_legacy_victim",
        "value_executes_lowest_ttl_victim",
        "both_arms_fallback_free",
        "both_arms_same_step_admission",
        "candidate_hindsight_gain_exact",
        "paired_agent_gain_isolated",
        "paired_computed_reduction_every_repeat",
        "pooled_computed_reduction_exact_4032",
        "paired_reclaim_equal",
    )
    performance_keys = (
        "mean_jct_noninferior_5pct",
        "throughput_noninferior_5pct",
        "p95_jct_noninferior_5pct",
        "three_of_four_repeats_avoid_5pct_jct_harm",
    )
    mechanism_passed = all(bool(signal[key]) for key in mechanism_keys)
    performance_passed = all(bool(signal[key]) for key in performance_keys)
    if not integrity_passed:
        status = "HOLD_P4L_RUNTIME_INTEGRITY"
    elif not bool(signal["collision_action_every_session"]):
        status = "HOLD_P4L_PARTIAL_COLLISION_EXPOSURE"
    elif not bool(signal["collision_shape_exact"]):
        status = "HOLD_P4L_COLLISION_SHAPE"
    elif not bool(signal["value_executes_lowest_ttl_victim"]):
        status = "NO_GO_P4L_VALUE_SELECTION"
    elif not mechanism_passed:
        status = "HOLD_P4L_MECHANISM_OR_COMPUTE"
    elif not performance_passed:
        status = "HOLD_P4L_PERFORMANCE_GUARDRAIL"
    else:
        status = "GO_P4L_DETERMINISTIC_COLLISION"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "mechanism_signal_passed": mechanism_passed,
        "performance_signal_passed": performance_passed,
        "worth_continuing": status == "GO_P4L_DETERMINISTIC_COLLISION",
        "paper_performance_claim_allowed": False,
        "primary_unit": "paired_session_block",
        "primary_unit_count": REPEATS,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "collision_1ms::ttl_value_v3_vs_legacy_v2_limit4",
        "next_gate": (
            "P4M_NATURAL_PRESSURE_REPLICATION"
            if status == "GO_P4L_DETERMINISTIC_COLLISION"
            else "P4L_PROTOCOL_DIAGNOSIS"
        ),
    }


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(exist_ok=False)
    p4h._write_json(
        run_dir / "config/resolved.json",
        {
            "run_id": RUN_ID,
            "parent_run_id": p4k.RUN_ID,
            "parent_result_sha256": P4K_RESULT_SHA256,
            "parent_manifest_sha256": P4K_MANIFEST_SHA256,
            "parent_source_manifest_sha256": P4K_SOURCE_MANIFEST_SHA256,
            "parent_source_drift": _parent_source_drift(),
            "parent_conformance": p4k._parent_conformance(),
            "selected_workflows": workflows,
            "mechanism": {
                "arms": list(ARMS),
                "arm_policies": ARM_POLICIES,
                "arm_subset_limits": ARM_SUBSET_LIMITS,
                "source_roles": [list(role) for role in SOURCE_ROLES],
                "pressure_role": list(PRESSURE_ROLE),
                "source_ready_delay_ms": SOURCE_READY_DELAY_MS,
                "action_release_delay_ms": ACTION_RELEASE_DELAY_MS,
                "prerequisite_role": list(PREREQUISITE_ROLE),
                "held_tool_patterns": sorted(HELD_TOOL_PATTERNS),
                "tool_post_release_delays_ms": TOOL_POST_RELEASE_DELAYS_MS,
                "continuation_transport_waits_for_pressure_completion": True,
                "value_proxy": "assigned_logical_ttl_ms_x_retained_tokens",
                "shadow_computation_common_to_both_arms": True,
                "synthetic_pressure": False,
            },
            "matrix": {
                "load_levels": [dict(row) for row in LOAD_LEVELS],
                "repeats": REPEATS,
                "expected_sessions": EXPECTED_SESSIONS,
                "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
                "collection_seed": COLLECTION_SEED,
                "arm_orders": {
                    f"r{repeat_index}": list(arm_order(0, repeat_index))
                    for repeat_index in range(REPEATS)
                },
            },
            "frozen_decision_gates": {
                "collision_action_per_session": 1,
                "active_source_leases": 4,
                "source_acquisition_lead_ms_min": SOURCE_READY_DELAY_MS,
                "source_acquisition_spread_ms_max": MAX_SOURCE_ACQUISITION_SPREAD_MS,
                "child_submit_requires_post_action": True,
                "protected_child_event_time_requires_eligible": True,
                "child_scheduler_ingress_requires_post_pressure": True,
                "target_action_must_be_only_revocation": True,
                "arrived_lease_count": 0,
                "required_reclaim_blocks": EXPECTED_REQUIRED_RECLAIM_BLOCKS,
                "singleton_reclaim_blocks": EXPECTED_RECLAIMED_BLOCKS,
                "post_action_slack_blocks": EXPECTED_POST_ACTION_SLACK_BLOCKS,
                "singleton_retained_tokens": 1024,
                "candidate_hindsight_gain_tokens_per_repeat": 1024,
                "candidate_computed_token_reduction_per_repeat_exact": (
                    EXPECTED_CONTINUATION_DELTA_TOKENS
                ),
                "candidate_agent_level_gain_must_be_isolated": True,
                "paired_child_role_orders_must_match": True,
                "performance_noninferiority_pct": 5.0,
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
    )
    p4h._write_jsonl(run_dir / "raw/frozen_predictions.jsonl", predictions)
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    source_paths = _source_paths()
    source_before = {str(path): p4b._sha256(path) for path in source_paths}
    p4h._write_json(run_dir / "hashes/source_manifest.before.json", source_before)
    try:
        sessions, environment = asyncio.run(
            collect(config, workflows, run_dir / "raw/hard_lease_trace.jsonl")
        )
        source_after = {str(path): p4b._sha256(path) for path in source_paths}
        p4h._write_json(run_dir / "hashes/source_manifest.after.json", source_after)
        if source_after != source_before:
            raise RuntimeError("runtime source files changed during P4l")
        lease_rows, admission_rows = p4b._telemetry_rows(sessions, environment)
        summary = summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        decision = evaluate(summary, sessions, environment)
        p4h._write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        p4h._write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        p4h._write_jsonl(run_dir / "raw/hard_admission_trace.jsonl", admission_rows)
        p4h._write_json(run_dir / "env/environment.json", environment)
        artifact_checks = {
            "session_count": len(sessions) == EXPECTED_SESSIONS,
            "workflow_run_count": sum(
                len(session["workflow_rows"]) for session in sessions
            )
            == EXPECTED_WORKFLOW_RUNS,
            "lease_trace_nonempty": bool(lease_rows),
            "admission_trace_nonempty": bool(admission_rows),
            "frozen_prediction_count": len(predictions) == 208,
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4l raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4l_deterministic_collision_canary_result_v1",
            "experiment_id": "p4l_deterministic_collision_canary",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "summary": summary,
            "decision": decision,
            "artifact_checks": artifact_checks,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
        p4h._write_json(run_dir / "summary/result.json", result)
        p4h._write_json(run_dir / "summary/decision.json", decision)
        manifest = {}
        for artifact in sorted(run_dir.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest[str(artifact.relative_to(run_dir))] = p4b._sha256(artifact)
        p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    except BaseException as error:
        p4h._write_json(
            run_dir / "logs/failure.json",
            {
                "failed_at": datetime.now(UTC).isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
    return run_dir, result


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
