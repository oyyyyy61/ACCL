from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ml_ttl import p4m_synchronized_collision_canary as p4m


def _request_id(session: str, kind: str, role: tuple[str, int], index: int) -> str:
    workflow_id, agent_index = role
    return f"e1t-{kind}-{session}-{workflow_id}-a{agent_index}-{index:07d}-x"


def test_registered_geometry_and_parent_are_frozen() -> None:
    assert p4m.ENGINE_BLOCKS == 272
    assert p4m.EXPECTED_REQUIRED_RECLAIM_BLOCKS == 46
    assert p4m.EXPECTED_RECLAIMED_BLOCKS == 63
    assert p4m.EXPECTED_POST_ACTION_SLACK_BLOCKS == 17
    assert p4m.SOURCE_COMPLETION_SPREAD_MAX_MS == 3.0
    assert p4m.PHYSICAL_INGRESS_GRACE_MS == 1000.0
    assert p4m.p4l.p4b._sha256(p4m.P4L_RESULT) == p4m.P4L_RESULT_SHA256
    assert p4m.p4l.p4b._sha256(p4m.P4L_MANIFEST) == p4m.P4L_MANIFEST_SHA256
    assert (
        p4m.p4l.p4b._sha256(p4m.P4L_SOURCE_MANIFEST) == p4m.P4L_SOURCE_MANIFEST_SHA256
    )
    assert p4m.p4l._manifest_valid(p4m.P4L_RUN_DIR, p4m.P4L_MANIFEST)
    assert p4m._parent_source_drift() == {}


def test_source_manifest_includes_wrapper_test_and_parent() -> None:
    paths = p4m._source_paths()
    assert Path(p4m.__file__) in paths
    assert p4m.PROJECT_ROOT / "tests/test_p4m_synchronized_collision_canary.py" in paths
    assert p4m.P4L_RESULT in paths
    assert p4m.P4L_MANIFEST in paths
    assert p4m.P4L_SOURCE_MANIFEST in paths


def test_patch_context_restores_p4l_globals() -> None:
    original_run_id = p4m.p4l.RUN_ID
    original_coordinator = p4m.p4l.CollisionCoordinator
    with p4m._patched_p4l():
        assert p4m.p4l.RUN_ID == p4m.RUN_ID
        assert p4m.p4l.CollisionCoordinator is p4m.SynchronizedCollisionCoordinator
        assert p4m.p4l.p4e.INGRESS_GRACE_MS == p4m.PHYSICAL_INGRESS_GRACE_MS
    assert p4m.p4l.RUN_ID == original_run_id
    assert p4m.p4l.CollisionCoordinator is original_coordinator
    assert p4m.p4l.p4e.INGRESS_GRACE_MS == 250.0


def test_pressure_rejects_source_completion_spread_before_original() -> None:
    coordinator = p4m.SynchronizedCollisionCoordinator()
    session = f"collision_1ms-r0-{p4m.p4l.VALUE_ARM}"
    state = coordinator._state(session)
    base_ns = 1_000_000_000
    for index, role in enumerate(p4m.p4l.SOURCE_ROLES):
        state["source_completed_ns"][role] = base_ns + index * 2_000_000
        state["source_events"][role].set()
    called = False

    async def original(*_args):
        nonlocal called
        called = True
        return None

    async def scenario():
        await coordinator.timed_generate(
            original,
            None,
            None,
            [],
            _request_id(session, "load", p4m.p4l.PRESSURE_ROLE, 9),
        )

    with pytest.raises(RuntimeError, match="source completion spread exceeded"):
        asyncio.run(scenario())
    assert called is False
    assert state["p4m_source_cohort_validated"] is False
    assert state["p4m_source_completion_spread_ms"] == 6.0


def test_continuation_scheduler_calls_are_completion_serialized() -> None:
    coordinator = p4m.SynchronizedCollisionCoordinator()
    session = f"collision_1ms-r0-{p4m.p4l.VALUE_ARM}"
    state = coordinator._state(session)
    state["pressure_complete_event"].set()
    active = 0
    max_active = 0
    starts: list[str] = []

    async def original(_engine, _sampling, _tokens, request_id):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        starts.append(p4m._role_name(p4m.p4l._request_role(request_id)))
        await asyncio.sleep(0.001)
        active -= 1
        return request_id, 0.0

    async def scenario():
        tasks = [
            asyncio.create_task(
                coordinator.timed_generate(
                    original,
                    None,
                    None,
                    [],
                    _request_id(session, "continue", role, index),
                )
            )
            for index, role in enumerate(reversed(p4m.CONTINUATION_ORDER))
        ]
        await asyncio.gather(*tasks)

    asyncio.run(scenario())
    assert max_active == 1
    assert tuple(starts) == p4m.EXPECTED_CONTINUATION_ORDER
    snapshot = coordinator.snapshot(session)
    assert (
        tuple(snapshot["p4m_continuation_started_roles"])
        == p4m.EXPECTED_CONTINUATION_ORDER
    )
    assert (
        tuple(snapshot["p4m_continuation_completed_roles"])
        == p4m.EXPECTED_CONTINUATION_ORDER
    )
