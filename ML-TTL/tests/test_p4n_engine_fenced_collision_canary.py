from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from ml_ttl import p4n_engine_fenced_collision_canary as p4n


def _request_id(session: str, kind: str, role: tuple[str, int], index: int) -> str:
    workflow_id, agent_index = role
    return f"e1t-{kind}-{session}-{workflow_id}-a{agent_index}-{index:07d}-x"


class _Collector:
    def __init__(self, lease_id: str) -> None:
        self.output = SimpleNamespace(
            finished=True,
            kv_transfer_params={"continuum_hard_lease_id": lease_id},
        )

    def get_nowait(self):
        output, self.output = self.output, None
        return output

    async def get(self):
        raise AssertionError("collector should already contain its final output")


class _Engine:
    def __init__(self) -> None:
        self.paused = False
        self.added: list[str] = []
        self.resume_add_count: int | None = None

    async def pause_generation(self, *, mode: str, clear_cache: bool) -> None:
        assert mode == "keep"
        assert clear_cache is False
        self.paused = True

    async def is_paused(self) -> bool:
        return self.paused

    async def add_request(self, request_id, prompt, sampling):
        assert self.paused
        assert len(prompt["prompt_token_ids"]) == 1024
        assert sampling == "sampling"
        self.added.append(request_id)
        return _Collector(f"lease-{len(self.added)}")

    async def resume_generation(self) -> None:
        self.resume_add_count = len(self.added)
        self.paused = False


def test_failed_predecessor_and_sources_are_frozen() -> None:
    assert p4n.SOURCE_COHORT_SPREAD_MAX_MS == 5.0
    assert p4n.p4m.p4l.p4b._sha256(p4n.P4M_FAILURE) == p4n.P4M_FAILURE_SHA256
    assert p4n.p4m.p4l.p4b._sha256(p4n.P4M_CONFIG) == p4n.P4M_CONFIG_SHA256
    assert (
        p4n.p4m.p4l.p4b._sha256(p4n.P4M_SOURCE_MANIFEST)
        == p4n.P4M_SOURCE_MANIFEST_SHA256
    )
    assert p4n._failed_parent_source_drift() == {}
    paths = p4n._source_paths()
    assert Path(p4n.__file__) in paths
    assert p4n.PROJECT_ROOT / "tests/test_p4n_engine_fenced_collision_canary.py" in paths
    assert p4n.P4M_FAILURE in paths


def test_patch_context_restores_p4m_and_p4l_globals() -> None:
    original_run_id = p4n.p4m.RUN_ID
    original_coordinator = p4n.p4m.SynchronizedCollisionCoordinator
    original_spread = p4n.p4m.SOURCE_COMPLETION_SPREAD_MAX_MS
    original_acquisition_spread = p4n.p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS
    with p4n._patched_p4m():
        assert p4n.p4m.RUN_ID == p4n.RUN_ID
        assert (
            p4n.p4m.SynchronizedCollisionCoordinator
            is p4n.EngineFencedCollisionCoordinator
        )
        assert p4n.p4m.SOURCE_COMPLETION_SPREAD_MAX_MS == 5.0
        assert p4n.p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS == 5.0
    assert p4n.p4m.RUN_ID == original_run_id
    assert p4n.p4m.SynchronizedCollisionCoordinator is original_coordinator
    assert p4n.p4m.SOURCE_COMPLETION_SPREAD_MAX_MS == original_spread
    assert (
        p4n.p4m.p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS
        == original_acquisition_spread
    )


def test_engine_fence_adds_all_sources_before_resume() -> None:
    coordinator = p4n.EngineFencedCollisionCoordinator()
    engine = _Engine()
    session = f"collision_1ms-r0-{p4n.p4m.p4l.VALUE_ARM}"

    async def original(_engine, _sampling, _tokens, request_id):
        role = p4n.p4m.p4l._request_role(request_id)
        if role != p4n.p4m.p4l.PREREQUISITE_ROLE:
            raise AssertionError("source requests must use acknowledged collectors")
        return SimpleNamespace(kv_transfer_params={}), 0.0, 0.0

    async def scenario():
        await coordinator.timed_generate(
            original,
            engine,
            "sampling",
            [1] * 1024,
            _request_id(session, "load", p4n.p4m.p4l.PREREQUISITE_ROLE, 0),
        )
        tasks = [
            asyncio.create_task(
                coordinator.timed_generate(
                    original,
                    engine,
                    "sampling",
                    [index + 2] * 1024,
                    _request_id(session, "load", role, index + 1),
                )
            )
            for index, role in enumerate(p4n.p4m.p4l.SOURCE_ROLES)
        ]
        return await asyncio.gather(*tasks)

    results = asyncio.run(scenario())
    expected_ids = [
        _request_id(session, "load", role, index + 1)
        for index, role in enumerate(p4n.p4m.p4l.SOURCE_ROLES)
    ]
    assert len(results) == 4
    assert engine.added == expected_ids
    assert engine.resume_add_count == 4
    assert engine.paused is False
    snapshot = coordinator.snapshot(session)
    assert snapshot["p4n_scheduler_pause_confirmed"] is True
    assert snapshot["p4n_source_add_ack_count"] == 4
    assert snapshot["p4n_source_add_ack_roles"] == [
        p4n.p4m._role_name(role) for role in p4n.p4m.p4l.SOURCE_ROLES
    ]
    assert snapshot["p4n_ingress_fence_confirmed"] is True
    assert snapshot["p4n_scheduler_resume_sent"] is True
    assert snapshot["source_lease_count"] == 4


def test_engine_fence_integrity_requires_every_session() -> None:
    barrier = {
        "p4n_scheduler_pause_confirmed": True,
        "p4n_source_add_ack_count": 4,
        "p4n_source_add_ack_roles": [
            p4n.p4m._role_name(role) for role in p4n.p4m.p4l.SOURCE_ROLES
        ],
        "p4n_source_add_ack_spread_ms": 0.5,
        "p4n_ingress_fence_confirmed": True,
        "p4n_scheduler_resume_sent": True,
        "p4n_fence_hold_ms": 1.0,
    }
    barriers = [dict(barrier) for _ in range(p4n.p4m.p4l.EXPECTED_SESSIONS)]
    assert p4n._engine_fences_complete(barriers)
    barriers[-1]["p4n_ingress_fence_confirmed"] = False
    assert not p4n._engine_fences_complete(barriers)
