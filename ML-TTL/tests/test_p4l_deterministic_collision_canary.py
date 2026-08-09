from __future__ import annotations

import asyncio
from collections import Counter

from ml_ttl import p4l_deterministic_collision_canary as p4l


def _selected():
    workflows, _ = p4l.selected_workflows()
    return workflows


def test_matrix_is_balanced_and_workflow_order_is_frozen() -> None:
    positions = {arm: Counter() for arm in p4l.ARMS}
    workflows = list(reversed(_selected()))
    for repeat_index in range(p4l.REPEATS):
        order = p4l.arm_order(0, repeat_index)
        for position, arm in enumerate(order):
            positions[arm][position] += 1
        assert [
            row["workflow_id"] for row in p4l.workflow_order(workflows, 0, repeat_index)
        ] == list(p4l.TARGET_WORKFLOW_IDS)
    assert all(positions[arm] == Counter({0: 2, 1: 2}) for arm in p4l.ARMS)
    assert p4l.EXPECTED_SESSIONS == 8
    assert p4l.EXPECTED_WORKFLOW_RUNS == 16


def test_collision_roles_have_frozen_ttls_and_geometry() -> None:
    workflows = _selected()
    lookup = {row["workflow_id"]: row for row in workflows}
    for role, expected_ttl in p4l.EXPECTED_SOURCE_TTLS_MS.items():
        workflow_id, agent_index = role
        assert lookup[workflow_id]["gated_conditional_ttls_ms"][agent_index] == (
            expected_ttl
        )
        assert lookup[workflow_id]["prefix_tokens"][agent_index] == 1024
    pressure_workflow, pressure_agent = p4l.PRESSURE_ROLE
    assert lookup[pressure_workflow]["gated_conditional_ttls_ms"][pressure_agent] == 0.0
    assert p4l.LOAD_LEVELS == ({"name": "collision_1ms", "interarrival_ms": 1.0},)
    assert p4l.MAX_SOURCE_ACQUISITION_SPREAD_MS == 3.0
    assert p4l.EXPECTED_REQUIRED_RECLAIM_BLOCKS == 62
    assert p4l.EXPECTED_RECLAIMED_BLOCKS == 63
    assert p4l.EXPECTED_POST_ACTION_SLACK_BLOCKS == 1
    assert lookup[p4l.M_WORKFLOW]["query_patterns"] == [
        "P4H_M_ABSENT_2",
        "P4H_M_COMMON_3",
        "P4H_M_SPARSE_1",
    ]
    assert lookup[p4l.M_WORKFLOW]["raw_outcomes"] == ["reuse", "reuse", "reuse"]
    assert lookup[p4l.N_WORKFLOW]["query_patterns"] == [
        "P4H_N_COMMON_3",
        "P4H_N_SPARSE_1",
        "P4H_N_ABSENT_2",
    ]
    assert lookup[p4l.N_WORKFLOW]["raw_outcomes"] == [
        "reuse",
        "terminal",
        "terminal",
    ]


def test_request_classifier_separates_source_pressure_and_continuation() -> None:
    session = f"collision_1ms-r0-{p4l.VALUE_ARM}"
    source = f"e1t-load-{session}-{p4l.M_WORKFLOW}-a1-0000001-x"
    pressure = f"e1t-load-{session}-{p4l.N_WORKFLOW}-a2-0000002-y"
    continuation = f"e1t-continue-{session}-{p4l.N_WORKFLOW}-a0-0000003-z"
    prerequisite = f"e1t-load-{session}-{p4l.M_WORKFLOW}-a0-0000000-w"
    assert p4l._request_session_id(source) == session
    assert p4l._request_session_id(pressure) == session
    assert p4l._request_role(source) == (p4l.M_WORKFLOW, 1)
    assert p4l._request_role(pressure) == p4l.PRESSURE_ROLE
    assert p4l._request_role(continuation) == (p4l.N_WORKFLOW, 0)
    assert p4l._request_role(prerequisite) == p4l.PREREQUISITE_ROLE
    assert p4l._request_role("e1t-warmup-0000000") is None


def test_parent_artifacts_and_source_boundary_are_frozen() -> None:
    assert p4l.p4b._sha256(p4l.P4K_RESULT) == p4l.P4K_RESULT_SHA256
    assert p4l.p4b._sha256(p4l.P4K_MANIFEST) == p4l.P4K_MANIFEST_SHA256
    assert p4l.p4b._sha256(p4l.P4K_SOURCE_MANIFEST) == p4l.P4K_SOURCE_MANIFEST_SHA256
    assert p4l._manifest_valid(p4l.P4K_RUN_DIR, p4l.P4K_MANIFEST)
    assert p4l._parent_source_drift() == {}
    assert p4l.p4k._parent_conformance()["passed"] is True


def test_source_manifest_includes_new_and_parent_dependencies() -> None:
    paths = p4l._source_paths()
    assert p4l.Path(p4l.__file__) in paths
    assert (
        p4l.PROJECT_ROOT / "tests/test_p4l_deterministic_collision_canary.py" in paths
    )
    assert p4l.P4K_RESULT in paths
    assert p4l.P4K_MANIFEST in paths
    assert p4l.P4K_SOURCE_MANIFEST in paths
    assert all(path in paths for path in p4l.p4k._source_paths())


def test_agent_attribution_uses_value_equivalent_legacy_victim_group() -> None:
    sessions = []
    collisions = []
    m1 = f"{p4l.M_WORKFLOW}|a1"
    m2 = f"{p4l.M_WORKFLOW}|a2"
    for repeat_index in range(p4l.REPEATS):
        for arm in p4l.ARMS:
            candidate = arm == p4l.VALUE_ARM
            agents = [
                {
                    "agent_index": 1,
                    "continuation_requested": True,
                    "computed_tokens": 0 if candidate else 1008,
                    "cached_tokens": 1056 if candidate else 48,
                },
                {
                    "agent_index": 2,
                    "continuation_requested": True,
                    "computed_tokens": 0,
                    "cached_tokens": 1056,
                },
            ]
            sessions.append(
                {
                    "repeat_index": repeat_index,
                    "arm": arm,
                    "workflow_rows": [
                        {"workflow_id": p4l.M_WORKFLOW, "agents": agents}
                    ],
                }
            )
            collisions.append(
                {
                    "repeat_index": repeat_index,
                    "arm": arm,
                    "legacy_roles": [m2 if candidate else m1],
                }
            )
    rows = p4l._paired_agent_attribution(sessions, collisions)
    assert len(rows) == p4l.REPEATS
    assert all(row["legacy_role_matched"] is False for row in rows)
    assert all(row["legacy_roles_value_equivalent"] is True for row in rows)
    assert all(row["victim_group_computed_token_delta"] == -1008 for row in rows)
    assert all(row["victim_group_cached_token_delta"] == 1008 for row in rows)
    assert all(row["other_roles_unchanged"] is True for row in rows)


def test_agent_attribution_rejects_changes_to_both_equivalent_victims() -> None:
    sessions = []
    collisions = []
    m1 = f"{p4l.M_WORKFLOW}|a1"
    for repeat_index in range(p4l.REPEATS):
        for arm in p4l.ARMS:
            candidate = arm == p4l.VALUE_ARM
            agents = [
                {
                    "agent_index": agent_index,
                    "continuation_requested": True,
                    "computed_tokens": 0 if candidate else 1008,
                    "cached_tokens": 1056 if candidate else 48,
                }
                for agent_index in (1, 2)
            ]
            sessions.append(
                {
                    "repeat_index": repeat_index,
                    "arm": arm,
                    "workflow_rows": [
                        {"workflow_id": p4l.M_WORKFLOW, "agents": agents}
                    ],
                }
            )
            collisions.append(
                {
                    "repeat_index": repeat_index,
                    "arm": arm,
                    "legacy_roles": [m1],
                }
            )
    rows = p4l._paired_agent_attribution(sessions, collisions)
    assert all(row["victim_group_computed_token_delta"] == -2016 for row in rows)
    assert all(row["victim_group_cached_token_delta"] == 2016 for row in rows)
    assert all(row["other_roles_unchanged"] is False for row in rows)


def test_pressure_waits_for_every_source_and_minimum_delay(monkeypatch) -> None:
    coordinator = p4l.CollisionCoordinator()
    session = f"collision_1ms-r0-{p4l.VALUE_ARM}"
    call_times: dict[str, int] = {}

    async def original(_engine, _sampling, _tokens, request_id):
        call_times[request_id] = p4l.time.monotonic_ns()
        await asyncio.sleep(0)
        return request_id, 0.0

    monkeypatch.setattr(
        p4l.e1t,
        "_kv_params",
        lambda output: {"continuum_hard_lease_id": f"lease:{output}"},
    )

    def request_id(role, index):
        workflow_id, agent_index = role
        return f"e1t-load-{session}-{workflow_id}-a{agent_index}-{index:07d}-x"

    async def scenario():
        pressure_id = request_id(p4l.PRESSURE_ROLE, 9)
        pressure = asyncio.create_task(
            coordinator.timed_generate(original, None, None, [], pressure_id)
        )
        await asyncio.sleep(0)
        prerequisite_id = request_id(p4l.PREREQUISITE_ROLE, 8)
        await coordinator.timed_generate(original, None, None, [], prerequisite_id)
        source_ids = []
        for index, role in enumerate(p4l.SOURCE_ROLES):
            source_id = request_id(role, index)
            source_ids.append(source_id)
            await coordinator.timed_generate(original, None, None, [], source_id)
        await pressure
        return pressure_id, source_ids

    pressure_id, source_ids = asyncio.run(scenario())
    assert call_times[pressure_id] - max(call_times[item] for item in source_ids) >= (
        int(p4l.SOURCE_READY_DELAY_MS * 1_000_000) - 500_000
    )
    snapshot = coordinator.snapshot(session)
    assert snapshot["source_role_count"] == 4
    assert snapshot["source_lease_count"] == 4
    assert snapshot["prerequisite_completed"] is True
    assert snapshot["pressure_waited_for_all_sources"] is True
    assert snapshot["post_source_delay_ms"] >= p4l.SOURCE_READY_DELAY_MS
    assert snapshot["pressure_completed"] is True


def test_tool_result_release_uses_pressure_completion_event() -> None:
    coordinator = p4l.CollisionCoordinator()
    session = f"collision_1ms-r0-{p4l.VALUE_ARM}"

    async def original(_engine, _sampling, _tokens, request_id):
        return request_id, 0.0

    original_kv = p4l.e1t._kv_params
    p4l.e1t._kv_params = lambda output: {"continuum_hard_lease_id": f"lease:{output}"}
    try:

        async def finish_pressure():
            prerequisite_id = f"e1t-load-{session}-{p4l.M_WORKFLOW}-a0-0000008-x"
            await coordinator.timed_generate(original, None, None, [], prerequisite_id)
            for index, role in enumerate(p4l.SOURCE_ROLES):
                workflow_id, agent_index = role
                request_id = (
                    f"e1t-load-{session}-{workflow_id}-a{agent_index}-{index:07d}-x"
                )
                await coordinator.timed_generate(original, None, None, [], request_id)
            pressure_id = f"e1t-load-{session}-{p4l.N_WORKFLOW}-a2-0000009-x"
            await coordinator.timed_generate(original, None, None, [], pressure_id)

        asyncio.run(finish_pressure())
    finally:
        p4l.e1t._kv_params = original_kv

    result = coordinator.run_search(
        lambda *_args: {"match_count": 1},
        "rg",
        ["target"],
        "P4H_M_COMMON_3",
        1,
        1.0,
    )
    assert result == {"match_count": 1}
    snapshot = coordinator.snapshot(session)
    assert snapshot["held_tool_result_count"] == 1
    assert snapshot["held_tools_released"] is True


def test_action_window_releases_client_before_transport_enters_scheduler(
    monkeypatch,
) -> None:
    coordinator = p4l.CollisionCoordinator()
    session = f"collision_1ms-r0-{p4l.VALUE_ARM}"
    times: dict[str, int] = {}

    async def original(_engine, _sampling, _tokens, request_id):
        if f"-{p4l.N_WORKFLOW}-a2-" in request_id:
            await asyncio.sleep((p4l.ACTION_RELEASE_DELAY_MS + 8.0) / 1000.0)
            times["pressure_return"] = p4l.time.monotonic_ns()
        elif request_id.startswith("e1t-continue-"):
            times["continuation_ingress"] = p4l.time.monotonic_ns()
        return request_id, 0.0

    monkeypatch.setattr(
        p4l.e1t,
        "_kv_params",
        lambda output: {"continuum_hard_lease_id": f"lease:{output}"},
    )

    def request_id(kind, role, index):
        workflow_id, agent_index = role
        return f"e1t-{kind}-{session}-{workflow_id}-a{agent_index}-{index:07d}-x"

    async def scenario():
        await coordinator.timed_generate(
            original,
            None,
            None,
            [],
            request_id("load", p4l.PREREQUISITE_ROLE, 0),
        )
        await asyncio.gather(
            *[
                coordinator.timed_generate(
                    original,
                    None,
                    None,
                    [],
                    request_id("load", role, index + 1),
                )
                for index, role in enumerate(p4l.SOURCE_ROLES)
            ]
        )
        pressure = asyncio.create_task(
            coordinator.timed_generate(
                original,
                None,
                None,
                [],
                request_id("load", p4l.PRESSURE_ROLE, 9),
            )
        )
        await asyncio.sleep(
            (p4l.SOURCE_READY_DELAY_MS + p4l.ACTION_RELEASE_DELAY_MS + 2.0) / 1000.0
        )
        continuation = asyncio.create_task(
            coordinator.timed_generate(
                original,
                None,
                None,
                [],
                request_id("continue", (p4l.N_WORKFLOW, 0), 10),
            )
        )
        await asyncio.gather(pressure, continuation)

    asyncio.run(scenario())
    snapshot = coordinator.snapshot(session)
    assert snapshot["tool_release_reason"] == "action_window_elapsed"
    assert snapshot["tool_release_after_pressure_invoke_ms"] >= (
        p4l.ACTION_RELEASE_DELAY_MS - 1.0
    )
    assert snapshot["continuation_transport_wait_count"] == 1
    assert times["continuation_ingress"] >= times["pressure_return"]
