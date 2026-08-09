from offload import (
    KVLocation,
    NextUseEstimator,
    NextUseEstimatorConfig,
    ProgramState,
    SegmentMeta,
    SegmentType,
    TTLEstimator,
    TTLEstimatorConfig,
    TTLState,
    WorkflowPhase,
)


def _segment(
    segment_id: str,
    node_id: str | None,
    tier: SegmentType,
    *,
    location: KVLocation = KVLocation.GPU,
    reclaimable: bool = False,
    token_range: tuple[int, int] | None = None,
    fanout: int = 1,
    ref_count: int = 1,
    recent_access_count: int = 0,
) -> SegmentMeta:
    return SegmentMeta(
        segment_id=segment_id,
        program_id="program-1",
        request_id="req-1",
        node_id=node_id,
        task_tier=tier,
        logical_block_range=(0, 1),
        token_range=token_range,
        fanout=fanout,
        ref_count=ref_count,
        recent_access_count=recent_access_count,
        location=location,
        reclaimable=reclaimable,
    )


def test_ttl_estimator_starts_and_expires_l1_l2_windows():
    state = ProgramState(program_id="program-1")
    l0 = _segment("l0", "workflow", SegmentType.L0)
    l1 = _segment("l1", "planner", SegmentType.L1)
    l2 = _segment("l2", "agent_1", SegmentType.L2_RESUME)
    dead = _segment("dead", "agent_9", SegmentType.L2_DEAD, reclaimable=True)

    estimator = TTLEstimator(
        TTLEstimatorConfig(
            default_ttl_ms=1000.0,
            min_ttl_ms=100.0,
            max_ttl_ms=600.0,
        )
    )
    segments = estimator.start_tool_wait_ttl(
        state,
        [l0, l1, l2, dead],
        current_time_ms=100.0,
        predicted_tool_ms=800.0,
    )

    assert l0.ttl_deadline is None
    assert l1.ttl_epoch == 1
    assert l1.ttl_start_time == 100.0
    assert l1.ttl_duration == 600.0
    assert l1.ttl_deadline == 700.0
    assert l1.ttl_state == TTLState.TTL_PROTECTED
    assert l2.ttl_epoch == 1
    assert dead.ttl_state == TTLState.TTL_INVALID

    estimator.refresh_ttl_states(segments, current_time_ms=701.0)

    assert l1.ttl_state == TTLState.OFFLOAD_ELIGIBLE
    assert l2.ttl_state == TTLState.OFFLOAD_ELIGIBLE


def test_ttl_estimator_invalidates_reused_segments():
    state = ProgramState(program_id="program-1")
    l1 = _segment("l1", "planner", SegmentType.L1)
    estimator = TTLEstimator()
    estimator.start_tool_wait_ttl(
        state,
        [l1],
        current_time_ms=0.0,
        predicted_tool_ms=500.0,
    )

    estimator.invalidate_on_reuse(state, [l1], reused_segment_ids={"l1"})

    assert l1.ttl_epoch == 2
    assert l1.ttl_state == TTLState.TTL_INVALID
    assert l1.ttl_start_time is None
    assert l1.ttl_deadline is None


def test_cost_benefit_ttl_extends_high_value_segments():
    state = ProgramState(program_id="program-1")
    low_value = _segment(
        "low",
        "planner",
        SegmentType.L1,
        token_range=(0, 16),
        fanout=1,
        ref_count=1,
    )
    high_value = _segment(
        "high",
        "planner",
        SegmentType.L1,
        token_range=(0, 64),
        fanout=4,
        ref_count=4,
        recent_access_count=2,
    )
    estimator = TTLEstimator(
        TTLEstimatorConfig(
            default_ttl_ms=300.0,
            max_ttl_ms=1200.0,
            cost_model_enabled=True,
            cold_start_mean_tool_ms=300.0,
            prefill_reload_ms_per_token=0.1,
            queue_wait_ms=600.0,
            memoryfulness=1.0,
        )
    )

    estimator.start_tool_wait_ttl(
        state,
        [low_value, high_value],
        current_time_ms=0.0,
        predicted_tool_ms=300.0,
    )

    assert high_value.ttl_duration is not None
    assert low_value.ttl_duration is not None
    assert high_value.ttl_duration > low_value.ttl_duration


def test_cost_benefit_ttl_shrinks_under_pressure_cost():
    state = ProgramState(program_id="program-1")
    low_pressure = _segment(
        "low-pressure",
        "planner",
        SegmentType.L1,
        token_range=(0, 64),
        fanout=4,
        ref_count=4,
    )
    high_pressure = _segment(
        "high-pressure",
        "planner",
        SegmentType.L1,
        token_range=(0, 64),
        fanout=4,
        ref_count=4,
    )
    estimator = TTLEstimator(
        TTLEstimatorConfig(
            default_ttl_ms=300.0,
            max_ttl_ms=1200.0,
            pressure_cost_factor=2.0,
            cost_model_enabled=True,
            cold_start_mean_tool_ms=300.0,
            prefill_reload_ms_per_token=0.1,
            queue_wait_ms=600.0,
            memoryfulness=1.0,
        )
    )

    estimator.start_tool_wait_ttl(
        state,
        [low_pressure],
        current_time_ms=0.0,
        predicted_tool_ms=300.0,
        gpu_pressure=0.1,
    )
    estimator.start_tool_wait_ttl(
        state,
        [high_pressure],
        current_time_ms=0.0,
        predicted_tool_ms=300.0,
        gpu_pressure=0.9,
    )

    assert high_pressure.ttl_duration is not None
    assert low_pressure.ttl_duration is not None
    assert high_pressure.ttl_duration < low_pressure.ttl_duration


def test_next_use_estimator_predicts_successor_and_prefetch_start():
    state = ProgramState(
        program_id="program-1",
        workflow_phase=WorkflowPhase.ACTIVE,
        active_node_id="planner",
        successors={
            "planner": ("agent_1", "agent_2"),
            "agent_1": ("reviewer",),
        },
        branch_state={
            "planner": "active",
            "agent_1": "pending",
            "agent_2": "pending",
            "agent_3": "waiting_external",
            "reviewer": "pending",
        },
    )
    l0 = _segment("l0", "workflow", SegmentType.L0)
    l2_cpu = _segment(
        "agent-1-local",
        "agent_1",
        SegmentType.L2_RESUME,
        location=KVLocation.CPU,
    )
    unknown = _segment("agent-3-local", "agent_3", SegmentType.L2_RESUME)
    dead = _segment("dead", "agent_9", SegmentType.L2_DEAD, reclaimable=True)

    estimator = NextUseEstimator(
        NextUseEstimatorConfig(
            default_successor_eta_ms=1000.0,
            h2d_ms=40.0,
            safety_margin_ms=10.0,
        )
    )
    estimator.estimate(
        state,
        [l0, l2_cpu, unknown, dead],
        current_time_ms=100.0,
        node_eta_ms={"agent_1": 250.0},
    )

    assert l0.next_use_time == 100.0
    assert l0.next_use_uncertain is False
    assert l2_cpu.next_use_time == 350.0
    assert l2_cpu.prefetch_start == 300.0
    assert l2_cpu.next_use_uncertain is False
    assert unknown.next_use_time is None
    assert unknown.next_use_uncertain is True
    assert dead.next_use_time is None
    assert dead.next_use_uncertain is False


def test_next_use_estimator_clears_next_use_when_workflow_done():
    state = ProgramState(
        program_id="program-1",
        workflow_phase=WorkflowPhase.DONE,
        active_node_id=None,
    )
    segment = _segment("agent-1-local", "agent_1", SegmentType.L2_RESUME)

    NextUseEstimator().estimate(state, [segment], current_time_ms=100.0)

    assert segment.next_use_time is None
    assert segment.next_use_uncertain is False
    assert segment.prefetch_start is None
