from offload import (
    KVLocation,
    PlacementPolicyConfig,
    PlacementPolicyEngine,
    PolicyIntentAction,
    ProgramState,
    SegmentMeta,
    SegmentType,
    TTLState,
    WorkflowPhase,
)


def _segment(
    segment_id: str,
    tier: SegmentType,
    *,
    node_id: str | None = "agent_1",
    location: KVLocation = KVLocation.GPU,
    ttl_state: TTLState = TTLState.OFFLOAD_ELIGIBLE,
    ttl_deadline: float | None = 50.0,
    next_use_time: float | None = None,
    prefetch_start: float | None = None,
    reclaimable: bool = False,
) -> SegmentMeta:
    return SegmentMeta(
        segment_id=segment_id,
        program_id="program-1",
        request_id="req-1",
        node_id=node_id,
        task_tier=tier,
        logical_block_range=(0, 1),
        location=location,
        ttl_state=ttl_state,
        ttl_deadline=ttl_deadline,
        next_use_time=next_use_time,
        prefetch_start=prefetch_start,
        reclaimable=reclaimable,
    )


def _state() -> ProgramState:
    return ProgramState(
        program_id="program-1",
        workflow_phase=WorkflowPhase.TOOL_WAITING,
        active_node_id="planner",
    )


def test_placement_engine_protects_copying_and_l0_segments():
    state = _state()
    copying = _segment(
        "copying",
        SegmentType.L2_RESUME,
        location=KVLocation.D2H_COPYING,
    )
    l0 = _segment("l0", SegmentType.L0, node_id="workflow")

    intents = PlacementPolicyEngine().decide(
        state,
        [copying, l0],
        current_time_ms=100.0,
        gpu_pressure=0.99,
    )

    assert [intent.action for intent in intents] == [
        PolicyIntentAction.KEEP_GPU_PROTECTED,
        PolicyIntentAction.KEEP_GPU_PROTECTED,
    ]
    assert intents[0].reason == "copy in progress"
    assert intents[1].reason == "active workflow L0 protected"


def test_placement_engine_pressure_gates_l1_after_ttl_expiry():
    state = _state()
    l1 = _segment("l1", SegmentType.L1, node_id="planner")

    low_pressure = PlacementPolicyEngine().decide(
        state,
        [l1],
        current_time_ms=100.0,
        gpu_pressure=0.2,
    )
    high_pressure = PlacementPolicyEngine().decide(
        state,
        [l1],
        current_time_ms=100.0,
        gpu_pressure=0.95,
    )

    assert low_pressure[0].action == PolicyIntentAction.OFFLOAD_ELIGIBLE
    assert high_pressure[0].action == PolicyIntentAction.OFFLOAD_REQUEST


def test_placement_engine_offloads_l2_when_ttl_expired_and_next_use_safe():
    state = _state()
    l2_resume = _segment(
        "l2-resume",
        SegmentType.L2_RESUME,
        next_use_time=1000.0,
    )
    l2_history = _segment(
        "l2-history",
        SegmentType.L2_HISTORY,
        next_use_time=None,
    )

    intents = PlacementPolicyEngine().decide(
        state,
        [l2_resume, l2_history],
        current_time_ms=100.0,
        gpu_pressure=0.1,
    )

    assert [intent.action for intent in intents] == [
        PolicyIntentAction.OFFLOAD_REQUEST,
        PolicyIntentAction.OFFLOAD_REQUEST,
    ]
    assert intents[0].priority == 20
    assert intents[1].priority == 10


def test_placement_engine_delays_offload_when_next_use_is_too_near():
    state = _state()
    l2 = _segment(
        "l2-near",
        SegmentType.L2_RESUME,
        next_use_time=180.0,
    )
    engine = PlacementPolicyEngine(
        PlacementPolicyConfig(d2h_ms=40.0, h2d_ms=40.0, safety_margin_ms=10.0)
    )

    intents = engine.decide(
        state,
        [l2],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )

    assert intents[0].action == PolicyIntentAction.KEEP_GPU_PROTECTED
    assert intents[0].reason == "next use too near for safe offload"


def test_placement_engine_prefetches_cpu_resident_segments_when_due():
    state = _state()
    cpu_segment = _segment(
        "cpu-l2",
        SegmentType.L2_RESUME,
        location=KVLocation.CPU,
        prefetch_start=90.0,
        next_use_time=150.0,
    )
    not_due = _segment(
        "cpu-not-due",
        SegmentType.L2_RESUME,
        location=KVLocation.CPU,
        prefetch_start=200.0,
        next_use_time=260.0,
    )

    intents = PlacementPolicyEngine().decide(
        state,
        [cpu_segment, not_due],
        current_time_ms=100.0,
    )

    assert len(intents) == 1
    assert intents[0].action == PolicyIntentAction.PREFETCH_GPU
    assert intents[0].segment_id == "cpu-l2"


def test_placement_engine_releases_l2_dead_directly():
    state = _state()
    dead = _segment(
        "dead",
        SegmentType.L2_DEAD,
        node_id="agent_9",
        reclaimable=True,
        ttl_state=TTLState.TTL_INVALID,
    )

    intents = PlacementPolicyEngine().decide(
        state,
        [dead],
        current_time_ms=100.0,
    )

    assert intents[0].action == PolicyIntentAction.RELEASE
    assert intents[0].reason == "L2 dead direct release"
