from offload import (
    CacheClass,
    KVLocation,
    LifecycleDecisionStatus,
    MetadataBridge,
    PlacementPolicyEngine,
    PolicyIntentAction,
    ProgramState,
    ReuseScope,
    SegmentMeta,
    SegmentType,
    SystemAction,
    SystemLifecycleAdapter,
    SystemLifecycleConfig,
    SystemPressure,
    TTLState,
    WorkflowPhase,
    WorkflowSwitchEvaluator,
)


def _segment(
    segment_id: str,
    tier: SegmentType,
    *,
    content_hash: str | None = None,
    reuse_scope: ReuseScope = ReuseScope.WORKFLOW_LOCAL,
    fanout: int = 1,
    recent_access_count: int = 0,
    must_restore: bool = False,
    location: KVLocation = KVLocation.GPU,
    ttl_state: TTLState = TTLState.OFFLOAD_ELIGIBLE,
    prefetch_start: float | None = None,
    reclaimable: bool = False,
) -> SegmentMeta:
    return SegmentMeta(
        segment_id=segment_id,
        program_id="old-program",
        request_id="req-1",
        node_id="workflow" if tier == SegmentType.L0 else "agent_1",
        task_tier=tier,
        reuse_scope=reuse_scope,
        fanout=fanout,
        recent_access_count=recent_access_count,
        must_restore=must_restore,
        content_hash=content_hash,
        logical_block_range=(0, 1),
        location=location,
        ttl_state=ttl_state,
        ttl_deadline=50.0,
        prefetch_start=prefetch_start,
        reclaimable=reclaimable,
    )


def test_workflow_switch_evaluator_reclassifies_old_segments():
    old_state = ProgramState(
        program_id="old-program",
        workflow_phase=WorkflowPhase.ACTIVE,
        current_l0_hashes={"old-l0"},
    )
    reusable_l0 = _segment(
        "old-l0",
        SegmentType.L0,
        content_hash="shared-l0",
    )
    hot_l1 = _segment(
        "hot-l1",
        SegmentType.L1,
        fanout=4,
        recent_access_count=3,
    )
    cold_l2 = _segment(
        "cold-l2",
        SegmentType.L2_HISTORY,
        reuse_scope=ReuseScope.BRANCH_LOCAL,
    )
    dead = _segment(
        "dead",
        SegmentType.L2_DEAD,
        reclaimable=True,
    )

    result = WorkflowSwitchEvaluator().evaluate(
        old_state,
        [reusable_l0, hot_l1, cold_l2, dead],
        new_program_id="new-program",
        new_l0_hashes={"shared-l0"},
        successors={"planner": ["agent_1"]},
    )

    assert old_state.workflow_phase == WorkflowPhase.SWITCHING
    assert result.new_program_state.program_id == "new-program"
    assert result.new_program_state.workflow_phase == WorkflowPhase.ACTIVE
    assert result.new_program_state.successors["planner"] == ("agent_1",)
    assert reusable_l0.cache_class == CacheClass.GLOBAL_CACHE
    assert reusable_l0.reclaimable is False
    assert hot_l1.cache_class == CacheClass.POST_WORKFLOW_COLD
    assert hot_l1.reclaimable is False
    assert cold_l2.cache_class == CacheClass.RECLAIMABLE
    assert dead.cache_class == CacheClass.RECLAIMABLE
    assert all(not segment.workflow_active for segment in result.segments)


def test_metadata_bridge_serializes_segments_and_policy_intents():
    state = ProgramState(
        program_id="program-1",
        workflow_phase=WorkflowPhase.TOOL_WAITING,
    )
    l2 = _segment(
        "l2",
        SegmentType.L2_RESUME,
        content_hash="hash-l2",
    )
    l2.program_id = "program-1"
    intent = PlacementPolicyEngine().decide(
        state,
        [l2],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )[0]

    metadata = MetadataBridge().build_request_metadata(
        program_id="program-1",
        segments=[l2],
        intents=[intent],
        extra={"trace_id": "trace-1"},
    )

    assert metadata["kv_program_id"] == "program-1"
    assert metadata["trace_id"] == "trace-1"
    assert metadata["kv_segments"][0]["segment_id"] == "l2"
    assert metadata["kv_segments"][0]["task_tier"] == "l2_resume"
    assert metadata["kv_policy_intents"][0]["action"] == "offload_request"
    assert metadata["kv_policy_intents"][0]["logical_block_ids"] == [0]
    assert metadata["allowed_offload_label_weights"] == {"l2_resume": 1.0}
    assert "allowed_offload_labels" not in metadata


def test_system_lifecycle_adapter_arbitrates_offload_prefetch_and_release():
    state = ProgramState(program_id="program-1")
    gpu_segment = _segment("gpu-l2", SegmentType.L2_RESUME)
    cpu_segment = _segment(
        "cpu-l2",
        SegmentType.L2_RESUME,
        location=KVLocation.CPU,
        prefetch_start=10.0,
    )
    dead = _segment(
        "dead",
        SegmentType.L2_DEAD,
        ttl_state=TTLState.TTL_INVALID,
        reclaimable=True,
    )
    for segment in (gpu_segment, cpu_segment, dead):
        segment.program_id = "program-1"

    intents = PlacementPolicyEngine().decide(
        state,
        [gpu_segment, cpu_segment, dead],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )
    decisions = SystemLifecycleAdapter().arbitrate(
        intents,
        {segment.segment_id: segment for segment in (gpu_segment, cpu_segment, dead)},
        pressure=SystemPressure(
            gpu_capacity_available=True,
            cpu_capacity_available=True,
        ),
    )
    by_id = {decision.intent.segment_id: decision for decision in decisions}

    assert by_id["gpu-l2"].status == LifecycleDecisionStatus.ACCEPTED
    assert by_id["gpu-l2"].system_action == SystemAction.SCHEDULE_D2H
    assert by_id["cpu-l2"].status == LifecycleDecisionStatus.ACCEPTED
    assert by_id["cpu-l2"].system_action == SystemAction.SCHEDULE_H2D
    assert by_id["dead"].status == LifecycleDecisionStatus.ACCEPTED
    assert by_id["dead"].system_action == SystemAction.RELEASE


def test_system_lifecycle_adapter_defers_when_capacity_is_unavailable():
    state = ProgramState(program_id="program-1")
    gpu_segment = _segment("gpu-l2", SegmentType.L2_RESUME)
    gpu_segment.program_id = "program-1"
    intent = PlacementPolicyEngine().decide(
        state,
        [gpu_segment],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )[0]

    decision = SystemLifecycleAdapter().arbitrate(
        [intent],
        {"gpu-l2": gpu_segment},
        pressure=SystemPressure(cpu_capacity_available=False),
    )[0]

    assert decision.status == LifecycleDecisionStatus.DEFERRED
    assert decision.system_action == SystemAction.NOOP
    assert decision.reason == "CPU capacity unavailable"


def test_system_lifecycle_adapter_can_defer_direct_release():
    state = ProgramState(program_id="program-1")
    dead = _segment(
        "dead",
        SegmentType.L2_DEAD,
        ttl_state=TTLState.TTL_INVALID,
        reclaimable=True,
    )
    dead.program_id = "program-1"
    intent = PlacementPolicyEngine().decide(
        state,
        [dead],
        current_time_ms=100.0,
    )[0]

    decision = SystemLifecycleAdapter(
        SystemLifecycleConfig(allow_direct_release=False)
    ).arbitrate([intent], {"dead": dead})[0]

    assert intent.action == PolicyIntentAction.RELEASE
    assert decision.status == LifecycleDecisionStatus.DEFERRED
    assert decision.system_action == SystemAction.MARK_RECLAIMABLE
