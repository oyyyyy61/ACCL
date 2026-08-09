from offload import (
    KVBlockEntry,
    KVLocation,
    LifecycleState,
    PolicyIntent,
    PolicyIntentAction,
    ProgramState,
    SegmentAction,
    SegmentDecision,
    SegmentMeta,
    SegmentType,
    WorkflowPhase,
)


def test_program_state_tracks_ttl_epochs():
    state = ProgramState(
        program_id="program-1",
        workflow_phase=WorkflowPhase.TOOL_WAITING,
        active_node_id="planner",
    )

    assert state.ttl_epoch_for("seg-1") == 0
    assert state.bump_ttl_epoch("seg-1") == 1
    assert state.bump_ttl_epoch("seg-1") == 2
    assert state.ttl_epoch_for("seg-1") == 2


def test_segment_meta_can_be_built_from_location_table_entry():
    entry = KVBlockEntry(
        request_id="req-1",
        agent_id="planner",
        logical_block_id=3,
        location=KVLocation.D2H_COPYING,
        gpu_block_id=7,
        cpu_block_id=2,
        segment_type=SegmentType.L1,
        ref_count=4,
        version=5,
    )

    segment = SegmentMeta.from_block_entry(
        entry,
        program_id="program-1",
        node_id="node-1",
        token_range=(96, 128),
        ttl_epoch=9,
    )

    assert segment.segment_id == "req-1:3"
    assert segment.task_tier == SegmentType.L1
    assert segment.logical_block_ids == (3,)
    assert segment.token_range == (96, 128)
    assert segment.lifecycle_state == LifecycleState.DEMOTING
    assert segment.ttl_epoch == 9
    assert segment.ref_count == 4
    assert segment.version == 5


def test_policy_intent_maps_existing_segment_decisions():
    decision = SegmentDecision(
        request_id="req-1",
        logical_block_id=0,
        segment_type=SegmentType.L2_DEAD,
        action=SegmentAction.RELEASE,
        priority=5,
        reason="L2 dead release",
    )

    intent = PolicyIntent.from_policy_decision(
        decision,
        program_id="program-1",
        ttl_epoch=3,
    )

    assert intent.action == PolicyIntentAction.RELEASE
    assert intent.segment_id == "req-1:0"
    assert intent.logical_block_ids == (0,)
    assert intent.task_tier == SegmentType.L2_DEAD
    assert intent.ttl_epoch == 3


def test_policy_intent_uses_segment_metadata_when_available():
    entry = KVBlockEntry(
        request_id="req-1",
        agent_id="coder",
        logical_block_id=2,
        location=KVLocation.GPU,
        gpu_block_id=11,
        cpu_block_id=None,
        segment_type=SegmentType.L1,
        ref_count=1,
    )
    segment = SegmentMeta.from_block_entry(
        entry,
        program_id="program-1",
        segment_id="seg-hot-l1",
        ttl_epoch=4,
    )
    decision = SegmentDecision(
        request_id="req-1",
        logical_block_id=2,
        segment_type=SegmentType.L1,
        action=SegmentAction.OFFLOAD_ELIGIBLE,
        priority=70,
        reason="L1 TTL expired without GPU pressure",
    )

    intent = PolicyIntent.from_policy_decision(
        decision,
        program_id="program-1",
        segment=segment,
    )

    assert intent.action == PolicyIntentAction.OFFLOAD_ELIGIBLE
    assert intent.segment_id == "seg-hot-l1"
    assert intent.logical_block_ids == (2,)
    assert intent.ttl_epoch == 4
