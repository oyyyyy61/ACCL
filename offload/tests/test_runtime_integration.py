import sys
from pathlib import Path

import pytest

from offload import (
    AgentKVOffloadManager,
    CPUBlockBuffer,
    InMemoryGPUBlockAllocator,
    KVLocation,
    LifecycleActionExecutor,
    LifecycleDecisionStatus,
    LifecycleExecutionResult,
    PlacementPolicyEngine,
    PolicyIntentAction,
    ProgramState,
    SegmentMeta,
    SegmentType,
    SystemAction,
    SystemLifecycleAdapter,
    SystemPressure,
    TTLState,
    build_application_kv_metadata,
    merge_native_kv_metadata,
)
from offload.core.policy import OffloadPolicyConfig
from offload.core.types import RequestState


def _segment(
    segment_id: str,
    request_id: str,
    tier: SegmentType,
    *,
    location: KVLocation = KVLocation.GPU,
    ttl_state: TTLState = TTLState.OFFLOAD_ELIGIBLE,
    prefetch_start: float | None = None,
) -> SegmentMeta:
    return SegmentMeta(
        segment_id=segment_id,
        program_id="program-1",
        request_id=request_id,
        node_id="agent_1",
        task_tier=tier,
        logical_block_range=(0, 1),
        location=location,
        ttl_state=ttl_state,
        ttl_deadline=10.0,
        prefetch_start=prefetch_start,
    )


def test_merge_native_kv_metadata_preserves_native_fields_and_adds_light_bias():
    segment = _segment("seg-1", "req-1", SegmentType.L2_RESUME)
    intent = PlacementPolicyEngine().decide(
        ProgramState(program_id="program-1"),
        [segment],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )[0]
    app_metadata = build_application_kv_metadata(
        program_id="program-1",
        segments=[segment],
        intents=[intent],
    )

    merged = merge_native_kv_metadata(
        {
            "offload_trace_id": "trace-1",
            "offload_block_tier_distribution": [{"l2_resume": 1.0}],
        },
        app_metadata,
    )

    assert merged is not None
    assert merged["offload_trace_id"] == "trace-1"
    assert merged["offload_block_tier_distribution"] == [{"l2_resume": 1.0}]
    assert merged["kv_program_id"] == "program-1"
    assert merged["allowed_offload_label_weights"] == {"l2_resume": 1.0}
    assert merged["kv_policy_intents"]
    assert merged["kv_segments"]
    assert "allowed_offload_labels" not in merged


def test_merge_native_kv_metadata_drops_legacy_store_label_gate():
    segment = _segment("seg-1", "req-1", SegmentType.L2_RESUME)
    intent = PlacementPolicyEngine().decide(
        ProgramState(program_id="program-1"),
        [segment],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )[0]
    app_metadata = build_application_kv_metadata(
        program_id="program-1",
        segments=[segment],
        intents=[intent],
    )

    merged = merge_native_kv_metadata(
        {"allowed_offload_labels": ["l0", "l1"]},
        app_metadata,
    )

    assert merged is not None
    assert "allowed_offload_labels" not in merged
    assert merged["allowed_offload_label_weights"] == {"l2_resume": 1.0}


def test_lifecycle_action_executor_calls_manager_try_offload_for_d2h():
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(
            num_blocks=8,
            initially_allocated=[1],
        ),
        offload_policy=OffloadPolicyConfig(enabled=False),
    )
    manager.register_request(
        "req-1",
        "agent_1",
        [1],
        segment_types=[SegmentType.L2_RESUME],
    )
    manager.call_start("req-1")
    segment = _segment("seg-1", "req-1", SegmentType.L2_RESUME)
    intent = PlacementPolicyEngine().decide(
        ProgramState(program_id="program-1"),
        [segment],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )[0]
    decision = SystemLifecycleAdapter().arbitrate(
        [intent],
        {"seg-1": segment},
        pressure=SystemPressure(cpu_capacity_available=True),
    )[0]

    result = LifecycleActionExecutor(manager).execute([decision])[0]

    assert isinstance(result, LifecycleExecutionResult)
    assert result.executed
    assert result.transfer_handle is not None
    assert result.transfer_handle.logical_block_ids == [0]
    assert manager.request_state("req-1") == RequestState.OFFLOADING_TO_CPU


def test_lifecycle_action_executor_calls_manager_start_reload_for_h2d():
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(
            num_blocks=8,
            initially_allocated=[1],
        ),
        offload_policy=OffloadPolicyConfig(enabled=False),
    )
    manager.register_request(
        "req-1",
        "agent_1",
        [1],
        segment_types=[SegmentType.L2_RESUME],
    )
    manager.call_start("req-1")
    d2h = manager.try_offload("req-1", [0])
    manager.complete_transfer(d2h.transfer_id)

    segment = _segment(
        "seg-1",
        "req-1",
        SegmentType.L2_RESUME,
        location=KVLocation.CPU,
        prefetch_start=0.0,
    )
    intent = PlacementPolicyEngine().decide(
        ProgramState(program_id="program-1"),
        [segment],
        current_time_ms=100.0,
        gpu_pressure=0.9,
    )[0]
    decision = SystemLifecycleAdapter().arbitrate(
        [intent],
        {"seg-1": segment},
        pressure=SystemPressure(gpu_capacity_available=True),
    )[0]

    result = LifecycleActionExecutor(manager).execute([decision])[0]

    assert result.executed
    assert result.transfer_handle is not None
    assert result.transfer_handle.logical_block_ids == [0]
    assert manager.request_state("req-1") == RequestState.UPLOADING_TO_GPU


def test_lifecycle_action_executor_records_non_transfer_actions():
    segment = _segment("seg-1", "req-1", SegmentType.L2_DEAD)
    intent = PlacementPolicyEngine().decide(
        ProgramState(program_id="program-1"),
        [segment],
        current_time_ms=100.0,
    )[0]
    decision = SystemLifecycleAdapter().arbitrate([intent], {"seg-1": segment})[0]
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=1, block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(num_blocks=1),
    )

    result = LifecycleActionExecutor(manager).execute([decision])[0]

    assert decision.status == LifecycleDecisionStatus.ACCEPTED
    assert decision.system_action == SystemAction.RELEASE
    assert intent.action == PolicyIntentAction.RELEASE
    assert not result.executed
    assert result.transfer_handle is None
    assert result.reason == "release recorded; no manager API call"


def test_benchmark_live_metadata_builds_schema_from_request_blocks():
    from offload.benchmarks.dag_policy.application_metadata import (
        build_live_application_metadata,
    )
    from offload.benchmarks.dag_policy.models import DAGNode, WorkflowSpec
    from offload.benchmarks.dag_policy.request_utils import (
        LifecycleRunContext,
        build_kv_transfer_params,
    )

    planner = DAGNode(
        node_id="planner",
        agent_id="planner",
        node_type="planner",
        deps=(),
        segment_type=SegmentType.L1,
    )
    worker = DAGNode(
        node_id="agent_1",
        agent_id="agent_1",
        node_type="branch",
        deps=("planner",),
        segment_type=SegmentType.L2_RESUME,
    )
    workflow = WorkflowSpec(
        record={"task_id": "sample-1"},
        shared_text="shared context",
        shared_token_count=16,
        l0_token_count=16,
        nodes=[planner, worker],
    )

    metadata = build_live_application_metadata(
        phase="cpu_offload_preload_policy",
        workflow=workflow,
        node=worker,
        request_id="req-live",
        prompt_token_count=48,
        segment_types=[
            SegmentType.L0,
            SegmentType.L1,
            SegmentType.L2_RESUME,
        ],
        block_size=16,
        predicted_tool_ms=200.0,
        gpu_pressure=0.95,
        current_time_ms=1000.0,
    )
    merged = build_kv_transfer_params(
        min_offload_tokens=32,
        max_offload_tokens=128,
        trace_id="trace-live",
        offload_block_labels=["l0", "l1", "l2_resume"],
        offload_block_tier_distribution=[
            {"l0": 1.0},
            {"l1": 1.0},
            {"l2_resume": 1.0},
        ],
        application_metadata=metadata,
        trace_file=Path("/tmp/lifecycle-trace.jsonl"),
        lifecycle_context=LifecycleRunContext(
            run_id="run-1",
            phase="candidate",
            workflow_id="workflow-1",
        ),
        workflow_terminal=True,
    )

    assert merged is not None
    assert merged["offload_trace_id"] == "trace-live"
    assert merged["offload_lifecycle_accounting"] is True
    assert merged["offload_run_id"] == "run-1"
    assert merged["offload_phase"] == "candidate"
    assert merged["offload_workflow_id"] == "workflow-1"
    assert merged["offload_workflow_terminal"] is True
    assert merged["max_offload_tokens"] == 128
    assert merged["offload_block_tier_distribution"] == [
        {"l0": 1.0},
        {"l1": 1.0},
        {"l2_resume": 1.0},
    ]
    assert merged["kv_program_id"] == "benchmark:cpu_offload_preload_policy"
    assert merged["kv_request_node_id"] == "agent_1"
    assert "min_offload_tokens" not in merged
    assert "offload_block_labels" not in merged
    assert merged["kv_segments"]
    assert merged["kv_policy_intents"]
    assert merged["kv_intent_action_counts"]
    assert merged["allowed_offload_label_weights"]


def test_lifecycle_context_from_args_is_explicit_and_fail_closed():
    from offload.benchmarks.dag_policy.request_utils import (
        LifecycleRunContext,
        lifecycle_context_from_args,
    )

    disabled = type("Args", (), {"lifecycle_accounting": False})()
    assert (
        lifecycle_context_from_args(
            disabled,
            phase="candidate",
            workflow_id="workflow-1",
        )
        is None
    )

    enabled = type(
        "Args",
        (),
        {"lifecycle_accounting": True, "lifecycle_run_id": "run-1"},
    )()
    assert lifecycle_context_from_args(
        enabled,
        phase="candidate",
        workflow_id="workflow-1",
    ) == LifecycleRunContext("run-1", "candidate", "workflow-1")

    missing = type(
        "Args",
        (),
        {"lifecycle_accounting": True, "lifecycle_run_id": None},
    )()
    with pytest.raises(ValueError, match="lifecycle_run_id"):
        lifecycle_context_from_args(
            missing,
            phase="candidate",
            workflow_id="workflow-1",
        )


def test_lifecycle_workflow_record_identity_is_canonical():
    from offload.benchmarks.dag_policy.request_utils import (
        lifecycle_workflow_id_from_record,
    )

    first = lifecycle_workflow_id_from_record(
        {"task_id": "sample-1", "nested": {"b": 2, "a": 1}}
    )
    second = lifecycle_workflow_id_from_record(
        {"nested": {"a": 1, "b": 2}, "task_id": "sample-1"}
    )

    assert first == second
    assert first.startswith("record-sha256:")
    with pytest.raises(ValueError, match="non-empty record"):
        lifecycle_workflow_id_from_record({})


@pytest.mark.parametrize(
    "parse_args",
    [
        pytest.param(
            __import__(
                "offload.benchmarks.dag_policy.config",
                fromlist=["parse_args"],
            ).parse_args,
            id="dag-policy",
        ),
        pytest.param(
            __import__(
                "offload.benchmarks.langgraph.config",
                fromlist=["parse_args"],
            ).parse_args,
            id="langgraph",
        ),
    ],
)
def test_lifecycle_cli_requires_explicit_run_id(monkeypatch, parse_args):
    base = ["benchmark", "--model", "m", "--dataset", "d", "--output", "o"]
    monkeypatch.setattr(sys, "argv", [*base, "--lifecycle-accounting"])
    with pytest.raises(SystemExit, match="2"):
        parse_args()

    monkeypatch.setattr(
        sys,
        "argv",
        [*base, "--lifecycle-accounting", "--lifecycle-run-id", "slot-7"],
    )
    args = parse_args()
    assert args.lifecycle_accounting is True
    assert args.lifecycle_run_id == "slot-7"


@pytest.mark.parametrize(
    ("trace_file", "trace_id", "workflow_terminal", "error"),
    [
        (None, "trace-1", False, "trace_file"),
        (Path("/tmp/trace.jsonl"), None, False, "trace_id"),
        (None, None, True, "workflow_terminal"),
    ],
)
def test_benchmark_strict_lifecycle_identity_fails_closed(
    trace_file,
    trace_id,
    workflow_terminal,
    error,
):
    from offload.benchmarks.dag_policy.request_utils import (
        LifecycleRunContext,
        build_kv_transfer_params,
    )

    context = (
        None
        if workflow_terminal
        else LifecycleRunContext("run-1", "candidate", "workflow-1")
    )
    with pytest.raises(ValueError, match=error):
        build_kv_transfer_params(
            min_offload_tokens=None,
            max_offload_tokens=16,
            trace_file=trace_file,
            trace_id=trace_id,
            lifecycle_context=context,
            workflow_terminal=workflow_terminal,
        )
