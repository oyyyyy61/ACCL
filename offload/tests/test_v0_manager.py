from offload import (
    AgentKVOffloadManager,
    CPUBlockBuffer,
    CPUBlockState,
    InMemoryGPUBlockAllocator,
    KVLocation,
    OffloadPolicyConfig,
    RequestState,
    SegmentAction,
    SegmentType,
    VLLMOffloadAdapter,
)


def test_d2h_keeps_source_gpu_blocks_until_copy_completion():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request("req0", "planner", [1, 3])

    handle = manager.call_start("req0", predicted_tool_ms=1000.0)

    assert handle is not None
    assert manager.request_state("req0") == RequestState.OFFLOADING_TO_CPU
    assert 1 in gpu_allocator.allocated
    assert 3 in gpu_allocator.allocated
    assert manager.cpu_buffer.get(0).state == CPUBlockState.D2H_COPYING
    assert manager.cpu_buffer.get(1).state == CPUBlockState.D2H_COPYING

    manager.complete_transfer(handle.transfer_id)

    assert manager.request_state("req0") == RequestState.WAITING_TOOL_CPU_RESIDENT
    assert 1 not in gpu_allocator.allocated
    assert 3 not in gpu_allocator.allocated
    entries = manager.location_table.entries_for_request("req0")
    assert [entry.location for entry in entries] == [KVLocation.CPU, KVLocation.CPU]
    assert [entry.gpu_block_id for entry in entries] == [None, None]


def test_call_finish_reloads_to_new_gpu_blocks_and_rebuilds_block_table():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request("req0", "planner", [1, 3])

    offload_handle = manager.call_start("req0")
    assert offload_handle is not None
    manager.complete_transfer(offload_handle.transfer_id)

    reload_handle = manager.call_finish("req0")

    assert reload_handle is not None
    assert manager.request_state("req0") == RequestState.UPLOADING_TO_GPU
    assert manager.cpu_buffer.get(0).state == CPUBlockState.H2D_COPYING
    assert manager.cpu_buffer.get(1).state == CPUBlockState.H2D_COPYING

    manager.complete_transfer(reload_handle.transfer_id)
    block_table = manager.admit_ready("req0")

    assert manager.request_state("req0") == RequestState.RUNNING_GPU
    assert block_table == [0, 2]
    assert manager.cpu_buffer.free_count == 4
    entries = manager.location_table.entries_for_request("req0")
    assert [entry.location for entry in entries] == [KVLocation.GPU, KVLocation.GPU]
    assert [entry.cpu_block_id for entry in entries] == [None, None]


def test_shared_blocks_are_not_selected_for_offload():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3, 4],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request(
        request_id="req0",
        agent_id="planner",
        gpu_block_ids=[1, 3, 4],
        ref_counts=[2, 1, 1],
    )

    handle = manager.call_start("req0")

    assert handle is not None
    assert handle.logical_block_ids == [1, 2]
    assert handle.source_block_ids == [3, 4]


def test_call_finish_during_d2h_starts_reload_after_d2h_completion():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request("req0", "planner", [1, 3])

    offload_handle = manager.call_start("req0")

    assert offload_handle is not None
    assert manager.call_finish("req0") is None
    reload_handle = manager.complete_transfer(offload_handle.transfer_id)

    assert reload_handle is not None
    assert manager.request_state("req0") == RequestState.UPLOADING_TO_GPU

    manager.complete_transfer(reload_handle.transfer_id)
    assert manager.admit_ready("req0") == [0, 2]


def test_payload_is_copied_to_cpu_and_restored_to_new_gpu_blocks():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
        block_size_bytes=16,
    )
    gpu_allocator.seed_block(1, b"a" * 16)
    gpu_allocator.seed_block(3, b"b" * 16)
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request("req0", "planner", [1, 3])

    offload_handle = manager.call_start("req0")
    assert offload_handle is not None
    manager.complete_transfer(offload_handle.transfer_id)

    assert manager.cpu_buffer.get(0).payload == bytearray(b"a" * 16)
    assert manager.cpu_buffer.get(1).payload == bytearray(b"b" * 16)

    reload_handle = manager.call_finish("req0")
    assert reload_handle is not None
    manager.complete_transfer(reload_handle.transfer_id)
    block_table = manager.admit_ready("req0")

    assert block_table == [0, 2]
    assert gpu_allocator.read_block(0) == b"a" * 16
    assert gpu_allocator.read_block(2) == b"b" * 16
    assert manager.cpu_buffer.get(0).payload == bytearray(16)
    assert manager.cpu_buffer.get(1).payload == bytearray(16)


def test_call_start_policy_can_keep_short_tool_wait_on_gpu():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
        offload_policy=OffloadPolicyConfig(min_predicted_tool_ms=500.0),
    )
    manager.register_request("req0", "planner", [1, 3])

    handle = manager.call_start("req0", predicted_tool_ms=100.0)

    assert handle is None
    assert manager.request_state("req0") == RequestState.WAITING_TOOL_GPU_RESIDENT
    assert manager.call_finish("req0") is None
    assert manager.admit_ready("req0") == [1, 3]


def test_call_start_policy_filters_protected_segments():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3, 4],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request(
        request_id="req0",
        agent_id="planner",
        gpu_block_ids=[1, 3, 4],
        segment_types=[SegmentType.L0, SegmentType.L1, SegmentType.L2_RESUME],
    )

    handle = manager.call_start("req0")

    assert handle is not None
    assert handle.logical_block_ids == [2]
    assert handle.source_block_ids == [4]


def test_vllm_adapter_blocks_scheduler_until_reload_updates_block_table():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
        block_size_bytes=16,
    )
    gpu_allocator.seed_block(1, b"x" * 16)
    gpu_allocator.seed_block(3, b"y" * 16)
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    adapter = VLLMOffloadAdapter(manager)
    adapter.register_request_from_block_table("req0", "planner", [1, 3])

    offload_handle = adapter.on_call_start("req0")
    assert offload_handle is not None
    assert not adapter.scheduler_admission("req0").ready

    adapter.on_transfer_complete(offload_handle.transfer_id)
    assert not adapter.scheduler_admission("req0").ready

    reload_handle = adapter.on_call_finish("req0")
    assert reload_handle is not None
    assert not adapter.scheduler_admission("req0").ready

    adapter.on_transfer_complete(reload_handle.transfer_id)
    admission = adapter.scheduler_admission("req0")
    assert admission.ready
    assert admission.block_table == [0, 2]
    assert adapter.admit_request("req0") == [0, 2]
    assert manager.request_state("req0") == RequestState.RUNNING_GPU


def test_layered_policy_protects_active_workflow_l0_prefix():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request(
        request_id="req0",
        agent_id="planner",
        gpu_block_ids=[1, 3],
        segment_types=[SegmentType.L0, SegmentType.L2_RESUME],
    )

    decisions = manager.segment_decisions("req0")
    handle = manager.call_start("req0")

    assert [decision.action for decision in decisions] == [
        SegmentAction.PROTECT,
        SegmentAction.OFFLOAD_CPU,
    ]
    assert handle is not None
    assert handle.logical_block_ids == [1]
    assert handle.source_block_ids == [3]


def test_layered_policy_uses_l1_ttl():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
        offload_policy=OffloadPolicyConfig(l1_ttl_ms=500.0),
    )
    manager.register_request(
        request_id="req0",
        agent_id="coder",
        gpu_block_ids=[1],
        segment_types=[SegmentType.L1],
    )

    short_wait = manager.segment_decisions("req0", predicted_tool_ms=100.0)
    long_wait = manager.segment_decisions("req0", predicted_tool_ms=900.0)
    pressured_wait = manager.segment_decisions(
        "req0",
        predicted_tool_ms=900.0,
        gpu_pressure=0.9,
    )

    assert short_wait[0].action == SegmentAction.KEEP_GPU
    assert long_wait[0].action == SegmentAction.OFFLOAD_ELIGIBLE
    assert pressured_wait[0].action == SegmentAction.OFFLOAD_CPU


def test_l1_ttl_expiry_without_pressure_does_not_start_d2h():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
        offload_policy=OffloadPolicyConfig(l1_ttl_ms=500.0),
    )
    manager.register_request(
        request_id="req0",
        agent_id="coder",
        gpu_block_ids=[1],
        segment_types=[SegmentType.L1],
    )

    handle = manager.call_start("req0", predicted_tool_ms=900.0, gpu_pressure=0.2)

    assert handle is None
    assert manager.request_state("req0") == RequestState.WAITING_TOOL_GPU_RESIDENT


def test_layered_selector_prioritizes_l2_history_when_cpu_buffer_is_limited():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3, 4],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=2, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request(
        request_id="req0",
        agent_id="planner",
        gpu_block_ids=[1, 3, 4],
        segment_types=[
            SegmentType.L1,
            SegmentType.L2_RESUME,
            SegmentType.L2_HISTORY,
        ],
    )

    handle = manager.call_start("req0", gpu_pressure=0.9)

    assert handle is not None
    assert handle.logical_block_ids == [1, 2]
    assert handle.source_block_ids == [3, 4]


def test_layered_policy_releases_l2_dead():
    gpu_allocator = InMemoryGPUBlockAllocator(
        num_blocks=8,
        initially_allocated=[1, 3],
    )
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=4, block_size_bytes=16),
        gpu_allocator=gpu_allocator,
    )
    manager.register_request(
        request_id="req0",
        agent_id="planner",
        gpu_block_ids=[1, 3],
        segment_types=[SegmentType.L2_DEAD, SegmentType.L2_RESUME],
    )

    decisions = manager.segment_decisions("req0")
    handle = manager.call_start("req0")

    assert [decision.action for decision in decisions] == [
        SegmentAction.RELEASE,
        SegmentAction.OFFLOAD_CPU,
    ]
    assert handle is not None
    assert handle.logical_block_ids == [1]
