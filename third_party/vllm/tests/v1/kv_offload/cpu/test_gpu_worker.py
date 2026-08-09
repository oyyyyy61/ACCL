# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random
import threading
import time
import uuid
from collections.abc import Callable, Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import (
    MAX_BATCH_COPY_DESCRIPTORS,
    CPUOffloadingWorker,
    SingleDirectionOffloadingHandler,
    _allocate_page_aligned_cpu_memory,
    _carve_cpu_tensor_views,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

NUM_GPU_BLOCKS = [64]
NUM_CPU_BLOCKS = [256]
GPU_PAGE_SIZES = [512, 1024]
BLOCK_SIZE_FACTORS = [1, 3]
NUM_TENSORS = [4]
SEEDS = [0]
DEVICE_TYPE = current_platform.device_type
DEVICES = [f"{DEVICE_TYPE}:0"]
NUM_MAPPINGS = [3]
NUM_MAPPINGS_PER_GROUP = [2]


@pytest.fixture
def cpu_worker_factory() -> Generator[Callable[..., CPUOffloadingWorker], None, None]:
    workers: list[CPUOffloadingWorker] = []

    def create(**kwargs) -> CPUOffloadingWorker:
        worker = CPUOffloadingWorker(**kwargs)
        workers.append(worker)
        return worker

    yield create

    for worker in reversed(workers):
        worker.shutdown()


def _new_pin_test_worker() -> CPUOffloadingWorker:
    worker = CPUOffloadingWorker.__new__(CPUOffloadingWorker)
    worker._mmap_region = None
    worker._cpu_allocation = torch.zeros(128, dtype=torch.int8)
    worker._cpu_allocation_backing = worker._cpu_allocation
    worker.cpu_tensors = [
        worker._cpu_allocation[:64].view(4, 16),
        worker._cpu_allocation[64:].view(4, 16),
    ]
    worker._manually_pinned_tensors = []
    worker._cpu_memory_pinned = False
    worker._cpu_memory_ready = False
    worker._pin_error = None
    worker._lifecycle_lock = threading.RLock()
    worker._closing = False
    worker.pin_thread = None
    worker._load_handler = MagicMock()
    worker._store_handler_shutdown = False
    worker._load_handler_shutdown = False
    return worker


def test_cpu_allocation_is_page_aligned_and_isolated() -> None:
    backing, allocation = _allocate_page_aligned_cpu_memory(
        4097,
        pin_memory=False,
    )

    page_size = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    assert allocation.data_ptr() % page_size == 0
    assert allocation.nbytes % page_size == 0
    assert allocation.nbytes >= 4097
    assert allocation.untyped_storage().data_ptr() == backing.data_ptr()
    assert (
        allocation.data_ptr() + allocation.nbytes <= backing.data_ptr() + backing.nbytes
    )


def test_carve_cpu_tensor_views_preserves_block_major_slice_offset() -> None:
    num_blocks = 3
    page_sizes = [5, 7, 4]
    row_size = sum(page_sizes)
    prefix_size = 13
    backing = torch.full(
        (prefix_size + num_blocks * row_size,),
        -1,
        dtype=torch.int8,
    )
    allocation = backing[prefix_size:]

    views = _carve_cpu_tensor_views(allocation, num_blocks, page_sizes)

    assert [view.stride() for view in views] == [(row_size, 1)] * len(page_sizes)
    assert [view.data_ptr() - allocation.data_ptr() for view in views] == [0, 5, 12]
    for value, view in enumerate(views, start=1):
        view.fill_(value)

    expected_row = torch.tensor(
        [*[1] * 5, *[2] * 7, *[3] * 4],
        dtype=torch.int8,
    )
    torch.testing.assert_close(
        allocation.view(num_blocks, row_size),
        expected_row.expand(num_blocks, -1),
    )
    torch.testing.assert_close(
        backing[:prefix_size],
        torch.full((prefix_size,), -1, dtype=torch.int8),
    )


def test_pin_cpu_tensors_registers_contiguous_allocation_once(monkeypatch) -> None:
    worker = _new_pin_test_worker()
    cudart = MagicMock()
    cudart.cudaHostRegister.return_value = SimpleNamespace(value=0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)

    worker._pin_cpu_tensors()

    cudart.cudaHostRegister.assert_called_once_with(
        worker._cpu_allocation.data_ptr(), worker._cpu_allocation.nbytes, 0
    )
    assert worker._cpu_memory_pinned
    assert worker._manually_pinned_tensors == [worker._cpu_allocation]


def test_pin_cpu_tensors_failure_is_propagated(monkeypatch) -> None:
    worker = _new_pin_test_worker()
    cudart = MagicMock()
    cudart.cudaHostRegister.return_value = SimpleNamespace(value=712)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)

    worker._pin_cpu_tensors()

    assert not worker._cpu_memory_pinned
    assert worker._manually_pinned_tensors == []
    with pytest.raises(RuntimeError, match="code=712"):
        worker._ensure_cpu_memory_ready()
    worker._load_handler.configure_cpu_load_backend.assert_not_called()


def test_pin_cpu_tensors_exception_is_propagated(monkeypatch) -> None:
    worker = _new_pin_test_worker()
    cudart = MagicMock()
    cudart.cudaHostRegister.side_effect = OSError("CUDA runtime unavailable")
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)

    worker._pin_cpu_tensors()

    assert not worker._cpu_memory_pinned
    with pytest.raises(RuntimeError, match="CUDA runtime unavailable") as exc_info:
        worker._ensure_cpu_memory_ready()
    assert isinstance(exc_info.value.__cause__, OSError)
    worker._load_handler.configure_cpu_load_backend.assert_not_called()


def test_shutdown_releases_registration_once(monkeypatch) -> None:
    worker = _new_pin_test_worker()
    worker._store_handler = MagicMock()
    worker._load_handler = MagicMock()
    worker._manually_pinned_tensors = [worker._cpu_allocation]
    worker._shutdown = False
    cudart = MagicMock()
    cudart.cudaHostUnregister.return_value = SimpleNamespace(value=0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)

    worker.shutdown()
    worker.shutdown()

    worker._store_handler.shutdown.assert_called_once_with()
    worker._load_handler.shutdown.assert_called_once_with()
    cudart.cudaHostUnregister.assert_called_once()
    assert worker.cpu_tensors == []
    assert worker._cpu_allocation is None


def test_shutdown_unregister_failure_is_retryable(monkeypatch) -> None:
    worker = _new_pin_test_worker()
    worker._store_handler = MagicMock()
    worker._load_handler = MagicMock()
    worker._manually_pinned_tensors = [worker._cpu_allocation]
    worker._shutdown = False
    cudart = MagicMock()
    cudart.cudaHostUnregister.side_effect = [
        SimpleNamespace(value=712),
        SimpleNamespace(value=0),
    ]
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)

    with pytest.raises(RuntimeError, match="code=712"):
        worker.shutdown()
    assert not worker._shutdown
    assert worker._cpu_allocation is not None
    assert worker._manually_pinned_tensors == [worker._cpu_allocation]

    worker.shutdown()

    worker._store_handler.shutdown.assert_called_once_with()
    worker._load_handler.shutdown.assert_called_once_with()
    assert cudart.cudaHostUnregister.call_count == 2
    assert worker._shutdown


def test_shutdown_transfer_sync_failure_is_retryable(monkeypatch) -> None:
    worker = _new_pin_test_worker()
    worker._store_handler = MagicMock()
    worker._store_handler.shutdown.side_effect = [OSError("sync failed"), None]
    worker._load_handler = MagicMock()
    worker._manually_pinned_tensors = [worker._cpu_allocation]
    worker._shutdown = False
    cudart = MagicMock()
    cudart.cudaHostUnregister.return_value = SimpleNamespace(value=0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)

    with pytest.raises(RuntimeError, match="synchronize"):
        worker.shutdown()
    assert not worker._shutdown
    assert worker._cpu_allocation is not None
    cudart.cudaHostUnregister.assert_not_called()

    worker.shutdown()

    assert worker._store_handler.shutdown.call_count == 2
    worker._load_handler.shutdown.assert_called_once_with()
    cudart.cudaHostUnregister.assert_called_once()
    assert worker._shutdown


def test_submit_is_rejected_after_shutdown() -> None:
    worker = _new_pin_test_worker()
    worker._store_handler = MagicMock()
    worker._load_handler = MagicMock()
    worker._shutdown = False

    worker.shutdown()

    with pytest.raises(RuntimeError, match="shutting down"):
        worker.submit_store(1, MagicMock(), MagicMock())
    worker._store_handler.transfer_async.assert_not_called()


def test_shutdown_waits_for_concurrent_submit() -> None:
    worker = _new_pin_test_worker()
    worker._store_handler = MagicMock()
    worker._load_handler = MagicMock()
    worker._shutdown = False
    worker._cpu_memory_ready = True
    submit_started = threading.Event()
    allow_submit_to_finish = threading.Event()
    shutdown_called = threading.Event()

    def transfer_async(*_args) -> bool:
        submit_started.set()
        assert allow_submit_to_finish.wait(timeout=5)
        return True

    worker._store_handler.transfer_async.side_effect = transfer_async
    worker._store_handler.shutdown.side_effect = shutdown_called.set
    submit_thread = threading.Thread(
        target=worker.submit_store,
        args=(1, MagicMock(), MagicMock()),
    )
    shutdown_thread = threading.Thread(target=worker.shutdown)

    submit_thread.start()
    assert submit_started.wait(timeout=5)
    shutdown_thread.start()
    assert not shutdown_called.wait(timeout=0.05)
    allow_submit_to_finish.set()
    submit_thread.join(timeout=5)
    shutdown_thread.join(timeout=5)

    assert not submit_thread.is_alive()
    assert not shutdown_thread.is_alive()
    assert shutdown_called.is_set()
    worker._store_handler.shutdown.assert_called_once_with()
    assert worker._shutdown


def test_submit_copy_batches_limits_driver_batch_size() -> None:
    handler = MagicMock()
    num_descriptors = MAX_BATCH_COPY_DESCRIPTORS * 2 + 17
    src = torch.arange(num_descriptors, dtype=torch.int64)
    dst = src + num_descriptors
    sizes = src + 2 * num_descriptors

    SingleDirectionOffloadingHandler._submit_copy_batches(
        handler,
        src,
        dst,
        sizes,
        is_src_access_order_any=True,
    )

    calls = handler._swap_blocks_batch.call_args_list
    assert [len(call.args[0]) for call in calls] == [
        MAX_BATCH_COPY_DESCRIPTORS,
        MAX_BATCH_COPY_DESCRIPTORS,
        17,
    ]
    for tensor_index, expected in enumerate((src, dst, sizes)):
        assert torch.equal(
            torch.cat([call.args[tensor_index] for call in calls]), expected
        )
    assert all(call.kwargs["is_src_access_order_any"] for call in calls)


@pytest.mark.parametrize("gpu_to_cpu", [True, False])
@pytest.mark.parametrize("num_mappings", NUM_MAPPINGS)
@pytest.mark.parametrize("gpu_page_size_bytes", GPU_PAGE_SIZES)
@pytest.mark.parametrize("block_size_factor", BLOCK_SIZE_FACTORS)
@pytest.mark.parametrize("num_gpu_blocks", NUM_GPU_BLOCKS)
@pytest.mark.parametrize("num_cpu_blocks", NUM_CPU_BLOCKS)
@pytest.mark.parametrize("num_tensors", NUM_TENSORS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_shared_memory", [False, True])
@torch.inference_mode()
def test_transfer(
    default_vllm_config,
    cpu_worker_factory,
    gpu_to_cpu: bool,
    num_mappings: int,
    gpu_page_size_bytes: int,
    block_size_factor: int,
    num_gpu_blocks: int,
    num_cpu_blocks: int,
    num_tensors: int,
    seed: int,
    device: str,
    use_shared_memory: bool,
) -> None:
    set_random_seed(seed)

    # build CanonicalKVCacheTensor list: one per tensor
    kv_cache_tensors: list[CanonicalKVCacheTensor] = []
    for i in range(num_tensors):
        gpu_tensor = torch.zeros(
            (num_gpu_blocks, gpu_page_size_bytes),
            dtype=torch.int8,
            device=device,
        )
        kv_cache_tensors.append(
            CanonicalKVCacheTensor(
                tensor=gpu_tensor,
                page_size_bytes=gpu_page_size_bytes,
            )
        )

    # one group containing all tensors, one data ref per tensor
    kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]] = [
        [
            CanonicalKVCacheRef(
                tensor_idx=i,
                page_size_bytes=gpu_page_size_bytes,
            )
            for i in range(num_tensors)
        ]
    ]

    kv_caches = CanonicalKVCaches(
        tensors=kv_cache_tensors,
        group_data_refs=kv_cache_groups_data_refs,
    )

    mmap_region: SharedOffloadRegion | None = None
    if use_shared_memory:
        cpu_page_size = round_up(
            gpu_page_size_bytes * num_tensors * block_size_factor,
            SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        )
        mmap_region = SharedOffloadRegion(
            instance_id=str(uuid.uuid4()),
            num_blocks=num_cpu_blocks,
            rank=0,
            kv_bytes_per_block=cpu_page_size,
            cpu_page_size=cpu_page_size,
        )

    worker = cpu_worker_factory(
        kv_caches=kv_caches,
        block_size_factor=block_size_factor,
        num_cpu_blocks=num_cpu_blocks,
        mmap_region=mmap_region,
    )

    # select block mappings
    gpu_blocks = random.sample(range(num_gpu_blocks), num_mappings * block_size_factor)
    cpu_blocks = random.sample(range(num_cpu_blocks), num_mappings)

    # expand cpu blocks to gpu-page granularity for uniform comparison:
    # each cpu block maps to block_size_factor consecutive sub-blocks
    cpu_blocks_expanded = [
        cpu_block * block_size_factor + j
        for cpu_block in cpu_blocks
        for j in range(block_size_factor)
    ]

    # maybe skip some GPU blocks to test reading/writing from the middle of a CPU block
    blocks_to_skip = block_size_factor - 1
    if blocks_to_skip > 0:
        gpu_blocks = gpu_blocks[blocks_to_skip:]
        cpu_blocks_expanded = cpu_blocks_expanded[blocks_to_skip:]

    # set transfer direction
    if gpu_to_cpu:
        handler = worker._store_handler
        src_spec = GPULoadStoreSpec(
            gpu_blocks, group_sizes=(len(gpu_blocks),), block_indices=(blocks_to_skip,)
        )
        dst_spec = CPULoadStoreSpec(cpu_blocks)
        dst_to_src = dict(zip(cpu_blocks_expanded, gpu_blocks))
        num_dst_sub_blocks = num_gpu_blocks
    else:
        handler = worker._load_handler
        src_spec = CPULoadStoreSpec(cpu_blocks)
        dst_spec = GPULoadStoreSpec(
            gpu_blocks, group_sizes=(len(gpu_blocks),), block_indices=(blocks_to_skip,)
        )
        dst_to_src = dict(zip(gpu_blocks, cpu_blocks_expanded))
        num_dst_sub_blocks = num_gpu_blocks

    # randomize src and dst tensors before transfer
    for tensor in handler.src_tensors:
        tensor.random_()
    for tensor in handler.dst_tensors:
        tensor.random_()

    # clone src and dst tensors before transfer
    orig_src_tensors = [x.clone() for x in handler.src_tensors]
    orig_dst_tensors = [x.clone() for x in handler.dst_tensors]

    # call transfer function via public API
    start_time = time.time()
    if gpu_to_cpu:
        assert worker.submit_store(1, src_spec, dst_spec)
    else:
        assert worker.submit_load(1, src_spec, dst_spec)
    assert worker._cpu_memory_ready
    assert worker.pin_thread is None
    assert {x.job_id for x in handler._transfers} == {1}

    # wait for transfer to complete
    end_time = time.time() + 10
    while time.time() < end_time:
        finished = worker.get_finished()
        if finished:
            assert finished[0].job_id == 1
            assert finished[0].success
            assert finished[0].transfer_size == (
                len(gpu_blocks)
                * sum([x.page_size_bytes for x in handler.kv_cache_groups_data_refs[0]])
            )
            assert finished[0].transfer_time > 0
            assert finished[0].transfer_time < (time.time() - start_time)
            break
        time.sleep(0.1)

    # verify src tensors did not change
    for orig_tensor, tensor in zip(orig_src_tensors, handler.src_tensors):
        assert torch.equal(orig_tensor, tensor)

    # verify dst tensors at gpu-page granularity.
    for src_tensor, dst_tensor, orig_dst_tensor in zip(
        handler.src_tensors,
        handler.dst_tensors,
        orig_dst_tensors,
    ):
        # view both GPU and CPU tensors as (n, gpu_page_size_bytes) for comparison.
        src_view = src_tensor.reshape(-1, gpu_page_size_bytes)
        dst_view = dst_tensor.reshape(-1, gpu_page_size_bytes)
        orig_dst_view = orig_dst_tensor.reshape(-1, gpu_page_size_bytes)
        for dst_sub_block in range(num_dst_sub_blocks):
            src_sub_block = dst_to_src.get(dst_sub_block)
            if src_sub_block is not None:
                expected = src_view[src_sub_block]
            else:
                expected = orig_dst_view[dst_sub_block]
            torch.testing.assert_close(dst_view[dst_sub_block].cpu(), expected.cpu())

    # Drop loop-variable refs so mmap_obj has no exported buffers at cleanup.
    del orig_tensor, tensor, src_tensor, dst_tensor, orig_dst_tensor
    del src_view, dst_view, orig_dst_view, expected

    worker.shutdown()
    if mmap_region:
        mmap_region.cleanup()


@torch.inference_mode()
def test_layerwise_load(default_vllm_config, cpu_worker_factory) -> None:
    num_layers = 3
    layer_names = tuple(f"model.layers.{idx}.self_attn" for idx in range(num_layers))
    layer_page_size_bytes = 256
    page_size_bytes = num_layers * layer_page_size_bytes
    num_gpu_blocks = 8
    num_cpu_blocks = 16

    gpu_tensor = torch.zeros(
        (num_gpu_blocks, page_size_bytes),
        dtype=torch.int8,
        device=f"{DEVICE_TYPE}:0",
    )
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=gpu_tensor,
                page_size_bytes=page_size_bytes,
            )
        ],
        group_data_refs=[
            [
                CanonicalKVCacheRef(
                    tensor_idx=0,
                    page_size_bytes=page_size_bytes,
                )
            ]
        ],
    )
    worker = cpu_worker_factory(
        kv_caches=kv_caches,
        block_size_factor=1,
        num_cpu_blocks=num_cpu_blocks,
    )
    assert worker.configure_layerwise_load(layer_names)

    cpu_blocks = [2, 3]
    gpu_blocks = [5, 6]
    worker.cpu_tensors[0].random_()
    expected = worker.cpu_tensors[0][cpu_blocks].clone()

    assert worker.submit_load(
        11,
        CPULoadStoreSpec(cpu_blocks),
        GPULoadStoreSpec(
            gpu_blocks,
            group_sizes=(len(gpu_blocks),),
            block_indices=(0,),
        ),
    )
    transfer = worker._load_handler._transfers[0]
    assert len(transfer.layer_events) == num_layers

    for layer_name in layer_names:
        worker.wait_for_layer_load(layer_name)
    worker.wait({11})

    torch.testing.assert_close(gpu_tensor[gpu_blocks].cpu(), expected)
    finished = worker.get_finished()
    assert len(finished) == 1
    assert finished[0].job_id == 11
    assert finished[0].transfer_size == len(gpu_blocks) * page_size_bytes
    worker.shutdown()


@torch.inference_mode()
def test_layerwise_load_separate_tensors(
    default_vllm_config, cpu_worker_factory
) -> None:
    num_layers = 3
    layer_names = tuple(f"model.layers.{idx}.self_attn" for idx in range(num_layers))
    page_size_bytes = 256
    num_gpu_blocks = 8
    num_cpu_blocks = 16

    gpu_tensors = [
        torch.zeros(
            (num_gpu_blocks, page_size_bytes),
            dtype=torch.int8,
            device=f"{DEVICE_TYPE}:0",
        )
        for _ in range(num_layers)
    ]
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=tensor,
                page_size_bytes=page_size_bytes,
            )
            for tensor in gpu_tensors
        ],
        group_data_refs=[
            [
                CanonicalKVCacheRef(
                    tensor_idx=idx,
                    page_size_bytes=page_size_bytes,
                )
                for idx in range(num_layers)
            ]
        ],
    )
    worker = cpu_worker_factory(
        kv_caches=kv_caches,
        block_size_factor=1,
        num_cpu_blocks=num_cpu_blocks,
    )
    assert worker.configure_layerwise_load(layer_names)

    cpu_blocks = [2, 3]
    gpu_blocks = [5, 6]
    expected = []
    for tensor in worker.cpu_tensors:
        tensor.random_()
        expected.append(tensor[cpu_blocks].clone())

    assert worker.submit_load(
        12,
        CPULoadStoreSpec(cpu_blocks),
        GPULoadStoreSpec(
            gpu_blocks,
            group_sizes=(len(gpu_blocks),),
            block_indices=(0,),
        ),
    )
    transfer = worker._load_handler._transfers[0]
    assert len(transfer.layer_events) == num_layers

    for layer_name in layer_names:
        worker.wait_for_layer_load(layer_name)
    worker.wait({12})

    for gpu_tensor, expected_tensor in zip(gpu_tensors, expected):
        torch.testing.assert_close(gpu_tensor[gpu_blocks].cpu(), expected_tensor)
    finished = worker.get_finished()
    assert len(finished) == 1
    assert finished[0].job_id == 12
    assert finished[0].transfer_size == (len(gpu_blocks) * page_size_bytes * num_layers)
    worker.shutdown()


@pytest.mark.parametrize("gpu_to_cpu", [True, False])
@pytest.mark.parametrize("num_mappings_per_group", NUM_MAPPINGS_PER_GROUP)
@pytest.mark.parametrize("gpu_page_size_bytes", GPU_PAGE_SIZES)
@pytest.mark.parametrize("block_size_factor", BLOCK_SIZE_FACTORS)
@pytest.mark.parametrize("num_gpu_blocks", NUM_GPU_BLOCKS)
@pytest.mark.parametrize("num_cpu_blocks", NUM_CPU_BLOCKS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_transfer_multi_group(
    default_vllm_config,
    cpu_worker_factory,
    gpu_to_cpu: bool,
    num_mappings_per_group: int,
    gpu_page_size_bytes: int,
    block_size_factor: int,
    num_gpu_blocks: int,
    num_cpu_blocks: int,
    seed: int,
    device: str,
) -> None:
    """Test transfers with three KV cache groups:
    - Group 0: aligned transfer with num_mappings_per_group blocks
    - Group 1: zero blocks (empty group)
    - Group 2: unaligned CPU->GPU transfer (logical_offset=block_size_factor-1,
      causing the implementation to skip source sub-blocks) with
      num_mappings_per_group blocks
    """
    set_random_seed(seed)

    # 3 groups, each with 2 tensors
    num_groups = 3
    tensors_per_group = 2
    num_tensors = num_groups * tensors_per_group
    kv_cache_tensors: list[CanonicalKVCacheTensor] = []
    for _ in range(num_tensors):
        gpu_tensor = torch.zeros(
            (num_gpu_blocks, gpu_page_size_bytes),
            dtype=torch.int8,
            device=device,
        )
        kv_cache_tensors.append(
            CanonicalKVCacheTensor(
                tensor=gpu_tensor,
                page_size_bytes=gpu_page_size_bytes,
            )
        )

    kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]] = [
        [
            CanonicalKVCacheRef(
                tensor_idx=g * tensors_per_group + i,
                page_size_bytes=gpu_page_size_bytes,
            )
            for i in range(tensors_per_group)
        ]
        for g in range(num_groups)
    ]

    canonical_kv_caches = CanonicalKVCaches(
        tensors=kv_cache_tensors, group_data_refs=kv_cache_groups_data_refs
    )

    worker = cpu_worker_factory(
        kv_caches=canonical_kv_caches,
        block_size_factor=block_size_factor,
        num_cpu_blocks=num_cpu_blocks,
    )

    # group 0: aligned, group 1: empty, group 2: unaligned on CPU->GPU
    group_sizes_in_cpu_blocks = [num_mappings_per_group, 0, num_mappings_per_group]

    total_cpu_blocks = sum(group_sizes_in_cpu_blocks)
    total_gpu_blocks_needed = total_cpu_blocks * block_size_factor
    gpu_blocks_all = random.sample(range(num_gpu_blocks), total_gpu_blocks_needed)
    cpu_blocks_all = random.sample(range(num_cpu_blocks), total_cpu_blocks)

    # split gpu/cpu blocks per group
    gpu_blocks_per_group: list[list[int]] = []
    cpu_blocks_per_group: list[list[int]] = []
    gpu_offset = 0
    cpu_offset = 0
    for size in group_sizes_in_cpu_blocks:
        gpu_count = size * block_size_factor
        gpu_blocks_per_group.append(gpu_blocks_all[gpu_offset : gpu_offset + gpu_count])
        cpu_blocks_per_group.append(cpu_blocks_all[cpu_offset : cpu_offset + size])
        gpu_offset += gpu_count
        cpu_offset += size

    # expand cpu blocks to gpu-page granularity
    cpu_blocks_expanded_per_group = [
        [
            cpu_block * block_size_factor + j
            for cpu_block in cpu_blocks
            for j in range(block_size_factor)
        ]
        for cpu_blocks in cpu_blocks_per_group
    ]

    # skip sub-blocks from group 2 to test unaligned transfers.
    sub_blocks_to_skip = block_size_factor - 1  # e.g. 2 when block_size_factor=3
    if sub_blocks_to_skip > 0:
        gpu_blocks_per_group[2] = gpu_blocks_per_group[2][
            sub_blocks_to_skip:-sub_blocks_to_skip
        ]
        cpu_blocks_expanded_per_group[2] = cpu_blocks_expanded_per_group[2][
            sub_blocks_to_skip:-sub_blocks_to_skip
        ]

    # build flat gpu_blocks list and group_sizes in GPU blocks
    gpu_blocks: list[int] = []
    group_sizes: list[int] = []
    for gpu_blks in gpu_blocks_per_group:
        gpu_blocks.extend(gpu_blks)
        group_sizes.append(len(gpu_blks))

    # build flat cpu_blocks list
    cpu_blocks = []
    for cpu_blks in cpu_blocks_per_group:
        cpu_blocks.extend(cpu_blks)

    # block_indices: only relevant for unaligned transfers
    block_indices: list[int] = [0, 0, sub_blocks_to_skip]

    if gpu_to_cpu:
        handler = worker._store_handler
        src_spec = GPULoadStoreSpec(
            gpu_blocks, group_sizes=group_sizes, block_indices=block_indices
        )
        dst_spec = CPULoadStoreSpec(cpu_blocks)
        # per-group mapping: cpu sub-block -> gpu sub-block
        dst_to_src_per_group = [
            dict(zip(expanded, gpu_blks))
            for expanded, gpu_blks in zip(
                cpu_blocks_expanded_per_group, gpu_blocks_per_group
            )
        ]
        num_dst_sub_blocks = num_cpu_blocks * block_size_factor
    else:
        handler = worker._load_handler
        src_spec = CPULoadStoreSpec(cpu_blocks)
        dst_spec = GPULoadStoreSpec(
            gpu_blocks, group_sizes=group_sizes, block_indices=block_indices
        )
        # per-group mapping: gpu sub-block -> cpu sub-block
        dst_to_src_per_group = [
            dict(zip(gpu_blks, expanded))
            for gpu_blks, expanded in zip(
                gpu_blocks_per_group, cpu_blocks_expanded_per_group
            )
        ]
        num_dst_sub_blocks = num_gpu_blocks

    # randomize src and dst tensors before transfer
    for tensor in handler.src_tensors:
        tensor.random_()
    for tensor in handler.dst_tensors:
        tensor.random_()

    orig_src_tensors = [x.clone() for x in handler.src_tensors]
    orig_dst_tensors = [x.clone() for x in handler.dst_tensors]

    if gpu_to_cpu:
        assert worker.submit_store(1, src_spec, dst_spec)
    else:
        assert worker.submit_load(1, src_spec, dst_spec)
    assert {x.job_id for x in handler._transfers} == {1}

    end_time = time.time() + 10
    while time.time() < end_time:
        finished = worker.get_finished()
        if finished:
            assert finished[0].job_id == 1
            assert finished[0].success
            expected_bytes = sum(
                group_size * sum([x.page_size_bytes for x in data_refs])
                for group_size, data_refs in zip(
                    group_sizes, handler.kv_cache_groups_data_refs
                )
            )
            assert finished[0].transfer_size == expected_bytes
            break
        time.sleep(0.1)

    # verify src tensors did not change
    for orig_tensor, tensor in zip(orig_src_tensors, handler.src_tensors):
        assert torch.equal(orig_tensor, tensor)

    # verify dst tensors at gpu-page granularity
    for group_idx, dst_to_src in enumerate(dst_to_src_per_group):
        group_tensor_offset = group_idx * tensors_per_group
        for tensor_idx in range(tensors_per_group):
            src_tensor = handler.src_tensors[group_tensor_offset + tensor_idx]
            dst_tensor = handler.dst_tensors[group_tensor_offset + tensor_idx]
            orig_dst_tensor = orig_dst_tensors[group_tensor_offset + tensor_idx]
            src_view = src_tensor.reshape(-1, gpu_page_size_bytes)
            dst_view = dst_tensor.reshape(-1, gpu_page_size_bytes)
            orig_dst_view = orig_dst_tensor.reshape(-1, gpu_page_size_bytes)
            for dst_sub_block in range(num_dst_sub_blocks):
                src_sub_block = dst_to_src.get(dst_sub_block)
                if src_sub_block is not None:
                    expected = src_view[src_sub_block]
                else:
                    expected = orig_dst_view[dst_sub_block]
                torch.testing.assert_close(
                    dst_view[dst_sub_block].cpu(), expected.cpu()
                )

    worker.shutdown()
