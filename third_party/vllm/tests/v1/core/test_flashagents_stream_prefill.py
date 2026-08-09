# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from transformers import OPTConfig

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import StreamInputUpdate
from vllm.v1.engine.async_llm import AsyncLLM, _remove_stream_prefill_sessions
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamPrefillState

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


@pytest.fixture(scope="module")
def local_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("flashagents-opt-config")
    config = OPTConfig(
        hidden_size=64,
        ffn_dim=256,
        num_attention_heads=4,
        num_hidden_layers=2,
        max_position_embeddings=8192,
    )
    config.architectures = ["OPTForCausalLM"]
    config.save_pretrained(model_dir)
    return str(model_dir)


def make_stream_request(
    *, num_tokens: int = 8, max_tokens: int = 4, request_id: str = "stream"
) -> Request:
    (request,) = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        max_tokens=max_tokens,
        req_ids=[request_id],
    )
    request.stream_prefill = True
    request.stream_prefill_session_id = f"session-{request_id}"
    request.stream_prefill_state = StreamPrefillState.PREFILLING
    request.stream_input_finished = False
    request.stream_active = True
    request.offload_eligible = False
    request.offload_owner = request.stream_prefill_session_id
    return request


def model_output(request_id: str, token_ids: list[int]) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[request_id],
        req_id_to_index={request_id: 0},
        sampled_token_ids=[token_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def run_scheduled_step(
    scheduler: Scheduler, request: Request, token_ids: list[int] | None = None
) -> int:
    output = scheduler.schedule()
    scheduled = output.num_scheduled_tokens.get(request.request_id, 0)
    scheduler.update_from_output(
        output, model_output(request.request_id, token_ids or [])
    )
    return scheduled


def move_to_waiting_input(scheduler: Scheduler, request: Request) -> None:
    run_scheduled_step(scheduler, request)
    scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_STREAM_INPUT


def test_update_appends_to_existing_request_without_add_request(
    local_model: str,
) -> None:
    scheduler = create_scheduler(model=local_model, device="cpu")
    request = make_stream_request()
    scheduler.add_request(request)
    add_request = Mock(wraps=scheduler.add_request)
    scheduler.add_request = add_request

    scheduler.update_stream_input(
        StreamInputUpdate(request.request_id, [10, 11], seqno=1)
    )

    assert scheduler.requests[request.request_id] is request
    assert list(request.prompt_token_ids or [])[-2:] == [10, 11]
    add_request.assert_not_called()


def test_seqno_order_duplicate_final_and_post_final_are_rejected() -> None:
    request = make_stream_request()

    assert request.append_stream_input([1], final=False, seqno=1) == 1
    with pytest.raises(ValueError, match="expected seqno 2"):
        request.append_stream_input([2], final=False, seqno=1)
    with pytest.raises(ValueError, match="expected seqno 2"):
        request.append_stream_input([3], final=False, seqno=3)

    assert request.append_stream_input([], final=True, seqno=2) == 2
    with pytest.raises(ValueError, match="already finalized"):
        request.append_stream_input([], final=True, seqno=3)
    with pytest.raises(ValueError, match="already finalized"):
        request.append_stream_input([4], final=False, seqno=3)


def test_non_final_keeps_tail_token_and_waiting_retains_request_and_kv(
    local_model: str,
) -> None:
    scheduler = create_scheduler(model=local_model, block_size=4, device="cpu")
    request = make_stream_request(num_tokens=9)
    scheduler.add_request(request)

    scheduled = run_scheduled_step(scheduler, request)
    assert scheduled == request.num_prompt_tokens - 1
    assert request.num_computed_tokens == request.num_prompt_tokens - 1

    scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_STREAM_INPUT
    assert request.request_id in scheduler.requests
    assert request.request_id in scheduler.waiting_stream_input
    block_ids = scheduler.kv_cache_manager.get_blocks(
        request.request_id
    ).get_block_ids()
    assert sum(len(group) for group in block_ids) > 0


def test_new_chunk_requeues_and_final_only_computes_remaining_prompt(
    local_model: str,
) -> None:
    scheduler = create_scheduler(model=local_model, block_size=4, device="cpu")
    request = make_stream_request(num_tokens=9)
    scheduler.add_request(request)
    move_to_waiting_input(scheduler, request)

    scheduler.update_stream_input(
        StreamInputUpdate(request.request_id, [20, 21], seqno=1)
    )
    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running
    assert run_scheduled_step(scheduler, request) == 2
    scheduler.schedule()
    computed_before_final = request.num_computed_tokens

    scheduler.update_stream_input(
        StreamInputUpdate(request.request_id, [22, 23], final=True, seqno=2)
    )
    expected_remaining = request.num_prompt_tokens - computed_before_final
    assert run_scheduled_step(scheduler, request, [101]) == expected_remaining
    assert request.stream_prefill_state == StreamPrefillState.DECODING
    assert list(request.output_token_ids) == [101]


def test_empty_final_schedules_reserved_tail_token(local_model: str) -> None:
    scheduler = create_scheduler(model=local_model, device="cpu")
    request = make_stream_request()
    scheduler.add_request(request)
    move_to_waiting_input(scheduler, request)

    scheduler.update_stream_input(
        StreamInputUpdate(request.request_id, [], final=True, seqno=1)
    )
    assert run_scheduled_step(scheduler, request, [102]) == 1
    assert request.stream_prefill_state == StreamPrefillState.DECODING


def test_max_model_len_failure_cleans_request_and_worker_notification(
    local_model: str,
) -> None:
    scheduler = create_scheduler(
        model=local_model, max_model_len=10, block_size=2, device="cpu"
    )
    scheduler.max_model_len = 10
    request = make_stream_request(num_tokens=9)
    scheduler.add_request(request)
    move_to_waiting_input(scheduler, request)

    with pytest.raises(ValueError, match="leaves no decode capacity"):
        scheduler.update_stream_input(
            StreamInputUpdate(request.request_id, [7], seqno=1)
        )

    assert request.request_id not in scheduler.requests
    assert request.request_id in scheduler.finished_req_ids
    assert scheduler.kv_cache_manager.get_blocks(
        request.request_id
    ).get_block_ids(allow_none=True) is None
    output = scheduler.schedule()
    assert request.request_id in output.finished_req_ids


@pytest.mark.asyncio
async def test_abort_releases_frontend_mapping_scheduler_kv_and_worker_cache(
    local_model: str,
) -> None:
    llm = AsyncLLM.__new__(AsyncLLM)
    llm.output_processor = Mock()
    output_processor_state = {"internal-stream": object()}

    def abort_frontend(*_args):
        output_processor_state.pop("internal-stream")
        return ["internal-stream"]

    llm.output_processor.abort_requests.side_effect = abort_frontend
    llm.engine_core = Mock()
    llm.engine_core.abort_requests_async = AsyncMock()
    llm._stream_prefill_request_ids = {"external-stream": "internal-stream"}
    llm._stream_prefill_next_seqnos = {"external-stream": 2}
    llm._stream_prefill_locks = {"external-stream": asyncio.Lock()}
    llm.log_requests = False

    await llm.abort("external-stream")

    llm.output_processor.abort_requests.assert_called_once_with(
        ("external-stream",), False
    )
    llm.engine_core.abort_requests_async.assert_awaited_once_with(
        ["internal-stream"]
    )
    assert not llm._stream_prefill_request_ids
    assert not llm._stream_prefill_next_seqnos
    assert not llm._stream_prefill_locks
    assert not output_processor_state

    scheduler = create_scheduler(model=local_model, block_size=2, device="cpu")
    request = make_stream_request(num_tokens=9, request_id="internal-stream")
    scheduler.add_request(request)
    move_to_waiting_input(scheduler, request)
    scheduler.finish_requests(
        request.request_id, RequestStatus.FINISHED_ABORTED
    )
    assert request.request_id not in scheduler.requests
    assert not request.stream_active
    assert request.offload_eligible
    assert request.offload_owner is None
    assert request.request_id in scheduler.finished_req_ids
    assert scheduler.kv_cache_manager.get_blocks(
        request.request_id
    ).get_block_ids(allow_none=True) is None
    worker_cache = {request.request_id: object()}
    output = scheduler.schedule()
    for request_id in output.finished_req_ids:
        worker_cache.pop(request_id, None)
    assert not worker_cache


@pytest.mark.asyncio
async def test_async_llm_assigns_seqno_and_rejects_duplicate() -> None:
    llm = AsyncLLM.__new__(AsyncLLM)
    llm.engine_core = Mock()
    llm.engine_core.resources.engine_dead = False
    llm.engine_core.update_stream_input_async = AsyncMock()
    llm.output_handler = None
    llm._stream_prefill_request_ids = {"external": "internal"}
    llm._stream_prefill_next_seqnos = {"external": 0}
    llm._stream_prefill_locks = {"external": asyncio.Lock()}

    await llm.append_stream_prefill("external", [1, 2])
    update = llm.engine_core.update_stream_input_async.await_args.args[0]
    assert update.request_id == "internal"
    assert update.seqno == 1
    assert llm._stream_prefill_next_seqnos["external"] == 1

    with pytest.raises(ValueError, match="expected seqno 2"):
        await llm.append_stream_prefill("external", [1, 2], chunk_seqno=1)
    assert llm.engine_core.update_stream_input_async.await_count == 1


@pytest.mark.asyncio
async def test_start_stream_prefill_passes_cache_salt() -> None:
    llm = AsyncLLM.__new__(AsyncLLM)
    llm.engine_core = Mock()
    llm.engine_core.resources.engine_dead = False
    llm.output_handler = None
    request = Mock()
    request.request_id = "internal"
    llm.input_processor = Mock()
    llm.input_processor.process_inputs.return_value = request
    llm.get_supported_tasks = AsyncMock(return_value=())
    llm._run_output_handler = Mock()
    llm._add_request = AsyncMock()
    llm._stream_prefill_request_ids = {}
    llm._stream_prefill_next_seqnos = {}
    llm._stream_prefill_locks = {}

    await llm.start_stream_prefill(
        "external",
        [1, 2],
        SamplingParams(max_tokens=1),
        cache_salt="sample-isolation",
    )

    prompt = llm.input_processor.process_inputs.call_args.args[1]
    assert prompt["cache_salt"] == "sample-isolation"


def test_normal_finish_cleans_stream_session_state() -> None:
    request_map = {"external": "internal"}
    next_seqnos = {"external": 3}
    locks = {"external": asyncio.Lock()}

    _remove_stream_prefill_sessions(
        ("internal",), request_map, next_seqnos, locks
    )

    assert not request_map
    assert not next_seqnos
    assert not locks


def test_mock_clock_runtime_event_order_and_required_fields(
    tmp_path, local_model: str
) -> None:
    scheduler = create_scheduler(model=local_model, block_size=4, device="cpu")
    trace_path = tmp_path / "trace.jsonl"
    scheduler.flashagents_trace_path = str(trace_path)
    clock = Mock()
    clock.wall = 1000.0
    clock.perf = 10.0
    scheduler._flashagents_wall_clock = lambda: clock.wall
    scheduler._flashagents_perf_clock = lambda: clock.perf
    request = make_stream_request(num_tokens=9, max_tokens=1)

    scheduler.add_request(request)
    clock.wall, clock.perf = 1000.1, 10.1
    run_scheduled_step(scheduler, request)
    clock.wall, clock.perf = 1000.2, 10.2
    scheduler.schedule()
    clock.wall, clock.perf = 1000.4, 10.4
    scheduler.update_stream_input(
        StreamInputUpdate(request.request_id, [], final=True, seqno=1)
    )
    clock.wall, clock.perf = 1000.5, 10.5
    run_scheduled_step(scheduler, request, [123])

    events = [json.loads(line) for line in trace_path.read_text().splitlines()]
    names = [event["event"] for event in events]
    expected = [
        "flashagents_chunk_enqueue",
        "flashagents_chunk_scheduled",
        "flashagents_chunk_completed",
        "flashagents_waiting_input_enter",
        "flashagents_chunk_enqueue",
        "flashagents_waiting_input_exit",
        "flashagents_stream_final_received",
        "flashagents_chunk_scheduled",
        "flashagents_decode_start",
        "flashagents_chunk_completed",
        "flashagents_first_output",
        "flashagents_request_finished",
    ]
    positions = []
    for name in expected:
        positions.append(names.index(name, positions[-1] + 1 if positions else 0))
    assert positions == sorted(positions)
    assert [event["timestamp"] for event in events] == sorted(
        event["timestamp"] for event in events
    )

    required = {
        "request_id",
        "stream_session_id",
        "chunk_seqno",
        "timestamp",
        "chunk_tokens",
        "final",
        "num_computed_tokens_before",
        "num_computed_tokens_after",
        "num_prompt_tokens",
        "num_gpu_blocks",
        "pending_stream_tokens",
        "waiting_stream_input_ms",
        "scheduler_queue_ms",
    }
    assert all(required <= event.keys() for event in events)


def test_chunk_completed_is_bound_to_its_model_runner_step(
    tmp_path, local_model: str
) -> None:
    scheduler = create_scheduler(
        model=local_model,
        max_num_seqs=1,
        max_num_batched_tokens=4,
        max_model_len=32,
        block_size=4,
        device="cpu",
    )
    trace_path = tmp_path / "async_steps.jsonl"
    scheduler.flashagents_trace_path = str(trace_path)
    clock = Mock()
    clock.wall = 2000.0
    clock.perf = 20.0
    scheduler._flashagents_wall_clock = lambda: clock.wall
    scheduler._flashagents_perf_clock = lambda: clock.perf
    request = make_stream_request(num_tokens=9)
    scheduler.add_request(request)

    clock.wall, clock.perf = 2000.1, 20.1
    first_output = scheduler.schedule()
    assert first_output.num_scheduled_tokens[request.request_id] == 4
    assert not first_output.flashagents_completed_chunk_seqnos

    clock.wall, clock.perf = 2000.2, 20.2
    second_output = scheduler.schedule()
    assert second_output.num_scheduled_tokens[request.request_id] == 4
    assert second_output.flashagents_completed_chunk_seqnos == {
        request.request_id: [0]
    }

    clock.wall, clock.perf = 2000.3, 20.3
    scheduler.update_from_output(first_output, model_output(request.request_id, []))
    events = [json.loads(line) for line in trace_path.read_text().splitlines()]
    assert not any(
        event["event"] == "flashagents_chunk_completed" for event in events
    )
    completed_steps = [
        event
        for event in events
        if event["event"] == "flashagents_prefill_step_completed"
    ]
    assert len(completed_steps) == 1
    assert completed_steps[0]["step_tokens"] == 4
    assert completed_steps[0]["num_computed_tokens_after"] == 4

    clock.wall, clock.perf = 2000.4, 20.4
    scheduler.update_from_output(second_output, model_output(request.request_id, []))
    events = [json.loads(line) for line in trace_path.read_text().splitlines()]
    completed = [
        event
        for event in events
        if event["event"] == "flashagents_chunk_completed"
    ]
    assert len(completed) == 1
    assert completed[0]["timestamp"] == 2000.4
    assert completed[0]["num_computed_tokens_after"] == 8
    completed_steps = [
        event
        for event in events
        if event["event"] == "flashagents_prefill_step_completed"
    ]
    assert len(completed_steps) == 2
    assert [event["num_computed_tokens_after"] for event in completed_steps] == [
        4,
        8,
    ]


def test_request_abort_event_precedes_finished_event(
    tmp_path, local_model: str
) -> None:
    scheduler = create_scheduler(model=local_model, device="cpu")
    scheduler.flashagents_trace_path = str(tmp_path / "abort.jsonl")
    request = make_stream_request()
    scheduler.add_request(request)
    scheduler.finish_requests(
        request.request_id, RequestStatus.FINISHED_ABORTED
    )

    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "abort.jsonl").read_text().splitlines()
    ]
    assert events.index("flashagents_request_abort") < events.index(
        "flashagents_request_finished"
    )
