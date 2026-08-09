# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

from vllm.v1.core import estimate_with_func


def _request():
    return SimpleNamespace(job_id="job-1", request_id="request-1")


def test_recorder_enriches_all_legacy_events(monkeypatch):
    wall_times = iter(float(value) for value in range(10, 17))
    monotonic_times = iter(range(100, 107))
    monkeypatch.setattr(estimate_with_func.time, "time",
                        lambda: next(wall_times))
    monkeypatch.setattr(estimate_with_func.time, "monotonic_ns",
                        lambda: next(monotonic_times))

    recorder = estimate_with_func.Continuum_Recorder()
    request = _request()
    recorder.request_arrives(request)
    recorder.request_finished(request)
    recorder.request_evicted_from_running_queue(request)
    recorder.request_pinned(request)
    recorder.request_unpinned(request)
    recorder.request_waiting_to_running(request, 12, 8)
    recorder.request_evicted_to_running(request, 15, 9)

    legacy_fields = [
        "Request_arrival_time",
        "Request_departure_time",
        "Request_evicted_from_running_queue_time",
        "pinned_time",
        "unpinned_time",
        "waiting_to_running",
        "evicted_to_running",
    ]
    event_types = [
        "request_arrival",
        "request_departure",
        "request_evicted_from_running_queue",
        "request_pinned",
        "request_unpinned",
        "request_waiting_to_running",
        "request_evicted_to_running",
    ]
    events = recorder.job_id_to_history[request.job_id]
    for index, (event, legacy_field, event_type) in enumerate(
            zip(events, legacy_fields, event_types)):
        assert event[legacy_field] == 10.0 + index
        assert event["wall_time_s"] == event[legacy_field]
        assert event["monotonic_ns"] == 100 + index
        assert event["event_type"] == event_type
        assert event["request_id"] == request.request_id
        assert event["job_id"] == request.job_id

    assert events[-2]["prompt_length"] == 12
    assert events[-2]["hit_length"] == 8
    assert events[-1]["prompt_length"] == 15
    assert events[-1]["hit_length"] == 9


def test_journal_appends_each_event_and_snapshot_remains(monkeypatch,
                                                         tmp_path):
    monkeypatch.setenv("RUN_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("CONTINUUM_TRACE_JOURNAL", "1")
    recorder = estimate_with_func.Continuum_Recorder()
    request = _request()

    recorder.request_arrives(request)
    journal_path = tmp_path / "scheduler_events.jsonl"
    assert len(journal_path.read_text().splitlines()) == 1

    recorder.request_finished(request)
    journal = [
        json.loads(line) for line in journal_path.read_text().splitlines()
    ]
    assert [event["event_type"] for event in journal] == [
        "request_arrival",
        "request_departure",
    ]
    assert journal[0]["request_id"] == request.request_id
    assert journal[0]["job_id"] == request.job_id
    assert journal[0]["wall_time_s"] == journal[0]["Request_arrival_time"]
    assert isinstance(journal[0]["monotonic_ns"], int)

    recorder.print_history()
    snapshot_path = tmp_path / "scheduler_timestamps"
    assert json.loads(snapshot_path.read_text()) == recorder.job_id_to_history
    assert not (tmp_path / "scheduler_timestamps.tmp").exists()


def test_journal_is_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("CONTINUUM_TRACE_JOURNAL", raising=False)
    recorder = estimate_with_func.Continuum_Recorder()

    recorder.request_arrives(_request())

    assert not (tmp_path / "scheduler_events.jsonl").exists()
