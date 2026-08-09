from argparse import Namespace

import pytest

from offload.benchmarks.dag_policy import native_trace


@pytest.mark.parametrize(
    ("prepare", "subdirectory", "phase", "safe_phase"),
    [
        (
            native_trace.prepare_native_trace_file,
            "native_offload_traces",
            "cpu/load",
            "cpu_load",
        ),
        (
            native_trace.prepare_overlap_trace_file,
            "overlap_traces",
            "cpu/load:branch",
            "cpu_load_branch",
        ),
    ],
)
def test_trace_path_collision_refuses_overwrite(
    tmp_path,
    monkeypatch,
    prepare,
    subdirectory,
    phase,
    safe_phase,
) -> None:
    monkeypatch.setattr(native_trace.time, "time_ns", lambda: 123)
    output = tmp_path / "result.json"
    trace_path = tmp_path / subdirectory / f"{safe_phase}_123.jsonl"
    trace_path.parent.mkdir(parents=True)
    trace_path.write_text("historical\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare(Namespace(output=str(output)), phase)

    assert trace_path.read_text(encoding="utf-8") == "historical\n"
