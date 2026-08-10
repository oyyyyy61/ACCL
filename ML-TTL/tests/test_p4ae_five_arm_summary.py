from __future__ import annotations

import json
from pathlib import Path

from ml_ttl import p4ae_five_arm_summary as summary


def test_main_delegates_to_shared_aggregate_and_marks_p4ae_schema(
    tmp_path: Path, monkeypatch
) -> None:
    results_root = tmp_path / "results"
    manifest = tmp_path / "matrix.json"
    output = tmp_path / "nested" / "summary.json"
    calls: list[tuple[Path, Path]] = []

    def fake_aggregate(root: Path, matrix_path: Path) -> dict[str, object]:
        calls.append((root, matrix_path))
        return {"schema_version": "legacy", "matrix_id": "p4ae-fixture"}

    monkeypatch.setattr(summary, "_aggregate_matrix", fake_aggregate)

    status = summary.main(
        [
            "--results-root",
            str(results_root),
            "--matrix-manifest",
            str(manifest),
            "--output",
            str(output),
        ]
    )

    assert status == 0
    assert calls == [(results_root, manifest)]
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload == {
        "matrix_id": "p4ae-fixture",
        "schema_version": summary.SCHEMA_VERSION,
    }
