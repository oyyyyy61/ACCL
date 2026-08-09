"""Data-readiness audit for E1 SWE-Bench TTL prediction."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1_predictability import PROJECT_ROOT
from ml_ttl.e1_trace import (
    MEASURED_DURATION_ORIGIN,
    extract_continuum_replay_events,
    extract_scheduler_bundle_events,
    load_canonical_events,
    summarize_events,
    write_canonical_events,
)


def load_audit_config(path: Path) -> dict[str, Any]:
    """Load and validate the E1 source-audit configuration."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "ml_ttl_e1_audit_config_v1":
        raise ValueError("unsupported E1 audit config schema")
    required = {
        "experiment_id",
        "run_id",
        "dataset_requirement",
        "sources",
        "main_readiness",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1 audit config keys: {missing}")
    if config["dataset_requirement"] != "swebench":
        raise ValueError("E1 audit is restricted to SWE-Bench")
    source_ids = [str(source["source_id"]) for source in config["sources"]]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("E1 audit source_id values must be unique")
    return config


def run_source_audit(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, tuple[Any, ...]]]:
    """Audit all local candidates and return extracted event collections."""
    source_results = []
    extracted: dict[str, tuple[Any, ...]] = {}
    for source in config["sources"]:
        result, events = _audit_source(source, config["main_readiness"])
        source_results.append(result)
        if events:
            extracted[str(source["source_id"])] = events
    ready_sources = [
        result["source_id"]
        for result in source_results
        if result["classification"] == "CONFIRMATORY_READY"
    ]
    measured_pilot_sources = [
        result["source_id"]
        for result in source_results
        if result["classification"] == "MEASURED_PILOT_ONLY"
    ]
    audit = {
        "schema_version": "ml_ttl_e1_source_audit_v1",
        "experiment_id": config["experiment_id"],
        "dataset_requirement": config["dataset_requirement"],
        "sources": source_results,
        "summary": {
            "source_count": len(source_results),
            "confirmatory_ready_sources": ready_sources,
            "measured_pilot_sources": measured_pilot_sources,
            "main_data_ready": bool(ready_sources),
            "decision": (
                "READY_FOR_E1_MAIN"
                if ready_sources
                else "COLLECTION_REQUIRED"
            ),
        },
        "claim_boundary": config["claim_boundary"],
    }
    return audit, extracted


def execute_source_audit(
    config_path: Path,
    output_root: Path,
    command: str,
    source_paths: Iterable[Path],
) -> tuple[Path, dict[str, Any]]:
    """Execute the E1 source audit and archive its evidence."""
    config = load_audit_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
    for name in ("config", "raw", "summary", "report", "hashes", "env"):
        (run_dir / name).mkdir(parents=True, exist_ok=False)
    audit, extracted = run_source_audit(config)
    resolved = {
        **config,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "command": command,
    }
    _write_json(run_dir / "config" / "resolved.json", resolved)
    _write_json(run_dir / "raw" / "source_audit.json", audit)
    for source_id, events in extracted.items():
        write_canonical_events(
            run_dir / "raw" / f"{source_id}_events.jsonl", events
        )
    _write_json(run_dir / "summary" / "readiness.json", audit["summary"])
    (run_dir / "report" / "E1_SOURCE_AUDIT.md").write_text(
        render_audit_report(audit), encoding="utf-8"
    )
    _write_json(run_dir / "env" / "environment.json", _environment())
    manifest = _manifest(
        run_dir,
        config_path,
        tuple(source_paths),
        tuple(_audit_input_paths(config)),
    )
    _write_json(run_dir / "hashes" / "MANIFEST.json", manifest)
    digest = _sha256(run_dir / "hashes" / "MANIFEST.json")
    (run_dir / "hashes" / "MANIFEST.json.sha256").write_text(
        f"{digest}  MANIFEST.json\n", encoding="utf-8"
    )
    return run_dir, audit


def render_audit_report(audit: dict[str, Any]) -> str:
    """Render a concise Chinese data-readiness report."""
    lines = [
        "# E1 SWE-Bench 数据源审计",
        "",
        f"总体判定：`{audit['summary']['decision']}`。",
        "",
        "| 数据源 | 分类 | 事件/记录 | 关键限制 |",
        "|---|---|---:|---|",
    ]
    for source in audit["sources"]:
        limitation = "; ".join(source.get("limitations", [])) or "无"
        lines.append(
            f"| {source['source_id']} | {source['classification']} | "
            f"{source.get('record_count', 0)} | {limitation} |"
        )
    lines.extend(
        [
            "",
            "## 结论",
            "",
            "只有 `CONFIRMATORY_READY` 数据源可以进入 E1 主判定。",
            "合成 replay 可用于负对照，缺少逐轮时间戳的轨迹可用于动作特征设计，",
            "作业级汇总只能支持端到端 JCT 描述。",
            "",
            "## 解释边界",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in audit["claim_boundary"])
    lines.append("")
    return "\n".join(lines)


def _audit_source(
    source: dict[str, Any],
    readiness: dict[str, Any],
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    adapter = str(source["adapter"])
    source_id = str(source["source_id"])
    if adapter == "continuum_replay":
        paths = tuple(_resolve_path(value) for value in source["result_paths"])
        events, extraction = extract_continuum_replay_events(
            paths,
            _resolve_path(source["metadata_path"]),
            source_id,
        )
        return (
            {
                "source_id": source_id,
                "adapter": adapter,
                "classification": "SYNTHETIC_NEGATIVE_CONTROL_ONLY",
                "record_count": len(events),
                "event_summary": summarize_events(events),
                "extraction": asdict(extraction),
                "limitations": [
                    "工具 gap 由 deterministic-seed lognormal 生成",
                    "任务文本真实，标签不随任务属性生成",
                ],
            },
            tuple(events),
        )
    if adapter == "swe_agent_parquet_manifest":
        root = _resolve_path(source["root_path"])
        readme = root / "README.md"
        text = readme.read_text(encoding="utf-8")
        example_match = re.search(r"num_examples:\s*(\d+)", text)
        parquet_files = sorted((root / "data").glob("*.parquet"))
        fields = _manifest_fields(text)
        return (
            {
                "source_id": source_id,
                "adapter": adapter,
                "classification": "MISSING_EVENT_TIMESTAMPS",
                "record_count": (
                    int(example_match.group(1)) if example_match else 0
                ),
                "parquet_files": len(parquet_files),
                "bytes": sum(path.stat().st_size for path in parquet_files),
                "declared_fields": fields,
                "limitations": [
                    "轨迹消息没有逐步开始/结束时间",
                    "无法恢复服务器定义的 inter-request reuse gap",
                ],
            },
            (),
        )
    if adapter == "continuum_job_aggregate":
        path = _resolve_path(source["result_path"])
        data = json.loads(path.read_text(encoding="utf-8"))
        jobs = data.get("job_durations", {})
        return (
            {
                "source_id": source_id,
                "adapter": adapter,
                "classification": "AGGREGATE_ONLY",
                "record_count": len(jobs),
                "summary_fields": sorted(key for key in data if key != "job_durations"),
                "limitations": [
                    "只保留首请求到末请求的作业级 JCT",
                    "缺少逐轮工具名、任务特征与复用间隔",
                ],
            },
            (),
        )
    if adapter == "scheduler_bundle":
        scheduler_path = _resolve_path(source["scheduler_path"])
        trajectory_root = _resolve_path(source["trajectory_root"])
        if not scheduler_path.is_file() or not trajectory_root.is_dir():
            missing = []
            if not scheduler_path.is_file():
                missing.append(str(scheduler_path))
            if not trajectory_root.is_dir():
                missing.append(str(trajectory_root))
            return (
                {
                    "source_id": source_id,
                    "adapter": adapter,
                    "classification": "AWAITING_COLLECTION",
                    "record_count": 0,
                    "missing_paths": missing,
                    "limitations": ["新的 SWE-Bench 实测回放尚未写入目标目录"],
                },
                (),
            )
        events, extraction = extract_scheduler_bundle_events(
            scheduler_path,
            trajectory_root,
            _resolve_path(source["metadata_path"]),
            source_id,
        )
        summary = summarize_events(events)
        classification = _measured_classification(
            summary, readiness, asdict(extraction)
        )
        limitations = []
        if classification != "CONFIRMATORY_READY":
            limitations.append("实测事件规模低于 E1 主实验预注册门槛")
        if extraction.mismatched_programs:
            limitations.append("部分程序的 server turn 与轨迹 turn 数量不一致")
        return (
            {
                "source_id": source_id,
                "adapter": adapter,
                "classification": classification,
                "record_count": len(events),
                "event_summary": summary,
                "extraction": asdict(extraction),
                "limitations": limitations,
            },
            tuple(events),
        )
    if adapter == "canonical_jsonl":
        path = _resolve_path(source["events_path"])
        if not path.is_file():
            return (
                {
                    "source_id": source_id,
                    "adapter": adapter,
                    "classification": "AWAITING_COLLECTION",
                    "record_count": 0,
                    "missing_paths": [str(path)],
                    "limitations": ["canonical E1 JSONL 尚未生成"],
                },
                (),
            )
        events = load_canonical_events(path)
        summary = summarize_events(events)
        classification = _measured_classification(summary, readiness)
        return (
            {
                "source_id": source_id,
                "adapter": adapter,
                "classification": classification,
                "record_count": len(events),
                "event_summary": summary,
                "limitations": [],
            },
            tuple(events),
        )
    raise ValueError(f"unsupported audit adapter: {adapter}")


def _measured_classification(
    summary: dict[str, Any],
    readiness: dict[str, Any],
    extraction: dict[str, Any] | None = None,
) -> str:
    if summary["duration_origins"] != [MEASURED_DURATION_ORIGIN]:
        return "INVALID_DURATION_PROVENANCE"
    ready = (
        int(summary["reuse_events"]) >= int(readiness["min_reuse_events"])
        and int(summary["programs"]) >= int(readiness["min_programs"])
        and int(summary["repos"]) >= int(readiness["min_repos"])
        and (
            not readiness.get("require_exact_request_join", False)
            or (
                int(
                    (extraction or {}).get(
                        "exact_request_id_programs", 0
                    )
                )
                >= int(summary["programs"])
                and int(
                    (extraction or {}).get(
                        "positional_fallback_programs", 0
                    )
                )
                == 0
                and int(
                    (extraction or {}).get(
                        "unmatched_scheduler_requests", 0
                    )
                )
                == 0
            )
        )
    )
    return "CONFIRMATORY_READY" if ready else "MEASURED_PILOT_ONLY"


def _manifest_fields(text: str) -> list[str]:
    fields = []
    for match in re.finditer(r"^\s*- name:\s*([A-Za-z0-9_]+)\s*$", text, re.MULTILINE):
        value = match.group(1)
        if value not in fields:
            fields.append(value)
    return fields


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _audit_input_paths(config: dict[str, Any]) -> Iterable[Path]:
    for source in config["sources"]:
        for key in (
            "events_path",
            "metadata_path",
            "result_path",
            "root_path",
            "scheduler_path",
            "trajectory_root",
        ):
            if source.get(key):
                yield _resolve_path(source[key])
        for value in source.get("result_paths", []):
            yield _resolve_path(value)


def _manifest(
    run_dir: Path,
    config_path: Path,
    source_paths: tuple[Path, ...],
    inputs: tuple[Path, ...],
) -> dict[str, Any]:
    records = []
    for path in (config_path, *source_paths, *inputs):
        resolved = path.resolve()
        if path.is_file():
            records.append({"path": str(resolved), "sha256": _sha256(path)})
        elif path.is_dir():
            records.append({"path": str(resolved), "kind": "directory"})
        else:
            records.append({"path": str(resolved), "kind": "missing"})
    output_files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and "hashes" not in path.relative_to(run_dir).parts
    )
    return {
        "schema_version": "ml_ttl_e1_audit_manifest_v1",
        "inputs_and_code": records,
        "outputs": [
            {
                "path": str(path.relative_to(run_dir)),
                "sha256": _sha256(path),
            }
            for path in output_files
        ],
    }


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
