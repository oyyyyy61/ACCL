"""Decision-time structured action features for measured E1 traces."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1_trace import TraceEvent, load_canonical_events, parse_bash_action


@dataclass(frozen=True)
class BundleSpec:
    """One immutable E1c raw/result bundle and its optional split map."""

    raw_run: Path
    result_run: Path
    manifest_sha256: str
    planned_splits: dict[str, str]


@dataclass(frozen=True)
class EnrichedEvent:
    """One canonical TTL event with reconstructed decision-time context."""

    event: TraceEvent
    split: str
    action: str
    action_family: str
    action_scope: str
    action_profile: str
    command_count: int
    path_count: int
    has_recursive: bool
    has_regex: bool
    has_wildcard: bool
    active_requests: int
    pressure_bin: str


_SEARCH = {"grep", "egrep", "fgrep", "rg", "find"}
_READ = {"cat", "head", "tail", "sed", "awk", "less", "more"}
_LIST = {"ls", "tree", "pwd", "du", "wc"}
_TEST = {"pytest", "pylint", "tox", "nox", "coverage"}
_MUTATE = {
    "chmod",
    "cp",
    "echo",
    "install",
    "mkdir",
    "mv",
    "printf",
    "rm",
    "tee",
    "touch",
}
_PACKAGE = {"pip", "pip3", "poetry", "uv"}
_SHELL_SEPARATORS = re.compile(r"(?:&&|\|\||[;|])")
_WILDCARD = re.compile(r"(?<!\\)[*?\[]")
_PATHISH = re.compile(r"(?:^\.?\.?/|/|\.[A-Za-z0-9]{1,8}$)")


def load_enriched_bundles(
    specs: Iterable[BundleSpec],
    *,
    pressure_threshold: int,
    verify_hashes: bool = True,
) -> tuple[tuple[EnrichedEvent, ...], dict[str, Any]]:
    """Load immutable bundles and join commands plus scheduler pressure."""
    rows: list[EnrichedEvent] = []
    bundle_audits = []
    for spec in specs:
        audit = verify_bundle(spec) if verify_hashes else {"verified": False}
        canonical = load_canonical_events(spec.raw_run / "canonical" / "events.jsonl")
        actions = _load_actions(spec.raw_run / "trajectories")
        intervals = _load_request_intervals(
            spec.raw_run / "server" / "scheduler_events.jsonl"
        )
        matched = 0
        for event in canonical:
            key = (event.program_id, event.action_hash)
            candidates = actions.get(key, [])
            if not candidates:
                raise ValueError(
                    f"action hash join failed for {event.event_id}"
                )
            action = candidates.pop(0)
            matched += 1
            features = parse_action_features(action)
            active = _active_at(intervals, event.decision_time_s)
            split = spec.planned_splits.get(event.program_id, "unassigned")
            rows.append(
                EnrichedEvent(
                    event=replace(
                        event,
                        features={
                            **event.features,
                            **features,
                            "gpu_active_requests": active,
                            "gpu_pressure_bin": (
                                "high" if active >= pressure_threshold else "low"
                            ),
                        },
                    ),
                    split=split,
                    action=action,
                    action_family=str(features["action_family"]),
                    action_scope=str(features["action_scope"]),
                    action_profile=str(features["action_profile"]),
                    command_count=int(features["action_command_count"]),
                    path_count=int(features["action_path_count"]),
                    has_recursive=bool(features["action_has_recursive"]),
                    has_regex=bool(features["action_has_regex"]),
                    has_wildcard=bool(features["action_has_wildcard"]),
                    active_requests=active,
                    pressure_bin="high" if active >= pressure_threshold else "low",
                )
            )
        unmatched = sum(len(values) for values in actions.values())
        if unmatched:
            raise ValueError(
                f"trajectory actions remain unmatched in {spec.raw_run}: {unmatched}"
            )
        bundle_audits.append(
            {
                **audit,
                "raw_run": str(spec.raw_run.resolve()),
                "events": len(canonical),
                "actions_joined": matched,
            }
        )
    event_ids = [row.event.event_id for row in rows]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("duplicate event IDs across E1c bundles")
    return tuple(rows), {
        "bundles": bundle_audits,
        "events": len(rows),
        "programs": len({row.event.program_id for row in rows}),
        "repos": len({row.event.repo for row in rows}),
        "reuse_events": sum(row.event.outcome == "reuse" for row in rows),
        "profile_counts": dict(sorted(Counter(row.action_profile for row in rows).items())),
        "pressure_counts": dict(sorted(Counter(row.pressure_bin for row in rows).items())),
        "split_counts": dict(sorted(Counter(row.split for row in rows).items())),
    }


def parse_action_features(action: str) -> dict[str, str | int | bool]:
    """Parse bounded shell-shape features without executing the command."""
    tokens, exact = _shell_tokens(action)
    command = _primary_command(tokens)
    family = _command_family(command, tokens)
    recursive = _has_recursive(command, tokens)
    wildcard = bool(_WILDCARD.search(action))
    command_count = 1 + len(_SHELL_SEPARATORS.findall(action))
    path_count = _path_count(tokens)
    regex = family == "search" and command not in {"find"} and not any(
        token in {"-F", "--fixed-strings"} for token in tokens
    )
    if recursive or wildcard or any(token in {".", "./", "/testbed"} for token in tokens):
        scope = "broad"
    elif command_count == 1 and path_count <= 1:
        scope = "narrow"
    else:
        scope = "bounded"
    return {
        "action_primary_command": command,
        "action_family": family,
        "action_scope": scope,
        "action_profile": f"{family}:{scope}",
        "action_command_count": command_count,
        "action_path_count": path_count,
        "action_has_recursive": recursive,
        "action_has_regex": regex,
        "action_has_wildcard": wildcard,
        "action_shell_parse_exact": exact,
    }


def verify_bundle(spec: BundleSpec) -> dict[str, Any]:
    """Verify manifest identity and every declared output under the run roots."""
    manifest_path = spec.result_run / "hashes" / "MANIFEST.json"
    if _sha256(manifest_path) != spec.manifest_sha256:
        raise ValueError(f"manifest hash mismatch: {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != "ml_ttl_e1c_manifest_v1":
        raise ValueError(f"unsupported manifest schema: {manifest_path}")
    roots = (spec.raw_run.resolve(), spec.result_run.resolve())
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError(f"manifest has no outputs: {manifest_path}")
    verified: set[Path] = set()
    for item in outputs:
        path = Path(str(item.get("path") or ""))
        if not path.is_absolute():
            raise ValueError(f"manifest output is not absolute: {path}")
        actual = path.resolve(strict=True)
        if not any(actual.is_relative_to(root) for root in roots):
            raise ValueError(f"manifest output is outside run roots: {actual}")
        if actual in verified:
            raise ValueError(f"duplicate manifest output: {actual}")
        if _sha256(actual) != str(item.get("sha256") or ""):
            raise ValueError(f"manifest output hash mismatch: {actual}")
        verified.add(actual)
    return {
        "verified": True,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": spec.manifest_sha256,
        "verified_outputs": len(verified),
    }


def _load_actions(root: Path) -> dict[tuple[str, str | None], list[str]]:
    actions: dict[tuple[str, str | None], list[str]] = {}
    paths = sorted(root.glob("*/*.traj.json"))
    if not paths:
        raise ValueError(f"no trajectories found under {root}")
    for path in paths:
        value = _read_json(path)
        program = str(value.get("instance_id") or value.get("info", {}).get("instance_id"))
        for message in value.get("messages", []):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            _, action = parse_bash_action(str(message.get("content") or ""))
            if not action:
                continue
            digest = hashlib.sha256(action.encode("utf-8")).hexdigest()
            actions.setdefault((program, digest), []).append(action)
    return actions


def _load_request_intervals(path: Path) -> tuple[tuple[float, float], ...]:
    by_request: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            kind = str(item.get("event_type") or "")
            if kind not in {"request_arrival", "request_departure"}:
                continue
            request_id = str(item.get("request_id") or "")
            if not request_id:
                raise ValueError(f"scheduler event lacks request_id: {path}")
            record = by_request.setdefault(request_id, {})
            key = "arrival" if kind == "request_arrival" else "departure"
            if key in record:
                raise ValueError(f"duplicate {kind} for {request_id}")
            record[key] = float(item["wall_time_s"])
    intervals = []
    for request_id, record in by_request.items():
        if set(record) != {"arrival", "departure"}:
            raise ValueError(f"incomplete scheduler interval: {request_id}")
        intervals.append((record["arrival"], record["departure"]))
    return tuple(intervals)


def _active_at(
    intervals: tuple[tuple[float, float], ...], decision_time_s: float | None
) -> int:
    if decision_time_s is None:
        return 0
    epsilon = 1e-6
    return sum(
        arrival <= decision_time_s < departure - epsilon
        for arrival, departure in intervals
    )


def _shell_tokens(action: str) -> tuple[list[str], bool]:
    try:
        return shlex.split(action, posix=True), True
    except ValueError:
        return re.findall(r"[^\s;&|]+", action), False


def _primary_command(tokens: list[str]) -> str:
    index = 0
    while index < len(tokens) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[index]):
        index += 1
    while index < len(tokens) and tokens[index] in {"command", "env", "sudo"}:
        index += 1
    if index >= len(tokens):
        return "unknown"
    return Path(tokens[index]).name.lower()


def _command_family(command: str, tokens: list[str]) -> str:
    lowered = [token.lower() for token in tokens]
    if command in _SEARCH:
        return "search"
    if command in _READ:
        return "read"
    if command in _LIST:
        return "list"
    if command in _TEST or (
        command in {"python", "python3"}
        and any(token in {"pytest", "unittest"} for token in lowered)
    ):
        return "test"
    if command in _MUTATE or command in {"apply_patch", "patch"}:
        return "mutate"
    if command in _PACKAGE:
        return "package"
    if command in {"python", "python3", "bash", "sh"}:
        return "execute"
    return "other"


def _has_recursive(command: str, tokens: list[str]) -> bool:
    if command in {"find", "tree"}:
        return True
    return any(
        token in {"-r", "-R", "--recursive"}
        or (token.startswith("-") and "r" in token[1:] and command in _SEARCH)
        for token in tokens[1:]
    )


def _path_count(tokens: list[str]) -> int:
    count = 0
    for token in tokens[1:]:
        if token.startswith("-") or token in {"&&", "||", "|", ";"}:
            continue
        cleaned = token.strip("'\"(),")
        if cleaned in {".", "..", "./", "/testbed"} or _PATHISH.search(cleaned):
            count += 1
    return count


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
