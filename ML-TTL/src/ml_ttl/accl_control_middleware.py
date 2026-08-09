"""Local control plane for ACCL experiments served through vLLM."""

from __future__ import annotations

from typing import Any

CONTROL_PREFIX = "/accl-control"


async def dispatch_control(
    engine: Any,
    path: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch one local ACCL control request to the in-process engine."""

    payload = payload or {}
    if path == f"{CONTROL_PREFIX}/health":
        return {"status": "ok"}
    if path == f"{CONTROL_PREFIX}/snapshot":
        return dict(await engine.get_kv_cache_snapshot())
    if path == f"{CONTROL_PREFIX}/reset-prefix-cache":
        reset = await engine.reset_prefix_cache(
            bool(payload.get("reset_running_requests", False)),
            bool(payload.get("reset_connector", False)),
        )
        return {"reset": bool(reset)}
    if path == f"{CONTROL_PREFIX}/continuation-state":
        required = {
            "run_id",
            "phase",
            "workflow_id",
            "expected_child_turn_index",
            "state",
            "event_mono",
        }
        missing = sorted(required - payload.keys())
        if missing:
            raise ValueError(f"missing continuation-state fields: {missing}")
        result = await engine.update_continuation_lease_state(
            str(payload["run_id"]),
            str(payload["phase"]),
            str(payload["workflow_id"]),
            int(payload["expected_child_turn_index"]),
            str(payload["state"]),
            float(payload["event_mono"]),
            float(payload.get("critical_path_weight", 1.0)),
        )
        return dict(result)
    raise ValueError(f"unsupported ACCL control path: {path}")


async def accl_control_middleware(request: Any, call_next: Any) -> Any:
    """Expose scheduler controls only on loopback experiment endpoints."""

    path = request.url.path
    if not path.startswith(CONTROL_PREFIX):
        return await call_next(request)

    from starlette.responses import JSONResponse

    client = request.client
    host = client.host if client is not None else ""
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        return JSONResponse({"error": "ACCL control is loopback-only"}, status_code=403)
    try:
        payload = await request.json() if request.method != "GET" else {}
        result = await dispatch_control(request.app.state.engine_client, path, payload)
    except (TypeError, ValueError) as error:
        return JSONResponse({"error": str(error)}, status_code=400)
    return JSONResponse(result)
