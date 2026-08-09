"""Compatibility shims for the local vLLM runtime environment."""

from __future__ import annotations

import inspect
import os
import sys
import typing
from collections.abc import Sequence
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, get_args, get_origin

VLLM_CURRENT_PROFILE = "current"
VLLM_010_PROFILE = "v0.10"
VLLM_API_PROFILES = (VLLM_CURRENT_PROFILE, VLLM_010_PROFILE)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_VLLM_SOURCE = Path(
    os.environ.get("ACCL_VLLM_ROOT", REPOSITORY_ROOT / "third_party/vllm")
).expanduser()


def prefer_built_vllm_source(source: str | Path | None = None) -> Path | None:
    """Select a vLLM source checkout or preserve the active environment.

    ``environment`` keeps the vLLM installed in the current Python environment
    and removes repository checkouts from import search precedence. ``auto``
    selects the canonical Agentrix checkout. Any other value is treated as an
    explicit source checkout.
    """

    requested = str(source or os.environ.get("OFFLOAD_VLLM_SOURCE", "auto"))
    if requested == "environment":
        _remove_repository_vllm_sources()
        return None

    if requested != "auto":
        candidate = Path(requested).expanduser().resolve()
        if not (candidate / "vllm" / "__init__.py").is_file():
            raise ValueError(f"invalid vLLM source checkout: {candidate}")
        _activate_vllm_source(candidate)
        return candidate

    candidate = CANONICAL_VLLM_SOURCE.resolve()
    if not (candidate / "vllm" / "__init__.py").is_file():
        return None
    extension = candidate / "vllm" / "_C_stable_libtorch.abi3.so"
    if not extension.exists():
        return None
    _activate_vllm_source(candidate)
    return candidate


def _activate_vllm_source(candidate: Path) -> None:
    candidate_str = str(candidate)
    if sys.path[0:1] != [candidate_str]:
        sys.path = [item for item in sys.path if item != candidate_str]
        sys.path.insert(0, candidate_str)
    loaded = sys.modules.get("vllm")
    loaded_file = Path(getattr(loaded, "__file__", "")) if loaded is not None else None
    if loaded_file is not None and candidate not in loaded_file.parents:
        for name in list(sys.modules):
            if name == "vllm" or name.startswith("vllm."):
                sys.modules.pop(name, None)


def _remove_repository_vllm_sources() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    historical_source = repository_root / "Agentrix" / "vllm"
    excluded = {
        repository_root,
        historical_source,
        CANONICAL_VLLM_SOURCE.resolve(),
    }
    retained: list[str] = []
    for entry in sys.path:
        try:
            resolved = Path(entry or os.getcwd()).resolve()
        except OSError:
            retained.append(entry)
            continue
        if resolved not in excluded:
            retained.append(entry)
    sys.path[:] = retained


def validate_vllm_api_profile(profile: str, version: str) -> None:
    if profile not in VLLM_API_PROFILES:
        raise ValueError(f"unsupported vLLM API profile: {profile}")
    if profile == VLLM_010_PROFILE and not version.startswith("0.10."):
        raise RuntimeError(
            f"vLLM API profile {profile} requires vLLM 0.10.x; loaded {version}"
        )


def reset_prefix_cache(llm: Any, *, reset_connector: bool = False) -> Any:
    """Reset prefix cache across current and vLLM 0.10 signatures."""

    method = llm.reset_prefix_cache
    parameters = inspect.signature(method).parameters
    if reset_connector and "reset_connector" in parameters:
        return method(reset_connector=True)
    return method()


def patch_torch_library_infer_schema() -> bool:
    """Provide torch.library.infer_schema on torch versions that lack it.

    The vLLM checkout used by this project imports ``infer_schema`` from
    ``torch.library``. Torch 2.3 does not expose that helper yet, so we install a
    small annotation-driven implementation before importing vLLM. Newer torch
    versions keep their native implementation.
    """

    import torch

    if hasattr(torch.library, "infer_schema"):
        return False

    def infer_schema(
        fn: Any,
        mutates_args: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        mutates = set(mutates_args or [])
        signature = inspect.signature(fn)
        try:
            hints = typing.get_type_hints(fn)
        except Exception:
            hints = getattr(fn, "__annotations__", {})
        args = []
        kwonly = False
        for param in signature.parameters.values():
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                raise ValueError("varargs are not supported in torch op schemas")
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                raise ValueError("kwargs are not supported in torch op schemas")
            if param.kind == inspect.Parameter.KEYWORD_ONLY and not kwonly:
                args.append("*")
                kwonly = True
            annotation = hints.get(param.name, param.annotation)
            schema_type = _schema_type(annotation)
            if param.name in mutates and schema_type == "Tensor":
                schema_type = "Tensor(a!)"
            arg = f"{schema_type} {param.name}"
            if param.default is not inspect.Parameter.empty:
                arg += f"={_schema_default(param.default)}"
            args.append(arg)
        return_annotation = hints.get("return", signature.return_annotation)
        returns = _schema_returns(return_annotation)
        return f"({', '.join(args)}) -> {returns}"

    torch.library.infer_schema = infer_schema
    return True


def _schema_returns(annotation: Any) -> str:
    if (
        annotation is inspect.Signature.empty
        or annotation is None
        or annotation is NoneType
    ):
        return "()"
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is tuple:
        items = ", ".join(_schema_type(arg) for arg in args if arg is not Ellipsis)
        return f"({items})"
    return _schema_type(annotation)


def _schema_type(annotation: Any) -> str:
    import torch

    if annotation is inspect.Signature.empty:
        raise ValueError("torch op schema inference requires type annotations")
    if isinstance(annotation, str):
        return _schema_type_from_name(annotation)
    if annotation is None or annotation is NoneType:
        return "NoneType"
    if annotation is torch.Tensor:
        return "Tensor"
    if annotation is int:
        return "int"
    if annotation is float:
        return "float"
    if annotation is bool:
        return "bool"
    if annotation is str:
        return "str"
    if annotation is torch.dtype:
        return "ScalarType"
    if annotation is torch.device:
        return "Device"
    if annotation is torch.layout:
        return "Layout"
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in {typing.Union, UnionType}:
        non_none = [arg for arg in args if arg is not NoneType]
        if len(non_none) == 1 and len(non_none) != len(args):
            return _schema_type(non_none[0]) + "?"
        if set(non_none) <= {int, float}:
            return "Scalar"
    if origin in {list, tuple, Sequence, typing.Sequence}:
        item_type = _schema_type(args[0]) if args else "Tensor"
        if item_type.endswith("?"):
            item_type = item_type[:-1]
        return item_type + "[]"
    name = getattr(annotation, "__name__", None)
    if name:
        return _schema_type_from_name(name)
    raise ValueError(f"unsupported torch op annotation: {annotation!r}")


def _schema_type_from_name(name: str) -> str:
    normalized = name.replace("typing.", "")
    if normalized in {"Tensor", "torch.Tensor"}:
        return "Tensor"
    if normalized in {"int", "SymInt"}:
        return "int"
    if normalized == "float":
        return "float"
    if normalized == "bool":
        return "bool"
    if normalized == "str":
        return "str"
    if normalized in {"dtype", "torch.dtype"}:
        return "ScalarType"
    if normalized in {"device", "torch.device"}:
        return "Device"
    if normalized.startswith("Optional[") and normalized.endswith("]"):
        return _schema_type_from_name(normalized[9:-1]) + "?"
    if normalized.startswith("list[") and normalized.endswith("]"):
        return _schema_type_from_name(normalized[5:-1]) + "[]"
    if normalized.startswith("Sequence[") and normalized.endswith("]"):
        return _schema_type_from_name(normalized[9:-1]) + "[]"
    raise ValueError(f"unsupported torch op annotation name: {name}")


def _schema_default(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return repr(value)
    return str(value)
