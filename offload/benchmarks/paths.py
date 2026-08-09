"""Clone-location-independent defaults for historical benchmark CLIs."""

from __future__ import annotations

import os
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _environment_path(name: str, fallback: Path) -> Path:
    return Path(os.environ.get(name, fallback)).expanduser()


DEFAULT_MODEL_PATH = _environment_path(
    "ACCL_MODEL_PATH", REPOSITORY_ROOT / "models/Qwen3-8B"
)
DEFAULT_DATA_ROOT = _environment_path(
    "ACCL_DATA_ROOT", REPOSITORY_ROOT / "datasets"
)
DEFAULT_OUTPUT_ROOT = _environment_path(
    "ACCL_OUTPUT_ROOT", REPOSITORY_ROOT / "runs/offload"
)
DEFAULT_VLLM_SOURCE = os.environ.get("ACCL_VLLM_ROOT", "auto")
