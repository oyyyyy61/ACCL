"""Run the frozen E0a probe from the reorganized project tree."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e0a_probe import main  # noqa: E402


if __name__ == "__main__":
    main()
