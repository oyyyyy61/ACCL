# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequential A-complete-then-B-complete FlashAgents baseline."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.flashagents.two_agent_baseline import main


if __name__ == "__main__":
    main()
