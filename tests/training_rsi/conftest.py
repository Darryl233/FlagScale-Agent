"""Match the import path of the skill's scripts/run.py entry point."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "flagscale_agent/skills/training-rsi/scripts"
sys.path.insert(0, str(SCRIPTS))
