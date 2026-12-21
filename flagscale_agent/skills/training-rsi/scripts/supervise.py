"""Collect one previously registered live training job, independently of the session."""

import sys
from pathlib import Path

from training_rsi.runner import supervise

if __name__ == "__main__":
    supervise(Path(sys.argv[1]))
