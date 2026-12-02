"""Compatibility imports for notebooks that used the original Lunar bandit module."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from box2d_calibration.bandits import (
    ALGORITHMS, CONDITIONS, FORMS, OnlinePolicy, directions, evaluation_sequences, label, summary_rows,
)
