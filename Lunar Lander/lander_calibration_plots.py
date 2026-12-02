"""Plot saved LunarLander calibration errors without importing the training code."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from box2d_calibration.plots import plot_metrics

__all__ = ["plot_metrics"]
