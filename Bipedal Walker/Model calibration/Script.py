"""Fit BipedalWalker-v3 on TD3 or synthetic returns and validate on paired held-out scenarios."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from walker_calibration import CASE
from box2d_calibration.sweep import CalibrationSweep

sweep = CalibrationSweep(CASE, HERE)
load_experiment = sweep.load_experiment
describe = sweep.describe
run_experiment = sweep.run_experiment
main = sweep.main


if __name__ == "__main__":
    main()
