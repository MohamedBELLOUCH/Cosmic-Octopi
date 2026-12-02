"""LunarLander version of the model calibration experiment in Figure 13.

Run this file to collect DQN or synthetic returns, fit a separate Xi for each pool
size and wet-experiment count, and measure errors on paired held-out scenarios.
Use --plan to inspect the settings and episode budget before starting training.
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

import model_calibration as calibration
from box2d_calibration.sweep import CalibrationSweep, calibration_grid, condition_setup, error_curves, method_setup, save_figure
from box2d_calibration.plots import plot_metrics
from box2d_calibration.protocol import save_result

sweep = CalibrationSweep(calibration.CASE, HERE)
load_parameters = calibration.load_parameters
load_experiment = sweep.load_experiment
describe = sweep.describe
run_method = sweep.run_method
run_experiment = sweep.run_experiment
main = sweep.main


if __name__ == "__main__":
    main()
