"""Test independence on prefix horizons and equality of arm means after cutoffs."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LANDER = HERE.parent
ROOT = LANDER.parent
sys.path.insert(0, str(LANDER))
sys.path.insert(0, str(ROOT))

from box2d_calibration.diagnostics import LUNAR_LANDER_WINDOWS, experiment
from box2d_calibration.diagnostics.experiment import plot_comparisons, trajectory_draws


def validate_setup(config):
    return experiment.validate_setup(config, LUNAR_LANDER_WINDOWS)


def read_calibration(path):
    return experiment.read_calibration(path, "LunarLander-v3")


def collect_trajectories(config, simulation, xi, cache):
    from blackbox import run_blackbox

    return experiment.collect_trajectories(config, simulation, xi, cache, run_blackbox=run_blackbox,
                                           geometry_key="flag_distances", env_id="LunarLander-v3")


def main():
    from model_calibration import CASE

    experiment.run_cli(CASE, HERE, geometry_key="flag_distances", mean_key="mean_flag_distance",
                       simulator_files=(LANDER / "blackbox.py", LANDER / "lander_dqn_experiment.py"),
                       windows_by_family=LUNAR_LANDER_WINDOWS)


if __name__ == "__main__":
    main()
