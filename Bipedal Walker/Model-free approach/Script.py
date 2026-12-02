"""Compare Scalarized UCB, Scalarized KG and Pareto-UCB on the always-active TD3 walkers."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WALKER = HERE.parent
sys.path[:0] = [str(HERE), str(WALKER), str(WALKER.parent)]

from box2d_calibration import model_free
from walker_calibration import ENV_ID, load_parameters
from walker_rollout import measure_upload, open_federation

CASE = model_free.Case(
    environment=ENV_ID, learner="TD3", geometry_key="segment_lengths",
    load_parameters=load_parameters, measure_upload=measure_upload, open_federation=open_federation,
    dynamics_keys=("gamma_seg", "mean_segment_length"),
    source_files=(HERE / "Script.py", HERE / "walker_rollout.py", WALKER / "walker_calibration.py",
                  WALKER / "walker_td3_experiment.py", WALKER / "walker_parameters.py"),
    training_packages=("stable-baselines3",),
)


def load_design(path, synthetic=False):
    return model_free.load_design(path, CASE, synthetic)


def run(design, output, interval, workers):
    model_free.run(CASE, design, output, interval, workers)


def main():
    model_free.run_cli(HERE, CASE, load_design)


if __name__ == "__main__":
    main()
