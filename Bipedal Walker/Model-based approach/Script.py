"""Compare MORBO, qNParEGO and NSGA-II on the always-active BipedalWalker-v3 white box."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WALKER = HERE.parent
sys.path[:0] = [str(WALKER), str(WALKER.parent)]

from box2d_calibration import model_based
from walker_calibration import ENV_ID, load_parameters, run_blackbox


def load_design(path, *, synthetic=False):
    sources = (Path(__file__).resolve(), WALKER / "walker_calibration.py", WALKER / "walker_parameters.py")
    return model_based.load_design(path, env_id=ENV_ID, load_parameters=load_parameters,
                                   simulator_files=sources, synthetic=synthetic)


def whitebox_cost(design, margins, seed):
    return model_based.whitebox_cost(design, margins, seed, run_blackbox=run_blackbox)


def run(design, output):
    model_based.run(design, output, objective=whitebox_cost)


def main():
    model_based.run_cli(HERE, load_design, run)


if __name__ == "__main__":
    main()
