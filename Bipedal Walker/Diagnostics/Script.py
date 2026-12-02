"""Test Walker cost-vector independence on prefixes and equality of arm means after cutoffs."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WALKER = HERE.parent
sys.path.insert(0, str(WALKER))
sys.path.insert(0, str(WALKER.parent))

from box2d_calibration.diagnostics import COST_VECTOR_WINDOWS
from box2d_calibration.diagnostics.experiment import run_cli
from walker_calibration import CASE


def main():
    run_cli(CASE, HERE, geometry_key="segment_lengths", mean_key="mean_segment_length",
            simulator_files=(WALKER / "walker_calibration.py", WALKER / "walker_td3_experiment.py",
                             WALKER / "walker_parameters.py"),
            windows_by_family=COST_VECTOR_WINDOWS)


if __name__ == "__main__":
    main()
