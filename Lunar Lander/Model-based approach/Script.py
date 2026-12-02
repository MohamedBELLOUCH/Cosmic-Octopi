"""Compare reductionist MORBO, qNParEGO and NSGA-II on the LunarLander white box."""

import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LANDER = HERE.parent
ROOT = LANDER.parent
sys.path[:0] = [str(LANDER), str(ROOT)]

from blackbox import load_parameters, run_blackbox
from box2d_calibration import model_based
from box2d_calibration.calibration import fingerprint
from box2d_calibration.model_based import (
    BO_ALGORITHMS, FIGURE_NAME, FORMS, RESULT_NAME, held_out_comparison, load_backends,
    save_figure, search_bo, search_nsga, standard_hypervolume,
)

ENV_ID = "LunarLander-v3"

# Earlier checkpoints identify the same numerical implementation by the single-file
# runner's hash. Recognize its LF and CRLF checkouts only for this verified port.
_PORTED_RUNNER = "0267356d1bac91758ca0d2821422fa84339ff81e86d1261c26df14f85f07cd14"
_ORIGINAL_RUNNERS = (
    "72ba11af74b9415f490dadb5e97f18a4560218e585b6b587d3f5169b83383ce7",
    "0fa7296b389a8fec95f3f0d16390c2c76eee8f9e7190447cf8a3ff9472a4c9af",
)


def load_design(path, *, synthetic=False):
    entry = Path(__file__).resolve()
    sources = (entry, LANDER / "blackbox.py", LANDER / "lander_dqn_experiment.py", LANDER / "landing_pad.py")
    design, output = model_based.load_design(path, env_id=ENV_ID, load_parameters=load_parameters,
                                             simulator_files=sources, synthetic=synthetic)
    if output.parent.is_dir() and not (output / RESULT_NAME).is_file():
        shared = Path(model_based.__file__).resolve()
        if hashlib.sha256(shared.read_text(encoding="utf-8").encode()).hexdigest() == _PORTED_RUNNER:
            hashes = dict(design["source_sha256"])
            del hashes[shared.relative_to(ROOT).as_posix()]
            for previous_hash in _ORIGINAL_RUNNERS:
                hashes[entry.relative_to(ROOT).as_posix()] = previous_hash
                previous = dict(design, source_sha256=hashes)
                folder = output.parent / fingerprint(previous)
                if (folder / RESULT_NAME).is_file():
                    return previous, folder
    return design, output


def whitebox_cost(design, margins, seed):
    return model_based.whitebox_cost(design, margins, seed, run_blackbox=run_blackbox)


def run(design, output):
    model_based.run(design, output, objective=whitebox_cost)


def main():
    model_based.run_cli(HERE, load_design, run)


if __name__ == "__main__":
    main()
