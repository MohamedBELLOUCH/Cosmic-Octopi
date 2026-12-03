"""Time one cumulative-reward path at a time using the project's OU, CIR and VH samplers."""

import argparse
import json
import math
from pathlib import Path
import platform
import sys
from time import get_clock_info, perf_counter_ns

import numpy as np
import scipy
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from box2d_calibration.checkpoints import save_checkpoint
from box2d_calibration.diffusions import PV_NAMES, reward_process_class
from box2d_calibration.protocol import OU_NAMES

PARAMETER_NAMES = {"ou": OU_NAMES, "cir": OU_NAMES, "peral_verhulst": PV_NAMES}


def read_setup(path):
    setup = json.loads(path.read_text(encoding="utf-8-sig"))
    lengths = setup["n"]
    if not isinstance(lengths, list) or not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("n must be a nonempty list of positive integer path lengths.")
    if len(set(lengths)) != len(lengths):
        raise ValueError("Each path length in n must appear only once.")
    if type(setup["N"]) is not int or setup["N"] < 1:
        raise ValueError("N must be a positive integer number of paths per process and length.")
    if type(setup["seed"]) is not int or setup["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if set(setup["processes"]) != set(PARAMETER_NAMES):
        raise ValueError(f"processes must contain {', '.join(PARAMETER_NAMES)}.")
    for process, names in PARAMETER_NAMES.items():
        params = setup["processes"][process]
        if set(params) != set(names):
            raise ValueError(f"{process} requires {', '.join(names)}.")
        values = (setup["initial_return"], *params.values())
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError(f"The initial return and the {process} parameters must be finite and positive.")
    return setup


def time_path(sampler, length):
    start = perf_counter_ns()
    path = sampler.sample(length)
    elapsed = perf_counter_ns() - start
    return path, elapsed


def make_sampler(setup, process, length):
    """Use the same fixed parameters and path stream in both runtime experiments."""
    names = PARAMETER_NAMES[process]
    params = setup["processes"][process]
    xi = np.zeros((4, 4))
    xi[-1, 0] = setup["initial_return"]
    xi[-1, 1:] = np.log([params[name] for name in names])
    stream = tuple(PARAMETER_NAMES).index(process) + 1
    rng = np.random.default_rng(np.random.SeedSequence(setup["seed"], spawn_key=(stream, length)))
    return reward_process_class({"process_id": process})(xi, 0.0, rng)


def benchmark(setup):
    lengths, count, seed = setup["n"], setup["N"], setup["seed"]
    order_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    samples = {}
    conditions = []
    for process in PARAMETER_NAMES:
        samples[process] = {}
        for n in lengths:
            sampler = make_sampler(setup, process, n)
            sampler.sample(n)  # One untimed warm-up per condition.
            records = {"runtime_ns": np.empty(count, dtype=np.int64), "paths": np.empty((count, n))}
            samples[process][n] = records
            conditions.append((sampler, n, records))

    with tqdm(total=count * len(conditions), desc="Sampling paths", unit="path", dynamic_ncols=True) as progress:
        for i in range(count):
            # Interleave the conditions to distribute changes in machine load across processes and lengths.
            for index in order_rng.permutation(len(conditions)):
                sampler, n, records = conditions[index]
                sampler.refresh(0.0, 0)  # Reset the return and retain this condition's RNG stream.
                path, elapsed = time_path(sampler, n)
                records["runtime_ns"][i] = elapsed
                records["paths"][i] = path
            progress.update(len(conditions))

    return {
        "setup": setup,
        "samples": samples,
        "timer": "time.perf_counter_ns",
        "clock_resolution_seconds": get_clock_info("perf_counter").resolution,
        "timed_operation": "sampler.sample(n), one call per recorded path",
        "environment": {"platform": platform.platform(), "processor": platform.processor(),
                        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=HERE / "setup.json", help="Path to the sampling setup JSON.")
    args = parser.parse_args()
    setup_path = args.setup.resolve()
    print(f"Loading {setup_path}", flush=True)
    setup = read_setup(setup_path)
    print(f"Timing {setup['N']} paths per process and length for n = {setup['n']}.", flush=True)
    result = benchmark(setup)
    output = setup_path.with_name("sampling_results.pkl")
    save_checkpoint(output, result)
    print(f"Saved paths and timings to {output}", flush=True)


if __name__ == "__main__":
    main()
