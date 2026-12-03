"""Time compatible OU, CIR and Peral-Verhulst likelihood fits on matched paths."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import sys
from time import get_clock_info, perf_counter_ns

import numpy as np
import scipy
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from box2d_calibration.calibration import PATH_FITTERS, cosmic_fitter, fingerprint
from box2d_calibration.checkpoints import remove_checkpoint, save_checkpoint
from box2d_calibration.diffusions import fit_approximate_path, fit_cir_path, parameter_bounds
from Runtime.Sampling.Script import PARAMETER_NAMES, make_sampler

SCHEMES = ("exact_mle", "kessler_mle", "ozaki_mle")
FIT_ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


def fitting_pairs(setup):
    return [(process, scheme) for process in setup["processes"] for scheme in setup["fitting_scheme_ids"]
            if (process, scheme) in PATH_FITTERS]


def read_setup(path):
    setup = json.loads(path.read_text(encoding="utf-8-sig"))
    lengths = setup["n"]
    if not isinstance(lengths, list) or not lengths or any(type(n) is not int or n < 3 for n in lengths):
        raise ValueError("n must list integer path lengths of at least three observations.")
    if len(set(lengths)) != len(lengths):
        raise ValueError("Path lengths must be distinct.")
    if type(setup["N"]) is not int or setup["N"] < 1:
        raise ValueError("N must be a positive integer number of paths per length.")
    if type(setup["seed"]) is not int or setup["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    schemes = setup["fitting_scheme_ids"]
    if (not isinstance(schemes, list) or not schemes or any(s not in SCHEMES for s in schemes)
            or len(schemes) != len(set(schemes))):
        raise ValueError(f"Choose distinct fitting_scheme_ids from {', '.join(SCHEMES)}.")
    if "processes" not in setup and "ou_parameters" in setup:
        setup["processes"] = {"ou": setup.pop("ou_parameters")}
    processes = setup["processes"]
    if not isinstance(processes, dict) or not processes or not processes.keys() <= PARAMETER_NAMES.keys():
        raise ValueError(f"Choose processes from {', '.join(PARAMETER_NAMES)}.")
    initial = setup["initial_return"]
    if type(initial) not in (int, float) or not np.isfinite(initial):
        raise ValueError("initial_return must be finite.")
    if initial <= 0 and ("cir" in processes or "peral_verhulst" in processes):
        raise ValueError("CIR and Peral-Verhulst fitting require a positive initial_return.")
    for process, params in processes.items():
        if not isinstance(params, dict) or set(params) != set(PARAMETER_NAMES[process]):
            raise ValueError(f"{process} requires {', '.join(PARAMETER_NAMES[process])}.")
        if any(type(p) not in (int, float) or not np.isfinite(p) or p <= 0 for p in params.values()):
            raise ValueError(f"{process} simulation parameters must be finite and positive.")
        bounds = parameter_bounds(dict(setup, process_id=process))
        if (bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] <= 0)
                or np.any(bounds[:, 1] <= bounds[:, 0])):
            raise ValueError(f"Each {process} fit parameter needs positive and increasing finite bounds.")
    if not fitting_pairs(setup):
        raise ValueError("The selected processes and fitting schemes have no compatible pairs.")
    return setup


def new_result(setup, environment):
    lengths, count = setup["n"], setup["N"]
    pairs = fitting_pairs(setup)
    paths = {process: {} for process, _ in pairs}
    warmups = {}
    longest = max(lengths)
    for process, by_length in paths.items():
        for n in lengths:
            sampler = make_sampler(setup, process, n)
            warmup = sampler.sample(n)  # Reserve the same first draw as Runtime/Sampling.
            if n == longest:
                warmups[process] = np.asarray(warmup)
            by_length[n] = np.empty((count, n))
            for i in range(count):
                sampler.refresh(0.0, 0)
                by_length[n][i] = sampler.sample(n)

    samples = {pair: {} for pair in pairs}
    for (process, _), records in samples.items():
        for n in lengths:
            records[n] = {
                "runtime_ns": np.full(count, -1, dtype=np.int64),
                "parameters": np.full((count, len(PARAMETER_NAMES[process])), np.nan),
                "log_likelihood": np.full(count, np.nan),
                "converged": np.zeros(count, dtype=bool),
                "errors": {},
            }
    return {
        "setup": setup, "environment": environment, "paths": paths, "samples": samples,
        "warmup_paths": warmups, "parameter_names": {p: PARAMETER_NAMES[p] for p in paths},
        "completed_repetitions": 0,
        "timer": "time.perf_counter_ns", "clock_resolution_seconds": get_clock_info("perf_counter").resolution,
        "timed_operation": "One likelihood fit on n observations (n - 1 unit-time transitions)",
    }


def time_fit(fit, path, bounds, record, i):
    start = perf_counter_ns()
    try:
        params, likelihood, converged = fit(path, bounds)
    except FIT_ERRORS as error:
        record["runtime_ns"][i] = perf_counter_ns() - start
        record["errors"][i] = f"{type(error).__name__}: {error}"
        return
    record["runtime_ns"][i] = perf_counter_ns() - start
    record["parameters"][i] = params
    record["log_likelihood"][i] = likelihood
    record["converged"][i] = converged


def path_fitter(process, scheme):
    if process == "cir":
        return partial(fit_cir_path, scheme=scheme)
    if (process, scheme) == ("ou", "exact_mle"):
        return cosmic_fitter().fit_ou_path
    return partial(fit_approximate_path, process=process, scheme=scheme)


def run(setup, output):
    lengths, count = setup["n"], setup["N"]
    pairs = fitting_pairs(setup)
    fitters = {pair: path_fitter(*pair) for pair in pairs}
    bounds = {p: parameter_bounds(dict(setup, process_id=p)) for p in setup["processes"]}
    print("Timing " + ", ".join(f"{p}/{s}" for p, s in pairs), flush=True)
    environment = {"platform": platform.platform(), "processor": platform.processor(),
                   "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                   "pymle_diffusion": version("pymle-diffusion")}
    checkpoint = output.with_name(f"{output.stem}.{fingerprint([setup, environment])}.partial.pkl")
    if checkpoint.is_file():
        with checkpoint.open("rb") as stream:
            result = pickle.load(stream)
        print(f"Resuming after {result['completed_repetitions']} completed repetitions.", flush=True)
    else:
        print(f"Generating {count:,} paths per process and length for n = {lengths}.", flush=True)
        result = new_result(setup, environment)

    print("Warming up each estimator on a separate path from its process.", flush=True)
    for (process, scheme), fit in fitters.items():
        try:
            fit(result["warmup_paths"][process], bounds[process])
        except FIT_ERRORS as error:
            print(f"{process}/{scheme} warm-up reported {error}.", flush=True)

    start = result["completed_repetitions"]
    conditions = [(pair, n) for pair in pairs for n in lengths]
    with tqdm(total=count * len(conditions), initial=start * len(conditions),
              desc="Fitting paths", unit="fit", file=sys.stdout, dynamic_ncols=True) as progress:
        for i in range(start, count):
            # Interleave the eight curves and lengths, retaining the same path for each method.
            order = np.random.default_rng(np.random.SeedSequence(setup["seed"], spawn_key=(0, i)))
            for index in order.permutation(len(conditions)):
                pair, n = conditions[index]
                process, _ = pair
                path = result["paths"][process][n][i]
                time_fit(fitters[pair], path, bounds[process], result["samples"][pair][n], i)
                progress.update(1)
            result["completed_repetitions"] = i + 1
            if (i + 1) % 10 == 0 and i + 1 < count:
                save_checkpoint(checkpoint, result)

    save_checkpoint(output, result)
    remove_checkpoint(checkpoint)
    for (process, scheme), records in result["samples"].items():
        converged = sum(record["converged"].sum() for record in records.values())
        print(f"{process}/{scheme} converged in {converged:,}/{count * len(lengths):,} fits.")
    print(f"Saved paths, fitting times and estimates to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=HERE / "setup.json", help="Path to the fitting setup JSON.")
    setup_path = parser.parse_args().setup.resolve()
    print(f"Loading {setup_path}", flush=True)
    run(read_setup(setup_path), setup_path.with_name("fitting_process_method_results.pkl"))


if __name__ == "__main__":
    main()
