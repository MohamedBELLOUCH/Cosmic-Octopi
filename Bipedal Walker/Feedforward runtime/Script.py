"""Time one complete BipedalWalker blackbox evaluation per random fitness-margin sequence."""

import argparse
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import sys
from time import get_clock_info, perf_counter_ns

import gymnasium
import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
WALKER = HERE.parent
ROOT = WALKER.parent
sys.path[:0] = [str(WALKER), str(ROOT)]
from box2d_calibration.calibration import fingerprint
from box2d_calibration.checkpoints import save_checkpoint
from box2d_calibration.sources import load_test_xi
from walker_calibration import ENV_ID, load_parameters, run_blackbox

INCREMENTS = ("overhead_increments_kib", "instability_increments")
RESULT_NAME = "feedforward_runtime_results.pkl"


def read_setup(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    grids = {"n": config["n"]}
    if "ROUND" in config:
        grids["ROUND"] = config["ROUND"]
    for key, values in grids.items():
        if (not isinstance(values, list) or not values or any(type(v) is not int or v < 1 for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{key} must list distinct positive integers.")
    if type(config["N"]) is not int or config["N"] < 1:
        raise ValueError("N must be a positive number of sequences per horizon.")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    bounds = np.asarray(config["fitness_margin_bounds"], dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("fitness_margin_bounds must contain two increasing finite endpoints.")
    config["fitness_margin_bounds"] = bounds.tolist()
    if type(config.get("synthetic_test")) is not bool:
        raise ValueError("Set synthetic_test to true or false.")
    return config


def draw_sequence(config, n, index):
    # Key each trial by horizon and repetition. Both modes can replay identical inputs.
    margins_stream, scenario_stream = np.random.SeedSequence([config["seed"], n, index]).spawn(2)
    margins = np.random.default_rng(margins_stream).uniform(*config["fitness_margin_bounds"], size=n)
    scenario_seed = int(scenario_stream.generate_state(1, dtype=np.uint64)[0])
    return margins, scenario_seed


def time_sequence(simulation, margins, scenario_seed, xi):
    n = len(margins)
    start = perf_counter_ns()
    rollout = run_blackbox(simulation, horizon=n, fitness_margins=margins, seed=scenario_seed,
                          simulated_rewards=xi is not None, xi=xi, progress=False)
    elapsed = perf_counter_ns() - start

    record = {"fitness_margins": margins, "blackbox_seed": scenario_seed, "runtime_ns": elapsed}
    for key in INCREMENTS:
        values = np.asarray(rollout[key], dtype=float)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError(f"Expected {n} finite {key} for blackbox seed {scenario_seed}.")
        record[key] = values
    return record


def run(setup_path):
    folder = setup_path.resolve().parent
    config = read_setup(setup_path)
    simulation_path = (folder / config["simulation_parameters_file"]).resolve()
    simulation = load_parameters(simulation_path)
    quotas = config.setdefault("ROUND", [simulation["ROUND"]])
    mode = "synthetic" if config["synthetic_test"] else "training"
    xi = None
    training_packages = {}
    if config["synthetic_test"]:
        xi_path, xi = load_test_xi(folder, config, ENV_ID)
        print(f"Using test Xi from {xi_path}", flush=True)
    else:
        # Load the TD3 and Box2D libraries before timing the first training trajectory.
        import_module("walker_td3_experiment")
        training_packages["stable_baselines3"] = version("stable-baselines3")
    torch.set_num_threads(1)  # Match the standalone Walker blackbox.
    sources = (Path(__file__).resolve(), WALKER / "walker_calibration.py", WALKER / "walker_parameters.py",
               WALKER / "walker_td3_experiment.py", ROOT / "box2d_calibration/protocol.py",
               ROOT / "box2d_calibration/diffusions.py")
    design = {
        "environment_id": ENV_ID, "mode": mode, "setup": config, "simulation": simulation, "xi": xi,
        "environment": {"platform": platform.platform(), "processor": platform.processor(),
                        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                        "gymnasium": gymnasium.__version__, "torch_num_threads": torch.get_num_threads(), **training_packages},
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    directory = folder / "results" / mode
    # Keep completed trials reusable when the list of ROUND values changes.
    fixed_setup = {k: v for k, v in config.items() if k != "ROUND"}
    cache = directory / "sequences" / fingerprint(dict(design, setup=fixed_setup))
    output = directory / fingerprint(design) / RESULT_NAME
    if output.is_file():
        print(f"Found completed {mode} benchmark at {output}", flush=True)
        return output

    horizons, count = config["n"], config["N"]
    simulations = {q: dict(simulation, ROUND=q) for q in quotas}
    conditions = [(q, n) for q in quotas for n in horizons]
    print(f"{mode}: {count} sequences per setting, ROUND = {quotas}, horizons = {horizons}.", flush=True)
    samples = {q: {} for q in quotas}
    for q, n in conditions:
        samples[q][n] = {
            "runtime_ns": np.empty(count, dtype=np.int64), "blackbox_seed": np.empty(count, dtype=np.uint64),
            **{key: np.empty((count, n)) for key in ("fitness_margins", *INCREMENTS)},
        }
    resumed = 0
    with tqdm(total=count * len(conditions), desc="BipedalWalker blackbox", unit="sequence",
              file=sys.stdout, dynamic_ncols=True) as bar:
        for i in range(count):
            order = np.random.default_rng(np.random.SeedSequence([config["seed"], 0, i]))
            for position in order.permutation(len(conditions)):
                q, n = conditions[position]
                trial = cache / f"ROUND_{q}" / f"n_{n}_sequence_{i + 1}.pkl"
                bar.set_postfix(ROUND=q, n=n, repetition=i + 1)
                if trial.is_file():
                    with trial.open("rb") as stream:
                        record = pickle.load(stream)
                    resumed += 1
                else:
                    margins, scenario_seed = draw_sequence(config, n, i)
                    record = time_sequence(simulations[q], margins, scenario_seed, xi)
                    save_checkpoint(trial, record)
                for key, values in samples[q][n].items():
                    values[i] = record[key]
                bar.update()

    result = {
        **design, "samples_by_round": samples, "simulation_by_round": simulations, "timer": "time.perf_counter_ns",
        "clock_resolution_seconds": get_clock_info("perf_counter").resolution,
        "timed_operation": "One fresh run_blackbox call over all n rounds, including federation initialization",
    }
    if len(quotas) == 1:
        result["samples"] = samples[quotas[0]]
        result["simulation"] = simulations[quotas[0]]
    save_checkpoint(output, result)
    print(f"Saved {count * len(conditions)} timings to {output} ({resumed} restored from checkpoints).", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=HERE / "setup.json", help="Path to the benchmark setup JSON.")
    path = parser.parse_args().setup.resolve()
    print(f"Loading {path}", flush=True)
    run(path)


if __name__ == "__main__":
    main()
