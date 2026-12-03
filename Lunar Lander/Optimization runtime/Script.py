"""Time full LunarLander MORBO and qNParEGO searches and their individual optimization steps."""

import argparse
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import get_clock_info, perf_counter_ns
from types import SimpleNamespace

from filelock import FileLock, Timeout
import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
LANDER = HERE.parent
ROOT = LANDER.parent
sys.path[:0] = [str(LANDER), str(ROOT)]

from blackbox import load_parameters, run_blackbox
from box2d_calibration import model_based
from box2d_calibration.calibration import fingerprint, load_checkpoint
from box2d_calibration.checkpoints import save_checkpoint
from lander_dqn_experiment import ENV_ID

RESULT_NAME = "optimization_runtime_results.pkl"
ALGORITHMS = model_based.BO_ALGORITHMS


def load_setup(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    horizons = config["n"]
    if (not isinstance(horizons, list) or not horizons or any(type(n) is not int or n < 1 for n in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("n must list distinct positive integer horizons in aggregation rounds.")
    for key in ("N", "n_iterations"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    forms = config["formulations"]
    if (not isinstance(forms, list) or not forms or any(f not in model_based.FORMS for f in forms)
            or len(set(forms)) != len(forms)):
        raise ValueError("formulations must list distinct choices from RTS and STR.")

    sources = (LANDER / "blackbox.py", LANDER / "lander_dqn_experiment.py", LANDER / "landing_pad.py",
               ROOT / "box2d_calibration" / "diffusions.py")
    base, _ = model_based.load_design(
        path.parent / config["model_based_setup_file"], env_id=ENV_ID,
        load_parameters=load_parameters, simulator_files=sources,
    )
    return config, {key: base[key] for key in (
        "synthetic_test", "xi_file", "xi", "simulation", "reductionist", "fitness_margin_bounds",
        "reference_costs", "reference_scale", "hyperparameters", "n_realizations_per_candidate",
        "held_out_scenario_seeds", "torch_num_threads", "source_sha256",
    )}


def horizon_design(base, n, iterations):
    reference = base["reference_costs"]
    if base["reference_scale"] is not None:
        reports = n * base["simulation"]["n_agents"]
        reference = (np.array([reports * base["xi"]["model_size_kib"], reports]) * base["reference_scale"]).tolist()
    return dict(base, simulation=dict(base["simulation"], horizon=n),
                reductionist=dict(base["reductionist"], horizon=n), reference_costs=reference,
                hyperparameters={a: dict(base["hyperparameters"][a], dimension=n, n_iterations=iterations)
                                 for a in ALGORITHMS})


def timed_call(function, durations):
    def call(*args, **kwargs):
        start = perf_counter_ns()
        value = function(*args, **kwargs)
        durations.append(perf_counter_ns() - start)
        return value
    return call


def time_search(path, design, algorithm, form, core, backend):
    state = load_checkpoint(path)
    if state is not None and "result" in state:
        return state["result"]
    if state is None:
        state = {"search": {}, "runtime_ns": 0, "initialization_ns": None, "iteration_ends_ns": [],
                 "proposal_ns": [], "update_ns": [], "whitebox_ns": [], "resumptions": 0}
    else:
        state["resumptions"] += 1

    kernels = SimpleNamespace(
        init_run=backend.init_run,
        acquisition_candidates=timed_call(backend.acquisition_candidates, state["proposal_ns"]),
        finish_iteration=timed_call(backend.finish_iteration, state["update_ns"]),
    )
    observe = timed_call(partial(model_based.whitebox_cost, design, run_blackbox=run_blackbox), state["whitebox_ns"])

    def checkpoint():
        nonlocal start
        run = state["search"]["run"]
        if not run["hypervolume_history"]:
            return
        steps = len(run["direction_angle_history"])
        if state["initialization_ns"] is not None and len(state["iteration_ends_ns"]) == steps:
            return
        # A completed initialization or batch can be resumed with its RNG and timing history.
        state["runtime_ns"] += perf_counter_ns() - start
        if state["initialization_ns"] is None:
            state["initialization_ns"] = state["runtime_ns"]
        else:
            state["iteration_ends_ns"].append(state["runtime_ns"])
        save_checkpoint(path, state)
        start = perf_counter_ns()

    start = perf_counter_ns()
    model_based.search_bo(design, algorithm, form, core, kernels, state["search"], observe, checkpoint)
    total_ns = state["runtime_ns"] + (perf_counter_ns() - start)
    hp = design["hyperparameters"][algorithm]
    steps = hp["n_iterations"]
    expected_calls = (hp["n_initial_points"] + steps * hp["batch_size"]) * design["n_realizations_per_candidate"]
    if (any(len(state[key]) != steps for key in ("proposal_ns", "update_ns", "iteration_ends_ns"))
            or len(state["whitebox_ns"]) != expected_calls):
        raise RuntimeError(f"Incomplete timing history for {algorithm} {form}.")
    proposals = np.asarray(state["proposal_ns"], dtype=np.int64)
    result = {
        "seed": design["seed"], "runtime_ns": total_ns, "initialization_runtime_ns": state["initialization_ns"],
        "iteration_runtime_ns": np.diff([state["initialization_ns"], *state["iteration_ends_ns"]]),
        "optimizer_step_runtime_ns": proposals + np.asarray(state["update_ns"], dtype=np.int64),
        "proposal_runtime_ns": proposals, "whitebox_runtime_ns": sum(state["whitebox_ns"]),
        "n_whitebox_calls": expected_calls, "resumptions": state["resumptions"],
    }
    save_checkpoint(path, {"result": result})
    return result


def run(path, *, plan=False):
    config, base = load_setup(path)
    designs = {n: horizon_design(base, n, config["n_iterations"]) for n in config["n"]}
    conditions = [(n, a, f) for n in designs for a in ALGORITHMS for f in config["formulations"]]
    repetitions = config["N"]
    total = repetitions * len(conditions)
    mode = "synthetic" if base["synthetic_test"] else "calibrated"
    print(f"{ENV_ID} | {mode} Xi | {', '.join(config['formulations'])} | horizons {config['n']}", flush=True)
    print(f"{total} full searches, {repetitions} repetitions per condition, {config['n_iterations']} steps each.",
          flush=True)
    for algorithm in ALGORITHMS:
        hp = base["hyperparameters"][algorithm]
        print(f"{algorithm}: {hp['n_initial_points']} initial sequences, batches of {hp['batch_size']}, "
              f"{base['n_realizations_per_candidate']} white-box realizations per sequence.", flush=True)
    if plan:
        return

    torch.set_num_threads(base["torch_num_threads"])
    environment = {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
                   "torch_num_threads": torch.get_num_threads(),
                   "versions": {p: version(p) for p in ("numpy", "torch", "scipy", "gpytorch", "botorch")}}
    identity = {"model_based_design": base, "seed": config["seed"], "n_iterations": config["n_iterations"],
                "environment": environment, "benchmark_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    directory = path.parent / "results" / mode
    cache = directory / "searches" / fingerprint(identity)
    output = directory / fingerprint({"identity": identity, "setup": config}) / RESULT_NAME
    cache.mkdir(parents=True, exist_ok=True)
    try:
        lock = FileLock(cache / ".run.lock")
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise SystemExit(f"Another benchmark is using {cache}.") from exc
    try:
        if output.is_file():
            print(f"Found completed benchmark at {output}", flush=True)
            return output
        print(f"Saving completed steps to {cache}", flush=True)
        backends = {name: model_based.load_backends(name) for name in ALGORITHMS}
        trials = {condition: [] for condition in conditions}
        with tqdm(total=total, desc="LunarLander optimization", unit="search", dynamic_ncols=True) as bar:
            for rep in range(1, repetitions + 1):
                order = np.random.default_rng(np.random.SeedSequence([config["seed"], 0, rep]))
                for position in order.permutation(len(conditions)):
                    condition = conditions[position]
                    n, name, form = condition
                    # The two algorithms receive the same Sobol initialization and scenario seeds.
                    seed = int(np.random.SeedSequence([config["seed"], n, rep]).generate_state(1)[0])
                    design = dict(designs[n], seed=seed)
                    bar.set_postfix(n=n, algorithm=name, formulation=form, repetition=rep)
                    trial = cache / f"{name}_{form}_n{n}_rep{rep}.pkl"
                    trials[condition].append(time_search(trial, design, name, form, *backends[name]))
                    bar.update()

        samples = {(name, form): {} for name in ALGORITHMS for form in config["formulations"]}
        for (n, name, form), rows in trials.items():
            samples[name, form][n] = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
        save_checkpoint(output, {
            **identity, "environment_id": ENV_ID, "mode": mode, "setup": config, "samples": samples,
            "reference_costs_by_horizon": {n: d["reference_costs"] for n, d in designs.items()},
            "timer": "time.perf_counter_ns", "clock_resolution_seconds": get_clock_info("perf_counter").resolution,
            "sample_axes": "samples[(algorithm, formulation)][horizon] stores rows in repetition order (1 to N). Each per-step array has one column per optimization iteration.",
            "timed_operations": {
                "runtime_ns": "Full search from initialization through Pareto extraction, including white-box evaluations. Checkpoint I/O and time between launches are excluded.",
                "initialization_runtime_ns": "Sobol initialization, its white-box evaluations and initial hypervolume",
                "iteration_runtime_ns": "Elapsed time of each full iteration, including evaluation of its candidate batch",
                "optimizer_step_runtime_ns": "Per iteration: GP fit and acquisition optimization plus the optimizer's post-batch update",
                "proposal_runtime_ns": "Per iteration: scalarization, GP fit and acquisition optimization",
                "whitebox_runtime_ns": "Total time in LunarLander white-box objective evaluations across the search",
            },
        })
        print(f"Saved {total} search timings to {output}", flush=True)
        return output
    finally:
        lock.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=HERE / "setup.json")
    parser.add_argument("--plan", action="store_true", help="print the resolved experiment without running searches")
    args = parser.parse_args()
    run(args.setup.resolve(), plan=args.plan)
