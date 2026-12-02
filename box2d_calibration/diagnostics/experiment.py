"""Run the paper's cost-vector diagnostics for each Box2D episode interval.

ROUND is measured in completed episodes per agent. All test horizons are measured
in aggregation rounds. Pass --plan to inspect the design and selected calibration.
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from tqdm import tqdm

from ..calibration import fingerprint, fit_identifiers
from ..protocol import save_result
from ..sources import load_test_xi, read_calibration, result_directory, synthetic_test
from . import ALL_WINDOWS, windows
from .plots import plot_comparisons


def validate_setup(config, windows_by_family=ALL_WINDOWS):
    def integer(value, name, minimum):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    def integer_list(values, name, minimum):
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name} must be a nonempty list")
        for value in values:
            integer(value, name, minimum)
        if len(set(values)) != len(values):
            raise ValueError(f"{name} contains duplicate values")

    integer_list(config["ROUND"], "ROUND", 1)
    xi_file = config.get("xi_file")
    if not synthetic_test(config) and xi_file is not None and (not isinstance(xi_file, str) or not xi_file.strip()):
        raise ValueError("xi_file must be a path to a saved Xi matrix or null for automatic lookup")
    for name, minimum in (("horizon_rounds", 2), ("n_independent_runs", 1), ("n_arms", 2),
                          ("workers", 1), ("seed", 0)):
        integer(config[name], name, minimum)
    bounds = np.asarray(config["fitness_margin_bounds"], dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("fitness_margin_bounds needs two increasing finite values")

    stats = config["statistics"]
    integer(stats["seed"], "statistics.seed", 0)
    for name in ("max_lag", "ljung_box_permutations", "autohsic_bootstrap_draws",
                 "bds_permutations", "mats_bootstrap_draws"):
        integer(stats[name], name, 1)
    if not 0 < stats["alpha"] < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not np.isfinite(stats["bds_distance_multiplier"]) or stats["bds_distance_multiplier"] <= 0:
        raise ValueError("bds_distance_multiplier must be finite and positive")
    horizon = config["horizon_rounds"]
    for family in windows_by_family:
        for kind, values in windows(family, stats, windows_by_family).items():
            name = f"{family} {kind} horizons"
            integer_list(values, name, 0 if kind == "cutoff" else 2)
            if values != sorted(values) or values[-1] > horizon:
                raise ValueError(f"{name} must be increasing and within horizon_rounds")
            shortest = horizon - values[-1] if kind == "cutoff" else values[0]
            minimum = stats["max_lag"] + 4 if family == "independence" else 2
            if shortest < minimum:
                raise ValueError(f"Each {family} {kind} window must contain at least {minimum} rounds")


def calibration_path(folder, config, simulation, env_id):
    """Use an explicit Xi, or find the corresponding saved sweep or standalone fit."""
    if config.get("xi_file") is not None:
        return (folder / config["xi_file"]).resolve()

    directory = (folder / config["simulation_parameters_file"]).resolve().parent / "Model calibration"
    cal = simulation["calibration"]
    count, wet = cal["n_agents"], cal["n_wet_experiments"]
    method = fit_identifiers(cal)
    matches = []
    for path in sorted(directory.glob(f"sweep_fits/agents_{count}_wet_{wet}_*/Xi_matrix.json")):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if (env_id in artifact and artifact.get("process_id", "ou") == method["process_id"]
                and artifact.get("fitting_scheme_id", "exact_mle") == method["fitting_scheme_id"]):
            matches.append(path)
    if len(matches) == 1:
        return matches[0]
    if matches:
        # The completed sweep indexes the exact fit if older calibration runs coexist.
        index = directory / "model_calibration_results.pkl"
        if index.is_file():
            with index.open("rb") as stream:
                sweep = pickle.load(stream)
            pair = (method["process_id"], method["fitting_scheme_id"])
            files = sweep.get("method_results", {}).get(pair, {}).get("fit_files", {})
            if (count, wet) in files:
                path = (directory / files[count, wet]).with_name("Xi_matrix.json").resolve()
                if path in matches:
                    return path
        paths = "\n".join(str(path) for path in matches)
        raise ValueError(f"Multiple {env_id} fits match. Set xi_file to the desired matrix:\n{paths}")
    standalone = directory / "Xi_matrix.json"
    if standalone.is_file():
        return standalone
    raise FileNotFoundError(f"No {env_id} calibration found in {directory}. Expected a {count}-agent, "
                            f"{wet}-wet-experiment sweep fit or {standalone.name}. "
                            "Set xi_file in the diagnostics setup to your saved Xi_matrix.json.")


def trajectory_draws(seed, index, n_arms, horizon):
    # Keeping ROUND outside the seed pairs the same arms and environments across the sweep.
    arm_stream, env_stream = np.random.SeedSequence([seed, index]).spawn(2)
    arms = np.random.default_rng(arm_stream).integers(n_arms, size=horizon)
    env_seed = int(env_stream.generate_state(1, dtype=np.uint64)[0])
    return arms, env_seed


def collect_trajectories(config, simulation, xi, cache, *, run_blackbox, geometry_key, env_id):
    runs, horizon = config["n_independent_runs"], simulation["horizon"]
    n_agents = simulation["n_agents"]
    arm_values = np.linspace(*config["fitness_margin_bounds"], config["n_arms"])
    # Both white boxes sum up to one instability contribution per candidate.
    scale = np.array([n_agents * xi["model_size_kib"], n_agents])
    costs = np.empty((runs, horizon, 2))
    arm_indices = np.empty((runs, horizon), dtype=int)
    seeds = np.empty(runs, dtype=np.uint64)
    geometry = np.empty((runs, n_agents))
    paths = [cache / "trajectories" / f"run_{i:05d}.pkl" for i in range(runs)]
    print(f"ROUND = {simulation['ROUND']} | {sum(p.is_file() for p in paths)}/{runs} trajectories cached", flush=True)
    for i, path in enumerate(tqdm(paths, desc=f"{env_id} trajectories", unit="run",
                                   file=sys.stdout, dynamic_ncols=True)):
        choices, seed = trajectory_draws(config["seed"], i, len(arm_values), horizon)
        if path.is_file():
            with path.open("rb") as stream:
                record = pickle.load(stream)
        else:
            run = run_blackbox(simulation, horizon, arm_values[choices], seed=seed,
                               simulated_rewards=True, xi=xi, progress=False)
            increments = np.column_stack((run["overhead_increments_kib"], run["instability_increments"]))
            if (increments.shape != (horizon, 2) or not np.isfinite(increments).all()
                    or np.any(increments < -1e-9) or np.any(increments > scale + 1e-8)):
                raise ValueError(f"Invalid cost increments at ROUND={simulation['ROUND']}, trajectory {i}, seed {seed}")
            record = {"costs": increments, "arm_indices": choices, "seed": seed,
                      geometry_key: run["timing"][geometry_key]}
            save_result(path, record, verbose=False)
        if record["seed"] != seed or not np.array_equal(record["arm_indices"], choices):
            raise ValueError(f"Trajectory seed or arms disagree with the setup in {path}")
        costs[i], arm_indices[i], seeds[i], geometry[i] = (
            record["costs"], record["arm_indices"], record["seed"], record[geometry_key])
    return {"costs": costs, "objective_names": ["overhead_increment_kib", "instability_increment"],
            "objective_scale": scale, "arm_indices": arm_indices, "arm_values": arm_values,
            "environment_seeds": seeds, geometry_key: geometry}


def run_cli(case, directory, *, geometry_key, mean_key, simulator_files, windows_by_family=ALL_WINDOWS):
    parser = argparse.ArgumentParser(description=f"{case.env_id} bandit diagnostics. {__doc__}")
    parser.add_argument("--setup", type=Path, default=directory / "setup.json")
    parser.add_argument("--plan", action="store_true", help="Check inputs and print the design")
    args = parser.parse_args()
    setup_path = args.setup.resolve()
    folder = setup_path.parent
    config = json.loads(setup_path.read_text(encoding="utf-8"))
    validate_setup(config, windows_by_family)
    synthetic = synthetic_test(config)
    output = result_directory(folder, config)
    base = case.load_parameters(folder / config["simulation_parameters_file"])
    print(f"Setup: {setup_path}\n{case.env_id} | "
          f"ROUND = {config['ROUND']} episodes per agent; {base['n_agents']} agents, "
          f"{config['n_independent_runs']} independent trajectories per setting, "
          f"{config['horizon_rounds']} aggregation rounds per trajectory.\n"
          f"{config['n_arms']} equally spaced fitness margins in {config['fitness_margin_bounds']}; "
          f"alpha = {config['statistics']['alpha']:g}.", flush=True)
    for family, kinds in windows_by_family.items():
        print(f"{family}: {', '.join(kinds)}", flush=True)
    try:
        if synthetic:
            xi_path, xi = load_test_xi(folder, config, case.env_id)
        else:
            xi_path = calibration_path(folder, config, base, case.env_id)
            xi = read_calibration(xi_path, case.env_id)
            if xi.get("synthetic", False):
                raise ValueError(f"{xi_path} is marked synthetic. Select a fitted Xi or enable synthetic_test.")
    except FileNotFoundError as error:
        if args.plan and not synthetic and config.get("xi_file") is None:
            print(f"Required input: {error}", flush=True)
            return
        parser.exit(1, f"{error}\n")
    print(f"{'Synthetic test' if synthetic else 'Fitted calibration'}: {xi_path}\nOutput: {output}", flush=True)
    if args.plan:
        return
    from .statistics import analyze

    sources = (*simulator_files, Path(__file__).resolve().parents[1] / "protocol.py")
    model_version = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    by_round = {}
    for quota in config["ROUND"]:
        simulation = dict(base, ROUND=quota, horizon=config["horizon_rounds"])
        dynamics = {key: simulation[key] for key in ("ROUND", "horizon", "n_agents", "temperature",
                    "scaling_constant", "gamma_sync", case.variance_key, mean_key)}
        reward_model = xi[case.env_id]
        if xi.get("process_id", "ou") != "ou":
            reward_model = [xi["process_id"], reward_model]
        data_key = fingerprint([1, model_version, dynamics, reward_model, xi["model_size_kib"],
                                config["seed"], config["n_arms"], config["fitness_margin_bounds"]])
        cache = output / "cache" / f"ROUND_{quota}" / data_key
        data = collect_trajectories(config, simulation, xi, cache, run_blackbox=case.run_blackbox,
                                    geometry_key=geometry_key, env_id=case.env_id)
        summaries = analyze(data, config["statistics"], config["workers"], cache, windows_by_family=windows_by_family)
        by_round[quota] = dict(data, **summaries, simulation_parameters=simulation,
                               trajectory_cache=cache.relative_to(output).as_posix())
    save_result(output / "diagnostics_results.pkl", {"schema_version": 1, "setup": config, "synthetic_test": synthetic,
                "calibration": xi, "calibration_source": str(xi_path), "environment": case.env_id,
                "simulated_rewards": True, "by_round": by_round})
    plot_comparisons(by_round, output / "figures", synthetic=synthetic)
