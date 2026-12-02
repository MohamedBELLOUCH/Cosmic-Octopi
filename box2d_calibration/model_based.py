"""Compare reductionist MORBO, qNParEGO and NSGA-II on a calibrated Box2D case study.

Run with --plan to inspect the design. Normal runs checkpoint search observations
and held-out costs and can be continued by repeating the same command.
"""

import argparse
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "Model-based baseline"
sys.path.insert(0, str(BASELINES))

from . import hypervolume_repetitions as repetitions
from .always_upload import AlwaysUpload, FEDERATIONS
from .checkpoints import save_checkpoint
from .diagnostics.experiment import calibration_path, read_calibration
from evaluate_random_threshold_baseline import sample_sequences
from evaluate_reductionist_comparison import standard_hypervolume
from reductionist_model_based_runner import extract_pareto_set, load_backends

BO_ALGORITHMS = ("MORBO", "qNParEGO")
FORMS = ("RTS", "STR")
RESULT_NAME = "model_based_results.pkl"
FIGURE_NAME = "model_based_hypervolume.png"


def load_design(path, *, env_id, load_parameters, simulator_files, synthetic=False):
    folder = path.resolve().parent
    config = json.loads(path.read_text(encoding="utf-8"))
    count = repetitions.repetition_count(config)
    if type(config["synthetic_test"]) is not bool:
        raise ValueError("synthetic_test must be true or false")
    synthetic = synthetic or config["synthetic_test"]
    horizon = config["horizon_rounds"]
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon_rounds must be a positive integer")
    bounds = np.asarray(config["fitness_margin_bounds"], dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("fitness_margin_bounds must specify finite increasing endpoints")

    simulation_file = Path(config["simulation_parameters_file"])
    simulation = load_parameters(folder / simulation_file)
    simulation["horizon"] = horizon
    xi_file = config["synthetic_xi_file" if synthetic else "xi_file"]
    if not synthetic and xi_file is None:
        try:
            fit = calibration_path(folder, config, simulation, env_id)
        except FileNotFoundError as error:
            directory = (folder / config["simulation_parameters_file"]).resolve().parent / "Model calibration"
            raise FileNotFoundError(
                f"No fitted {env_id} Xi matrix found in {directory}. Set xi_file in {path.name} "
                "to your saved fit, or pass --synthetic to use the Ant test matrix."
            ) from error
        fit_name = fit.relative_to((folder / simulation_file).resolve().parent)
        xi_file = (simulation_file.parent / fit_name).as_posix()
    xi = read_calibration((folder / xi_file).resolve(), env_id)
    if xi.get("synthetic", False) != synthetic:
        raise ValueError(f"The synthetic marker in {xi_file} disagrees with synthetic_test")

    max_reports = horizon * simulation["n_agents"]
    reference = config["reference_costs"]
    if reference is None:
        scale = config["reference_scale"]
        if not np.isfinite(scale) or scale < 1:
            raise ValueError("reference_scale must be finite and at least one")
        reference = np.array([max_reports * xi["model_size_kib"], max_reports]) * scale
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (2,) or not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError("reference_costs must contain two positive finite costs")

    # Import the numerical search design only. Dynamics, reward parameters,
    # uncompressed policy size and normalization all come from the selected study.
    settings = json.loads((folder / config["optimizer_settings_file"]).read_text(encoding="utf-8"))
    design = {key: settings[key] for key in (
        "seed", "torch_num_threads", "n_realizations_per_candidate", "hyperparameters",
        "baseline", "baseline_sampling", "held_out_evaluation", "held_out_scenario_seeds",
    )}
    for algorithm in BO_ALGORITHMS:
        design["hyperparameters"][algorithm]["dimension"] = horizon
    design["held_out_evaluation"]["note"] = (
        "Score the same NSGA-II threshold sequences under RTS and STR. Sample one learned "
        "threshold with replacement per round and reuse the held-out costs for both scores."
    )
    seeds = design["held_out_scenario_seeds"]
    if (len(seeds) != design["held_out_evaluation"]["n_realizations_per_solution"]
            or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError("Provide one distinct held-out seed per evaluation realization")
    if design["baseline"]["n_realizations_per_margin"] != 1:
        raise ValueError("The reference NSGA-II threshold search uses one realization per grid point")
    design.update({
        "approach": "reductionist", "synthetic_test": synthetic, "xi_file": xi_file,
        "optimizer_settings_file": config["optimizer_settings_file"],
        "simulation": simulation, "xi": xi,
        "reductionist": {"class_name": env_id, "horizon": horizon},
        "fitness_margin_bounds": {env_id: bounds.tolist()}, "reference_costs": reference.tolist(),
        "reference_scale": config["reference_scale"] if config["reference_costs"] is None else None,
        "objective_names": ["total_overhead_kib", "total_instability"],
    })
    sources = (
        Path(__file__).resolve(), *simulator_files, ROOT / "box2d_calibration" / "protocol.py",
        ROOT / "MORBO" / "script_holistic_gravity.py", ROOT / "MORBO" / "script_reductionist_gravity.py",
        ROOT / "qNParEGO" / "runner.py", BASELINES / "reductionist single fitness margin baseline.py",
        BASELINES / "holistic single fintess margin baseline.py",
        BASELINES / "reductionist_model_based_runner.py",
        BASELINES / "evaluate_random_threshold_baseline.py", BASELINES / "evaluate_reductionist_comparison.py",
    )
    design["source_sha256"] = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sources}
    mode = "synthetic" if synthetic else "calibrated"
    design, output = repetitions.study_location(design, folder / config["output_directory"] / mode,
                                                __file__, RESULT_NAME)
    design[repetitions.COUNT] = count
    return design, output


def whitebox_cost(design, margins, seed, *, run_blackbox):
    result = run_blackbox(design["simulation"], horizon=design["reductionist"]["horizon"], fitness_margins=margins,
                          seed=int(seed), simulated_rewards=True, xi=design["xi"], progress=False)
    costs = np.array([result["total_overhead_kib"], result["total_instability"]])
    if not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError(f"Invalid {design['reductionist']['class_name']} costs for seed {seed}: {costs}")
    return costs


def search_bo(design, algorithm, form, core, backend, record, observe, checkpoint):
    """Use the original search kernels with the selected simulator and resumable batches."""
    if "pareto" in record:
        return
    hp = design["hyperparameters"][algorithm]
    seed = design["seed"]
    if "run" not in record:
        record["run"] = backend.init_run(seed, hp)
    run = record["run"]
    rng = np.random.default_rng()
    rng.bit_generator.state = run["rng_state"]
    if run["torch_rng_state"] is None:
        torch.manual_seed(seed)
    else:
        torch.set_rng_state(run["torch_rng_state"])
    reference = np.asarray(design["reference_costs"])
    epsilon = hp["direction_endpoint_epsilon"]
    directions = core.unit_directions(hp["hypervolume_directions"], epsilon)
    low, high = design["fitness_margin_bounds"][design["reductionist"]["class_name"]]
    held_out = set(design["held_out_scenario_seeds"])
    n_initial, batch = hp["n_initial_points"], hp["batch_size"]
    total = n_initial + batch * hp["n_iterations"]
    sobol = torch.quasirandom.SobolEngine(hp["dimension"], scramble=True, seed=seed)
    initial = sobol.draw(n_initial, dtype=torch.float64).numpy()

    with tqdm(total=total, initial=len(run["X_unit"]), desc=f"{algorithm} {form}",
              unit="sequence", dynamic_ncols=True, ascii=True) as bar:
        def measure(x):
            seeds = []
            while len(seeds) < design["n_realizations_per_candidate"]:
                draw = int(rng.integers(0, 2**63))
                if draw not in held_out and draw not in seeds:
                    seeds.append(draw)
            margins = low + (high - low) * x
            costs = np.stack([observe(margins, s) for s in seeds])
            core.append_observation(run, x, costs, np.asarray(seeds, dtype=np.uint64))
            run["rng_state"] = rng.bit_generator.state
            checkpoint()
            bar.update()

        while len(run["X_unit"]) < n_initial:
            measure(initial[len(run["X_unit"])])
        if not run["hypervolume_history"]:
            if algorithm == "MORBO":
                run["center"] = run["X_unit"].mean(axis=0)
            run["hypervolume_history"].append(core.estimated_hypervolume(
                run["cost_realizations"], form, directions, reference))
            run["evaluation_counts"].append(n_initial)
            checkpoint()

        while len(run["direction_angle_history"]) < hp["n_iterations"]:
            iteration = len(run["direction_angle_history"])
            if run["pending_X"] is None:
                bar.set_postfix_str(f"fitting GP / acquisition {iteration + 1}/{hp['n_iterations']}")
                angle = float(rng.uniform(epsilon, np.pi / 2 - epsilon))
                run["pending_X"] = backend.acquisition_candidates(run, form, angle, hp, reference)
                run["pending_angle"] = angle
                run["rng_state"] = rng.bit_generator.state
                run["torch_rng_state"] = torch.get_rng_state()
                checkpoint()
            bar.set_postfix_str(f"evaluating batch {iteration + 1}/{hp['n_iterations']}")
            start = n_initial + iteration * batch
            while len(run["X_unit"]) < start + batch:
                measure(run["pending_X"][len(run["X_unit"]) - start])
            backend.finish_iteration(run, form, run["pending_angle"], hp, directions, reference)
            checkpoint()
    record["pareto"] = extract_pareto_set(run, form, design, hp, core)
    checkpoint()


def search_nsga(design, helpers, record, observe, checkpoint):
    if "margin_sequences" in record:
        return
    cfg = design["baseline"]
    bounds = design["fitness_margin_bounds"][design["reductionist"]["class_name"]]
    horizon = design["reductionist"]["horizon"]
    grid = np.linspace(*bounds, cfg["n_grid_points"])
    if "grid_costs" not in record:
        rng = np.random.default_rng(design["seed"])
        seeds = rng.choice(2**32, size=len(grid), replace=False)
        if set(map(int, seeds)).intersection(design["held_out_scenario_seeds"]):
            raise ValueError("NSGA-II training and held-out seeds overlap. Change the evaluation seeds.")
        record.update(grid_margins=grid, grid_seeds=seeds, grid_costs=np.full((len(grid), 2), np.nan))
    missing = np.flatnonzero(np.isnan(record["grid_costs"][:, 0]))
    with tqdm(total=len(grid), initial=len(grid) - len(missing), desc="NSGA-II threshold grid",
              unit="margin", dynamic_ncols=True, ascii=True) as bar:
        for i in missing:
            record["grid_costs"][i] = observe(np.full(horizon, grid[i]), record["grid_seeds"][i])
            checkpoint()
            bar.update()
    regression = helpers.GaussianCostRegression(grid, record["grid_costs"], cfg["smoothing"]["bandwidth"])
    record.update(helpers.optimize_surrogates(regression, bounds, cfg["nsga2"]))
    sampling = design["baseline_sampling"]
    support, indices, physical, _ = sample_sequences(
        record["pareto_margins"], sampling["n_sequences"], horizon, sampling["seed"], bounds)
    record.update(threshold_support=support, sampled_indices=indices, margin_sequences=physical)
    checkpoint()


def held_out_comparison(design, state, observe, core, checkpoint, *, evaluation=None):
    if evaluation is None:
        evaluation = state.setdefault("held_out", {"scenario_seeds": design["held_out_scenario_seeds"]})
    if "cost_realizations" not in evaluation:
        first = state.setdefault("held_out", evaluation)
        if "margin_sequences" not in first:
            sequences = {label: item["pareto"]["pareto_margin_sequences"] for label, item in state["searches"].items()}
            sequences["NSGA-II"] = state["baseline"]["margin_sequences"]
            unique, inverse = np.unique(np.concatenate(list(sequences.values())), axis=0, return_inverse=True)
            groups, start = {}, 0
            for label, values in sequences.items():
                groups[label] = inverse.reshape(-1)[start:start + len(values)]
                start += len(values)
            first.update(margin_sequences=unique, groups=groups)
        shape = (len(first["margin_sequences"]), len(evaluation["scenario_seeds"]), 2)
        evaluation.update(margin_sequences=first["margin_sequences"], groups=first["groups"],
                          cost_realizations=np.full(shape, np.nan))
        checkpoint()
    costs = evaluation["cost_realizations"]
    missing = np.argwhere(np.isnan(costs[:, :, 0]))
    total = costs.shape[0] * costs.shape[1]
    with tqdm(total=total, initial=total - len(missing), desc="Shared held-out evaluation",
              unit="simulation", dynamic_ncols=True, ascii=True) as bar:
        for i, j in missing:
            costs[i, j] = observe(evaluation["margin_sequences"][i], evaluation["scenario_seeds"][j])
            checkpoint()
            bar.update()
    cfg = design["held_out_evaluation"]
    directions = core.unit_directions(cfg["hypervolume_directions"], cfg["direction_endpoint_epsilon"])
    reference = np.asarray(design["reference_costs"])
    rows = []
    for form in FORMS:
        for algorithm in (*BO_ALGORITHMS, "NSGA-II"):
            label = "NSGA-II" if algorithm == "NSGA-II" else f"{algorithm} {form}"
            sample = costs[evaluation["groups"][label]]
            mean_costs = sample.mean(axis=1)
            exact = standard_hypervolume(mean_costs, reference)
            polar = core.estimated_hypervolume(sample, form, directions, reference)
            rows.append({"algorithm": algorithm, "formulation": form, "n_solutions": len(sample),
                         "n_realizations": sample.shape[1], "mean_costs": mean_costs,
                         "standard_hypervolume_of_means": exact, "quadrature_hypervolume": polar,
                         "hypervolume": exact if form == "RTS" else polar})
    return rows


def save_figure(rows, design, path, *, always_upload=None):
    from matplotlib.figure import Figure
    from .hypervolume_plots import draw_always_upload, draw_hypervolume_bars

    figure = Figure(figsize=(7.1, 4.3), layout="constrained")
    ax = figure.subplots()
    x = np.arange(len(FORMS))
    width = 0.23
    count = repetitions.repetition_count(design)
    draw_hypervolume_bars(ax, x, width, rows, (*BO_ALGORITHMS, "NSGA-II"), count=count,
                          seed=design.get("seed", 42), colors=("#26739e", "#de9044", "#489779"))
    if always_upload is not None:
        draw_always_upload(ax, x, width, always_upload)
    mode = "synthetic test" if design["synthetic_test"] else "calibrated"
    ylabel = "Mean normalized hypervolume" if count > 1 else "Normalized hypervolume"
    ax.set(title=f"{design['reductionist']['class_name']} ({mode}), {design['reductionist']['horizon']} aggregation rounds",
           ylabel=ylabel if count < 3 else f"{ylabel} (90% CI)", xticks=x, xticklabels=FORMS, ylim=(0, 1.08))
    ax.legend(ncols=2 if always_upload is not None else 3, loc="upper center",
              bbox_to_anchor=(0.5, -0.07), frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    figure.savefig(path, dpi=220)


def run(design, output, *, objective):
    from filelock import FileLock, Timeout

    output.mkdir(parents=True, exist_ok=True)
    result_path = output / RESULT_NAME
    try:
        lock = FileLock(output / ".run.lock")
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise SystemExit(f"Another process is already writing {result_path}") from exc
    try:
        if result_path.is_file():
            print(f"Loading checkpoint {result_path}", flush=True)
            with result_path.open("rb") as stream:
                state = pickle.load(stream)
            if repetitions.base_design(state["setup"]) != repetitions.base_design(design):
                raise ValueError("The saved setup differs from the requested experiment.")
        else:
            state = {"setup": design, "complete": False, "searches": {}, "baseline": {}}

        def checkpoint():
            save_checkpoint(result_path, state)

        def observe(margins, seed):
            return objective(design, margins, seed)

        def verify_versions():
            versions = {name: version(name) for name in ("numpy", "torch", "scipy", "gpytorch", "botorch", "pymoo")}
            if state.setdefault("versions", versions) != versions:
                raise ValueError("The dependency versions differ from the checkpoint. Use the original environment or a new output_directory.")

        torch.set_num_threads(design["torch_num_threads"])
        searches = state["searches"]
        core = None
        search_needed = ("margin_sequences" not in state["baseline"] or
                         any("pareto" not in searches.get(f"{name} {form}", {}) for name in BO_ALGORITHMS for form in FORMS))
        if search_needed:
            state["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            verify_versions()
            backends = {name: load_backends(name) for name in BO_ALGORITHMS}
            core = backends["MORBO"][0]
            helpers = importlib.import_module("reductionist single fitness margin baseline").load_search_helpers()
            print(f"Saving progress to {result_path}", flush=True)
            for name in BO_ALGORITHMS:
                for form in FORMS:
                    record = searches.setdefault(f"{name} {form}", {})
                    search_bo(design, name, form, core, backends[name][1], record, observe, checkpoint)
            search_nsga(design, helpers, state["baseline"], observe, checkpoint)

        # Older checkpoints already contain the first cohort, including partially evaluated costs.
        if "hypervolume_evaluations" not in state and "held_out" in state:
            first = state["held_out"]
            if state["complete"]:
                first["summary"] = state["summary"]
            state["hypervolume_evaluations"] = [first]

        training_seeds = set(map(int, state["baseline"]["grid_seeds"]))
        for search in searches.values():
            training_seeds.update(map(int, np.asarray(search["run"]["scenario_seeds"]).flat))

        def evaluate(record):
            nonlocal core
            if core is None:
                verify_versions()
                core = load_backends("MORBO")[0]
            return held_out_comparison(design, state, observe, core, checkpoint, evaluation=record)

        always_upload = None
        if design["reductionist"]["class_name"] in FEDERATIONS:
            always_upload = AlwaysUpload(design, output, model_based=True)
        repetitions.evaluate_repetitions(state, design, design["held_out_scenario_seeds"], training_seeds,
                                         evaluate, checkpoint, always_upload=always_upload)
        save_figure(state["summary"], design, output / FIGURE_NAME, always_upload=state.get("always_upload"))
        for row in state["summary"]:
            print(f"{row['formulation']}  {row['algorithm']:8}  {row['hypervolume']:.6f}")
        if always_upload is not None:
            for form, value in state["always_upload"]["mean_hypervolume"].items():
                print(f"{form}  Always upload  {value:.6f}")
        print(f"Results: {result_path}\nFigure:  {output / FIGURE_NAME}", flush=True)
    finally:
        lock.release()


def run_cli(folder, load_design, run):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=folder / "setup.json")
    parser.add_argument("--synthetic", action="store_true", help="use the Ant test Xi for this invocation")
    parser.add_argument("--plan", action="store_true", help="show the design without running or writing results")
    args = parser.parse_args()
    try:
        design, output = load_design(args.setup, synthetic=args.synthetic)
    except FileNotFoundError as error:
        if args.plan:
            print(f"Required input: {error}", flush=True)
            return
        parser.exit(1, f"{error}\n")
    sim = design["simulation"]
    print(f"{design['reductionist']['class_name']} | {'synthetic test' if design['synthetic_test'] else 'calibrated'} | "
          f"{sim['n_agents']} agents | {sim['horizon']} aggregation rounds | {sim['ROUND']} episodes/round")
    if "mean_segment_length" in sim:
        print(f"Always-active walkers | mean leg segment {sim['mean_segment_length']} px | "
              f"variance {sim['gamma_seg']} px^2 | synchronization probability {sim['gamma_sync']}")
    if design["reductionist"]["class_name"] in FEDERATIONS:
        print("Always upload: all synchronization-eligible agents, evaluated on the same held-out seeds (RTS and STR).")
    print(f"Xi: {(args.setup.resolve().parent / design['xi_file']).resolve()}")
    for name in BO_ALGORITHMS:
        hp = design["hyperparameters"][name]
        print(f"{name} RTS and STR: {hp['n_initial_points']} initial + {hp['n_iterations']} batches of "
              f"{hp['batch_size']}, {design['n_realizations_per_candidate']} realizations per sequence")
    nsga = design["baseline"]["nsga2"]
    print(f"NSGA-II: {design['baseline']['n_grid_points']} grid points, population {nsga['pop_size']}, "
          f"{nsga['n_generations']} generations, {design['baseline_sampling']['n_sequences']} sampled sequences")
    print(f"Hypervolume evaluations: {repetitions.repetition_count(design)} repetitions, "
          f"{len(design['held_out_scenario_seeds'])} shared held-out scenarios each\n"
          f"Reference costs (KiB, instability): {design['reference_costs']}\nOutput: {output}", flush=True)
    if not args.plan:
        run(design, output)
