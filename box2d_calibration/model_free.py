"""Run the reductionist online bandits and their held-out evaluation on one Box2D federation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import pickle
from threading import Thread
from typing import Callable

import numpy as np
import torch
from filelock import FileLock, Timeout
from matplotlib.figure import Figure
from tqdm import tqdm

from . import hypervolume_repetitions as repetitions
from .always_upload import AlwaysUpload, FEDERATIONS
from .bandits import ALGORITHMS, CONDITIONS, FORMS, OnlinePolicy, evaluation_sequences, label, summary_rows
from .calibration import fingerprint
from .checkpoints import remove_checkpoint, save_checkpoint
from .diagnostics.experiment import read_calibration

ROOT = Path(__file__).resolve().parents[1]
RESULT = "model_free_results.pkl"
FIGURE = "model_free_hypervolume.png"


@dataclass(frozen=True)
class Case:
    environment: str
    learner: str
    geometry_key: str
    load_parameters: Callable
    measure_upload: Callable
    open_federation: Callable
    dynamics_keys: tuple
    source_files: tuple
    training_packages: tuple = ()


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def trajectory_cache_id(case, design, sources):
    sim = design["simulation"]
    keys = ("n_agents", "ROUND", "gamma_sync", "temperature", "scaling_constant", *case.dynamics_keys)
    dynamics = {key: sim[key] for key in keys}
    if not design["synthetic_test"]:
        key = case.learner.lower()
        dynamics[key] = sim[key]
    return fingerprint([case.environment, design["synthetic_test"], dynamics, design["model_size_kib"],
                        design["xi"], sources, design["versions"], design["torch_num_threads"]])


def load_design(path, case, synthetic=False):
    path = path.resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    count = repetitions.repetition_count(cfg)
    if type(cfg["synthetic_test"]) is not bool:
        raise ValueError("synthetic_test must be true or false")
    synthetic = synthetic or cfg["synthetic_test"]
    sim = case.load_parameters(path.parent / cfg["simulation_parameters_file"])
    rounds = positive_int(cfg["n_online_rounds"], "n_online_rounds")
    horizon = positive_int(cfg["horizon_rounds"], "horizon_rounds")
    ref = json.loads((path.parent / cfg["bandit_settings_file"]).read_text(encoding="utf-8"))
    settings = {name: {k: v for k, v in ref["algorithm_settings"][name].items() if not k.endswith("_note")}
                for name in ALGORITHMS}
    ucb, kg, pareto = (settings[name] for name in ALGORITHMS)
    if any(ucb[k] != kg[k] for k in ("arm_interval", "n_arms", "n_scalarization_directions",
                                      "direction_endpoint_epsilon", "cost_reference")):
        raise ValueError("Scalarized UCB and KG must share the arm grid, directions and cost reference")
    if (pareto["exploration_coefficient"] != 2 or ucb["observation_mode"] != "cost"
            or ref["feedback"]["Pareto UCB"] != "current_overhead_next_global_iteration_instability"):
        raise ValueError("The reference settings do not match the cost-bandit implementations")
    if rounds <= kg["initial_pulls_per_pair"] * kg["n_arms"] * kg["n_scalarization_directions"]:
        raise ValueError("n_online_rounds must leave adaptive KG rounds after arm/direction initialization")
    for opts in (ucb, kg):
        opts["n_online_iterations"] = rounds
    arms = np.linspace(*ucb["arm_interval"], ucb["n_arms"]).tolist()
    eval_ref = ref["evaluation"]
    n_seeds = positive_int(cfg["n_held_out_scenarios"], "n_held_out_scenarios")
    seeds = eval_ref["scenario_seeds"][:n_seeds]
    streams = np.random.SeedSequence(ref["seed"]).spawn(2)
    env_seed, selection_seed = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in streams]
    if len(set(seeds)) != n_seeds or env_seed in seeds:
        raise ValueError("n_held_out_scenarios must select distinct available seeds, separate from the online federation")
    xi = None
    if synthetic:
        xi = read_calibration((path.parent / cfg["synthetic_xi_file"]).resolve(), case.environment)
        if xi.get("synthetic") is not True:
            raise ValueError(f"synthetic_xi_file must identify a synthetic {case.environment} matrix")
        payload = xi["model_size_kib"]
    else:
        payload = case.measure_upload(sim)
    bounds = np.array([sim["n_agents"] * payload, sim["n_agents"]])
    reference = cfg["reference_costs"]
    if reference is None:
        scale = cfg["reference_scale"]
        if not np.isfinite(scale) or scale < 1:
            raise ValueError("reference_scale must be finite and at least one")
        reference = horizon * bounds * scale
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (2,) or not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError("reference_costs must contain two positive finite costs")

    files = [Path(__file__).resolve(), Path(__file__).with_name("bandits.py"), *case.source_files]
    files += [ROOT / name for name in (
        "box2d_calibration/protocol.py", "Scalarized UCB/RTS_Scalarized_UCB.py", "Scalarized UCB/STR_Scalarized_UCB.py",
        "Scalarized Knowledge Gradient/RTS_Scalarized_KG.py", "Scalarized Knowledge Gradient/STR_Scalarized_KG.py",
        "Model-free baseline/pareto_online.py", "Pareto UCB/Pareto_UCB.py",
    )]
    source = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
    versions = {name: version(name) for name in ("gymnasium", "numpy", "scipy", "torch")}
    if not synthetic:
        import Box2D
        versions["Box2D"] = Box2D.__version__
        versions.update({package: version(package) for package in case.training_packages})
    design = {
        "environment": case.environment, "approach": "reductionist", "synthetic_test": synthetic,
        "simulation": sim, "xi": xi, "model_size_kib": payload, "arms": arms,
        "n_online_rounds": rounds, "horizon_rounds": horizon, "algorithm_settings": settings, "feedback": ref["feedback"],
        "seed": ref["seed"], "online_environment_seed": env_seed, "selection_seed": selection_seed,
        "increment_cost_upper_bounds": bounds.tolist(), "reference_costs": reference.tolist(),
        "objectives": ["total_overhead_kib", "total_instability"], "torch_num_threads": ref["torch_num_threads"],
        "evaluation": {"sampling_seed": eval_ref["sampling_seed"], "scenario_seeds": seeds,
                       "n_random_sequences": positive_int(cfg["n_random_sequences"], "n_random_sequences"),
                       "hypervolume_directions": eval_ref["hypervolume_directions"],
                       "direction_endpoint_epsilon": eval_ref["direction_endpoint_epsilon"]},
        "bandit_settings_file": cfg["bandit_settings_file"], "source_sha256": source, "versions": versions,
    }
    design["trajectory_cache_id"] = trajectory_cache_id(case, design, source)
    mode = "synthetic" if synthetic else "training"
    design, output = repetitions.study_location(design, path.parent / cfg["output_directory"] / mode,
                                                __file__, RESULT, lambda source: trajectory_cache_id(case, design, source))
    design[repetitions.COUNT] = count
    return design, output, positive_int(cfg["checkpoint_every_rounds"], "checkpoint_every_rounds"), positive_int(
        cfg["evaluation_workers"], "evaluation_workers")


def load_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def round_costs(row):
    return np.array([row["overhead_increment_kib"], row["instability_increment"]], dtype=float)


def trajectory(case, design, cache, seed, interval, advance, *, condition=None, sequence=None, episodes=False, stop=None):
    """Cache completed rollouts and resume an interrupted one at an episode barrier."""
    arms = np.asarray(design["arms"])
    if condition is None:
        sequence = np.asarray(sequence, dtype=int)
        horizon = len(sequence)
        key = "eval_" + fingerprint([seed, arms[sequence].tolist(), sequence.tolist()])
        policy = None
    else:
        name, form = condition
        horizon = design["n_online_rounds"]
        key = "online_" + fingerprint([condition, seed, design["selection_seed"], design["algorithm_settings"][name],
                                      arms.tolist(), horizon, design["increment_cost_upper_bounds"]])
        policy = OnlinePolicy(design, name, form)
    path, partial = cache / f"{key}.pkl", cache / f"{key}.partial.pkl"
    with FileLock(str(path) + ".lock"):
        if path.is_file():
            saved = load_pickle(path)["summary"]
            advance(horizon)
            return saved
        previous = load_pickle(partial) if partial.is_file() else {}
        rows = previous.get("rounds", [])
        if policy is not None:
            # Replaying observed decisions reconstructs the RNG and pending delayed feedback.
            for i, row in enumerate(rows):
                arm, direction = policy.select()
                if (arm, direction) != (row["arm"], row["scalarizer"]):
                    raise ValueError("Saved bandit decisions disagree with their seed and observations")
                policy.observe(i, arm, direction, round_costs(row))
        advance(len(rows))
        if rows and episodes:
            tqdm.write(f"Resuming {key} after round {len(rows)}")
        with case.open_federation(design, seed, previous.pop("federation", None)) as (federation, geometry):
            for i in range(len(rows), horizon):
                arm, direction = policy.select() if policy else (int(sequence[i]), None)
                episode_bar = (tqdm(total=design["simulation"]["n_agents"] * design["simulation"]["ROUND"],
                                    desc=f"Round {i + 1}/{horizon}", unit="ep", leave=False, ascii=True, dynamic_ncols=True)
                               if episodes and not design["synthetic_test"] else nullcontext())
                with episode_bar as progress:
                    row = federation.step(i + 1, arms[arm], progress)
                costs = round_costs(row)
                bounds = np.asarray(design["increment_cost_upper_bounds"])
                if not np.isfinite(costs).all() or np.any(costs < 0) or np.any(costs > bounds + 1e-9):
                    raise ValueError(f"Round {i + 1}: invalid {case.environment} increments {costs}")
                row.update(arm=arm, scalarizer=direction)
                if policy:
                    policy.observe(i, arm, direction, costs)
                    row["recommended_arm_indices"] = policy.bandit.recommended_arms()
                rows.append(row)
                cancelled = stop is not None and stop.is_set()
                if len(rows) < horizon and (len(rows) % interval == 0 or cancelled):
                    save_checkpoint(partial, {"rounds": rows, "federation": federation.snapshot()})
                advance(1)
                if cancelled and len(rows) < horizon:
                    raise InterruptedError("Evaluation stopped at a saved round boundary")
        totals = np.stack([round_costs(row) for row in rows]).sum(axis=0)
        summary = {"total_costs": totals, "seed": seed, "n_rounds": horizon,
                   "trajectory_file": (Path("..") / "trajectory_cache" / cache.name / path.name).as_posix()}
        if policy:
            summary.update(policy.result())
            expected = horizon - int(name == "Pareto UCB")
            if summary["n_completed_observations"] != expected:
                raise RuntimeError(f"{name} produced an incomplete feedback history")
        save_checkpoint(path, {"summary": summary, "rounds": rows, case.geometry_key: geometry,
                               "condition": condition, "synthetic_test": design["synthetic_test"],
                               "trajectory_cache_id": design["trajectory_cache_id"]})
        remove_checkpoint(partial)
        return summary


def init_worker(case, design, cache, sequences, interval, updates, stop):
    global _worker
    torch.set_num_threads(design["torch_num_threads"])
    _worker = case, design, cache, sequences, interval, updates, stop


def evaluate_job(job):
    case, design, cache, sequences, interval, updates, stop = _worker
    if stop.is_set():
        raise InterruptedError("Evaluation stopped")
    i, j = job
    seed = design["evaluation"]["scenario_seeds"][j]
    return job, trajectory(case, design, cache, seed, interval, updates.put, sequence=sequences[i], stop=stop)


def held_out(case, design, cache, sequences, interval, workers):
    seeds = design["evaluation"]["scenario_seeds"]
    costs = np.empty((len(sequences), len(seeds), 2))
    paths = np.empty(costs.shape[:2], dtype=object)
    jobs = list(np.ndindex(paths.shape))
    total = len(jobs) * design["horizon_rounds"]
    print(f"Held-out evaluation: {len(sequences)} distinct sequences x {len(seeds)} seeds, "
          f"{design['horizon_rounds']} rounds per rollout.", flush=True)
    with tqdm(total=total, desc="Held-out evaluation", unit="round", ascii=True, dynamic_ncols=True) as bar:
        if workers == 1:
            for i, j in jobs:
                result = trajectory(case, design, cache, seeds[j], interval, bar.update, sequence=sequences[i], episodes=True)
                costs[i, j], paths[i, j] = result["total_costs"], result["trajectory_file"]
        else:
            ctx = multiprocessing.get_context("spawn")
            updates, stop = ctx.Queue(), ctx.Event()

            def show_progress():
                for amount in iter(updates.get, None):
                    bar.update(amount)

            thread = Thread(target=show_progress, daemon=True)
            thread.start()
            try:
                with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx, initializer=init_worker,
                                         initargs=(case, design, cache, sequences, interval, updates, stop)) as pool:
                    futures = []
                    try:
                        for job in jobs:
                            futures.append(pool.submit(evaluate_job, job))
                        for future in as_completed(futures):
                            (i, j), result = future.result()
                            costs[i, j], paths[i, j] = result["total_costs"], result["trajectory_file"]
                    except BaseException:
                        stop.set()
                        for future in futures:
                            future.cancel()
                        raise
            finally:
                updates.put(None)
                thread.join()
                updates.close()
                updates.join_thread()
    return costs, paths


def save_figure(case, result, path):
    from .hypervolume_plots import draw_always_upload, draw_hypervolume_bars

    design = result["setup"]
    mode = "synthetic test" if design["synthetic_test"] else f"{case.learner} training"
    figure = Figure(figsize=(7.1, 4.3), layout="constrained")
    ax = figure.subplots()
    x, width = np.arange(len(FORMS)), 0.23
    count = repetitions.repetition_count(design)
    draw_hypervolume_bars(ax, x, width, result["summary"], ALGORITHMS, count=count,
                          seed=design.get("seed", 42), colors=("#26739e", "#de9044", "#489779"))
    if "always_upload" in result:
        draw_always_upload(ax, x, width, result["always_upload"])
    ylabel = "Mean normalized hypervolume" if count > 1 else "Normalized hypervolume"
    ax.set(title=f"{case.environment} ({mode}), {design['horizon_rounds']} aggregation rounds",
           ylabel=ylabel if count < 3 else f"{ylabel} (90% CI)", xticks=x, xticklabels=FORMS, ylim=(0, 1.08))
    ax.legend(ncols=2 if "always_upload" in result else 3, loc="upper center",
              bbox_to_anchor=(0.5, -0.07), frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    figure.savefig(path, dpi=220)


def run(case, design, output, interval, workers):
    torch.set_num_threads(design["torch_num_threads"])
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / RESULT
    with FileLock(str(output / ".run.lock"), timeout=0):
        cache = output.parent / "trajectory_cache" / design["trajectory_cache_id"]
        cache.mkdir(parents=True, exist_ok=True)
        if result_path.is_file():
            print(f"Loading comparison {result_path}", flush=True)
            result = load_pickle(result_path)
            if repetitions.base_design(result["setup"]) != repetitions.base_design(design):
                raise ValueError("The saved setup differs from the requested experiment.")
        else:
            print(f"Loading and saving federation trajectories in {cache}", flush=True)
            training = {}
            for condition in CONDITIONS:
                key = label(*condition)
                with tqdm(total=design["n_online_rounds"], desc=key, unit="round", ascii=True, dynamic_ncols=True) as bar:
                    training[key] = trajectory(case, design, cache, design["online_environment_seed"], interval, bar.update,
                                               condition=condition, episodes=True)
            draws, groups, sequences = evaluation_sequences(design, training)
            result = {"complete": False, "setup": design, "training": training, "groups": groups,
                      "uniform_draws": draws, "unique_arm_sequences": sequences,
                      "margin_sequences": np.asarray(design["arms"])[sequences]}

        if "hypervolume_evaluations" not in result and result["complete"]:
            first = {key: result[key] for key in ("scenario_seeds", "cost_realizations", "trajectory_files", "summary")}
            result["hypervolume_evaluations"] = [first]

        def checkpoint():
            save_checkpoint(result_path, result)

        def evaluate(record):
            settings = dict(design, evaluation=dict(design["evaluation"], scenario_seeds=record["scenario_seeds"]))
            costs, paths = held_out(case, settings, cache, result["unique_arm_sequences"], interval, workers)
            record.update(cost_realizations=costs, trajectory_files=paths)
            if record["repetition"] == 1:
                # Preserve the original single-cohort fields and trajectory links.
                result.update(scenario_seeds=record["scenario_seeds"], cost_realizations=costs, trajectory_files=paths)
            return summary_rows(settings, result["groups"], costs)

        always_upload = None
        if case.environment in FEDERATIONS:
            always_upload = AlwaysUpload(design, output, model_based=False, checkpoint_interval=interval)
        repetitions.evaluate_repetitions(result, design, design["evaluation"]["scenario_seeds"],
                                         [design["online_environment_seed"]], evaluate, checkpoint,
                                         always_upload=always_upload)
        save_figure(case, result, output / FIGURE)
        for row in result["summary"]:
            print(f"{row['formulation']}  {row['algorithm']:15}  {row['hypervolume']:.6f}")
        if always_upload is not None:
            for form, value in result["always_upload"]["mean_hypervolume"].items():
                print(f"{form}  Always upload  {value:.6f}")
        print(f"Figure: {output / FIGURE}", flush=True)


def run_cli(here, case, load_case_design):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=here / "setup.json")
    parser.add_argument("--synthetic", action="store_true", help="use the Ant test Xi in both online and held-out rounds")
    parser.add_argument("--workers", type=int, help="override the number of held-out workers")
    parser.add_argument("--plan", action="store_true", help="inspect settings without training or writing results")
    args = parser.parse_args()
    design, output, interval, workers = load_case_design(args.setup, args.synthetic)
    if args.workers is not None:
        workers = positive_int(args.workers, "workers")
    sim, evaluation = design["simulation"], design["evaluation"]
    mode = "synthetic Ant Xi" if design["synthetic_test"] else f"measured {case.learner} training"
    print(f"{case.environment} | {mode} | "
          f"{sim['n_agents']} agents | {sim['ROUND']} episodes/agent/round")
    if case.environment in FEDERATIONS:
        print("Always upload: all synchronization-eligible agents, evaluated on the same held-out seeds (RTS and STR).")
    print(f"Scalarized UCB and KG (RTS, STR) and one Pareto-UCB baseline: {design['n_online_rounds']} online rounds each.\n"
          f"Physical margins: {design['arms']}\nHeld-out: {evaluation['n_random_sequences']} draws per set, "
          f"{len(evaluation['scenario_seeds'])} shared seeds per repetition, {design['horizon_rounds']} rounds per sequence.\n"
          f"Hypervolume evaluation repetitions: {repetitions.repetition_count(design)}")
    print(f"Reference costs (KiB, instability): {design['reference_costs']}\n"
          f"Checkpoint every {interval} rounds | {workers} held-out workers\nOutput: {output}", flush=True)
    if not args.plan:
        try:
            run(case, design, output, interval, workers)
        except Timeout:
            parser.exit(1, f"Another process is running this configuration in {output}\n")
