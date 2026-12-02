"""Wet-experiment fitting, paired validation, and checkpoint storage for the Box2D studies."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import importlib.util
from itertools import combinations
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from tqdm import tqdm

from .diffusions import (PV_TARGETS, fit_approximate_path, fit_cir_path,
                         named_parameter_bounds, parameter_bounds, reward_process_class)
from .protocol import OU_NAMES, RewardProcess, save_result

TARGETS = ["first_episode_return", "log_mean_reversion_rate", "log_long_term_cumulative_reward", "log_sigma"]
METRICS = ("total_overhead_kib", "total_instability")
TRAJECTORY_CACHE = "trajectory_cache"
DEFAULT_METHOD = ("ou", "exact_mle")
PROCESS_IDS = ("ou", "peral_verhulst", "jacobi", "cir")


def fit_identifiers(settings):
    process = settings.get("process_id", DEFAULT_METHOD[0])
    scheme = settings.get("fitting_scheme_id", DEFAULT_METHOD[1])
    if not isinstance(process, str) or not isinstance(scheme, str) or (process, scheme) not in PATH_FITTERS:
        available = ", ".join(f"{p}/{s}" for p, s in PATH_FITTERS)
        raise ValueError(f"Unsupported calibration selection: process_id={process!r}, fitting_scheme_id={scheme!r}. "
                         f"Available combinations: {available}.")
    return {"process_id": process, "fitting_scheme_id": scheme}


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_checkpoint(path, legacy_path=None):
    """Load a completed pickle, copying an older checkpoint into the local cache on first use."""
    source = path if path.is_file() else legacy_path
    if source is None or not source.is_file():
        return None
    with source.open("rb") as stream:
        saved = pickle.load(stream)
    if source != path:
        print(f"Reusing earlier checkpoint {source}", flush=True)
        save_result(path, saved)
    return saved


def validation_dynamics(setup):
    # A measured run is independent of the calibration method and the number of validation cases.
    return {key: value for key, value in setup.items() if key not in ("calibration", "validation")}


def cosmic_fitter():
    """Reuse the exact-density PyMLE estimator and the existing standardized ridge regression."""
    path = Path(__file__).resolve().parents[1] / "Model calibration" / "script.py"
    spec = importlib.util.spec_from_file_location("cosmic_ou_fitting", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as error:
        if error.name == "pymle":
            raise SystemExit("Install the fitting dependency in this interpreter with "
                             "python -m pip install pymle-diffusion==0.0.9") from error
        raise
    return module


def subset_design(geometry, warmups, receiver_rng):
    """Draw a receiver from the whole wet pool for every nonempty donor subset."""
    fitnesses = np.mean(warmups, axis=1)
    for size in range(1, len(geometry) + 1):
        for subset in combinations(range(len(geometry)), size):
            target = int(receiver_rng.integers(len(geometry)))
            yield subset, target, [float(fitnesses[list(subset)].mean()), size, geometry[target], 1.0]


def collect_subset_paths(clients, geometry, warmups, receiver_rng, terrain_seeds, episodes, index,
                         aggregate, continue_receiver, branch_cache=None, legacy_branch_cache=None):
    """Branch each nonempty donor subset from a matched receiver's warm-up state (Algorithm 3)."""
    if branch_cache is not None:
        # A resumed branch must start from the same warm-up as its siblings.
        # The parent directory already identifies the seed, learner and environment settings.
        warmup_key = fingerprint([geometry, warmups])
        branch_cache = branch_cache / warmup_key
        if legacy_branch_cache is not None:
            legacy_branch_cache = legacy_branch_cache / warmup_key
    rows = []
    for subset, target, features in subset_design(geometry, warmups, receiver_rng):
        path_file = None
        if branch_cache is not None:
            subset_id = "_".join(map(str, subset))
            path_file = branch_cache / f"subset_{subset_id}_receiver_{target}.pkl"
            legacy_file = legacy_branch_cache / path_file.name if legacy_branch_cache is not None else None
            row = load_checkpoint(path_file, legacy_file)
            if row is not None:
                rows.append(row)
                print(f"Loaded wet {index + 1}, subset {subset}, receiver {target}.", flush=True)
                continue
        weights = aggregate([clients[i] for i in subset])
        path, lengths = continue_receiver(
            clients[target], geometry[target], weights, episodes,
            terrain_seeds[target], f"Wet {index + 1}, subset {subset}, receiver {target}",
        )
        row = {"subset": subset, "receiver": target, "features": features,
               "episode_returns": path, "episode_lengths": lengths}
        if path_file is not None:
            save_result(path_file, row)
        rows.append(row)
    return rows


def fit_reward_paths(experiments, cal, fitter):
    """Estimate each observed path once. Rows retain wet-experiment and subset order."""
    rows = [row for wet in experiments for row in wet["rows"]]
    design = np.asarray([row["features"] for row in rows], dtype=float)
    method = fit_identifiers(cal)
    process, scheme = method["process_id"], method["fitting_scheme_id"]
    bounds = parameter_bounds(cal)
    targets = np.full((len(rows), len(TARGETS)), np.nan)
    diagnostics = []
    valid = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(tqdm(rows, desc=f"Fitting {process}/{scheme}", unit="path", file=sys.stdout, dynamic_ncols=True)):
        path = np.asarray(row["episode_returns"], dtype=float)
        try:
            if not np.isfinite(path).all() or np.ptp(path) == 0:
                raise ValueError("Nonfinite or constant episode returns")
            if process == "cir":
                params, likelihood, converged = fit_cir_path(path, bounds, scheme)
            elif scheme == "exact_mle":
                params, likelihood, converged = fitter.fit_ou_path(path, bounds)
            else:
                params, likelihood, converged = fit_approximate_path(path, bounds, process, scheme)
            valid[i] = converged and np.isfinite(likelihood) and np.isfinite(params).all() and (params > 0).all()
            at_lower = np.isclose(params, bounds[:, 0])
            at_upper = np.isclose(params, bounds[:, 1])
            diagnostics.append({"parameters": params, "log_likelihood": likelihood, "converged": bool(converged),
                                "at_lower": at_lower, "at_upper": at_upper})
            if valid[i]:
                targets[i] = [path[0], *np.log(params)]
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            diagnostics.append({"error": str(error)})
    return {"features": design, "targets": targets, "valid": valid, "diagnostics": diagnostics}


def fit_ou_paths(experiments, cal, fitter):
    return fit_reward_paths(experiments, dict(cal, process_id="ou", fitting_scheme_id="exact_mle"), fitter)


PATH_FITTERS = {DEFAULT_METHOD: fit_ou_paths, ("cir", "exact_mle"): fit_reward_paths,
                **{(process, scheme): fit_reward_paths for process in ("ou", "peral_verhulst", "cir")
                   for scheme in ("kessler_mle", "ozaki_mle")}}


def metric_errors(measured, simulated):
    """One RMSE per objective over paired horizon totals. Percentage errors require nonzero baselines."""
    reference = np.asarray(measured, dtype=float)
    residual = np.asarray(simulated, dtype=float) - reference
    if not (np.isfinite(reference).all() and np.isfinite(residual).all()):
        raise ValueError("Nonfinite objective during validation")
    result = {}
    for i, name in enumerate(METRICS):
        errors = residual[:, i]
        rmspe = None
        if np.all(reference[:, i] != 0):
            rmspe = float(100 * np.sqrt(np.mean((errors / reference[:, i]) ** 2)))
        result[name] = {"rmse": float(np.sqrt(np.mean(errors ** 2))), "rmspe_percent": rmspe}
    return result


@dataclass(frozen=True)
class CalibrationCase:
    """Bind the study's learning algorithm and geometry to the common calibration procedure."""

    env_id: str
    learner: str
    variance_key: str
    features: list[str]
    default_setup: Path
    load_parameters: Callable
    run_blackbox: Callable
    wet_settings: Callable
    collect_experiment: Callable

    def collect_synthetic_experiment(self, setup, index):
        cal = setup["calibration"]
        source = setup["synthetic_xi"]
        matrix = np.asarray(source[self.env_id], dtype=float)
        pool_seq, receiver_seq, branch_seq = np.random.SeedSequence([setup["seed"], 1, index]).spawn(3)
        pool_seed = int(pool_seq.generate_state(1)[0])
        # Each donor subset branches from the same pool before its first exchange.
        pool = dict(setup, n_agents=cal["n_agents"], gamma_sync=0.0)
        warmup = self.run_blackbox(pool, horizon=1, seed=pool_seed, simulated_rewards=True, xi=source, progress=False)
        geometry_key = {"LunarLander-v3": "flag_distances", "BipedalWalker-v3": "segment_lengths"}[self.env_id]
        geometry = warmup["timing"][geometry_key]
        returns = warmup["rounds"][0]["episode_returns"]
        rows = []
        source_process = reward_process_class(source)
        design = subset_design(geometry, returns, np.random.default_rng(receiver_seq))
        for subset, receiver, features in design:
            process = source_process(matrix, geometry[receiver], np.random.default_rng(branch_seq.spawn(1)[0]))
            process.refresh(features[0], len(subset))
            rows.append({"subset": subset, "receiver": receiver, "features": features,
                         "episode_returns": process.sample(cal["post_aggregation_episodes"]), "episode_lengths": None})
        return {"wet_experiment": index + 1, "synthetic_test": True, "pool_seed": pool_seed,
                geometry_key: geometry, "warmup_returns": returns, "warmup_timing": warmup["timing"]["rounds"][0],
                "model_size_kib": source["model_size_kib"], "rows": rows}

    def check_calibration(self, setup, stage):
        cal = setup["calibration"]
        if stage in ("all", "fit", "validate"):
            fit_identifiers(cal)
        for key, minimum in (("n_agents", 2), ("n_wet_experiments", 1), ("post_aggregation_episodes", 3)):
            if type(cal[key]) is not int or cal[key] < minimum:
                raise ValueError(f"calibration.{key} must be an integer >= {minimum}")
        if stage in ("all", "fit"):
            if setup[self.variance_key] == 0:
                raise ValueError(f"Estimating the geometry coefficient requires positive {self.variance_key}")
            if cal["n_wet_experiments"] * (2 ** cal["n_agents"] - 1) < 4:
                raise ValueError("At least four independent feature rows are required to fit Xi")
            bounds = parameter_bounds(cal)
            if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
                    or np.any(bounds[:, 0] <= 0) or np.any(bounds[:, 1] <= bounds[:, 0])):
                raise ValueError("Each fitted parameter needs positive and increasing finite bounds")
            if not math.isfinite(cal["ridge_alpha"]) or cal["ridge_alpha"] < 0:
                raise ValueError("ridge_alpha must be finite and nonnegative")
        if stage in ("all", "validate"):
            valid = setup["validation"]
            if type(valid["n_scenarios"]) is not int or valid["n_scenarios"] < 1:
                raise ValueError("validation.n_scenarios must be a positive integer")
            low, high = valid["fitness_margin_bounds"]
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise ValueError("Invalid validation fitness margin bounds")

    def wet_experiments(self, setup, directory, *, collect, checkpoint_subsets=True, start_index=0):
        signature = self.wet_settings(setup)
        synthetic = "synthetic_xi" in setup
        if synthetic:
            signature = dict(signature, synthetic_xi=setup["synthetic_xi"])
        legacy_folder = directory / f"wet_experiments_{fingerprint(signature)}"
        folder = directory / TRAJECTORY_CACHE / ("simulated" if synthetic else "training") / legacy_folder.name
        print(f"Looking for calibration paths in {folder}", flush=True)
        experiments = []
        target = setup["calibration"]["n_wet_experiments"]
        for index in range(start_index, target):
            path = folder / f"wet_{index + 1:03d}.pkl"
            saved = load_checkpoint(path, legacy_folder / path.name)
            if saved is not None:
                if saved["settings"] != signature or saved["experiment"]["wet_experiment"] != index + 1:
                    raise ValueError(f"Incompatible wet experiment in {path}")
                experiment = saved["experiment"]
                print(f"Loaded wet experiment {index + 1}/{target}.", flush=True)
            elif collect:
                print(f"{'Simulating' if synthetic else 'Training'} wet experiment {index + 1}/{target}.", flush=True)
                if synthetic:
                    experiment = self.collect_synthetic_experiment(setup, index)
                elif checkpoint_subsets:
                    branches = f"branches_{index + 1:03d}"
                    experiment = self.collect_experiment(setup, index, branch_cache=folder / branches,
                                                    legacy_branch_cache=legacy_folder / branches)
                else:
                    experiment = self.collect_experiment(setup, index)
                save_result(path, {"settings": signature, "experiment": experiment})
            else:
                raise FileNotFoundError(f"Missing calibration data {path}. Collect this pool with the same setup.")
            experiments.append(experiment)
        return experiments, folder

    def fit_matrix(self, setup, experiments, wet_path, directory, fitter, *, path_fits=None):
        cal = setup["calibration"]
        method = fit_identifiers(cal)
        cache_root = wet_path.parent.parent
        wet_data = wet_path.relative_to(cache_root.parent).as_posix() if cache_root.name == TRAJECTORY_CACHE else wet_path.name
        if path_fits is None:
            fit_paths = PATH_FITTERS[method["process_id"], method["fitting_scheme_id"]]
            path_fits = fit_paths(experiments, cal, fitter)
        # A matrix estimated with M wet experiments may use only the first M experiments.
        n_rows = sum(len(wet["rows"]) for wet in experiments)
        design = path_fits["features"][:n_rows]
        valid = path_fits["valid"][:n_rows]
        targets = path_fits["targets"][:n_rows][valid]
        diagnostics = path_fits["diagnostics"][:n_rows]
        filtered = design[valid]
        rank = int(np.linalg.matrix_rank(filtered)) if len(filtered) else 0
        report = {**method, "wet_data": wet_data, "fit_settings": cal, "features": design, "valid": valid,
                  "transformed_targets": targets, "rank": rank, "diagnostics": diagnostics}
        provenance = {}
        if "synthetic_xi" in setup:
            provenance = {"synthetic": True, "source_xi_id": fingerprint(setup["synthetic_xi"])}
            report.update(provenance)
        if rank != 4:
            save_result(directory / "calibration_fit.pkl", report)
            raise ValueError(f"Design rank {rank}/4 with {valid.sum()}/{n_rows} usable paths. "
                             "Inspect calibration_fit.pkl or collect more wet experiments.")
        try:
            matrix = fitter.regress_matrix_regularized(filtered, targets, cal["ridge_alpha"])
            if not np.isfinite(matrix).all():
                raise ValueError(f"The fitted {self.env_id} matrix has nonfinite coefficients")
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            save_result(directory / "calibration_fit.pkl", dict(report, error=str(error)))
            raise
        hits = sum(bool(item["at_lower"][1]) for item, ok in zip(diagnostics, valid, strict=True) if ok)
        print(f"Used {valid.sum()}/{n_rows} paths. Long-term level lower bound reached "
              f"on {hits} of the fitted paths.", flush=True)
        peral = method["process_id"] == "peral_verhulst"
        bound_settings = {f"{method['process_id']}_fit_bounds": named_parameter_bounds(cal)}
        artifact = {**method, **provenance, self.env_id: matrix.tolist(),
                    "feature_order": self.features, "target_order": list(PV_TARGETS) if peral else TARGETS,
                    "model_size_kib": experiments[0]["model_size_kib"], "wet_data": wet_data,
                    "n_wet_experiments": len(experiments), "valid_paths": int(valid.sum()),
                    "mu_lower_bound_hits": hits, "ridge_alpha": cal["ridge_alpha"], **bound_settings}
        save_result(directory / "calibration_fit.pkl", dict(report, Xi=matrix))
        save_result(directory / "Xi_matrix.json", artifact)
        return artifact

    def measured_validation_cases(self, setup, directory, *, collect=True):
        """Collect independent reference scenarios once, for pairing with each fitted matrix."""
        valid = setup["validation"]
        references = []
        dynamics = validation_dynamics(setup)
        source = setup.get("synthetic_xi")
        mode = "synthetic" if source is not None else "measured"
        for index in range(valid["n_scenarios"]):
            margin_seq, run_seq = np.random.SeedSequence([setup["seed"], 2, index]).spawn(2)
            seed = int(run_seq.generate_state(1)[0])
            margins = np.random.default_rng(margin_seq).uniform(*valid["fitness_margin_bounds"], size=setup["horizon"])
            reference_key = fingerprint([1, dynamics, seed, margins.tolist()])
            cache = directory / TRAJECTORY_CACHE / "black_box" / f"{mode}_validation_{reference_key}.pkl"
            print(f"Validation {index + 1}/{valid['n_scenarios']}. Looking for {cache}", flush=True)
            measured = load_checkpoint(cache, directory / cache.name)
            if measured is not None:
                print(f"Loaded {mode} reference.", flush=True)
            elif collect:
                measured = self.run_blackbox(setup, fitness_margins=margins, seed=seed,
                                             simulated_rewards=source is not None, xi=source)
                measured["simulation_parameters"] = dynamics
                save_result(cache, measured)
            else:
                raise FileNotFoundError(f"Missing held-out {mode} realization {cache}. Run collection to generate it.")
            references.append({"reference_file": cache.relative_to(directory).as_posix(), "seed": seed,
                               "fitness_margins": margins,
                               "timing": measured["timing"], "totals": [measured[key] for key in METRICS],
                               "reference_increments": [measured["overhead_increments_kib"],
                                                        measured["instability_increments"]]})
        return references

    def compare_matrix(self, setup, artifact, references, *, directory=None):
        if directory is None:
            directory = self.default_setup.parent / "Model calibration"
        cases, surrogate_totals = [], []
        reference_totals = np.asarray([ref["totals"] for ref in references])
        method = fit_identifiers(setup.get("calibration", {}))
        if isinstance(artifact, dict) and any(artifact.get(key, value) != value for key, value in method.items()):
            raise ValueError("The matrix and the calibration setup specify different processes or fitting schemes.")
        dynamics = validation_dynamics(setup)
        fit_key = fingerprint([1, artifact if isinstance(artifact, dict) else np.asarray(artifact).tolist()])
        folder = directory / TRAJECTORY_CACHE / "white_box" / method["process_id"] / method["fitting_scheme_id"] / fit_key
        for ref in references:
            scenario_key = fingerprint([dynamics, Path(ref["reference_file"]).name, ref["seed"],
                                        np.asarray(ref["fitness_margins"]).tolist(), ref["timing"]])
            cache = folder / f"scenario_{ref['seed']}_{scenario_key}.pkl"
            simulated = load_checkpoint(cache)
            if simulated is None:
                simulated = self.run_blackbox(setup, fitness_margins=ref["fitness_margins"], seed=ref["seed"],
                                         simulated_rewards=True, xi=artifact, timing=ref["timing"])
                simulated.update(method, reference_file=ref["reference_file"], calibration=artifact,
                                 simulation_parameters=dynamics)
                save_result(cache, simulated)
            else:
                print(f"Loaded white-box realization {cache}", flush=True)
            surrogate_totals.append([simulated[key] for key in METRICS])
            cases.append({"reference_file": ref["reference_file"], "surrogate_file": cache.relative_to(directory).as_posix(),
                          "seed": ref["seed"],
                          "fitness_margins": ref["fitness_margins"], "reference_increments": ref["reference_increments"],
                          "surrogate": simulated})
        return {"setup": setup, "calibration": artifact, "cases": cases, "metric_order": METRICS,
                "measured_totals": reference_totals, "simulated_totals": np.asarray(surrogate_totals),
                "errors": metric_errors(reference_totals, surrogate_totals)}

    def validate_matrix(self, setup, artifact, directory):
        result = self.compare_matrix(setup, artifact, self.measured_validation_cases(setup, directory), directory=directory)
        save_result(directory / "validation_results.pkl", result)
        for key, values in result["errors"].items():
            percent = values["rmspe_percent"]
            detail = "undefined (zero reference total)" if percent is None else f"{percent:.2f}%"
            print(f"{key} -- RMSE {values['rmse']:.4g}, RMSPE {detail}", flush=True)
        return result

    def main(self):
        parser = argparse.ArgumentParser(description=f"Collect, fit or validate one {self.env_id} calibration.")
        parser.add_argument("stage", nargs="?", default="all", choices=("all", "collect", "fit", "validate"))
        parser.add_argument("--setup", type=Path, default=self.default_setup)
        args = parser.parse_args()
        setup = self.load_parameters(args.setup)
        self.check_calibration(setup, args.stage)
        directory = args.setup.resolve().parent / "Model calibration"
        torch.set_num_threads(1)
        print(f"Loaded {args.setup}. Selected stage: {args.stage}.", flush=True)
        fitter = cosmic_fitter() if args.stage in ("all", "fit") else None
        if args.stage != "validate":
            experiments, wet_path = self.wet_experiments(setup, directory, collect=args.stage != "fit")
        if args.stage in ("all", "fit"):
            artifact = self.fit_matrix(setup, experiments, wet_path, directory, fitter)
        if args.stage == "validate":
            artifact = json.loads((directory / "Xi_matrix.json").read_text(encoding="utf-8"))
            print(f"Loaded Xi fitted to {artifact['n_wet_experiments']} wet experiments from "
                  f"{artifact['wet_data']}.", flush=True)
        if args.stage in ("all", "validate"):
            self.validate_matrix(setup, artifact, directory)
