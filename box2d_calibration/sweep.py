"""Sweep calibration pools and wet-experiment counts against shared held-out scenarios."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from matplotlib.figure import Figure

from . import calibration
from .plots import plot_metrics
from .protocol import save_result
from .sources import load_test_xi, result_directory, synthetic_test


def calibration_grid(experiment):
    """Read the two selection lists, including setups saved with the older singular fields."""
    selections = {}
    for axis, field in enumerate(("process_id", "fitting_scheme_id")):
        key = field + "s"
        values = experiment.get(key, [experiment.get(field, calibration.DEFAULT_METHOD[axis])])
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"{key} must be a nonempty list of identifiers")
        if field in experiment and values != [experiment[field]]:
            raise ValueError(f"{field} and {key} specify different selections")
        if len(set(values)) != len(values):
            raise ValueError(f"{key} contains duplicate identifiers")
        available = {pair[axis] for pair in calibration.PATH_FITTERS}
        if field == "process_id":
            available.update(calibration.PROCESS_IDS)
        unknown = [v for v in values if v not in available]
        if unknown:
            raise ValueError(f"Unknown {key}: {unknown}. Available: {sorted(available)}")
        selections[key] = values
    requested = list(product(selections["process_ids"], selections["fitting_scheme_ids"]))
    methods = [pair for pair in requested if pair in calibration.PATH_FITTERS]
    if not methods:
        raise ValueError(f"No supported process and fitting scheme among {requested}. "
                         f"Available combinations: {list(calibration.PATH_FITTERS)}")
    return selections, methods, [pair for pair in requested if pair not in calibration.PATH_FITTERS]


def method_setup(setup, pair):
    return dict(setup, calibration=dict(setup["calibration"], process_id=pair[0], fitting_scheme_id=pair[1]))


def condition_setup(setup, count, wet_count):
    cal = dict(setup["calibration"], n_agents=count, n_wet_experiments=wet_count)
    return dict(setup, calibration=cal)


def error_curves(measured, simulated, bootstrap_replicates, seed):
    """Resample whole paired validation scenarios using the same indices for every curve."""
    residual = simulated - measured
    percent = np.full_like(residual, np.nan)
    defined = np.all(measured != 0, axis=0)
    percent[..., defined] = 100 * residual[..., defined] / np.abs(measured[:, defined])
    n_cases = len(measured)
    indices = None
    if n_cases > 2 and bootstrap_replicates:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
        indices = rng.integers(0, n_cases, size=(bootstrap_replicates, n_cases))
    curves = {}
    for values, key, band in ((residual, "root_mean_square_error", "rmse"),
                              (percent, "root_mean_square_percentage_error", "rmspe")):
        squares = np.square(values)
        curves[key] = np.sqrt(squares.mean(axis=-2))
        lower = upper = None
        if indices is not None:
            resampled = np.take(squares, indices, axis=-2)
            rms = np.sqrt(resampled.mean(axis=-2))
            lower, upper = np.quantile(rms, [0.05, 0.95], axis=-2)
        curves[f"{band}_band_lower"] = lower
        curves[f"{band}_band_upper"] = upper
    return curves


def save_figure(method_results, path, *, synthetic=False):
    figure = Figure(figsize=(10, 4.1 * len(method_results)), layout="constrained")
    if synthetic:
        figure.suptitle("Model calibration · synthetic test")
    panels = figure.subplots(len(method_results), 2, squeeze=False)
    for ((process, scheme), result), axes in zip(method_results.items(), panels, strict=True):
        plot_metrics(axes, result["metric_error"])
        if len(method_results) > 1:
            axes[0].set_title(f"{process} / {scheme}", loc="left")
    with TemporaryDirectory(dir=path.parent) as tmp:
        image = Path(tmp) / path.name
        figure.savefig(image, dpi=180)
        image.replace(path)
    print(f"Saved {path}", flush=True)


@dataclass(frozen=True)
class CalibrationSweep:
    case: calibration.CalibrationCase
    directory: Path

    def load_experiment(self, path):
        experiment = json.loads(path.read_text(encoding="utf-8"))
        experiment["synthetic_test"] = synthetic_test(experiment)
        selections, methods, _ = calibration_grid(experiment)
        experiment.pop("process_id", None)
        experiment.pop("fitting_scheme_id", None)
        experiment.update(selections)
        setup = self.case.load_parameters(path.parent / experiment["simulation_parameters_file"])
        for key, minimum in (("agent_counts", 2), ("wet_experiment_counts", 1)):
            values = experiment[key]
            if not isinstance(values, list) or not values or any(type(v) is not int or v < minimum for v in values):
                raise ValueError(f"{key} must be a nonempty list of integers >= {minimum}")
            if len(set(values)) != len(values):
                raise ValueError(f"{key} contains duplicate values")
        replicates = experiment["bootstrap_replicates"]
        if type(replicates) is not int or replicates < 0:
            raise ValueError("bootstrap_replicates must be a nonnegative integer")
        setup["horizon"] = experiment["validation"]["horizon_rounds"]
        if type(setup["horizon"]) is not int or setup["horizon"] < 1:
            raise ValueError("validation.horizon_rounds must be a positive integer")
        setup["validation"] = {key: experiment["validation"][key] for key in ("n_scenarios", "fitness_margin_bounds")}
        setup["calibration"]["post_aggregation_episodes"] = experiment["post_aggregation_episodes"]
        for pair in methods:
            selected = method_setup(setup, pair)
            for count in experiment["agent_counts"]:
                largest = condition_setup(selected, count, max(experiment["wet_experiment_counts"]))
                self.case.check_calibration(largest, "all")
        if len(methods) == 1:
            setup = method_setup(setup, methods[0])
        return experiment, setup

    def describe(self, experiment, setup):
        _, methods, skipped = calibration_grid(experiment)
        counts = experiment["agent_counts"]
        budgets = experiment["wet_experiment_counts"]
        maximum = max(budgets)
        branches = maximum * sum(2 ** n - 1 for n in counts)
        warmups = maximum * sum(counts) * setup["ROUND"]
        continuations = branches * experiment["post_aggregation_episodes"]
        cases, rounds = setup["validation"]["n_scenarios"], setup["horizon"]
        validation_episodes = cases * setup["n_agents"] * rounds * setup["ROUND"]
        names = ", ".join(f"{p}/{s}" for p, s in methods)
        reference = "synthetic Xi" if synthetic_test(experiment) else self.case.learner
        if skipped:
            print("Skipping unavailable combinations: " + ", ".join(f"{p}/{s}" for p, s in skipped), flush=True)
        print(f"{self.case.env_id} calibration: {names}. {counts} agents, wet experiment counts {budgets}.\n"
              f"{len(methods) * len(counts) * len(budgets)} matrices; each calibration pool warms up for "
              f"{setup['ROUND']} complete episodes per agent.\n"
              f"Cold start: {warmups:,} warm-up episodes + {branches:,} subset paths x "
              f"{experiment['post_aggregation_episodes']:,} episodes = {warmups + continuations:,} calibration episodes.\n"
              f"Held-out {reference} reference: {cases} scenarios x {setup['n_agents']} agents x "
              f"{rounds} rounds x {setup['ROUND']} episodes = {validation_episodes:,} episodes, shared across all matrices.",
              flush=True)

    def run_method(self, experiment, setup, directory, fitter, fit_paths, references, *, cache_only):
        counts = experiment["agent_counts"]
        budgets = sorted(experiment["wet_experiment_counts"])
        n_cases = setup["validation"]["n_scenarios"]
        shape = (len(counts), len(budgets))
        matrices = np.full((*shape, 4, 4), np.nan)
        simulated = np.full((*shape, n_cases, len(calibration.METRICS)), np.nan)
        increments = np.full((*shape, n_cases, setup["horizon"], len(calibration.METRICS)), np.nan)
        fit_files, failures = {}, {}
        wet_directories, surrogate_files = {}, {}
        for group, count in enumerate(counts):
            wet_runs, fit_parts = [], []
            for point, budget in enumerate(budgets):
                condition = condition_setup(setup, count, budget)
                print(f"Calibration with {count} agents, {budget} wet experiments.", flush=True)
                new_runs, wet_path = self.case.wet_experiments(condition, directory, collect=not cache_only,
                                                                 start_index=len(wet_runs))
                wet_directories[count] = wet_path.relative_to(directory).as_posix()
                wet_runs.extend(new_runs)
                fit_parts.append(fit_paths(new_runs, condition["calibration"], fitter))
                # Smaller budgets use prefixes of the same measured paths and their fitted parameters.
                paths = {key: np.concatenate([part[key] for part in fit_parts]) for key in ("features", "targets", "valid")}
                paths["diagnostics"] = [item for part in fit_parts for item in part["diagnostics"]]
                fit_key = calibration.fingerprint([wet_path.name, condition["calibration"]])
                folder = directory / "sweep_fits" / f"agents_{count}_wet_{budget}_{fit_key}"
                fit_files[count, budget] = str((folder / "calibration_fit.pkl").relative_to(directory))
                try:
                    artifact = self.case.fit_matrix(condition, wet_runs, wet_path, folder, fitter, path_fits=paths)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                    failures[count, budget] = f"Fit failed: {error}"
                    print(failures[count, budget], flush=True)
                    continue
                matrices[group, point] = artifact[self.case.env_id]
                if references is None:
                    references = self.case.measured_validation_cases(setup, directory, collect=not cache_only)
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        comparison = self.case.compare_matrix(condition, artifact, references, directory=directory)
                except (ValueError, ArithmeticError) as error:
                    failures[count, budget] = f"Surrogate evaluation failed: {error}"
                    print(failures[count, budget], flush=True)
                    continue
                simulated[group, point] = comparison["simulated_totals"]
                surrogate_files[count, budget] = [case["surrogate_file"] for case in comparison["cases"]]
                for scenario, case in enumerate(comparison["cases"]):
                    run = case["surrogate"]
                    increments[group, point, scenario] = np.column_stack((run["overhead_increments_kib"],
                                                                          run["instability_increments"]))
                for metric, errors in comparison["errors"].items():
                    percent = errors["rmspe_percent"]
                    display = "undefined (zero reference total)" if percent is None else f"{percent:.3g}%"
                    print(f"  {metric}: RMSE {errors['rmse']:.4g}, RMSPE {display}", flush=True)

        measured = (np.asarray([ref["totals"] for ref in references]) if references is not None
                    else np.full((n_cases, len(calibration.METRICS)), np.nan))
        metrics = {"agent_counts": counts, "wet_experiment_counts": budgets, "metric_order": calibration.METRICS,
                   "source_metrics": measured, "surrogate_metrics": simulated, "surrogate_increments": increments,
                   "estimated_matrices": matrices, "confidence_level": 0.90,
                   **error_curves(measured, simulated, experiment["bootstrap_replicates"], setup["seed"])}
        return {"simulation_parameters": setup, "metric_error": metrics, "validation_cases": references or [],
                "fit_files": fit_files, "failures": failures, "wet_data_directories": wet_directories,
                "surrogate_files": surrogate_files}

    def run_experiment(self, experiment, setup, directory, *, cache_only=False):
        selections, methods, skipped = calibration_grid(experiment)
        synthetic = synthetic_test(experiment)
        setup = dict(setup)
        if synthetic:
            source_path, setup["synthetic_xi"] = load_test_xi(directory, experiment, self.case.env_id)
            print(f"Simulating calibration and held-out reference returns using {source_path}", flush=True)
        else:
            setup.pop("synthetic_xi", None)
        directory = result_directory(directory, experiment)
        fitter = calibration.cosmic_fitter()
        method_results = {}
        references = None
        print(f"Trajectory cache: {directory / calibration.TRAJECTORY_CACHE}", flush=True)
        for pair in methods:
            print(f"Calibrating {pair[0]} with {pair[1]}.", flush=True)
            result = self.run_method(experiment, method_setup(setup, pair), directory, fitter, calibration.PATH_FITTERS[pair],
                                references, cache_only=cache_only)
            method_results[pair] = result
            references = result["validation_cases"] or None

        result = {"experiment_setup": dict(experiment, **selections), "simulation_parameters": setup,
                  "synthetic_test": synthetic,
                  "validation_cases": references or [], "method_results": method_results, "skipped_combinations": skipped}
        if len(methods) == 1:
            # Preserve the original result fields for consumers of a single-method sweep.
            result.update(method_results[methods[0]])
        else:
            result["failures"] = {(*pair, *condition): message for pair, run in method_results.items()
                                  for condition, message in run["failures"].items()}
        path = directory / "model_calibration_results.pkl"
        save_result(path, result)
        save_figure(method_results, path.with_suffix(".png"), synthetic=synthetic)
        return result

    def main(self):
        parser = argparse.ArgumentParser(description=f"{self.case.env_id} model calibration experiment")
        parser.add_argument("--setup", type=Path, default=self.directory / "setup.json")
        parser.add_argument("--plan", action="store_true", help="Print the workload without training or writing results")
        parser.add_argument("--cache-only", action="store_true",
                            help="Fit and evaluate using saved calibration trajectories and held-out references.")
        args = parser.parse_args()
        path = args.setup.resolve()
        print(f"Reading {path}", flush=True)
        experiment, setup = self.load_experiment(path)
        self.describe(experiment, setup)
        if args.plan:
            if synthetic_test(experiment):
                source_path, _ = load_test_xi(path.parent, experiment, self.case.env_id)
                print(f"Synthetic test matrix: {source_path}", flush=True)
            print(f"Output: {result_directory(path.parent, experiment)}", flush=True)
            return
        torch.set_num_threads(1)
        result = self.run_experiment(experiment, setup, path.parent, cache_only=args.cache_only)
        if result["failures"]:
            print(f"{len(result['failures'])} configurations have unavailable results. Details are saved in the pickle.",
                  flush=True)
            configurations = (len(result["method_results"]) * len(experiment["agent_counts"])
                              * len(experiment["wet_experiment_counts"]))
            if len(result["failures"]) == configurations:
                raise SystemExit("No configuration produced a valid comparison.")
