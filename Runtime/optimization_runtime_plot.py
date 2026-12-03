"""Plot full-search and optimizer-step timings from the two case studies."""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import bootstrap

from .feedforward_runtime_plot import CASES


COLORS = {
    ("Lunar Lander", "RTS"): "#0072B2", ("Bipedal Walker", "RTS"): "#D55E00",
    ("Lunar Lander", "STR"): "#009E73", ("Bipedal Walker", "STR"): "#AA4499",
}


def _configured_mode(folder):
    setup = json.loads((folder / "setup.json").read_text(encoding="utf-8-sig"))
    model_setup = json.loads((folder / setup["model_based_setup_file"]).read_text(encoding="utf-8-sig"))
    return "synthetic" if model_setup["synthetic_test"] else "calibrated"


def _timing_statistics(rows, setup, label):
    horizons = sorted(rows)
    count, steps = setup["N"], setup["n_iterations"]
    # Axis 0 selects the metric, axis 1 the horizon, and axis 2 the independent search.
    seconds = np.empty((2, len(horizons), count))
    for i, n in enumerate(horizons):
        full = np.asarray(rows[n]["runtime_ns"], dtype=float)
        per_step = np.asarray(rows[n]["optimizer_step_runtime_ns"], dtype=float)
        if (full.shape != (count,) or per_step.shape != (count, steps)
                or not np.isfinite(full).all() or not np.isfinite(per_step).all()
                or np.any(full < 0) or np.any(per_step < 0)):
            raise ValueError(f"{label} at horizon {n} needs {count} valid search timings with {steps} steps each.")
        seconds[0, i] = full / 1e9
        seconds[1, i] = per_step.mean(axis=1) / 1e9
    means = seconds.mean(axis=-1)
    ci = None
    if count > 1:
        ci = bootstrap((seconds,), np.mean, axis=-1, method="percentile", confidence_level=0.90,
                       n_resamples=5000, batch=32, rng=setup["seed"]).confidence_interval
    return horizons, means, ci


def plot_optimization_runtime(mode=None, log_scale=False):
    """Display and save a separate two-panel figure for MORBO and qNParEGO."""
    runtime_dir = Path(__file__).resolve().parent
    folders = {case: runtime_dir.parent / case / "Optimization runtime" for case, _, _ in CASES}
    if mode is None:
        modes = {_configured_mode(folder) for folder in folders.values()}
        if len(modes) != 1:
            raise ValueError("The case studies use different Xi modes. Select mode='synthetic' or mode='calibrated'.")
        mode = modes.pop()
    if mode not in ("synthetic", "calibrated"):
        raise ValueError("Choose mode='synthetic' or mode='calibrated'.")

    runs = {}
    for case, env_id, style in CASES:
        folder = folders[case]
        paths = (folder / "results" / mode).glob("*/optimization_runtime_results.pkl")
        path = max(paths, key=lambda p: (p.stat().st_mtime_ns, p.parent.name), default=None)
        if path is None:
            print(f"No completed {mode} optimization benchmark for {case}. Run {folder / 'Script.py'} to collect timings.")
            continue
        with path.open("rb") as stream:
            result = pickle.load(stream)
        if (result["environment_id"], result["mode"]) != (env_id, mode):
            raise ValueError(f"The case or Xi mode in {path} does not match the selected experiment.")
        setup = result["setup"]
        runs[case] = style, setup, result["samples"]
        print(f"{case} ({mode}), {setup['N']} searches per horizon and formulation, "
              f"{setup['n_iterations']} steps per search: {path}")
    if not runs:
        return

    different_budgets = len({setup["n_iterations"] for _, setup, _ in runs.values()}) > 1
    for algorithm in ("MORBO", "qNParEGO"):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharex=True, layout="constrained")
        try:
            ticks = set()
            for case, (style, setup, samples) in runs.items():
                for form in setup["formulations"]:
                    label = f"{case}, {form}"
                    if different_budgets:
                        label += f" ({setup['n_iterations']} steps)"
                    horizons, means, ci = _timing_statistics(samples[algorithm, form], setup, f"{algorithm}, {label}")
                    if log_scale and (np.any(means <= 0) or (ci is not None and np.any(ci.low <= 0))):
                        raise ValueError("Use log_scale=False to display zero runtimes or confidence limits.")
                    ticks.update(horizons)
                    color = COLORS[case, form]
                    for j, ax in enumerate(axes):
                        ax.plot(horizons, means[j], linestyle=style, color=color, marker="o" if form == "RTS" else "s",
                                markersize=3.5, linewidth=1.7, label=label)
                        if ci is not None:
                            if len(horizons) == 1:
                                ax.vlines(horizons, ci.low[j], ci.high[j], color=color)
                            else:
                                ax.fill_between(horizons, ci.low[j], ci.high[j], color=color, alpha=0.16, linewidth=0)

            fig.suptitle(f"{algorithm} optimization runtime ({mode} Xi)")
            for ax, ylabel in zip(axes, ("Mean time per full search (s)", "Mean time per optimizer step (s)")):
                ax.set(xlabel="Horizon $n$ (aggregation rounds)", ylabel=ylabel)
                if log_scale:
                    ax.set_yscale("log")
                else:
                    ax.set_ylim(bottom=0)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="0.88", linewidth=0.6)
                ax.spines[["top", "right"]].set_visible(False)
            if len(ticks) <= 6:
                axes[0].set_xticks(sorted(ticks))
            else:
                axes[0].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 2), frameon=False)
            output = runtime_dir / f"optimization_runtime_{algorithm}_{mode}.pdf"
            fig.savefig(output, bbox_inches="tight")
            print(f"Saved {output}")
            plt.show()
        finally:
            plt.close(fig)
