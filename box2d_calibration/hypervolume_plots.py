"""Plot the saved RTS and STR hypervolumes and bootstrap intervals for their means."""

import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.container import BarContainer


APPROACHES = {
    "model_based": ("Model-based approach", "calibrated", ("MORBO", "qNParEGO", "NSGA-II")),
    "model_free": ("Model-free approach", "training", ("Scalarized UCB", "Scalarized KG", "Pareto UCB")),
}
FORMULATIONS = ("RTS", "STR")


def draw_always_upload(ax, centers, bar_width, baseline):
    """Draw each formulation's baseline and label its bars with the relative change in mean hypervolume."""
    references = [baseline["mean_hypervolume"][form] for form in FORMULATIONS]
    for bars in ax.containers:
        if isinstance(bars, BarContainer):
            labels = [
                f"{(bar.get_height() - ref) / ref:+.1%}" if ref > 0 else "N/A"
                for bar, ref in zip(bars, references, strict=True)
            ]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
    for i, (center, value) in enumerate(zip(centers, references, strict=True)):
        ax.hlines(value, center - 1.5 * bar_width, center + 1.5 * bar_width,
                  color="#202020", linestyle="--", linewidth=2, zorder=4,
                  label="Always upload" if i == 0 else "_nolegend_")


def _bar_statistics(rows, algorithms, count, seed):
    keys = [(name, form) for name in algorithms for form in FORMULATIONS]
    by_key = {(row["algorithm"], row["formulation"]): row for row in rows}
    if len(rows) != len(keys) or set(by_key) != set(keys):
        raise ValueError("Expected one hypervolume summary per algorithm and formulation.")

    samples = np.empty((count, len(keys)))
    for column, key in enumerate(keys):
        row = by_key[key]
        values = row.get("hypervolume_by_repetition")
        if values is None and count == 1:
            values = [row["hypervolume"]]  # Original single-evaluation result files.
        values = np.asarray(values, dtype=float)
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f"{key} must have {count} finite per-repetition hypervolumes.")
        samples[:, column] = values

    shape = (len(algorithms), len(FORMULATIONS))
    means = samples.mean(axis=0).reshape(shape)
    if count < 3:
        return means, None

    # Resample whole repetitions together so each draw preserves the shared scenarios across bars.
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=5000)
    lower, upper = np.quantile((weights @ samples) / count, [0.05, 0.95], axis=0)
    errors = np.stack((means - lower.reshape(shape), upper.reshape(shape) - means))
    return means, np.maximum(errors, 0.0)  # Roundoff may put a constant bar just outside its bounds.


def draw_hypervolume_bars(ax, x, width, rows, algorithms, *, count, seed, colors, show_values=False):
    """Draw the means and, for three or more independent repetitions, their 90% bootstrap intervals."""
    means, errors = _bar_statistics(rows, algorithms, count, seed)
    for i, (name, color) in enumerate(zip(algorithms, colors, strict=True)):
        bars = ax.bar(x + (i - 1) * width, means[i], width=width, label=name, color=color,
                      yerr=None if errors is None else errors[:, i], capsize=4,
                      error_kw={"ecolor": "#222222", "elinewidth": 1.2, "capthick": 1.2})
        if show_values:
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)


def plot_hypervolume(case_dir, environment, approach, *, mode=None, run_id=None):
    folder_name, default_mode, algorithms = APPROACHES[approach]
    experiment = case_dir / folder_name
    config = json.loads((experiment / "setup.json").read_text(encoding="utf-8"))
    horizon = config["horizon_rounds"]
    count = config.get("n_hypervolume_repetitions", 1)
    if type(count) is not int or count < 1:
        raise ValueError("n_hypervolume_repetitions must be a positive integer.")
    if mode is None:
        mode = "synthetic" if config["synthetic_test"] else default_mode
    if mode not in (default_mode, "synthetic"):
        raise ValueError(f"Choose '{default_mode}' or 'synthetic' for mode.")

    directory = experiment / config["output_directory"] / mode
    filename = f"{approach}_results.pkl"
    if run_id is None:
        paths = sorted(directory.glob(f"*/{filename}"),
                       key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True)
    else:
        paths = [directory / run_id / filename]
    for path in paths:
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            result = pickle.load(stream)
        if not result.get("complete"):
            continue
        design = result["setup"]
        if approach == "model_based":
            study = design["reductionist"]
            env_id, rounds = study["class_name"], study["horizon"]
        else:
            env_id, rounds = design["environment"], design["horizon_rounds"]
            if run_id is None and "n_online_rounds" in config and design["n_online_rounds"] != config["n_online_rounds"]:
                continue
        if (env_id == environment and rounds == horizon and design["synthetic_test"] == (mode == "synthetic")
                and design.get("n_hypervolume_repetitions", 1) == count):
            break
    else:
        location = directory if run_id is None else directory / run_id
        print(f"No completed {mode} {environment} result for {horizon} rounds and {count} evaluation(s) in {location}.")
        return

    print(f"Plotting {path} ({count} hypervolume evaluation(s))")
    fig, ax = plt.subplots(figsize=(6.4, 4.1), layout="constrained")
    x, width = np.arange(len(FORMULATIONS)), 0.24
    expects_baseline = environment in ("LunarLander-v3", "BipedalWalker-v3")
    draw_hypervolume_bars(ax, x, width, result["summary"], algorithms, count=count, seed=design.get("seed", 42),
                          colors=("#0072B2", "#D55E00", "#009E73"),
                          show_values="always_upload" not in result and not expects_baseline)
    if "always_upload" in result:
        draw_always_upload(ax, x, width, result["always_upload"])
    elif expects_baseline:
        print(f"Run {folder_name}/Script.py to add the always-upload lines and percentage labels to these bars.")
    mode_label = "synthetic Ant test" if mode == "synthetic" else mode
    ylabel = "Mean normalized hypervolume" if count > 1 else "Normalized hypervolume"
    ax.set(title=f"{environment}, {folder_name.lower()}\n{horizon} aggregation rounds ({mode_label})",
           ylabel=ylabel if count < 3 else f"{ylabel} (90% CI)",
           xticks=x, xticklabels=FORMULATIONS, ylim=(0, 1.08), yticks=np.linspace(0, 1, 6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.88", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=2 if "always_upload" in result else 3, loc="upper center",
              bbox_to_anchor=(0.5, -0.07), frameon=False)
    plt.show()
    plt.close(fig)
