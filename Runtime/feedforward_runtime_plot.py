"""Plot measured runtimes from the two feedforward blackbox benchmarks."""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.stats import bootstrap


CASES = (
    ("Lunar Lander", "LunarLander-v3", "-"),
    ("Bipedal Walker", "BipedalWalker-v3", "--"),
)


def _load_run(folder, env_id, mode):
    paths = (folder / "results" / mode).glob("*/feedforward_runtime_results.pkl")
    path = max(paths, key=lambda p: p.stat().st_mtime_ns, default=None)
    if path is None:
        print(f"No completed {mode} run for {folder.parent.name}. Run {folder / 'Script.py'} to collect timings.")
        return None
    with path.open("rb") as stream:
        result = pickle.load(stream)
    if (result["environment_id"], result["mode"]) != (env_id, mode):
        raise ValueError(f"The case or mode in {path} does not match the selected experiment.")
    samples = result.get("samples_by_round")
    if samples is None:  # Older experiments saved a single episodes-per-round setting.
        samples = {result["simulation"]["ROUND"]: result["samples"]}
    setup = result["setup"]
    print(f"{folder.parent.name} ({mode}), ROUND = {sorted(samples)}, N = {setup['N']}: {path}")
    return samples, setup


def plot_feedforward_runtime(mode=None, log_scale=False):
    """Plot the mean seconds per blackbox evaluation and pointwise 90% bootstrap intervals."""
    runtime_dir = Path(__file__).resolve().parent
    folders = {case: runtime_dir.parent / case / "Feedforward runtime" for case, _, _ in CASES}
    if mode is None:
        modes = set()
        for folder in folders.values():
            setup = json.loads((folder / "setup.json").read_text(encoding="utf-8-sig"))
            modes.add("synthetic" if setup["synthetic_test"] else "training")
        if len(modes) != 1:
            raise ValueError("The setups use different modes. Set mode='synthetic' or mode='training'.")
        mode = modes.pop()
    if mode not in ("synthetic", "training"):
        raise ValueError("Choose mode='synthetic' or mode='training'.")

    runs = {}
    for case, env_id, style in CASES:
        run = _load_run(folders[case], env_id, mode)
        if run is not None:
            runs[case] = (style, *run)
    if not runs:
        return

    quotas = sorted({q for _, samples, _ in runs.values() for q in samples})
    if len(quotas) <= 10:
        colors = dict(zip(quotas, plt.get_cmap("tab10").colors))
    else:
        colors = dict(zip(quotas, plt.get_cmap("viridis")(np.linspace(0.1, 0.9, len(quotas)))))

    fig, ax = plt.subplots(figsize=(7.4, 4.7), layout="constrained")
    for case, (style, samples, setup) in runs.items():
        for q, rows in sorted(samples.items()):
            horizons = sorted(rows)
            seconds = np.asarray([rows[n]["runtime_ns"] for n in horizons], dtype=float) / 1e9
            if (seconds.shape != (len(horizons), setup["N"]) or not np.isfinite(seconds).all()
                    or np.any(seconds < 0)):
                raise ValueError(f"Invalid timings for {case} at ROUND = {q}.")
            means = seconds.mean(axis=1)
            ci = None
            if setup["N"] > 1:
                ci = bootstrap((seconds,), np.mean, axis=1, method="percentile", confidence_level=0.90,
                               n_resamples=5000, batch=32, rng=setup["seed"]).confidence_interval
            if log_scale and (np.any(means <= 0) or (ci is not None and np.any(ci.low <= 0))):
                raise ValueError("Use log_scale=False to display zero runtimes or confidence limits.")
            ax.plot(horizons, means, linestyle=style, color=colors[q], marker="o", markersize=3,
                    linewidth=1.7, label=f"{case}, ROUND = {q}")
            if ci is not None:
                if len(horizons) == 1:
                    ax.vlines(horizons, ci.low, ci.high, color=colors[q])
                else:
                    ax.fill_between(horizons, ci.low, ci.high, color=colors[q], alpha=0.14, linewidth=0)

    ax.set(xlabel="Horizon $n$ (aggregation rounds)", ylabel="Mean runtime per blackbox evaluation (s)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    if log_scale:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="0.88", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=len(runs), loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    output = runtime_dir / f"feedforward_runtime_{mode}.pdf"
    fig.savefig(output, bbox_inches="tight")
    print(f"Saved {output}")
    plt.show()
    plt.close(fig)
