"""Plot the saved overhead and instability diagnostics for either Box2D case study."""

import pickle

import numpy as np


def plot_comparisons(by_round, output, *, synthetic=False):
    from matplotlib.figure import Figure

    output.mkdir(parents=True, exist_ok=True)
    first = next(iter(by_round.values()))
    for family, population in (("independence", "trajectories"), ("mean_equality", "arms")):
        for window in first[family]:
            figure = Figure(figsize=(11, 3.8), layout="constrained")
            if synthetic:
                figure.suptitle("Bandit diagnostics · synthetic test")
            axes = figure.subplots(1, 3, sharex=True, sharey=True)
            for quota, condition in by_round.items():
                summary = condition[family][window]
                for axis, test, rates in zip(axes, summary["test_names"], summary["rejection_percentage"], strict=True):
                    axis.plot(summary["horizons"], rates, marker="o", markersize=3, label=f"ROUND = {quota}")
                    axis.set_title(test)
            axes[0].set_ylabel(f"Testable {population} rejected (%)")
            axes[0].set_ylim(-2, 102)
            axes[0].legend()
            figure.supxlabel("Prefix horizon (aggregation rounds)" if window == "prefix"
                             else "Cutoff (aggregation rounds discarded)")
            path = output / f"{family}_{window}.png"
            figure.savefig(path, dpi=180)
            print(f"Saved {path}", flush=True)


def plot_bandit_diagnostics(path, *, windows_by_family=None):
    """Show one figure per test with one panel for each selected window."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if not path.is_file():
        print(f"Waiting for {path}. Rerun this cell when the diagnostics finish.")
        return
    print(f"Loading {path}")
    with path.open("rb") as file:
        result = pickle.load(file)

    by_round = result["by_round"]
    first_condition = next(iter(by_round.values()))
    final_round = result["setup"]["horizon_rounds"]
    alpha = result["setup"]["statistics"]["alpha"]
    mode = " · synthetic test" if result.get("synthetic_test") else ""
    diagnostics = (
        ("independence", "Temporal independence", "trajectories"),
        ("mean_equality", "Identical distribution (equality of means)", "arms"),
    )
    window_labels = {
        "prefix": ("Rounds 1 through $p$", "Prefix horizon $p$ (aggregation rounds)"),
        "cutoff": (f"Rounds $p+1$ through {final_round}", "Cutoff $p$ (aggregation rounds discarded)"),
    }
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#4D4D4D", "#E69F00")
    styles = ("-", "--", "-.", ":")
    markers = ("o", "s", "^", "D", "v", "P")

    for family, title, population in diagnostics:
        selected = tuple(first_condition[family] if windows_by_family is None else windows_by_family[family])
        for test in first_condition[family][selected[0]]["test_names"]:
            width = 6.2 if len(selected) == 1 else 9.5
            fig, grid = plt.subplots(1, len(selected), figsize=(width, 4.1), squeeze=False,
                                     sharey=True, layout="constrained")
            axes = grid[0]
            fig.suptitle(f"{title} · {test} (α = {alpha:.2g}){mode}")
            for ax, window in zip(axes, selected, strict=True):
                panel_title, xlabel = window_labels[window]
                for i, (quota, condition) in enumerate(by_round.items()):
                    summary = condition[family][window]
                    test_index = list(summary["test_names"]).index(test)
                    ax.plot(
                        summary["horizons"], summary["rejection_percentage"][test_index],
                        label=f"ROUND = {quota}", color=colors[i % len(colors)],
                        linestyle=styles[i % len(styles)], marker=markers[i % len(markers)],
                        linewidth=1.5, markersize=4,
                    )
                if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
                    ax.text(0.5, 0.5, f"No testable {population}", transform=ax.transAxes,
                            ha="center", va="center")
                ax.set(title=panel_title, xlabel=xlabel, ylim=(-2, 102), yticks=range(0, 101, 20))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="0.88", linewidth=0.6)
                ax.spines[["top", "right"]].set_visible(False)

            axes[0].set_ylabel(f"Testable {population} rejected (%)")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=min(4, len(labels)), frameon=False)
            plt.show()
            plt.close(fig)
