"""Plot saved Box2D calibration errors without importing either training algorithm."""

import numpy as np


def plot_metrics(axes, metrics):
    """Draw overhead and instability RMSPE against the number of wet experiments."""
    budgets = np.asarray(metrics["wet_experiment_counts"])
    order = np.argsort(budgets)
    x = budgets[order]
    errors = np.asarray(metrics["root_mean_square_percentage_error"])
    lower = metrics.get("rmspe_band_lower")
    upper = metrics.get("rmspe_band_upper")
    metric_order = list(metrics.get("metric_order", ("total_overhead_kib", "total_instability")))
    objectives = (("total_overhead_kib", "Total overhead"), ("total_instability", "Total instability"))
    for ax, (key, label) in zip(axes, objectives, strict=True):
        objective = metric_order.index(key)
        for group, count in enumerate(metrics["agent_counts"]):
            line, = ax.plot(x, errors[group, order, objective], marker="o", label=f"{count} agents")
            if lower is not None and upper is not None:
                ax.fill_between(x, lower[group, order, objective], upper[group, order, objective],
                                color=line.get_color(), linewidth=0, alpha=0.16)
        if not np.isfinite(errors[..., objective]).any():
            ax.text(0.5, 0.5, "RMSPE unavailable", transform=ax.transAxes, ha="center")
        ax.set(xlabel="Number of wet experiments", ylabel=f"{label} RMSPE (%)", xticks=x)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
