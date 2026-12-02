"""Bandit diagnostics for the two Box2D case studies."""

ALL_WINDOWS = {"independence": ("prefix", "cutoff"), "mean_equality": ("prefix", "cutoff")}
COST_VECTOR_WINDOWS = {"independence": ("prefix",), "mean_equality": ("cutoff",)}
LUNAR_LANDER_WINDOWS = COST_VECTOR_WINDOWS


def windows(family, stats, windows_by_family=ALL_WINDOWS):
    """Map each requested window to its aggregation-round horizons."""
    return {kind: stats["cutoff_horizons" if kind == "cutoff" else f"{family}_horizons"]
            for kind in windows_by_family[family]}
