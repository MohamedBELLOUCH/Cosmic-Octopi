"""Sweep leg-segment length variance for a fixed number of BipedalWalker-v3 clients.

As in the LunarLander variance experiment, clients train independently and the
server averages their online networks for held-out evaluation at each checkpoint.
Each repetition pairs initialization, client training seeds and terrain seeds
across variance conditions. Lengths are in native Gymnasium pixels.
"""

from pathlib import Path
import sys


EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EXPERIMENT_DIR / "leg_segment_distance_results.pkl"
sys.path.insert(0, str(EXPERIMENT_DIR.parent))

# Keep the original script's experiment helpers available to notebooks that import them.
from walker_td3_experiment import (
    BOOTSTRAP_RESAMPLES, CONFIDENCE_LEVEL, ENV_ID, ENV_KWARGS, AdjustableWalker, EpisodeBlockTD3,
    finite_number, initialize_clients, load_common_setup, make_learner, make_walker, mean_weights,
    prepare_experiment, resized_leg_fixture, run_repetition, sample_segment_lengths, save_figure,
    save_results, summarize_returns, test_checkpoint,
)


def load_setup(path):
    setup = load_common_setup(path)
    n_agents = setup.get("n_agents")
    if type(n_agents) is not int or n_agents < 1:
        raise ValueError("n_agents must be an integer greater than or equal to 1.")
    variances = setup["gamma_seg_values"]
    if not isinstance(variances, list) or not variances:
        raise ValueError("gamma_seg_values must be a nonempty list of variances in squared pixels.")
    if any(not finite_number(v) or v < 0 for v in variances) or len(set(variances)) != len(variances):
        raise ValueError("gamma_seg_values must contain distinct finite, nonnegative variances.")
    return setup


def run_experiment(setup):
    n_agents, repetitions = setup["n_agents"], setup["n_repetitions"]
    result = prepare_experiment(setup, [n_agents], "gamma_seg")
    result["repetitions_by_gamma"] = {}
    variances = setup["gamma_seg_values"]
    for index, variance in enumerate(variances, start=1):
        print(f"Condition {index}/{len(variances)} | gamma_seg = {variance:g} px²", flush=True)
        runs = [run_repetition(setup, variance, i) for i in range(repetitions)]
        result["repetitions_by_gamma"][variance] = runs
        result["curves"][variance] = summarize_returns(runs, n_agents, setup["seed"])
    return result


def main():
    setup_path = EXPERIMENT_DIR / "setup.json"
    print(f"Loading {setup_path}", flush=True)
    setup = load_setup(setup_path)
    save_results(run_experiment(setup), RESULTS_PATH)


if __name__ == "__main__":
    main()
