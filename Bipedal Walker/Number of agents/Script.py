"""Compare nested groups of independently trained TD3 agents on BipedalWalker-v3.

Each repetition trains one pool of max(agent_counts) walkers. At each checkpoint,
the first k clients provide the actor and critics for group k. Every group uses
the same held-out walker and terrain seeds. Training continues with local weights.
"""

from pathlib import Path
import sys


EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EXPERIMENT_DIR / "number_of_agents_results.pkl"
sys.path.insert(0, str(EXPERIMENT_DIR.parent))

from walker_td3_experiment import (
    finite_number, load_common_setup, prepare_experiment, run_repetition, save_results, summarize_returns,
)


def load_setup(path):
    setup = load_common_setup(path)
    counts = setup.get("agent_counts")
    if not isinstance(counts, list) or not counts or any(type(k) is not int or k < 1 for k in counts):
        raise ValueError("agent_counts must be a nonempty list of positive integers.")
    if len(set(counts)) != len(counts):
        raise ValueError("Each group size in agent_counts must be distinct.")
    variance = setup.get("gamma_seg")
    if not finite_number(variance) or variance < 0:
        raise ValueError("gamma_seg must be a finite, nonnegative variance in squared pixels.")
    return setup


def run_experiment(setup):
    counts = setup["agent_counts"]
    variance = setup["gamma_seg"]
    result = prepare_experiment(setup, counts, "agent_counts")
    runs = [run_repetition(setup, variance, i, agent_counts=counts) for i in range(setup["n_repetitions"])]
    result["repetitions"] = runs
    result["curves"] = {k: summarize_returns(runs, k, setup["seed"]) for k in counts}
    return result


def main():
    setup_path = EXPERIMENT_DIR / "setup.json"
    print(f"Loading {setup_path}", flush=True)
    setup = load_setup(setup_path)
    save_results(run_experiment(setup), RESULTS_PATH)


if __name__ == "__main__":
    main()
