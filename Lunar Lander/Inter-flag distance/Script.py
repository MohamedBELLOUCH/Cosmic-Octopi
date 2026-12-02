"""Compare inter-flag distance variances for a fixed number of LunarLander agents.

Each variance gets a fresh pool of clients and a held-out pad from the same
distribution. Within a repetition the conditions share initialization, client
seeds and test episode seeds. Each checkpoint averages all clients for testing.
"""

from pathlib import Path
import sys

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parent))
from lander_dqn_experiment import load_setup, prepare_experiment, run_condition, save_results

RESULTS_PATH = EXPERIMENT_DIR / "inter_flag_distance_results.pkl"


def main():
    setup_path = EXPERIMENT_DIR / "setup.json"
    print(f"Loading {setup_path}", flush=True)
    setup = load_setup(setup_path, vary_gamma=True)
    n_agents = setup["n_agents"]
    variances = setup["gamma_flag_values"]
    counts = [n_agents]
    result = prepare_experiment(setup, counts)
    result["sweep_parameter"] = "gamma_flag"
    result["repetitions_by_gamma"] = {}
    result["curves"] = {}
    for index, variance in enumerate(variances, start=1):
        print(f"Condition {index}/{len(variances)} | gamma_flag = {variance:g}", flush=True)
        runs, group_curves = run_condition(setup, counts, variance, result["checkpoint_episodes_per_agent"])
        result["repetitions_by_gamma"][variance] = runs
        result["curves"][variance] = group_curves[n_agents]
    save_results(result, RESULTS_PATH)


if __name__ == "__main__":
    main()
