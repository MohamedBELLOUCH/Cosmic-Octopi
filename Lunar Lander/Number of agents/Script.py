"""Compare nested groups of independently trained LunarLander DQNs.

Edit setup.json and run this file. Each repetition trains one pool of agents.
At each checkpoint the first k models supply the policy for group size k.
The held-out agent uses one fixed pad and the same episode seeds for all policies.
"""

from pathlib import Path
import sys

EXPERIMENT_DIR = Path(__file__).resolve().parent
LANDER_DIR = EXPERIMENT_DIR.parent
sys.path.insert(0, str(LANDER_DIR))

# Preserve the helpers that were importable from this experiment's original script.
from lander_dqn_experiment import (
    BOOTSTRAP_RESAMPLES, CONFIDENCE_LEVEL, ENV_ID, DQNTrainer, group_weights, load_setup,
    make_lander, make_training_env, prepare_experiment, run_condition, run_repetition, sample_widths,
    save_figure, save_results, summarize_returns, test_checkpoint,
)

RESULTS_PATH = EXPERIMENT_DIR / "number_of_agents_results.pkl"


def main():
    setup_path = EXPERIMENT_DIR / "setup.json"
    print(f"Loading {setup_path}", flush=True)
    setup = load_setup(setup_path)
    counts = setup["agent_counts"]
    result = prepare_experiment(setup, counts)
    result["repetitions"], result["curves"] = run_condition(
        setup, counts, setup["gamma_flag"], result["checkpoint_episodes_per_agent"]
    )
    save_results(result, RESULTS_PATH)


if __name__ == "__main__":
    main()
