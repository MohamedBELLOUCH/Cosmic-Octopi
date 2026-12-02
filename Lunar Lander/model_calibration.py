"""Collect LunarLander wet experiments, fit Xi, and validate against independent DQN runs.

Run with no arguments for all three stages, or select collect, fit, or validate.
Completed wet experiments and measured validation scenarios are cached separately.
"""

from contextlib import closing
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from box2d_calibration.calibration import (
    CalibrationCase, DEFAULT_METHOD, METRICS, PATH_FITTERS, TARGETS, TRAJECTORY_CACHE,
    collect_subset_paths, cosmic_fitter, fingerprint, fit_identifiers, fit_ou_paths, load_checkpoint,
    metric_errors, validation_dynamics,
)
from blackbox import (
    DEFAULT_SETUP, OU_NAMES, LearningClock, aggregate, load_parameters, model_size_kib,
    run_blackbox, save_result, train_round, training_pool,
)

FEATURES = ["mean_contributor_fitness", "number_of_contributors", "receiver_inter_flag_percent", "intercept"]


def wet_settings(setup):
    # Increasing M or changing the OU fit must preserve the existing measured paths.
    keys = ("seed", "ROUND", "gamma_learn", "gamma_break", "gamma_step", "gamma_flag", "mean_flag_distance", "dqn")
    cal = setup["calibration"]
    return {"version": 1, **{key: setup[key] for key in keys}, "n_agents": cal["n_agents"],
            "post_aggregation_episodes": cal["post_aggregation_episodes"]}


def continue_receiver(receiver, width, weights, episodes, terrain_seed, label):
    """Branch at an episode boundary, keeping the receiver's independent DQN learning state."""
    from lander_dqn_experiment import make_training_env

    if receiver.observation is not None:
        raise ValueError("A calibration branch must start at a completed episode boundary")
    with closing(make_training_env(width)) as env:
        # Box2D worlds cannot be deep-copied. The completed flight is over, so the
        # branch only needs a fresh seeded world and the receiver's learning state.
        branch = deepcopy(receiver, {id(receiver.env): env})
        env.single_action_space.seed(terrain_seed)
        branch.next_reset_seed = terrain_seed
        branch.online.load_state_dict(weights)
        returns, lengths = [], []
        for _ in tqdm(range(episodes), desc=label, unit="ep", leave=False, file=sys.stdout, dynamic_ncols=True):
            before = branch.steps
            returns.append(branch.train_episode())
            lengths.append(branch.steps - before)
    return np.asarray(returns), np.asarray(lengths)


def collect_experiment(setup, index, *, branch_cache=None, legacy_branch_cache=None):
    cal = setup["calibration"]
    count = cal["n_agents"]
    pool_seq, clock_seq, receiver_seq, terrain_seq = np.random.SeedSequence(
        [setup["seed"], 1, index]
    ).spawn(4)
    pool_seed = int(pool_seq.generate_state(1)[0])
    receiver_rng = np.random.default_rng(receiver_seq)
    terrain_seeds = terrain_seq.generate_state(count).tolist()
    with training_pool(setup, count, pool_seed) as (clients, widths):
        clocks = [LearningClock(setup, np.random.default_rng(seq)) for seq in clock_seq.spawn(count)]
        with tqdm(total=count * setup["ROUND"], desc=f"Wet {index + 1} warm-up", unit="ep",
                  leave=False, file=sys.stdout, dynamic_ncols=True) as flights:
            # This controlled wet round needs all local models for its all-subsets design.
            warmups, timing = train_round(clients, clocks, setup["ROUND"], flights)
        rows = collect_subset_paths(clients, widths, warmups, receiver_rng, terrain_seeds,
                                    cal["post_aggregation_episodes"], index, aggregate, continue_receiver,
                                    branch_cache, legacy_branch_cache)
        return {"wet_experiment": index + 1, "pool_seed": pool_seed, "terrain_seeds": terrain_seeds,
                "flag_distances": widths, "warmup_returns": warmups, "warmup_timing": timing,
                "model_size_kib": model_size_kib(clients[0].online), "rows": rows}


CASE = CalibrationCase(
    env_id="LunarLander-v3", learner="DQN", variance_key="gamma_flag", features=FEATURES,
    default_setup=DEFAULT_SETUP, load_parameters=load_parameters, run_blackbox=run_blackbox,
    wet_settings=wet_settings, collect_experiment=collect_experiment,
)
check_calibration = CASE.check_calibration
wet_experiments = CASE.wet_experiments
fit_matrix = CASE.fit_matrix
measured_validation_cases = CASE.measured_validation_cases
compare_matrix = CASE.compare_matrix
validate_matrix = CASE.validate_matrix
main = CASE.main


if __name__ == "__main__":
    main()
