"""BipedalWalker-v3 SPA calibration with continuously active Stable-Baselines3 TD3 learners."""

from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from box2d_calibration.calibration import CalibrationCase, collect_subset_paths
from box2d_calibration.diffusions import reward_process_class
from box2d_calibration.protocol import Exchange, exchange_candidates, model_size_kib
from walker_parameters import ENV_ID, sample_segment_lengths, validate_td3_settings

DEFAULT_SETUP = HERE / "simulation parameters.json"
FEATURES = ["mean_contributor_fitness", "number_of_contributors", "receiver_leg_segment_length_px", "intercept"]


def load_parameters(path=DEFAULT_SETUP):
    setup = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, minimum in (("seed", 0), ("n_agents", 1), ("ROUND", 1), ("horizon", 1)):
        if type(setup[key]) is not int or setup[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("mean_segment_length", "temperature", "scaling_constant"):
        if not math.isfinite(setup[key]) or setup[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(setup["gamma_seg"]) or setup["gamma_seg"] < 0:
        raise ValueError("gamma_seg must be a finite nonnegative variance in squared pixels")
    if not 0 <= setup["gamma_sync"] <= 1 or not math.isfinite(setup["fitness_margin"]):
        raise ValueError("Use gamma_sync in [0, 1] and a finite fitness margin")
    validate_td3_settings(setup["td3"])
    return setup


def pool_inputs(setup, count, seed):
    length_seq, network_seq, client_seq = np.random.SeedSequence(seed).spawn(3)
    lengths = sample_segment_lengths(np.random.default_rng(length_seq), count,
                                     setup["mean_segment_length"], setup["gamma_seg"])
    return lengths, network_seq, client_seq


@contextmanager
def training_pool(setup, count, seed):
    from walker_td3_experiment import initialize_clients, make_learner

    lengths, networks, seeds = pool_inputs(setup, count, seed)
    with ExitStack() as resources:
        clients = [make_learner(resources, length, int(seq.generate_state(1)[0]), setup["td3"])
                   for length, seq in zip(lengths, seeds.spawn(count), strict=True)]
        initialize_clients(clients, int(networks.generate_state(1)[0]))
        yield clients, lengths


def aggregate(clients):
    from walker_td3_experiment import mean_weights

    # The singleton average can alias live tensors. Keep an independent server snapshot.
    return {name: deepcopy(mean_weights([getattr(client, name) for client in clients]))
            for name in ("actor", "critic")}


def receive(client, weights):
    client.actor.load_state_dict(weights["actor"])
    client.critic.load_state_dict(weights["critic"])


def upload_size_kib(client):
    return model_size_kib(client.actor) + model_size_kib(client.critic)


def train_episodes(client, quota, label, progress):
    """Read full-precision episode returns and lengths from SB3's Monitor after the final update."""
    start_steps = client.num_timesteps
    client.learn_block(quota, gym.spec(ENV_ID).max_episode_steps, label, progress)
    env = client.get_env()
    returns = env.env_method("get_episode_rewards", indices=0)[0][-quota:]
    lengths = env.env_method("get_episode_lengths", indices=0)[0][-quota:]
    if len(returns) != quota or len(lengths) != quota or sum(lengths) != client.num_timesteps - start_steps:
        raise RuntimeError(f"{label} did not complete exactly {quota} whole episodes")
    return returns, lengths


def train_round(clients, quota, round_id, progress):
    paths, episode_lengths = [], []
    for index, client in enumerate(clients, start=1):
        path, lengths = train_episodes(client, quota, f"Round {round_id} | walker {index}/{len(clients)}", progress)
        paths.append(path)
        episode_lengths.append(lengths)
    frame = {"time": round_id * quota, "episode_counts": [quota] * len(clients),
             "episode_lengths": episode_lengths, "steps": [sum(lengths) for lengths in episode_lengths]}
    return paths, frame


def continue_receiver(receiver, segment_length, weights, episodes, terrain_seed, label):
    """Fork the warmed-up TD3 learner at an episode boundary onto a fresh seeded walker."""
    from walker_td3_experiment import make_training_env

    with closing(make_training_env(segment_length, terrain_seed)) as env:
        # Box2D worlds and the logger are external resources. All mutable training state,
        # including the replay buffer, target networks, optimizer moments and RNGs, is private.
        branch = deepcopy(receiver, {id(receiver.get_env()): env, id(receiver.logger): receiver.logger})
        branch.set_env(env, force_reset=True)
        branch.action_space.seed(terrain_seed)
        receive(branch, weights)
        with tqdm(total=episodes, desc=label, unit="ep", leave=False, file=sys.stdout,
                  dynamic_ncols=True) as progress:
            path, lengths = train_episodes(branch, episodes, label, progress)
    return np.asarray(path, dtype=float), np.asarray(lengths, dtype=int)


def wet_settings(setup):
    keys = ("seed", "ROUND", "gamma_seg", "mean_segment_length", "td3")
    cal = setup["calibration"]
    return {"version": 1, "environment": ENV_ID, **{key: setup[key] for key in keys},
            "n_agents": cal["n_agents"], "post_aggregation_episodes": cal["post_aggregation_episodes"]}


def collect_experiment(setup, index, *, branch_cache=None, legacy_branch_cache=None):
    cal = setup["calibration"]
    count = cal["n_agents"]
    pool_seq, receiver_seq, terrain_seq = np.random.SeedSequence([setup["seed"], 1, index]).spawn(3)
    pool_seed = int(pool_seq.generate_state(1)[0])
    terrain_seeds = terrain_seq.generate_state(count).tolist()
    with training_pool(setup, count, pool_seed) as (clients, lengths):
        with tqdm(total=count * setup["ROUND"], desc=f"Wet {index + 1} warm-up", unit="ep",
                  leave=False, file=sys.stdout, dynamic_ncols=True) as progress:
            warmups, timing = train_round(clients, setup["ROUND"], 1, progress)
        rows = collect_subset_paths(clients, lengths, warmups, np.random.default_rng(receiver_seq), terrain_seeds,
                                    cal["post_aggregation_episodes"], index, aggregate, continue_receiver,
                                    branch_cache, legacy_branch_cache)
        return {"wet_experiment": index + 1, "pool_seed": pool_seed, "terrain_seeds": terrain_seeds,
                "segment_lengths": lengths, "warmup_returns": warmups, "warmup_timing": timing,
                "warmup_td3_updates": [client._n_updates for client in clients],
                "model_size_kib": upload_size_kib(clients[0]), "rows": rows}


def run_blackbox(setup, horizon=None, fitness_margins=None, *, seed=None, simulated_rewards=False,
                 timing=None, xi=None, progress=True):
    """Run TD3 or its calibrated white box. Each round advances every walker by ROUND episodes."""
    if horizon is None:
        horizon = setup["horizon"] if fitness_margins is None else len(fitness_margins)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive number of rounds")
    margins = (np.full(horizon, setup["fitness_margin"]) if fitness_margins is None
               else np.asarray(fitness_margins, dtype=float))
    if margins.shape != (horizon,) or not np.isfinite(margins).all():
        raise ValueError("Provide one finite fitness margin per round")
    seed = setup["seed"] if seed is None else seed
    count, quota = setup["n_agents"], setup["ROUND"]
    pool_seq, sync_seq, reward_seq = np.random.SeedSequence(seed).spawn(3)
    pool_seed = int(pool_seq.generate_state(1)[0])
    sync_rng = np.random.default_rng(sync_seq)

    with ExitStack() as resources:
        if simulated_rewards:
            if timing is None:
                if not isinstance(xi, dict):
                    raise ValueError("A standalone white box needs the Xi artifact with its upload size")
                lengths, _, _ = pool_inputs(setup, count, pool_seed)
                frames = [{"time": (r + 1) * quota, "episode_counts": [quota] * count,
                           "candidates": exchange_candidates(count, setup["gamma_sync"], sync_rng)}
                          for r in range(horizon)]
                timing = {"segment_lengths": lengths, "model_size_kib": xi["model_size_kib"], "rounds": frames}
            process_type = reward_process_class(xi)
            if isinstance(xi, dict):
                xi = xi[ENV_ID]
            xi = np.asarray(xi, dtype=float)
            if xi.shape != (4, 4) or not np.isfinite(xi).all():
                raise ValueError(f"Provide a finite 4 x 4 {ENV_ID} calibration matrix")
            if len(timing["rounds"]) != horizon or len(timing["segment_lengths"]) != count:
                raise ValueError("The measured schedule must match the horizon and walker count")
            for frame in timing["rounds"]:
                if list(frame["episode_counts"]) != [quota] * count:
                    raise ValueError("Each walker must complete ROUND episodes at every exchange")
                candidates = frame["candidates"]
                if len(set(candidates)) != len(candidates) or any(i not in range(count) for i in candidates):
                    raise ValueError("Invalid synchronization candidates")
            processes = [process_type(xi, length, np.random.default_rng(seq)) for length, seq in
                         zip(timing["segment_lengths"], reward_seq.spawn(count), strict=True)]
        else:
            clients, lengths = resources.enter_context(training_pool(setup, count, pool_seed))
            timing = {"segment_lengths": lengths, "model_size_kib": upload_size_kib(clients[0]), "rounds": []}
        exchange = Exchange(setup, count, timing["model_size_kib"])
        global_weights = None
        records = []
        label = "Simulated rewards" if simulated_rewards else "TD3 black box"
        bar = resources.enter_context(tqdm(range(horizon), desc=label, unit="round", file=sys.stdout,
                                           dynamic_ncols=True, disable=not progress))
        for index in bar:
            if simulated_rewards:
                frame = timing["rounds"][index]
                paths = [process.sample(quota) for process in processes]
            else:
                with tqdm(total=count * quota, desc=f"Round {index + 1}/{horizon}", unit="ep",
                          leave=False, file=sys.stdout, dynamic_ncols=True, disable=not progress) as episodes:
                    paths, frame = train_round(clients, quota, index + 1, episodes)
                frame["candidates"] = exchange_candidates(count, setup["gamma_sync"], sync_rng)
                timing["rounds"].append(frame)
            outcome = exchange.step(index + 1, margins[index], paths, frame["candidates"])
            if not simulated_rewards and outcome["contributors"]:
                global_weights = aggregate([clients[i] for i in outcome["contributors"]])
            for i in outcome["receivers"]:
                if simulated_rewards:
                    processes[i].refresh(exchange.fitness, exchange.last_count)
                else:
                    receive(clients[i], global_weights)
            records.append(dict(outcome, round=index + 1, episode_returns=paths))
            bar.set_postfix(uploads=len(outcome["contributors"]), refresh=False)
    overhead = np.asarray([record["overhead_increment_kib"] for record in records])
    instability = np.asarray([record["instability_increment"] for record in records])
    result = {"seed": seed, "simulated_rewards": simulated_rewards, "fitness_margins": margins,
              "timing": timing, "rounds": records, "overhead_increments_kib": overhead,
              "instability_increments": instability, "total_overhead_kib": float(overhead.sum()),
              "total_instability": float(instability.sum())}
    if simulated_rewards:
        result["xi_matrix"] = xi.copy()
    return result


CASE = CalibrationCase(
    env_id=ENV_ID, learner="TD3", variance_key="gamma_seg", features=FEATURES,
    default_setup=DEFAULT_SETUP, load_parameters=load_parameters, run_blackbox=run_blackbox,
    wet_settings=wet_settings, collect_experiment=collect_experiment,
)
