"""Shared Walker geometry, TD3 training and checkpoint comparisons for the two sweeps."""

from contextlib import ExitStack, closing
from dataclasses import replace
import json
from numbers import Real
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from types import FunctionType

import gymnasium as gym
from gymnasium.envs.box2d import bipedal_walker as walker
from gymnasium.utils import EzPickle
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.type_aliases import RolloutReturn
import torch
from tqdm import tqdm

from walker_parameters import ENV_ID, finite_number, sample_segment_lengths, validate_td3_settings

ENV_KWARGS = {"hardcore": False, "render_mode": None}
CONFIDENCE_LEVEL = 0.90
BOOTSTRAP_RESAMPLES = 5000


def load_common_setup(path):
    with path.open(encoding="utf-8") as file:
        setup = json.load(file)
    for key, minimum in (("episodes_per_round", 1), ("n_repetitions", 1), ("n_episodes", 0), ("seed", 0)):
        value = setup.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer greater than or equal to {minimum}.")
    mean = setup["mean_segment_length"]
    if not finite_number(mean) or mean <= 0:
        raise ValueError("mean_segment_length must be a finite positive length in pixels.")
    validate_td3_settings(setup["td3"])
    return setup


def resized_leg_fixture(template, half_height):
    half_width = max(x for x, _ in template.shape.vertices)
    return walker.fixtureDef(
        shape=walker.polygonShape(box=(half_width, float(half_height))),
        density=template.density, friction=template.friction, restitution=template.restitution,
        filter=template.filter, isSensor=template.isSensor,
    )


class AdjustableWalker(walker.BipedalWalker):
    def __init__(self, *, leg_segment_length, render_mode=None, hardcore=False):
        if (isinstance(leg_segment_length, bool) or not isinstance(leg_segment_length, Real)
                or not 0 < leg_segment_length <= sys.float_info.max):
            raise ValueError("LEG_SEGMENT_LENGTH must be a finite, positive number of pixels.")
        pixels = float(leg_segment_length)
        height = pixels / walker.SCALE
        # Box2D stores its shape vertices and spawn coordinates as single-precision values.
        with np.errstate(over="ignore", under="ignore"):
            half_height = np.float32(height / 2)
            spawn_height = np.float32(walker.TERRAIN_HEIGHT + 2 * height)
        if half_height == 0 or not np.isfinite(spawn_height):
            raise ValueError("LEG_SEGMENT_LENGTH is outside Box2D's coordinate range.")

        super().__init__(render_mode=render_mode, hardcore=hardcore)
        EzPickle.__init__(self, leg_segment_length=pixels, render_mode=render_mode, hardcore=hardcore)
        self.leg_segment_length = pixels
        stock_reset = walker.BipedalWalker.reset
        self._reset_walker = stock_reset
        if height != walker.LEG_H:
            # Gymnasium 1.3 builds the bodies and joints inside reset using these three
            # globals. Give that same method private geometry for this walker instance.
            geometry = dict(
                stock_reset.__globals__, LEG_H=height,
                LEG_FD=resized_leg_fixture(walker.LEG_FD, half_height),
                LOWER_FD=resized_leg_fixture(walker.LOWER_FD, half_height),
            )
            self._reset_walker = FunctionType(
                stock_reset.__code__, geometry, stock_reset.__name__,
                stock_reset.__defaults__, stock_reset.__closure__,
            )
            self._reset_walker.__kwdefaults__ = stock_reset.__kwdefaults__

    def reset(self, *, seed=None, options=None):
        return self._reset_walker(self, seed=seed, options=options)


def make_walker(leg_segment_length):
    spec = replace(gym.spec(ENV_ID), entry_point=AdjustableWalker)
    return gym.make(spec, leg_segment_length=leg_segment_length, **ENV_KWARGS)


class EpisodeBlockTD3(TD3):
    """Resume local TD3 training for an exact number of complete episodes."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._episode_limit = None
        # SB3 uses global NumPy and torch CPU RNGs for replay, exploration and target noise.
        # Save each learner's streams after seeded initialization, then resume them by block.
        self._numpy_state = np.random.get_state()
        self._torch_state = torch.get_rng_state()

    def collect_rollouts(self, *args, **kwargs):
        # Stop before the next rollout so SB3 stores and trains on the last transition.
        if self._episode_limit is not None and self._episode_num >= self._episode_limit:
            return RolloutReturn(episode_timesteps=0, n_episodes=0, continue_training=False)
        return super().collect_rollouts(*args, **kwargs)

    def learn_block(self, episodes, max_episode_steps, label, progress):
        target = self._episode_num + episodes
        progress.set_postfix_str(label)

        def report_episode(local_vars, global_vars):
            episode = local_vars["infos"][0].get("episode")
            if episode is not None:
                progress.set_postfix_str(f"{label} | return {episode['r']:.1f}", refresh=False)
                progress.update(1)
            return True

        outer_numpy = np.random.get_state()
        with torch.random.fork_rng(devices=[]):
            np.random.set_state(self._numpy_state)
            torch.set_rng_state(self._torch_state)
            self._episode_limit = target
            try:
                self.learn(total_timesteps=episodes * max_episode_steps, callback=report_episode,
                           reset_num_timesteps=False)
            finally:
                self._numpy_state = np.random.get_state()
                self._torch_state = torch.get_rng_state()
                np.random.set_state(outer_numpy)
                self._episode_limit = None
        if self._episode_num != target:
            raise RuntimeError(f"{label} reached episode {self._episode_num}, expected {target}.")


def make_training_env(length, seed):
    return make_vec_env(make_walker, n_envs=1, seed=seed, env_kwargs={"leg_segment_length": length})


def make_learner(resources, length, seed, settings):
    env = resources.enter_context(closing(make_training_env(length, seed)))
    kwargs = settings.copy()
    layers = kwargs.pop("net_arch")
    noise_std = kwargs.pop("action_noise_std")
    shape = env.action_space.shape
    noise = NormalActionNoise(mean=np.zeros(shape), sigma=np.full(shape, noise_std))
    return EpisodeBlockTD3(
        policy="MlpPolicy", env=env, seed=seed, action_noise=noise, policy_kwargs={"net_arch": layers, "n_critics": 2},
        train_freq=(1, "step"), device="cpu", verbose=0, **kwargs,
    )


def initialize_clients(clients, model_seed):
    """Give all online and target networks the same weights while preserving each client's RNGs."""
    first = clients[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        template = first.policy_class(first.observation_space, first.action_space, first.lr_schedule,
                                      **first.policy_kwargs)
    weights = template.state_dict()
    for client in clients:
        client.policy.load_state_dict(weights)
    return template.actor.eval().requires_grad_(False)


def mean_weights(networks):
    states = [network.state_dict() for network in networks]
    if len(states) == 1:
        return states[0]
    return {name: torch.stack([state[name] for state in states]).mean(dim=0) for name in states[0]}


@torch.inference_mode()
def test_checkpoint(clients, test_actor, test_env, test_seeds, progress):
    actor_weights = mean_weights([client.actor for client in clients])
    critic_weights = mean_weights([client.critic for client in clients])
    test_actor.load_state_dict(actor_weights)
    returns = []
    for seed in test_seeds:
        observation, _ = test_env.reset(seed=seed)
        total = 0.0
        while True:
            action, _ = test_actor.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = test_env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        returns.append(total)
        progress.update(1)

    # Portable snapshots of the inference actor and of both online Q-functions.
    return {
        "state_dict": {name: value.cpu().numpy().copy() for name, value in actor_weights.items()},
        "critic_state_dict": {name: value.cpu().numpy().copy() for name, value in critic_weights.items()},
        "episode_returns": np.asarray(returns, dtype=np.float64),
    }


def run_repetition(setup, variance, repetition, *, agent_counts=None):
    """Train one pool and test the first k clients for each requested group size."""
    counts = [setup["n_agents"]] if agent_counts is None else agent_counts
    n_agents, budget = max(counts), setup["n_episodes"]
    interval, mean = setup["episodes_per_round"], setup["mean_segment_length"]
    full_rounds = budget // interval
    seed = setup["seed"] + repetition
    init_seq, training_seq, lengths_seq, test_length_seq, terrain_seq = np.random.SeedSequence(seed).spawn(5)
    model_seed = int(init_seq.generate_state(1)[0])
    client_seeds = [int(seq.generate_state(1)[0]) for seq in training_seq.spawn(n_agents)]
    lengths = sample_segment_lengths(np.random.default_rng(lengths_seq), n_agents, mean, variance)
    test_length = sample_segment_lengths(np.random.default_rng(test_length_seq), 1, mean, variance)[0]
    test_seeds = terrain_seq.generate_state(interval).tolist()
    label = f"gamma_seg={variance:g} | repetition {repetition + 1}/{setup['n_repetitions']}"
    print(f"{label} | seed {seed} | held-out walker {test_length:.2f} px | client lengths (px) "
          + ", ".join(f"{length:.2f}" for length in lengths), flush=True)

    max_steps = gym.spec(ENV_ID).max_episode_steps
    total = n_agents * budget + (1 + full_rounds * len(counts)) * interval
    with ExitStack() as resources:
        clients = [make_learner(resources, length, client_seed, setup["td3"])
                   for length, client_seed in zip(lengths, client_seeds, strict=True)]
        test_env = resources.enter_context(closing(make_walker(test_length)))
        test_actor = initialize_clients(clients, model_seed)
        progress = resources.enter_context(tqdm(total=total, desc=label, unit="ep", file=sys.stdout,
                                               ascii=True, dynamic_ncols=True, miniters=1))
        progress.set_postfix_str("round 0 | testing shared initial actor")
        # All initial weights are identical. One copy preserves those exact values.
        initial = test_checkpoint(clients[:1], test_actor, test_env, test_seeds, progress)
        history = [{count: initial for count in counts}]
        for round_id, start in enumerate(range(0, budget, interval), start=1):
            block = min(interval, budget - start)
            stage = f"round {round_id}/{full_rounds}" if block == interval else "final local episodes"
            for i, client in enumerate(clients, start=1):
                client.learn_block(block, max_steps, f"{stage} | training agent {i}/{n_agents}", progress)
            if block == interval:
                checkpoint = {}
                for count in counts:
                    progress.set_postfix_str(f"{stage} | testing group of {count}")
                    checkpoint[count] = test_checkpoint(clients[:count], test_actor, test_env, test_seeds, progress)
                history.append(checkpoint)
        env_steps = [client.num_timesteps for client in clients]

    return {
        "seed": seed, "model_seed": model_seed, "client_seeds": client_seeds,
        "client_segment_lengths": lengths, "test_segment_length": test_length,
        "test_episode_seeds": test_seeds, "client_env_steps": env_steps, "checkpoints": history,
    }


def summarize_returns(runs, n_agents, seed):
    samples = np.stack([
        np.concatenate([checkpoint[n_agents]["episode_returns"] for checkpoint in run["checkpoints"]])
        for run in runs
    ])
    lower = upper = None
    if len(runs) > 1:
        # Each bootstrap sample resamples entire repetitions, preserving correlations across episodes.
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(5,)))
        count = len(runs)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAP_RESAMPLES) / count
        tail = (1 - CONFIDENCE_LEVEL) / 2
        lower, upper = np.quantile(weights @ samples, [tail, 1 - tail], axis=0)
    return {"mean": samples.mean(axis=0), "ci_lower": lower, "ci_upper": upper}


def prepare_experiment(setup, counts, sweep_parameter):
    torch.set_num_threads(1)
    budget, interval = setup["n_episodes"], setup["episodes_per_round"]
    repetitions = setup["n_repetitions"]
    checkpoints = list(range(0, budget + 1, interval))
    print(f"Training {max(counts)} TD3 agents for {budget} episodes each | testing groups {counts} "
          f"at round 0 and every {interval} episodes | {repetitions} repetition(s).", flush=True)
    if budget % interval:
        print(f"The last {budget % interval} local episodes follow the final checkpoint "
              f"at {checkpoints[-1]} episodes per agent.", flush=True)
    return {
        "setup": setup, "env_id": ENV_ID, "sweep_parameter": sweep_parameter,
        "aggregation": "Equal-weight checkpoint average for evaluation. Clients continue local training.",
        "group_agent_ids": {count: list(range(1, count + 1)) for count in counts},
        "checkpoint_episodes_per_agent": checkpoints,
        "test_episode": np.arange(1, 1 + len(checkpoints) * interval),
        "confidence_level": CONFIDENCE_LEVEL, "ci_method": "pointwise percentile bootstrap over repetitions",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES if repetitions > 1 else 0,
        "curves": {},
    }


def save_figure(result, path):
    setup = result["setup"]
    count = setup["n_repetitions"]
    episodes = result["test_episode"]
    figure = Figure(figsize=(11, 5), layout="constrained")
    ax = figure.subplots()
    detail = "1 repetition" if count == 1 else f"{count} repetitions"
    if count > 2:
        detail += ", pointwise 90% CIs"
    if result.get("sweep_parameter") == "agent_counts":
        title = f"BipedalWalker-v3 number of agents (gamma_seg = {setup['gamma_seg']:g} px², {detail})"
        labels = {k: "1 agent (standalone)" if k == 1 else f"{k} agents" for k in result["curves"]}
    else:
        title = f"BipedalWalker-v3 leg-segment variance ({setup['n_agents']} agents, {detail})"
        labels = {v: f"gamma_seg = {v:g} px²" for v in result["curves"]}

    for value, curve in result["curves"].items():
        line, = ax.plot(episodes, curve["mean"], label=labels[value],
                        linewidth=1.1, marker=".", markersize=2.5)
        if count > 2:
            ax.fill_between(episodes, curve["ci_lower"], curve["ci_upper"], color=line.get_color(),
                            alpha=0.17, linewidth=0)
    ax.set(title=title,
           xlabel="Evaluation episode", ylabel="Cumulative reward per episode",
           xlim=(0.5, len(episodes) + 0.5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    figure.savefig(path, dpi=180)


def save_results(result, path):
    figure_path = path.with_suffix(".png")
    with TemporaryDirectory(dir=path.parent) as tmp:
        data_file = Path(tmp) / path.name
        with data_file.open("wb") as file:
            pickle.dump(result, file, protocol=pickle.HIGHEST_PROTOCOL)
        data_file.replace(path)
        print(f"Saved results to {path}", flush=True)
        image_file = Path(tmp) / figure_path.name
        save_figure(result, image_file)
        image_file.replace(figure_path)
    print(f"Saved figure to {figure_path}", flush=True)
