"""Advance one continuously active Walker federation with an adaptive margin at each exchange."""

from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
import random

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from box2d_calibration.diffusions import reward_process_class
from box2d_calibration.protocol import Exchange, exchange_candidates
from walker_calibration import ENV_ID, aggregate, pool_inputs, receive, train_round, training_pool, upload_size_kib


def measure_upload(simulation):
    """Measure the actor and both online critics with the configured architecture."""
    from walker_td3_experiment import make_learner

    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with ExitStack() as stack, torch.random.fork_rng(devices=[]):
            settings = dict(simulation["td3"], buffer_size=1)
            client = make_learner(stack, simulation["mean_segment_length"], 0, settings)
            return upload_size_kib(client)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


class WalkerActionHistory(gym.Wrapper):
    """Reconstruct the native Box2D world after an interruption without running TD3 again."""

    def __init__(self, env):
        super().__init__(env)
        self.first_reset = None
        self.episodes = []
        self.actions = []

    def reset(self, *, seed=None, options=None):
        if self.first_reset is None:
            self.first_reset = {
                "seed": seed, "options": deepcopy(options),
                "rng": deepcopy(self.unwrapped.np_random.bit_generator.state) if seed is None else None,
            }
        elif self.actions:
            # SB3 automatically resets once after each whole episode.
            self.episodes.append(np.stack(self.actions))
            self.actions.clear()
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        transition = self.env.step(action)
        self.actions.append(action.copy())
        return transition

    def restore(self, vec, first_reset, episodes):
        # Gym reuses its Box2D world. Resetting from the last terrain RNG alone
        # can reproduce the first observation while changing subsequent steps.
        if first_reset["rng"] is not None:
            self.unwrapped.np_random.bit_generator.state = first_reset["rng"]
        vec._seeds[0] = first_reset["seed"]
        vec.set_options(first_reset["options"])
        observation = vec.reset()
        for actions in episodes:
            for index, action in enumerate(actions, 1):
                _, _, terminated, truncated, _ = self.env.step(action)
                if (terminated or truncated) != (index == len(actions)):
                    raise ValueError("The Walker checkpoint replay disagrees with a saved episode boundary")
            observation = vec.reset()
        self.episodes = episodes
        return observation


REPLAY_ARRAYS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")
LEARNER_FIELDS = ("num_timesteps", "_episode_num", "_n_updates", "_total_timesteps", "_num_timesteps_at_start",
                  "_current_progress_remaining", "_last_obs", "_last_original_obs", "_last_episode_starts", "_numpy_state", "_torch_state",
                  "ep_info_buffer", "ep_success_buffer")
MONITOR_FIELDS = ("episode_returns", "episode_lengths", "episode_times", "total_steps", "t_start")


def client_snapshot(client):
    monitor = client.get_env().envs[0]
    history = monitor.env
    if monitor.needs_reset or monitor.rewards or history.first_reset is None or history.actions:
        raise RuntimeError("Walker checkpoints require an episode boundary for every client")
    replay = client.replay_buffer
    used = replay.size()
    return {
        # TD3.get_parameters includes the online and target networks and both Adam optimizers.
        "parameters": client.get_parameters(), "learner": {k: getattr(client, k) for k in LEARNER_FIELDS},
        "replay_pos": replay.pos, "replay_full": replay.full,
        "replay": {name: getattr(replay, name)[:used] for name in REPLAY_ARRAYS},
        "monitor": {k: getattr(monitor, k) for k in MONITOR_FIELDS},
        "first_reset": history.first_reset, "episode_actions": history.episodes,
        "action_rng": client.action_space.np_random.bit_generator.state,
    }


def restore_client(client, state):
    vec = client.get_env()
    monitor = vec.envs[0]
    observation = monitor.env.restore(vec, state["first_reset"], state["episode_actions"])
    if not np.array_equal(observation, state["learner"]["_last_obs"]):
        raise ValueError("The checkpoint's next Walker terrain could not be reconstructed")
    for k, value in state["monitor"].items():
        setattr(monitor, k, value)
    client.set_parameters(state["parameters"])
    for k, value in state["learner"].items():
        setattr(client, k, value)
    replay = client.replay_buffer
    replay.pos, replay.full = state["replay_pos"], state["replay_full"]
    for name, array in state["replay"].items():
        getattr(replay, name)[:replay.size()] = array
    client.action_space.np_random.bit_generator.state = state["action_rng"]


class Federation:
    def __init__(self, simulation, size, sync_rng):
        self.simulation = simulation
        self.exchange = Exchange(simulation, simulation["n_agents"], size)
        self.sync_rng = sync_rng
        self.clients = []
        self.processes = []
        self.global_weights = None

    def step(self, round_number, margin, episode_progress=None):
        sim = self.simulation
        quota, count = sim["ROUND"], sim["n_agents"]
        if self.clients:
            bar = nullcontext(episode_progress) if episode_progress is not None else tqdm(disable=True)
            with bar as progress:
                paths, timing = train_round(self.clients, quota, round_number, progress)
        else:
            paths = [process.sample(quota) for process in self.processes]
            timing = {"time": round_number * quota, "episode_counts": [quota] * count}
        candidates = exchange_candidates(count, sim["gamma_sync"], self.sync_rng)
        outcome = self.exchange.step(round_number, margin, paths, candidates)
        if self.clients and outcome["contributors"]:
            self.global_weights = aggregate([self.clients[i] for i in outcome["contributors"]])
        for i in outcome["receivers"]:
            if self.clients:
                receive(self.clients[i], self.global_weights)
            else:
                self.processes[i].refresh(self.exchange.fitness, self.exchange.last_count)
        return dict(outcome, round=round_number, margin=float(margin), candidates=candidates,
                    timing=timing, episode_returns=np.asarray(paths, dtype=float))

    def snapshot(self):
        return {"exchange": self.exchange, "sync_rng": self.sync_rng, "processes": self.processes,
                "global_weights": self.global_weights, "clients": [client_snapshot(c) for c in self.clients]}

    def restore(self, state):
        self.exchange = state["exchange"]
        self.sync_rng = state["sync_rng"]
        self.processes = state["processes"]
        self.global_weights = state["global_weights"]
        for client, saved in zip(self.clients, state["clients"], strict=True):
            restore_client(client, saved)


@contextmanager
def open_federation(design, seed, snapshot=None):
    """Use the Walker black box's geometry, synchronization and reward seed streams."""
    sim = design["simulation"]
    count = sim["n_agents"]
    pool, sync, rewards = np.random.SeedSequence(seed).spawn(3)
    pool_seed = int(pool.generate_state(1)[0])
    size = design["model_size_kib"]
    federation = Federation(sim, size, np.random.default_rng(sync))
    with ExitStack() as stack:
        if design["synthetic_test"]:
            lengths, _, _ = pool_inputs(sim, count, pool_seed)
            if snapshot is None:
                xi = np.asarray(design["xi"][ENV_ID], dtype=float)
                process_type = reward_process_class(design["xi"])
                federation.processes = [process_type(xi, length, np.random.default_rng(stream))
                                        for length, stream in zip(lengths, rewards.spawn(count), strict=True)]
        else:
            federation.clients, lengths = stack.enter_context(training_pool(sim, count, pool_seed))
            if upload_size_kib(federation.clients[0]) != size:
                raise ValueError("The live TD3 payload differs from the size used for normalization")
            for client in federation.clients:
                monitor = client.get_env().envs[0]
                monitor.env = WalkerActionHistory(monitor.env)
        if snapshot is not None:
            if federation.clients:
                episodes = sum(len(saved["episode_actions"]) for saved in snapshot["clients"])
                tqdm.write(f"Restoring TD3 checkpoint and replaying saved Box2D actions from {episodes} walker episodes.")
            federation.restore(snapshot)
            del snapshot
        yield federation, lengths
