"""A live LunarLander federation with one selectable physical margin per exchange."""

from contextlib import ExitStack, closing, contextmanager

import numpy as np
import torch

from blackbox import LearningClock, aggregate, pool_inputs, train_round, training_pool
from box2d_calibration.diffusions import reward_process_class
from box2d_calibration.protocol import Exchange, exchange_candidates, model_size_kib

REPLAY_FIELDS = ("pos", "full", "observations", "next_observations", "actions", "rewards", "dones", "timeouts")


def dqn_upload_size(mean_width):
    """Measure the online network exchanged by the DQN federation, before any flight."""
    from lander_dqn_experiment import QNetwork, make_training_env

    with closing(make_training_env(mean_width)) as env, torch.random.fork_rng(devices=[]):
        return model_size_kib(QNetwork(env))


def client_snapshot(client):
    # train_round stops at terminal states. The next reset constructs a fresh
    # Box2D world from the saved terrain RNG, so no physics objects are pickled.
    if client.observation is not None or client.episode_return != 0:
        raise RuntimeError("DQN checkpoints require a completed episode for every agent")
    return {
        "online": client.online.state_dict(), "target": client.target.state_dict(),
        "optimizer": client.optimizer.state_dict(),
        "replay": {name: getattr(client.replay, name) for name in REPLAY_FIELDS},
        "steps": client.steps, "next_reset_seed": client.next_reset_seed,
        "exploration_rng": client.exploration_rng.getstate(), "replay_rng": client.replay_rng.get_state(),
        "action_rng": client.env.single_action_space.np_random.bit_generator.state,
        "terrain_rng": client.env.envs[0].unwrapped.np_random.bit_generator.state,
    }


def restore_client(client, state):
    client.online.load_state_dict(state["online"])
    client.target.load_state_dict(state["target"])
    client.optimizer.load_state_dict(state["optimizer"])
    for name, value in state["replay"].items():
        setattr(client.replay, name, value)
    client.steps = state["steps"]
    client.next_reset_seed = state["next_reset_seed"]
    client.exploration_rng.setstate(state["exploration_rng"])
    client.replay_rng.set_state(state["replay_rng"])
    client.env.single_action_space.np_random.bit_generator.state = state["action_rng"]
    client.env.envs[0].unwrapped.np_random.bit_generator.state = state["terrain_rng"]


class Federation:
    """Keep clients, clocks, reward processes and the last server model across rounds."""

    def __init__(self, simulation, size, sync_rng):
        self.simulation = simulation
        self.exchange = Exchange(simulation, simulation["n_agents"], size)
        self.sync_rng = sync_rng
        self.clients = []
        self.clocks = []
        self.processes = []
        self.global_weights = None

    def step(self, round_number, margin, episode_progress=None):
        sim = self.simulation
        quota = sim["ROUND"]
        if self.clients:
            paths, timing = train_round(self.clients, self.clocks, quota, episode_progress)
        else:
            paths = [process.sample(quota) for process in self.processes]
            timing = {"episode_counts": [quota] * sim["n_agents"]}
        candidates = exchange_candidates(sim["n_agents"], sim["gamma_sync"], self.sync_rng)
        outcome = self.exchange.step(round_number, margin, paths, candidates)
        if self.clients and outcome["contributors"]:
            self.global_weights = aggregate([self.clients[i] for i in outcome["contributors"]])
        for i in outcome["receivers"]:
            if self.clients:
                self.clients[i].online.load_state_dict(self.global_weights)
            else:
                self.processes[i].refresh(self.exchange.fitness, self.exchange.last_count)
        return dict(outcome, round=round_number, margin=float(margin), candidates=candidates,
                    timing=timing, episode_returns=np.asarray(paths, dtype=float))

    def snapshot(self):
        return {"exchange": self.exchange, "sync_rng": self.sync_rng, "clocks": self.clocks,
                "processes": self.processes, "global_weights": self.global_weights,
                "clients": [client_snapshot(client) for client in self.clients]}

    def restore(self, state):
        self.exchange = state["exchange"]
        self.sync_rng = state["sync_rng"]
        self.clocks = state["clocks"]
        self.processes = state["processes"]
        self.global_weights = state["global_weights"]
        for client, saved in zip(self.clients, state["clients"], strict=True):
            restore_client(client, saved)


@contextmanager
def open_federation(design, seed, snapshot=None):
    """Use the same four RNG streams and initialization as LunarLander run_blackbox."""
    sim = design["simulation"]
    count = sim["n_agents"]
    pool, clocks, sync, rewards = np.random.SeedSequence(seed).spawn(4)
    pool_seed = int(pool.generate_state(1)[0])
    size = design["model_size_kib"]
    federation = Federation(sim, size, np.random.default_rng(sync))
    with ExitStack() as stack:
        if design["synthetic_test"]:
            widths, _, _ = pool_inputs(sim, count, pool_seed)
            if snapshot is None:
                matrix = np.asarray(design["xi"]["LunarLander-v3"], dtype=float)
                process_type = reward_process_class(design["xi"])
                federation.processes = [process_type(matrix, width, np.random.default_rng(stream))
                                        for width, stream in zip(widths, rewards.spawn(count), strict=True)]
        else:
            federation.clients, widths = stack.enter_context(training_pool(sim, count, pool_seed))
            if model_size_kib(federation.clients[0].online) != size:
                raise ValueError("The live DQN payload differs from the size used for normalization")
            if snapshot is None:
                federation.clocks = [LearningClock(sim, np.random.default_rng(stream))
                                     for stream in clocks.spawn(count)]
        if snapshot is not None:
            federation.restore(snapshot)
        yield federation, widths
