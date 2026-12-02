"""Shared DQN training, checkpoint evaluation and confidence intervals for LunarLander."""

from contextlib import ExitStack, closing
from copy import deepcopy
import json
import math
from pathlib import Path
import pickle
import random
import sys
from tempfile import TemporaryDirectory

import gymnasium as gym
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

LANDER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LANDER_DIR / "cleanrl"))
from cleanrl.dqn import QNetwork, linear_schedule
from cleanrl_utils.buffers import ReplayBuffer
from landing_pad import AdjustableLandingPad, validate_inter_flag_distance

ENV_ID = "LunarLander-v3"
CONFIDENCE_LEVEL = 0.90
BOOTSTRAP_RESAMPLES = 5000


def validate_dqn_settings(dqn):
    for key in ("buffer_size", "batch_size", "train_every", "updates_per_batch",
                "target_interval", "exploration_decay_steps", "warmup_steps"):
        minimum = 0 if key == "warmup_steps" else 1
        if type(dqn[key]) is not int or dqn[key] < minimum:
            raise ValueError(f"{key} must be an integer greater than or equal to {minimum}.")
    for key in ("learning_rate", "discount", "start_epsilon", "end_epsilon"):
        if type(dqn[key]) not in (int, float) or not math.isfinite(dqn[key]):
            raise ValueError(f"{key} must be a finite number.")
    if dqn["learning_rate"] <= 0 or not 0 <= dqn["discount"] <= 1:
        raise ValueError("Use a positive DQN learning rate and a discount in [0, 1].")
    if not 0 <= dqn["end_epsilon"] <= dqn["start_epsilon"] <= 1:
        raise ValueError("Exploration probabilities must satisfy 0 <= end_epsilon <= start_epsilon <= 1.")


def load_setup(path, *, vary_gamma=False):
    with path.open(encoding="utf-8") as file:
        setup = json.load(file)
    counts = [setup["n_agents"]] if vary_gamma else setup["agent_counts"]
    variances = setup["gamma_flag_values"] if vary_gamma else [setup["gamma_flag"]]
    if not isinstance(counts, list) or not counts or any(type(k) is not int or k < 1 for k in counts):
        raise ValueError("Agent counts must be positive integers, with at least one count.")
    if len(set(counts)) != len(counts):
        raise ValueError("Each group size in agent_counts must be distinct.")

    if not isinstance(variances, list) or not variances:
        raise ValueError("Provide at least one gamma_flag variance.")
    for variance in variances:
        if type(variance) not in (int, float) or not math.isfinite(variance) or variance < 0:
            raise ValueError("Each gamma_flag variance must be a finite, nonnegative number.")
    if len(set(variances)) != len(variances):
        raise ValueError("Each value in gamma_flag_values must be distinct.")

    for key, minimum in (("n_episodes", 0), ("seed", 0), ("episodes_per_round", 1), ("n_repetitions", 1)):
        if type(setup[key]) is not int or setup[key] < minimum:
            raise ValueError(f"{key} must be an integer greater than or equal to {minimum}.")
    mean = setup["mean_flag_distance"]
    if type(mean) not in (int, float) or not 0 < mean <= 100:
        raise ValueError("The mean inter-flag distance must be in (0, 100].")
    validate_dqn_settings(setup["dqn"])
    return setup


def sample_widths(rng, count, mean, variance):
    """Sample percentages, redrawing Gamma proposals beyond the screen edges."""
    if variance == 0:
        return [float(mean)] * count
    shape, scale = mean**2 / variance, variance / mean
    if not math.isfinite(shape) or not math.isfinite(scale) or min(shape, scale) <= 0:
        raise ValueError("The configured Gamma shape and scale must be positive and finite.")
    widths = []
    while len(widths) < count:
        width = rng.gamma(shape, scale)
        if width <= 100:
            widths.append(validate_inter_flag_distance(width))
    return widths


def make_lander(width):
    return AdjustableLandingPad(gym.make(ENV_ID, continuous=False), width)


def make_training_env(width):
    return gym.vector.SyncVectorEnv(
        [lambda: make_lander(width)], autoreset_mode=gym.vector.AutoresetMode.DISABLED
    )


class DQNTrainer:
    """The notebook's local DQN update, with a private replay buffer and random streams."""

    def __init__(self, env, initial_policy, seed, settings):
        self.env = env
        self.seed = seed
        self.settings = settings
        self.steps = 0
        self.observation = None
        self.episode_return = 0.0
        self.next_reset_seed = seed
        self.exploration_rng = random.Random(seed)
        self.replay_rng = np.random.RandomState(seed)
        env.single_action_space.seed(seed)
        self.online = deepcopy(initial_policy).train()
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=settings["learning_rate"])
        self.replay = ReplayBuffer(
            settings["buffer_size"], env.single_observation_space, env.single_action_space,
            device="cpu", handle_timeout_termination=False,
        )

    def update_q_network(self):
        indices = self.replay_rng.randint(self.replay.size(), size=self.settings["batch_size"])
        batch = self.replay._get_samples(indices)
        with torch.no_grad():
            next_q = self.target(batch.next_observations).amax(dim=1)
            target = batch.rewards.flatten() + self.settings["discount"] * (1 - batch.dones.flatten()) * next_q
        chosen_q = self.online(batch.observations).gather(1, batch.actions).squeeze(1)
        loss = F.mse_loss(chosen_q, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

    def train_step(self):
        """Advance one Gym step. Pausing between calls preserves an unfinished flight."""
        if self.observation is None:
            self.observation, _ = self.env.reset(seed=self.next_reset_seed)
            self.next_reset_seed = None
        obs = self.observation
        settings = self.settings
        epsilon = linear_schedule(
            settings["start_epsilon"], settings["end_epsilon"], settings["exploration_decay_steps"], self.steps
        )
        if self.exploration_rng.random() < epsilon:
            action = np.array([self.env.single_action_space.sample()])
        else:
            with torch.no_grad():
                action = self.online(torch.from_numpy(obs)).argmax(dim=1).numpy()
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        # Time limits end an episode but still bootstrap from its final observation.
        self.replay.add(obs, next_obs, action, reward, terminated, [info])
        self.steps += 1
        self.episode_return += float(reward[0])
        if self.steps >= settings["warmup_steps"]:
            if self.steps % settings["train_every"] == 0:
                for _ in range(settings["updates_per_batch"]):
                    self.update_q_network()
            if self.steps % settings["target_interval"] == 0:
                self.target.load_state_dict(self.online.state_dict())
        self.observation = next_obs
        if terminated[0] or truncated[0]:
            total = self.episode_return
            self.observation = None
            self.episode_return = 0.0
            return total
        return None

    def train_episode(self):
        """Train to the next termination or time limit and return the full episode return."""
        while (total := self.train_step()) is None:
            pass
        return total


@torch.no_grad()
def group_weights(clients, count):
    states = [client.online.state_dict() for client in clients[:count]]
    if count == 1:
        return states[0]
    return {key: torch.stack([state[key] for state in states]).mean(dim=0) for key in states[0]}


@torch.inference_mode()
def test_checkpoint(policy, env, seeds, progress):
    episode_returns = []
    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            action = policy(torch.from_numpy(observation)).argmax().item()
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        episode_returns.append(total)
        progress.update(1)
    # Store portable NumPy copies. torch.as_tensor restores each weight for load_state_dict.
    weights = {key: value.cpu().numpy().copy() for key, value in policy.state_dict().items()}
    return {"state_dict": weights, "episode_returns": np.asarray(episode_returns)}


def run_repetition(setup, repetition_index, checkpoint_episodes):
    counts = setup["agent_counts"]
    n_clients = max(counts)
    budget = setup["n_episodes"]
    round_length = setup["episodes_per_round"]
    n_rounds = len(checkpoint_episodes) - 1
    seed = setup["seed"] + repetition_index
    init_seq, clients_seq, widths_seq, test_width_seq, test_seq = np.random.SeedSequence(seed).spawn(5)
    model_seed = int(init_seq.generate_state(1)[0])
    client_seeds = [int(seq.generate_state(1)[0]) for seq in clients_seq.spawn(n_clients)]
    mean, variance = setup["mean_flag_distance"], setup["gamma_flag"]
    widths = sample_widths(np.random.default_rng(widths_seq), n_clients, mean, variance)
    test_width = sample_widths(np.random.default_rng(test_width_seq), 1, mean, variance)[0]
    test_seeds = test_seq.generate_state(round_length).tolist()
    label = f"Repetition {repetition_index + 1}/{setup['n_repetitions']} | gamma_flag = {variance:g}"
    print(f"{label} | seed {seed} | test width {test_width:.2f}% | client widths "
          + ", ".join(f"{width:.2f}%" for width in widths), flush=True)

    # Round zero has one common initial policy, so it needs just one set of flights.
    total = n_clients * budget + round_length * (1 + n_rounds * len(counts))
    with ExitStack() as resources:
        envs = [resources.enter_context(closing(make_training_env(w))) for w in widths]
        test_env = resources.enter_context(closing(make_lander(test_width)))
        torch.manual_seed(model_seed)
        test_policy = QNetwork(envs[0])
        clients = [
            DQNTrainer(env, test_policy, client_seed, setup["dqn"])
            for env, client_seed in zip(envs, client_seeds, strict=True)
        ]
        test_policy.eval().requires_grad_(False)
        progress = resources.enter_context(tqdm(total=total, desc=label, unit="ep", file=sys.stdout,
                                              dynamic_ncols=True, ascii=True, miniters=1))
        progress.set_postfix_str("round 0, testing common initial model")
        initial = test_checkpoint(test_policy, test_env, test_seeds, progress)
        history = [{k: initial for k in counts}]
        for round_id, start in enumerate(range(0, budget, round_length), start=1):
            block_size = min(round_length, budget - start)
            stage = f"round {round_id}/{n_rounds}" if block_size == round_length else "final local episodes"
            for index, client in enumerate(clients, start=1):
                progress.set_postfix_str(f"{stage}, training agent {index}/{n_clients}")
                for _ in range(block_size):
                    client.train_episode()
                    progress.update(1)
            if block_size < round_length:
                break
            checkpoint = {}
            for k in counts:
                progress.set_postfix_str(f"{stage}, testing group of {k}")
                test_policy.load_state_dict(group_weights(clients, k))
                checkpoint[k] = test_checkpoint(test_policy, test_env, test_seeds, progress)
            history.append(checkpoint)

    return {
        "seed": seed, "model_seed": model_seed, "client_seeds": client_seeds,
        "client_flag_distances": widths, "test_flag_distance": test_width,
        "test_episode_seeds": test_seeds, "checkpoints": history,
    }


def summarize_returns(runs, counts, seed):
    """Compute pointwise intervals for mean episode returns by resampling whole runs."""
    n_runs = len(runs)
    weights = None
    if n_runs > 1:
        # Use the same resampled repetitions for every group and every episode.
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(5,)))
        weights = rng.multinomial(n_runs, np.full(n_runs, 1 / n_runs), size=BOOTSTRAP_RESAMPLES) / n_runs
    tail = (1 - CONFIDENCE_LEVEL) / 2
    curves = {}
    for k in counts:
        samples = np.stack([
            np.concatenate([point[k]["episode_returns"] for point in run["checkpoints"]])
            for run in runs
        ])
        lower = upper = None
        if weights is not None:
            lower, upper = np.quantile(weights @ samples, [tail, 1 - tail], axis=0)
        curves[k] = {"mean": samples.mean(axis=0), "ci_lower": lower, "ci_upper": upper}
    return curves


def prepare_experiment(setup, counts):
    """Record the common episode schedule and the settings used to compare checkpoints."""
    torch.set_num_threads(1)
    budget, interval = setup["n_episodes"], setup["episodes_per_round"]
    checkpoints = list(range(0, budget + 1, interval))
    print(f"Training {max(counts)} agents per pool for {budget} episodes each. "
          f"Testing group sizes {counts} at initialization and every {interval} completed episodes.", flush=True)
    if budget % interval:
        print(f"The final {budget % interval} local episodes follow the last scheduled test "
              f"at {checkpoints[-1]} training episodes per agent.", flush=True)
    if setup["n_repetitions"] == 1:
        print("One repetition selected. Confidence bands require at least two repetitions.", flush=True)
    return {
        "setup": setup, "env_id": ENV_ID,
        "group_agent_ids": {k: list(range(1, k + 1)) for k in counts},
        "checkpoint_episodes_per_agent": checkpoints,
        "test_episode": np.arange(1, 1 + len(checkpoints) * interval),
        "confidence_level": CONFIDENCE_LEVEL, "ci_method": "pointwise percentile bootstrap over repetitions",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES if setup["n_repetitions"] > 1 else 0,
    }


def run_condition(setup, counts, variance, checkpoints):
    """Train new local models at one variance, then summarize their test returns."""
    condition = dict(setup, agent_counts=counts, gamma_flag=variance)
    runs = [run_repetition(condition, i, checkpoints) for i in range(setup["n_repetitions"])]
    if len(runs) > 1:
        print(f"Computing pointwise 90% confidence intervals across {len(runs)} repetitions.", flush=True)
    return runs, summarize_returns(runs, counts, setup["seed"])


def save_figure(result, path):
    setup = result["setup"]
    n_runs = setup["n_repetitions"]
    figure = Figure(figsize=(11, 5), layout="constrained")
    ax = figure.subplots()
    episodes = result["test_episode"]
    if result.get("sweep_parameter") == "gamma_flag":
        labels = {v: f"gamma_flag = {v:g}" for v in result["curves"]}
        fixed_setting = f"{setup['n_agents']} agents"
    else:
        labels = {k: "1 agent (standalone)" if k == 1 else f"{k} agents" for k in result["curves"]}
        fixed_setting = f"gamma_flag = {setup['gamma_flag']:g}"
    for value, curve in result["curves"].items():
        line, = ax.plot(episodes, curve["mean"], label=labels[value], linewidth=1.1, marker=".", markersize=2.5)
        if curve["ci_lower"] is not None:
            ax.fill_between(episodes, curve["ci_lower"], curve["ci_upper"], color=line.get_color(),
                            alpha=0.15, linewidth=0)
    detail = "1 repetition" if n_runs == 1 else f"{n_runs} repetitions, pointwise 90% CIs"
    ax.set(title=f"LunarLander-v3 episode returns ({detail}, {fixed_setting})",
           xlabel="Test episode", ylabel="Cumulative reward per test episode", xlim=(0.5, len(episodes) + 0.5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    figure.savefig(path, dpi=180)


def save_results(result, results_path):
    figure_path = results_path.with_suffix(".png")
    with TemporaryDirectory(dir=results_path.parent) as temp:
        data_file = Path(temp) / results_path.name
        with data_file.open("wb") as file:
            pickle.dump(result, file, protocol=pickle.HIGHEST_PROTOCOL)
        data_file.replace(results_path)
        print(f"Saved results to {results_path}", flush=True)
        figure_file = Path(temp) / figure_path.name
        save_figure(result, figure_file)
        figure_file.replace(figure_path)
    print(f"Saved figure to {figure_path}", flush=True)
