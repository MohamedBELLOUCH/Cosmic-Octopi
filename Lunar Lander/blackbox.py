"""LunarLander Selective Pressure Allocation with measured or calibrated rewards.

Run this file for a measured DQN trajectory. Import run_blackbox to supply a
different horizon or one fitness margin per round. Its simulated_rewards mode
generates OU returns and can reuse the timing of a measured run for comparison.
All durations are in simulated time units.
"""

import argparse
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from box2d_calibration.diffusions import reward_process_class
from box2d_calibration.protocol import Exchange, OU_NAMES, exchange_candidates, model_size_kib, save_result

DEFAULT_SETUP = HERE / "simulation parameters.json"


def load_parameters(path=DEFAULT_SETUP):
    setup = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("gamma_learn", "gamma_step", "temperature", "scaling_constant"):
        if not math.isfinite(setup[key]) or setup[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("gamma_break", "gamma_flag"):
        if not math.isfinite(setup[key]) or setup[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not 0 <= setup["gamma_sync"] <= 1 or not 0 < setup["mean_flag_distance"] <= 100:
        raise ValueError("Use gamma_sync in [0, 1] and mean_flag_distance in (0, 100]")
    if not math.isfinite(setup["fitness_margin"]):
        raise ValueError("fitness_margin must be finite")
    for key in ("ROUND", "horizon", "n_agents"):
        if type(setup[key]) is not int or setup[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(setup["seed"]) is not int or setup["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    return setup


def pool_inputs(setup, count, seed):
    from lander_dqn_experiment import sample_widths
    width_seq, network_seq, client_seq = np.random.SeedSequence(seed).spawn(3)
    widths = sample_widths(np.random.default_rng(width_seq), count,
                           setup["mean_flag_distance"], setup["gamma_flag"])
    return widths, network_seq, client_seq


@contextmanager
def training_pool(setup, count, seed):
    from lander_dqn_experiment import DQNTrainer, QNetwork, make_training_env, validate_dqn_settings

    validate_dqn_settings(setup["dqn"])
    widths, network_seq, client_seq = pool_inputs(setup, count, seed)
    with ExitStack() as stack:
        envs = [stack.enter_context(closing(make_training_env(width))) for width in widths]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(network_seq.generate_state(1)[0]))
            initial = QNetwork(envs[0])
        clients = [DQNTrainer(env, initial, int(seq.generate_state(1)[0]), setup["dqn"])
                   for env, seq in zip(envs, client_seq.spawn(count), strict=True)]
        yield clients, widths


def aggregate(clients):
    """Use the LunarLander notebook's equal-client average of online Q-networks."""
    from lander_dqn_experiment import group_weights

    # A singleton's state_dict aliases its live parameters in group_weights.
    return deepcopy(group_weights(clients, len(clients)))


class LearningClock:
    """Independent alternating exponential learning/break periods, initially active."""

    def __init__(self, setup, rng):
        self.rng = rng
        self.learn = setup["gamma_learn"]
        self.rest = setup["gamma_break"]
        self.step = setup["gamma_step"]
        self.start = 0.0
        self._start_period()

    def _start_period(self):
        duration = self.rng.exponential(self.learn)
        self.end = self.start + duration
        self.capacity = math.floor(duration / self.step)
        self.used = 0

    def _next_period(self):
        self.start = self.end + self.rng.exponential(self.rest)
        self._start_period()

    def next_step(self):
        while self.used == self.capacity:
            self._next_period()
        self.used += 1
        return self.start + self.used * self.step

    def pause(self, duration):
        """Waiting at the barrier suspends the learning clock and its unused step slots."""
        self.start += duration
        self.end += duration


def train_round(clients, clocks, quota, episode_progress=None):
    """Each agent stops at its quota of real episode ends. The last arrival sets the barrier."""
    paths, steps, arrivals = [], [], []
    for client, clock in zip(clients, clocks, strict=True):
        completed = []
        start_steps = client.steps
        while len(completed) < quota:
            instant = clock.next_step()
            value = client.train_step()
            if value is not None:
                completed.append(value)
                if episode_progress is not None:
                    episode_progress.update()
        paths.append(completed)
        steps.append(client.steps - start_steps)
        arrivals.append(instant)
    boundary = max(arrivals)
    for clock, arrival in zip(clocks, arrivals, strict=True):
        clock.pause(boundary - arrival)
    timing = {"time": boundary, "arrival_times": arrivals,
              "steps": steps, "episode_counts": [len(path) for path in paths]}
    return paths, timing


def run_blackbox(setup, horizon=None, fitness_margins=None, *, seed=None, simulated_rewards=False,
                 timing=None, xi=None, progress=True):
    """Return one increment per scheduled round, the totals, the reward paths and the timing.

    Pass the saved Xi JSON object for a standalone white box. The episode barrier
    and synchronization probability completely specify its exchange schedule.
    Pass measured timing for a paired comparison that also preserves arrival times.
    """
    if horizon is None:
        horizon = setup["horizon"] if fitness_margins is None else len(fitness_margins)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive number of rounds")
    margins = (np.full(horizon, setup["fitness_margin"]) if fitness_margins is None
               else np.asarray(fitness_margins, dtype=float))
    if margins.shape != (horizon,) or not np.isfinite(margins).all():
        raise ValueError("Provide one finite fitness margin per scheduled round")
    seed = setup["seed"] if seed is None else seed
    count = setup["n_agents"]
    pool_seq, clock_seq, sync_seq, reward_seq = np.random.SeedSequence(seed).spawn(4)
    pool_seed = int(pool_seq.generate_state(1)[0])
    sync_rng = np.random.default_rng(sync_seq)
    with ExitStack() as resources:
        if simulated_rewards:
            if timing is None:
                if not isinstance(xi, dict):
                    raise ValueError("For a standalone white box pass the Xi JSON object, including model_size_kib")
                widths, _, _ = pool_inputs(setup, count, pool_seed)
                frames = [{"candidates": exchange_candidates(count, setup["gamma_sync"], sync_rng),
                           "episode_counts": [setup["ROUND"]] * count} for _ in range(horizon)]
                timing = {"flag_distances": widths, "model_size_kib": xi["model_size_kib"], "rounds": frames}
            process_type = reward_process_class(xi)
            if isinstance(xi, dict):
                xi = xi["LunarLander-v3"]
            xi = np.asarray(xi, dtype=float)
            if xi.shape != (4, 4) or not np.isfinite(xi).all():
                raise ValueError("Provide a finite 4 x 4 LunarLander calibration matrix")
            if len(timing["rounds"]) != horizon or len(timing["flag_distances"]) != count:
                raise ValueError("The measured timing must match the horizon and number of agents")
            for frame in timing["rounds"]:
                if list(frame["episode_counts"]) != [setup["ROUND"]] * count:
                    raise ValueError("Every agent must have completed ROUND episodes at each barrier")
                candidates = frame["candidates"]
                if len(set(candidates)) != len(candidates) or any(i not in range(count) for i in candidates):
                    raise ValueError("Invalid candidate IDs in the exchange schedule")
            processes = [process_type(xi, width, np.random.default_rng(seq)) for width, seq in
                         zip(timing["flag_distances"], reward_seq.spawn(count), strict=True)]
        else:
            clients, widths = resources.enter_context(training_pool(setup, count, pool_seed))
            clocks = [LearningClock(setup, np.random.default_rng(seq)) for seq in clock_seq.spawn(count)]
            timing = {"flag_distances": widths, "model_size_kib": model_size_kib(clients[0].online), "rounds": []}
        exchange = Exchange(setup, count, timing["model_size_kib"])
        global_weights = None
        round_records = []
        label = "Simulated rewards" if simulated_rewards else "DQN black box"
        bar = resources.enter_context(tqdm(range(horizon), desc=label, unit="round", file=sys.stdout,
                                           dynamic_ncols=True, disable=not progress))
        for index in bar:
            if simulated_rewards:
                frame = timing["rounds"][index]
                paths = [proc.sample(n) for proc, n in zip(processes, frame["episode_counts"], strict=True)]
            else:
                with tqdm(total=count * setup["ROUND"], desc=f"Round {index + 1}/{horizon}", unit="ep",
                          leave=False, file=sys.stdout, dynamic_ncols=True, disable=not progress) as flights:
                    paths, frame = train_round(clients, clocks, setup["ROUND"], flights)
                frame["candidates"] = exchange_candidates(count, setup["gamma_sync"], sync_rng)
                timing["rounds"].append(frame)
            outcome = exchange.step(index + 1, margins[index], paths, frame["candidates"])
            if not simulated_rewards and outcome["contributors"]:
                global_weights = aggregate([clients[i] for i in outcome["contributors"]])
            for i in outcome["receivers"]:
                if simulated_rewards:
                    processes[i].refresh(exchange.fitness, exchange.last_count)
                else:
                    clients[i].online.load_state_dict(global_weights)
            round_records.append(dict(outcome, round=index + 1, episode_returns=paths))
            bar.set_postfix(uploads=len(outcome["contributors"]), refresh=False)
    overhead = np.array([row["overhead_increment_kib"] for row in round_records])
    instability = np.array([row["instability_increment"] for row in round_records])
    result = {"seed": seed, "simulated_rewards": simulated_rewards, "fitness_margins": margins,
              "timing": timing, "rounds": round_records, "overhead_increments_kib": overhead,
              "instability_increments": instability, "total_overhead_kib": float(overhead.sum()),
              "total_instability": float(instability.sum())}
    if simulated_rewards:
        result["xi_matrix"] = xi.copy()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--simulated-rewards", action="store_true", help="Load the calibrated Xi and simulate returns")
    args = parser.parse_args()
    setup = load_parameters(args.setup)
    torch.set_num_threads(1)
    directory = args.setup.resolve().parent / "Model calibration"
    print(f"Loaded {args.setup}. Evaluating {setup['n_agents']} agents for {setup['horizon']} rounds.", flush=True)
    xi = None
    if args.simulated_rewards:
        xi = json.loads((directory / "Xi_matrix.json").read_text(encoding="utf-8"))
    result = run_blackbox(setup, simulated_rewards=args.simulated_rewards, xi=xi)
    name = "whitebox_results.pkl" if args.simulated_rewards else "blackbox_results.pkl"
    save_result(directory / name, {"setup": setup, **result})


if __name__ == "__main__":
    main()
