"""Selective Pressure Allocation exchanges and reward dynamics shared by the Box2D studies."""

import json
import math
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import numpy as np

OU_NAMES = ("mean_reversion_rate", "long_term_cumulative_reward", "sigma")


def save_result(path, value, *, verbose=True):
    """Replace a complete result atomically, even when a previous run exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if path.suffix == ".json":
            temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        else:
            with temporary.open("wb") as stream:
                pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    if verbose:
        print(f"Saved {path}", flush=True)


def model_size_kib(policy):
    return sum(w.numel() * w.element_size() for w in policy.state_dict().values()) / 1024


def exchange_candidates(count, probability, rng):
    return np.flatnonzero(rng.random(count) < probability).tolist()


class Exchange:
    """Apply the same fitness-margin decisions and objective definitions to either reward source."""

    def __init__(self, setup, count, model_size_kib):
        self.temperature = setup["temperature"]
        self.scaling = setup["scaling_constant"]
        self.model_size_kib = model_size_kib
        self.pending = [[] for _ in range(count)]
        self.last_exchange = np.zeros(count, dtype=int)
        self.agent_base_model_round = np.zeros(count, dtype=int)
        self.global_model_round = 0
        self.fitness = 0.0
        self.last_count = 0
        self.upper = 0.0
        self.previous_min = math.inf

    def step(self, k, margin, paths, candidates):
        for pending, path in zip(self.pending, paths, strict=True):
            pending.extend(path)
        reports = {i: np.asarray(self.pending[i], dtype=float) for i in candidates if self.pending[i]}
        if any(not np.isfinite(values).all() for values in reports.values()):
            raise ValueError(f"Nonfinite episode return in round {k}")
        freshness = {i: int(self.last_exchange[i]) - k for i in candidates}
        scores = {i: values.mean() * math.exp(freshness[i] / self.temperature)
                  for i, values in reports.items()}
        # Cosmic Octopi bootstraps the first global model from the available reports.
        contributors = [i for i in scores if self.last_count == 0 or scores[i] - self.fitness > margin]
        if contributors:
            ages = np.array([freshness[i] for i in contributors])
            weights = np.exp((ages - ages.max()) / self.temperature)
            self.fitness = float(np.average([reports[i].mean() for i in contributors], weights=weights))
            self.last_count = len(contributors)
            self.global_model_round = k
            receivers = list(candidates)
        else:
            receivers = [i for i in candidates if self.last_count and self.fitness != 0 and freshness[i] <= -2]

        # Paper Eqs. 18-22: historical upper, current/previous round lower,
        # and the sum of candidate means, each over that candidate's complete episodes.
        current_min = min((float(values.min()) for values in reports.values()), default=math.inf)
        self.upper = max(self.upper, max((float(v.max()) for v in reports.values()), default=self.upper))
        lower = min(self.previous_min, current_min)
        instability = 0.0
        if self.upper > lower:
            for values in reports.values():
                scaled = (values - lower) / (self.upper - lower)
                instability += float(np.exp(-self.scaling * scaled).mean())
        self.previous_min = current_min
        for i in candidates:
            self.last_exchange[i] = k
            self.pending[i].clear()
        for i in receivers:
            self.agent_base_model_round[i] = self.global_model_round
        return {"contributors": contributors, "receivers": receivers, "freshness": freshness,
                "local_fitness": scores, "global_fitness": self.fitness, "global_count": self.last_count,
                "global_model_round": self.global_model_round, "agent_base_model_round": self.agent_base_model_round.tolist(),
                "overhead_increment_kib": len(contributors) * self.model_size_kib,
                "instability_increment": instability}


class RewardProcess:
    """One agent's exact unit-episode OU process. The third feature is local geometry."""

    def __init__(self, xi, width, rng):
        self.xi, self.width, self.rng = xi, width, rng
        self.refresh(0.0, 0)

    def refresh(self, fitness, count):
        initial, log_rate, log_level, log_sigma = np.array([fitness, count, self.width, 1.0]) @ self.xi
        with np.errstate(over="raise", under="ignore", invalid="raise", divide="raise"):
            rate, self.level, sigma = np.exp([log_rate, log_level, log_sigma])
            if not np.isfinite(initial) or min(rate, self.level, sigma) <= 0:
                raise ValueError("Xi predicts unusable OU parameters for this agent")
            self.decay = np.exp(-rate)
            self.drift = -np.expm1(-rate)
            self.noise = sigma * np.sqrt(-np.expm1(-2 * rate) / (2 * rate))
        self.value = float(initial)

    def sample(self, count):
        rewards = []
        for shock in self.rng.standard_normal(count):
            rewards.append(self.value)
            self.value = self.decay * self.value + self.drift * self.level + self.noise * shock
        return rewards
