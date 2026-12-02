"""Use the Cosmic Octopi bandits and score their final sets of recommended margins."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in
                ("Scalarized UCB", "Scalarized Knowledge Gradient", "Model-free baseline")]
from RTS_Scalarized_UCB import RTS_ScalarizedMultiObjectiveUCB
from STR_Scalarized_UCB import STR_ScalarizedMultiObjectiveUCB
from RTS_Scalarized_KG import RTS_ScalarizedMultiObjectiveKG
from STR_Scalarized_KG import STR_ScalarizedMultiObjectiveKG
from pareto_online import CostParetoUCB, DelayedCostFeedback
from Pareto_UCB import get_pareto_indices, hypervolume_2d

ALGORITHMS = ("Scalarized UCB", "Scalarized KG", "Pareto UCB")
FORMS = ("RTS", "STR")
CONDITIONS = tuple((name, form) for form in FORMS for name in ALGORITHMS[:2]) + (("Pareto UCB", None),)


def label(name, form):
    return name if form is None else f"{name} {form}"


def directions(count, epsilon):
    angles = np.clip((np.arange(count) + 0.5) * np.pi / (2 * count), epsilon, np.pi / 2 - epsilon)
    return np.column_stack((np.cos(angles), np.sin(angles)))


class OnlinePolicy:
    def __init__(self, design, algorithm, formulation):
        self.name = algorithm
        self.bounds = np.asarray(design["increment_cost_upper_bounds"])
        self.feedback = None
        options = design["algorithm_settings"][algorithm]
        seed = design["selection_seed"]
        count = len(design["arms"])
        if algorithm == "Pareto UCB":
            self.bandit = CostParetoUCB(count, seed)
            self.feedback = DelayedCostFeedback(self.bandit, self.bounds)
        else:
            weights = directions(options["n_scalarization_directions"], options["direction_endpoint_epsilon"])
            kwargs = dict(K=count, D=2, weights_list=weights, seed=seed,
                          exploration_coefficient=options["exploration_coefficient"])
            if algorithm == "Scalarized UCB":
                kwargs.update(z=options["cost_reference"], observation_mode=options["observation_mode"],
                              initialization=options["initialization"])
                if formulation == "RTS":
                    self.bandit = RTS_ScalarizedMultiObjectiveUCB(**kwargs, mean_scope=options["rts_mean_scope"])
                else:
                    self.bandit = STR_ScalarizedMultiObjectiveUCB(**kwargs)
            else:
                cls = RTS_ScalarizedMultiObjectiveKG if formulation == "RTS" else STR_ScalarizedMultiObjectiveKG
                self.bandit = cls(**kwargs, horizon=design["n_online_rounds"], reference=options["cost_reference"],
                                  initial_pulls_per_pair=options["initial_pulls_per_pair"])

    def select(self):
        if self.feedback is not None:
            return int(self.bandit.select_action()), None
        arm, direction = self.bandit.select_action()
        return int(arm), int(direction)

    def observe(self, index, arm, direction, costs):
        if self.feedback is None:
            self.bandit.update(arm, direction, costs / self.bounds)
        else:
            self.feedback.observe(index, arm, costs)

    def result(self):
        bandit = self.bandit
        record = {"recommended_arm_indices": bandit.recommended_arms(), "n_completed_observations": bandit.n}
        if self.feedback is not None:
            record.update(pull_counts=bandit.ni.copy(), mean_cost_vectors=-bandit.mean_vec.copy(),
                          delayed_observations=self.feedback.observations, pending_final_action=self.feedback.pending)
        elif self.name == "Scalarized KG":
            record["bandit_state"] = bandit.state_dict()
        else:
            record.update(pull_counts=bandit.ni.copy(), mean_cost_vectors=bandit.mean_vec.copy(),
                          scalar_ucbs=deepcopy(bandit.scalar_ucbs))
        return record


def evaluation_sequences(design, training):
    """Use one common uniform draw at every position, then deduplicate within and across sets."""
    cfg = design["evaluation"]
    draws = np.random.default_rng(cfg["sampling_seed"]).random((cfg["n_random_sequences"], design["horizon_rounds"]))
    groups, sets = {}, []
    for name, form in CONDITIONS:
        key = label(name, form)
        subset = np.asarray(training[key]["recommended_arm_indices"], dtype=int)
        if not len(subset):
            raise ValueError(f"{key} did not recommend an observed arm")
        sampled = subset[(draws * len(subset)).astype(int)]
        unique = np.unique(sampled, axis=0)
        groups[key] = {"recommended_arm_indices": subset, "sampled_arm_sequences": sampled,
                       "n_solutions": len(unique)}
        sets.append(unique)
    sequences, inverse = np.unique(np.concatenate(sets), axis=0, return_inverse=True)
    offset = 0
    for group in groups.values():
        count = group["n_solutions"]
        group["sequence_indices"] = inverse.reshape(-1)[offset:offset + count]
        offset += count
    return draws, groups, sequences


def summary_rows(design, groups, realizations):
    cfg = design["evaluation"]
    rays = directions(cfg["hypervolume_directions"], cfg["direction_endpoint_epsilon"])
    reference = np.asarray(design["reference_costs"])
    if not np.isfinite(realizations).all() or np.any(realizations < 0):
        raise ValueError("Held-out cost realizations must be complete, finite and nonnegative")
    rows = []
    for form in FORMS:
        for name in ALGORITHMS:
            group = groups[label(name, None if name == "Pareto UCB" else form)]
            samples = realizations[group["sequence_indices"]]
            means = samples.mean(axis=1)
            # RTS is the exact dominated area of the mean costs, normalized to (1, 1).
            improvements = np.maximum(1 - means / reference, 0)
            exact = hypervolume_2d(improvements[get_pareto_indices(improvements)])
            # STR averages each candidate's directional length across scenarios first.
            costs = means[:, None, :] if form == "RTS" else samples
            gain = np.maximum(1 - costs / reference, 0)
            lengths = (gain[:, :, None, :] / rays).min(axis=-1).mean(axis=1)
            polar = float((np.pi / 4) * np.mean(lengths.max(axis=0) ** 2))
            rows.append({"algorithm": name, "formulation": form, "n_solutions": len(samples),
                         "n_realizations": samples.shape[1], "mean_costs": means,
                         "exact_mean_cost_hypervolume": exact, "quadrature_hypervolume": polar,
                         "hypervolume": exact if form == "RTS" else polar})
    return rows
