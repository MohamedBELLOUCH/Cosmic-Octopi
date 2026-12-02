"""Evaluate one upload per synchronization-eligible agent on the optimizer's held-out scenarios."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
import pickle
import sys

import numpy as np
from tqdm import tqdm

from .checkpoints import remove_checkpoint, save_checkpoint
from .hypervolume_repetitions import ALWAYS_UPLOAD_VERSIONS

# Each rollout supports both the calibrated reward process and the live federation.
FEDERATIONS = {
    "BipedalWalker-v3": ("Bipedal Walker", "walker_rollout", "segment_lengths", "TD3"),
    "LunarLander-v3": ("Lunar Lander", "lander_rollout", "flag_distances", "DQN"),
}


class AlwaysUpload:
    def __init__(self, design, output, *, model_based, checkpoint_interval=5):
        from .bandits import directions

        environment = design["reductionist"]["class_name"] if model_based else design["environment"]
        folder, module_name, self.geometry_key, learner = FEDERATIONS[environment]
        case_dir = Path(__file__).resolve().parents[1] / folder
        for directory in (case_dir, case_dir / "Model-free approach"):
            if str(directory) not in sys.path:
                sys.path.append(str(directory))
        rollout = import_module(module_name)
        self.open_federation = rollout.open_federation
        xi = design["xi"]
        self.simulated = model_based or design["synthetic_test"]
        self.horizon = design["reductionist"]["horizon"] if model_based else design["horizon_rounds"]
        self.federation = {
            "simulation": design["simulation"], "xi": xi, "synthetic_test": self.simulated,
            "model_size_kib": xi["model_size_kib"] if model_based else design["model_size_kib"],
        }
        self.source = "synthetic Xi" if design["synthetic_test"] else ("calibrated Xi" if model_based else learner)
        self.reference = np.asarray(design["reference_costs"], dtype=float)
        settings = design["held_out_evaluation"] if model_based else design["evaluation"]
        self.rays = directions(settings["hypervolume_directions"], settings["direction_endpoint_epsilon"])
        self.interval = checkpoint_interval
        files = (Path(__file__), Path(rollout.__file__))
        revision = sha256(b"\x00".join(p.read_text(encoding="utf-8").encode() for p in files)).hexdigest()
        self.version = ALWAYS_UPLOAD_VERSIONS.get(revision, revision)
        self.output = output
        self.cache = output / "always_upload" / self.version[:16]

    def rollout(self, seed):
        path = self.cache / f"seed_{seed}.pkl"
        partial = path.with_suffix(".partial.pkl")
        if path.is_file():
            with path.open("rb") as stream:
                return pickle.load(stream)["total_costs"], path
        saved = {}
        if partial.is_file():
            with partial.open("rb") as stream:
                saved = pickle.load(stream)
        rows = saved.get("rounds", [])
        with self.open_federation(self.federation, seed, saved.pop("federation", None)) as (federation, geometry):
            remaining = range(len(rows) + 1, self.horizon + 1)
            for k in tqdm(remaining, initial=len(rows), total=self.horizon, unit="round",
                          desc=f"Always upload | seed {seed}", disable=self.simulated, leave=False,
                          dynamic_ncols=True):
                # The exchange uses a strict lower fitness cutoff. Minus infinity admits
                # every finite report, while the federation still draws its usual candidates.
                row = federation.step(k, -np.inf)
                if row["contributors"] != row["candidates"]:
                    raise ValueError(f"Always-upload failed to include every eligible agent in round {k}")
                row["margin"] = None
                rows.append(row)
                if not self.simulated and k < self.horizon and k % self.interval == 0:
                    save_checkpoint(partial, {"rounds": rows, "federation": federation.snapshot()})
        increments = np.asarray([[row["overhead_increment_kib"], row["instability_increment"]] for row in rows])
        if not np.isfinite(increments).all() or np.any(increments < 0):
            raise ValueError(f"Invalid always-upload costs for seed {seed}")
        totals = increments.sum(axis=0)
        save_checkpoint(path, {"policy": "always_upload", "reward_source": self.source, "seed": seed,
                               "gamma_sync": self.federation["simulation"]["gamma_sync"],
                               self.geometry_key: geometry, "rounds": rows, "total_costs": totals})
        remove_checkpoint(partial)
        return totals, path

    def evaluate(self, record, checkpoint):
        seeds = list(map(int, record["scenario_seeds"]))
        baseline = record.get("always_upload", {})
        if baseline.get("version") != self.version or baseline.get("scenario_seeds") != seeds:
            baseline = {"version": self.version, "scenario_seeds": list(seeds), "cost_realizations": [],
                        "trajectory_files": []}
            record["always_upload"] = baseline
        if "hypervolume" in baseline:
            return
        costs = baseline["cost_realizations"]
        for seed in tqdm(seeds[len(costs):], initial=len(costs), total=len(seeds), unit="scenario",
                         desc=f"Always upload · repetition {record['repetition']}", dynamic_ncols=True):
            totals, path = self.rollout(seed)
            costs.append(totals)
            baseline["trajectory_files"].append(path.relative_to(self.output).as_posix())
            checkpoint()

        costs = np.asarray(costs)
        # A fixed policy has a single point in the RTS front. STR averages directional
        # lengths over the same scenarios before squaring and integrating over angles.
        rts = np.maximum(1 - costs.mean(axis=0) / self.reference, 0).prod()
        gains = np.maximum(1 - costs / self.reference, 0)
        lengths = (gains[:, None, :] / self.rays).min(axis=2).mean(axis=0)
        str_hv = (np.pi / 4) * np.mean(lengths ** 2)
        baseline["hypervolume"] = {"RTS": float(rts), "STR": float(str_hv)}
