"""Compare the Cosmic Octopi model-free bandits on a single LunarLander-v3 federation."""

from functools import partial
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LANDER = HERE.parent
ROOT = LANDER.parent
sys.path[:0] = [str(HERE), str(LANDER), str(ROOT)]

from blackbox import load_parameters
from box2d_calibration import model_free
from box2d_calibration.bandits import ALGORITHMS, CONDITIONS, FORMS, OnlinePolicy, evaluation_sequences, label, summary_rows
from box2d_calibration.calibration import fingerprint
from box2d_calibration.model_free import FIGURE, RESULT, evaluate_job, load_pickle, positive_int, round_costs
from lander_rollout import dqn_upload_size, open_federation


def measure_upload(simulation):
    return dqn_upload_size(simulation["mean_flag_distance"])


CASE = model_free.Case(
    environment="LunarLander-v3", learner="DQN", geometry_key="flag_distances",
    load_parameters=load_parameters, measure_upload=measure_upload, open_federation=open_federation,
    dynamics_keys=("gamma_learn", "gamma_break", "gamma_flag", "gamma_step", "mean_flag_distance"),
    source_files=(HERE / "Script.py", HERE / "lander_rollout.py", LANDER / "blackbox.py",
                  LANDER / "lander_dqn_experiment.py", LANDER / "landing_pad.py",
                  LANDER / "cleanrl/cleanrl/dqn.py", LANDER / "cleanrl/cleanrl_utils/buffers.py"),
)
ENV_ID = CASE.environment
trajectory = partial(model_free.trajectory, CASE)
held_out = partial(model_free.held_out, CASE)
init_worker = partial(model_free.init_worker, CASE)
save_figure = partial(model_free.save_figure, CASE)

# The shared implementation produces the same Lunar trajectories and recommendations.
# Reopen pre-port results and partial trajectories only for this verified revision.
_SHARED_REVISION = "2e81b1fe24e29960d55af6b31d43dccd8579ded12b6d49e90656b4df07bf3ada"
_PREVIOUS_SOURCES = (
    ("6416887534428aa9e2dfabfd91482b0a061ad70300c8a45037e67a8a8e65962a",
     "4536ec16239caa9909cfafa8b5c89568a02cb053cedf9e05ad8776ba269f001b"),
    ("f803eae844db66cf5a85a191c366a1937588a26a697204cc87d72af1ff6a289d",
     "684485d8d5238ca8ae1f899b3fad167e856bd54f8085af4c18dcf3c527a1903b"),
)


def load_design(path, synthetic=False):
    design, output, interval, workers = model_free.load_design(path, CASE, synthetic)
    mode = output.parent
    cache = mode / "trajectory_cache"
    if not mode.is_dir() or output.is_dir() or (cache / design["trajectory_cache_id"]).is_dir():
        return design, output, interval, workers
    shared = ("box2d_calibration/model_free.py", "box2d_calibration/bandits.py")
    revision = sha256(b"\x00".join((ROOT / key).read_text(encoding="utf-8").encode() for key in shared)).hexdigest()
    if revision == _SHARED_REVISION:
        for runner, bandits in _PREVIOUS_SOURCES:
            source = {key: value for key, value in design["source_sha256"].items() if key not in shared}
            source["Lunar Lander/Model-free approach/Script.py"] = runner
            source["Lunar Lander/Model-free approach/lunar_bandits.py"] = bandits
            cache_id = model_free.trajectory_cache_id(CASE, design, source)
            previous = dict(design, source_sha256=source, trajectory_cache_id=cache_id)
            folder = mode / fingerprint(previous)
            if (folder / model_free.RESULT).is_file() or (cache / previous["trajectory_cache_id"]).is_dir():
                return previous, folder, interval, workers
    return design, output, interval, workers


def run(design, output, interval, workers):
    model_free.run(CASE, design, output, interval, workers)


def main():
    model_free.run_cli(HERE, CASE, load_design)


if __name__ == "__main__":
    main()
