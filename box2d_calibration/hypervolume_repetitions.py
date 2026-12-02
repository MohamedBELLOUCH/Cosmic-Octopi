"""Repeat held-out RTS and STR scoring on fixed candidate sets for both Box2D studies."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from .calibration import fingerprint


COUNT = "n_hypervolume_repetitions"

# Exact source revisions that produce the original LunarLander always-upload trajectories.
ALWAYS_UPLOAD_VERSIONS = {
    "7ab3774de9c9dce6badaea98802540cf01971767929fcdca04620234a2aa1ba6":
        "2197a7e43bb11ca0221861b1cbb28f7638caab6e583a5731415656e387dc033a",
}


def repetition_count(config):
    value = config.get(COUNT, 1)
    if type(value) is not int or value < 1:
        raise ValueError(f"{COUNT} must be a positive integer")
    return value


def base_design(design):
    """The evaluation budget can change while a search or training checkpoint is in use."""
    return {key: value for key, value in design.items() if key != COUNT}


# The drivers hash their entire file, including CLI and checkpoint I/O. Reuse earlier
# studies only for verified revisions with the same numerical implementation.
# Each pair of historical digests covers LF and CRLF checkouts.
_DRIVERS = {
    "model_based.py": ("fe40b4908433a89ef70d68ef9407cf76b1966375a118f9c89926ab941d3723c1",
                       ("d0dc0d5364354085a9925a5fd52d78a332797e60f0c6294dddbb6765a54326c5",
                        "8cab9b2178b1d3ccfb5c84eb8f15fa4d6fe38f387d050b9d5c0d26a22c5c3997",
                        "465c92b1198365401c0d8c447fa77d768297734e4369c48fe04db1bcce0f98b3",
                        "c3c5f1d232fad792711b290bf5b16815c895ed5ca2c894d3c8bac290d9734411",
                        "f9139a78ed4f53fce7012764604fd01746126b1c64825811f0c4e643f2d3cfe1",
                        "99bc5a10edc545b6bb3ae7576491bea6bac229c06c039fc6c97df0d89b82e081",
                        "0267356d1bac91758ca0d2821422fa84339ff81e86d1261c26df14f85f07cd14",
                        "b9bf3913737fe728fbf143af9798f5ffd5e6746cc5fe7923a79a16dd27653d06")),
    "model_free.py": ("8eb60ab1c7e3bdd233b81263fbb4a51662db3824cb93397b0413c3042cbbafd5",
                      ("518d7c784a8a0e37092ffb330504649b28ef3b15fabcc1c19ff1338906448981",
                       "c144455f50e0b1b390f97a156534f4347f059c3aae791361da4ff7733d5c25b1",
                       "b81ed509c64acad7eace7b2194d865f29c6d0a2109ed8227cbea5549931cf959",
                       "353d43ae182d93b6291deb3bda2d45c6204db0dcbe84d335d08c542d5abfc000",
                       "7c678d0169779b24af678ea6ea553a2cbdf4a4c281c2b0cbc7670f928e00f262",
                       "75cd5cdb7b536d754a1fd2dc867efafa539d80bac1b93ca6e5511306ad8e216b",
                       "351fd087314af0bb50c6850b1c51342da9b873e70cbac003873a47cf8d8edefc",
                       "75e9826d3c99ae38d70f5925a2eb43edc3ae7edcc8906a98817cbd2de5f3ec12")),
}

# Lunar's first releases kept these same numerical kernels in the case-study folder.
_LUNAR_STANDALONE = {
    "model_based.py": (
        {"Script.py": "72ba11af74b9415f490dadb5e97f18a4560218e585b6b587d3f5169b83383ce7"},
        {"Script.py": "0fa7296b389a8fec95f3f0d16390c2c76eee8f9e7190447cf8a3ff9472a4c9af"},
    ),
    "model_free.py": (
        {"Script.py": "6416887534428aa9e2dfabfd91482b0a061ad70300c8a45037e67a8a8e65962a",
         "lunar_bandits.py": "4536ec16239caa9909cfafa8b5c89568a02cb053cedf9e05ad8776ba269f001b"},
        {"Script.py": "f803eae844db66cf5a85a191c366a1937588a26a697204cc87d72af1ff6a289d",
         "lunar_bandits.py": "684485d8d5238ca8ae1f899b3fad167e856bd54f8085af4c18dcf3c527a1903b"},
    ),
}


def study_location(design, folder, module, result_name, trajectory_id=None):
    """Keep the original output and physics cache when extending an existing study."""
    folder = folder.resolve()
    current = folder / fingerprint(design)

    def exists(candidate, path):
        return (path / result_name).is_file() or (
            trajectory_id is not None and (folder / "trajectory_cache" / candidate["trajectory_cache_id"]).is_dir())

    if not folder.is_dir() or exists(design, current):
        return design, current
    driver = Path(module)
    verified, old_hashes = _DRIVERS[driver.name]
    if sha256(driver.read_text(encoding="utf-8").encode()).hexdigest() != verified:
        return design, current
    key = f"box2d_calibration/{driver.name}"
    sources = design["source_sha256"]
    candidates = [{**sources, key: digest} for digest in old_hashes]
    lunar = "Lunar Lander/Model-based approach/" if trajectory_id is None else "Lunar Lander/Model-free approach/"
    bandits_key = "box2d_calibration/bandits.py"
    original_bandits = sources.get(bandits_key) in (
        "9597abc80c7fb5f2b9753e809c23ed182999e71ec088d4b019a6a345f31a375a",
        "851135dbdbf35b4128076a35e4414a39c9843ad63348dd69351af5d36e97711d")
    if lunar + "Script.py" in sources and (trajectory_id is None or original_bandits):
        standalone = {name: digest for name, digest in sources.items() if name not in (key, bandits_key)}
        for aliases in _LUNAR_STANDALONE[driver.name]:
            candidates.append({**standalone, **{lunar + name: digest for name, digest in aliases.items()}})
    for source in candidates:
        previous = dict(design, source_sha256=source)
        if trajectory_id is not None:
            previous["trajectory_cache_id"] = trajectory_id(source)
        path = folder / fingerprint(previous)
        if exists(previous, path):
            return previous, path
    return design, current


def seed_batches(first_seeds, count, training_seeds):
    first = list(map(int, first_seeds))
    used = set(map(int, training_seeds))
    if not first or len(set(first)) != len(first) or used.intersection(first):
        raise ValueError("Held-out scenario seeds must be distinct and separate from training seeds")
    yield first
    used.update(first)
    rng = np.random.default_rng(first)
    for _ in range(1, count):
        seeds = []
        while len(seeds) < len(first):
            seed = int(rng.integers(0, 2**63, dtype=np.int64))
            if seed not in used:
                used.add(seed)
                seeds.append(seed)
        yield seeds


def mean_summary(records):
    """Report each statistic as its mean across evaluations of the same candidate set."""
    summaries = [{(row["algorithm"], row["formulation"]): row for row in record["summary"]}
                 for record in records]
    rows = []
    for key, first in summaries[0].items():
        samples = [summary[key] for summary in summaries]
        values = [float(row["hypervolume"]) for row in samples]
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite hypervolume for {key}")
        row = dict(first)
        if len(samples) > 1:
            for name in ("mean_costs", "quadrature_hypervolume", "standard_hypervolume_of_means",
                         "exact_mean_cost_hypervolume"):
                if name in first:
                    row[name] = np.mean([sample[name] for sample in samples], axis=0)
        row.update(n_hypervolume_repetitions=len(values), hypervolume_by_repetition=values,
                   hypervolume=float(np.mean(values)))
        rows.append(row)
    return rows


def evaluate_repetitions(state, design, first_seeds, training_seeds, evaluate, checkpoint, *, always_upload=None):
    """Resume the requested prefix, retaining completed and in-progress records beyond it."""
    count = repetition_count(design)
    records = state.setdefault("hypervolume_evaluations", [])
    summary_source = sha256(Path(__file__).read_bytes()).hexdigest()
    baseline_ready = always_upload is None or state.get("always_upload", {}).get("version") == always_upload.version
    if (state["complete"] and state["setup"].get(COUNT) == count and len(records) >= count
            and state.get("hypervolume_summary_source_sha256") == summary_source and baseline_ready):
        return
    state.update(setup=dict(design, n_hypervolume_repetitions=count), complete=False)
    checkpoint()
    for index, seeds in enumerate(seed_batches(first_seeds, count, training_seeds)):
        if index == len(records):
            records.append({"scenario_seeds": seeds})
        record = records[index]
        if list(record["scenario_seeds"]) != seeds:
            raise ValueError(f"Saved scenario seeds disagree with hypervolume repetition {index + 1}")
        record["repetition"] = index + 1
        if "summary" not in record:
            checkpoint()
            print(f"Hypervolume evaluation {index + 1}/{count} ({len(seeds)} shared held-out scenarios)", flush=True)
            record["summary"] = evaluate(record)
            checkpoint()
        if always_upload is not None:
            always_upload.evaluate(record, checkpoint)
    if always_upload is not None:
        scores = {form: [r["always_upload"]["hypervolume"][form] for r in records[:count]]
                  for form in ("RTS", "STR")}
        state["always_upload"] = {"version": always_upload.version, "hypervolume_by_repetition": scores,
                                  "mean_hypervolume": {form: float(np.mean(values)) for form, values in scores.items()}}
    state.update(summary=mean_summary(records[:count]), complete=True,
                 hypervolume_summary_source_sha256=summary_source)
    checkpoint()
