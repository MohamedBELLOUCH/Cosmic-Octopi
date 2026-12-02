"""Apply the Cosmic Octopi tests to prefix and cutoff windows of one ROUND setting."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
import sys

import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "Statistical tests"
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(ROOT))
from analysis import ljung_box_test
from independence_comparison import autohsic_test, bds_test
from mean_comparison import TEST_NAMES, group_summary, holm, mats_test, pillai_test, welch_james_test
from box2d_calibration.protocol import save_result
from . import ALL_WINDOWS, windows

METHODS = {"independence": ["Ljung-Box", "AutoHSIC", "BDS"], "mean_equality": TEST_NAMES}


def test_result(function, *args):
    """Keep the other tests usable if this test is undefined on a particular window."""
    try:
        value = function(*args)
        if isinstance(value, tuple):
            record = {"statistic": value[0], "pvalue": value[1]}
            if function is welch_james_test:
                record.update(contrast_rank=value[2], full_contrast_rank=value[3])
        else:
            record = value
        if not 0 <= record["pvalue"] <= 1:
            raise ValueError("The reference distribution returned an undefined p-value")
        return record
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return {"pvalue": np.nan, "reason": str(error)}


def independence_tests(series, stats, seed):
    lb_seed, hsic_seed, bds_seed = seed.spawn(3)
    return {"tests": {
        "Ljung-Box": test_result(ljung_box_test, series, stats["max_lag"],
                                 stats["ljung_box_permutations"], lb_seed),
        "AutoHSIC": test_result(autohsic_test, series, stats["max_lag"],
                                stats["autohsic_bootstrap_draws"], hsic_seed),
        "BDS": test_result(bds_test, series, stats["bds_permutations"],
                           bds_seed, stats["bds_distance_multiplier"]),
    }}


def mean_equality_tests(values, mask, stats, seed):
    counts = mask.sum(axis=0)
    try:
        if np.any(counts < 2):
            raise ValueError("Fewer than two observations for this arm in at least one aggregation round")
        means, cov, counts, varying = group_summary(values, mask)
    except ValueError as error:
        return {"counts": counts, "tests": {name: {"pvalue": np.nan, "reason": str(error)}
                                            for name in TEST_NAMES}}
    return {"counts": counts, "varying_coordinates": varying, "tests": {
        "MANOVA": test_result(pillai_test, means, cov, counts),
        "Welch-James": test_result(welch_james_test, means, cov, counts),
        "MATS": test_result(mats_test, means, cov, counts, stats["mats_bootstrap_draws"], seed),
    }}


def initialize_worker(costs, arm_indices, stats, windows_by_family=ALL_WINDOWS):
    global _worker_data, _thread_limit
    _thread_limit = threadpool_limits(limits=1)
    _worker_data = costs, arm_indices, stats, windows_by_family


def evaluate_unit(family, index):
    # One worker handles all windows of one trajectory (independence) or one arm (means).
    costs, arms, stats, windows_by_family = _worker_data
    result = {}
    for window, horizons in windows(family, stats, windows_by_family).items():
        result[window] = []
        for p in horizons:
            span = slice(0, p) if window == "prefix" else slice(p, None)
            seed = np.random.SeedSequence([stats["seed"], int(window == "cutoff"), p, index,
                                           int(family == "mean_equality")])
            if family == "independence":
                detail = independence_tests(costs[index, span], stats, seed)
            else:
                detail = mean_equality_tests(costs[:, span], arms[:, span] == index, stats, seed)
            result[window].append(detail)
    return result


def summarize(family, records, stats, windows_by_family=ALL_WINDOWS):
    summaries = {}
    for window, horizons in windows(family, stats, windows_by_family).items():
        names = METHODS[family]
        details = [[record[window][i] for record in records] for i in range(len(horizons))]
        pvalues = np.array([[[d["tests"][name]["pvalue"] for d in row] for row in details]
                            for name in names])
        tested = np.isfinite(pvalues)
        decisions = pvalues.copy()
        if family == "mean_equality":
            # Retain the prespecified Holm family size when some arms are untestable.
            for i in range(len(names)):
                for h in range(len(horizons)):
                    valid = tested[i, h]
                    adjusted = holm(np.where(valid, pvalues[i, h], 1.0))
                    decisions[i, h] = np.where(valid, adjusted, np.nan)
        rejected = ((decisions <= stats["alpha"]) & tested).sum(axis=2)
        n_tested = tested.sum(axis=2)
        percentages = np.divide(100.0 * rejected, n_tested, out=np.full(rejected.shape, np.nan),
                                where=n_tested > 0)
        summary = {"horizons": horizons, "test_names": names, "details": details,
                   "pvalues": pvalues, "n_planned": len(records), "n_tested": n_tested,
                   "n_rejected": rejected, "rejection_percentage": percentages}
        if family == "mean_equality":
            summary["holm_adjusted_pvalues"] = decisions
        if np.any(n_tested != len(records)):
            print(f"{family} ({window}): some tests were undefined. Counts and reasons are saved.", flush=True)
        summaries[window] = summary
    return summaries


def analyze(data, stats, workers, cache, *, windows_by_family=ALL_WINDOWS):
    normalized = data["costs"] / data["objective_scale"]
    indices = data["arm_indices"]
    digest = hashlib.sha256(json.dumps([stats, windows_by_family], sort_keys=True).encode())
    for path in (Path(__file__), TESTS / "analysis.py", TESTS / "independence_comparison.py",
                 TESTS / "mean_comparison.py"):
        digest.update(path.read_bytes())
    digest.update(normalized.tobytes())
    digest.update(indices.tobytes())
    target = cache / "tests" / digest.hexdigest()[:16]
    result = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize_worker, initargs=(normalized, indices, stats, windows_by_family)) as pool:
        for family, count in (("independence", len(normalized)), ("mean_equality", len(data["arm_values"]))):
            paths = [target / f"{family}_{i:05d}.pkl" for i in range(count)]
            records = [None] * count
            pending = {}
            for i, path in enumerate(paths):
                if path.is_file():
                    with path.open("rb") as stream:
                        records[i] = pickle.load(stream)
                else:
                    pending[pool.submit(evaluate_unit, family, i)] = i
            unit = "trajectory" if family == "independence" else "arm"
            print(f"{family}: {count - len(pending)}/{count} cached", flush=True)
            with tqdm(total=count, initial=count - len(pending), desc=family.replace("_", " ").capitalize(),
                      unit=unit, file=sys.stdout, dynamic_ncols=True) as progress:
                for job in as_completed(pending):
                    i = pending[job]
                    records[i] = job.result()
                    save_result(paths[i], records[i], verbose=False)
                    progress.update()
            result[family] = summarize(family, records, stats, windows_by_family)
    return result
