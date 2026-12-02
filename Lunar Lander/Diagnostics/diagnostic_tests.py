"""Lunar Lander tests for independence prefixes and mean-equality cutoffs."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from box2d_calibration.diagnostics import LUNAR_LANDER_WINDOWS, statistics
from box2d_calibration.diagnostics.statistics import (
    METHODS, TEST_NAMES, TESTS, autohsic_test, bds_test, evaluate_unit, group_summary, holm,
    independence_tests, ljung_box_test, mats_test, mean_equality_tests, pillai_test, test_result, welch_james_test,
)

analyze = partial(statistics.analyze, windows_by_family=LUNAR_LANDER_WINDOWS)
initialize_worker = partial(statistics.initialize_worker, windows_by_family=LUNAR_LANDER_WINDOWS)
summarize = partial(statistics.summarize, windows_by_family=LUNAR_LANDER_WINDOWS)
windows = partial(statistics.windows, windows_by_family=LUNAR_LANDER_WINDOWS)
