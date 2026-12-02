"""Collect wet experiments, fit Xi, or validate one BipedalWalker-v3 calibration configuration."""

from walker_calibration import CASE, collect_experiment, load_parameters, run_blackbox

check_calibration = CASE.check_calibration
wet_experiments = CASE.wet_experiments
fit_matrix = CASE.fit_matrix
measured_validation_cases = CASE.measured_validation_cases
compare_matrix = CASE.compare_matrix
validate_matrix = CASE.validate_matrix
main = CASE.main


if __name__ == "__main__":
    main()
