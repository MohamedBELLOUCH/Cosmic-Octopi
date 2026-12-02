"""Run a standalone measured or calibrated BipedalWalker-v3 federation."""

import argparse
import json
from pathlib import Path

import torch

from walker_calibration import DEFAULT_SETUP, load_parameters, run_blackbox
from box2d_calibration.protocol import save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--simulated-rewards", action="store_true", help="Use the calibrated OU reward process")
    args = parser.parse_args()
    setup = load_parameters(args.setup)
    directory = args.setup.resolve().parent / "Model calibration"
    torch.set_num_threads(1)
    print(f"Loaded {args.setup}. Evaluating {setup['n_agents']} walkers for {setup['horizon']} rounds.", flush=True)
    xi = None
    if args.simulated_rewards:
        xi = json.loads((directory / "Xi_matrix.json").read_text(encoding="utf-8"))
    result = run_blackbox(setup, simulated_rewards=args.simulated_rewards, xi=xi)
    name = "whitebox_results.pkl" if args.simulated_rewards else "blackbox_results.pkl"
    save_result(directory / name, {"setup": setup, **result})


if __name__ == "__main__":
    main()
