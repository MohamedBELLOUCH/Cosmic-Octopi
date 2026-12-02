# Bipedal Walker model calibration

## Running the experiment

From the Cosmic Octopi project root in Windows Command Prompt, use the Python 3.13 environment from the Walker notebooks. The first command installs the requirements, including PyMLE for the exact likelihood fit.

```cmd
"..\.venv313\Scripts\python.exe" -m pip install -r "Bipedal Walker\requirements.txt"
"..\.venv313\Scripts\python.exe" "Bipedal Walker\Model calibration\Script.py"
```

Append `--plan` to print the selected pairs and episode budget. A normal run reuses completed paths and validation scenarios for the selected mode. Append `--cache-only` to fit and evaluate from those saved inputs. A missing input in this mode is reported by filename. Training progress bars count completed episodes.

## Simulation and calibration settings

Edit `../simulation parameters.json` to control the walkers and `setup.json` in this folder to choose the calibration sweep.

The default `"synthetic_test": true` generates calibration trajectories and independent validation scenarios with the Walker's `../Xi_matrices/Xi_test.json` and stores them under `synthetic/`. Set it to `false` to use TD3 trajectories. The calibration section of `Paper plots.ipynb` follows this setting.

| Setting | Meaning and initial value |
| --- | --- |
| `ROUND` | Every walker completes 20 local episodes before the next exchange. Each round advances the episode clock by 20. |
| `gamma_sync` | Each walker independently becomes eligible for synchronization with probability 0.9 at each barrier. Walkers that skip an exchange keep training in every round. |
| `mean_segment_length`, `gamma_seg` | Each walker draws one leg-segment length with mean 34 pixels and variance 10 square pixels. All four segments use this length. The Gamma shape is `mean_segment_length**2 / gamma_seg` and its scale is `gamma_seg / mean_segment_length`. Positive variance supplies the variation needed to fit the length coefficient. |
| `n_agents` | 20 agents in each held-out federation. `temperature`, `scaling_constant`, and the fitness margins have the same meanings as in LunarLander. |
| `td3` | The Walker notebook's CPU Stable-Baselines3 TD3 on standard terrain. The actor and two online critics form one upload. Target networks, optimizers, replay buffers, random streams, and update counters stay local. |
| `agent_counts`, `wet_experiment_counts` | Pools of 6, 7, and 8 walkers, each fitted using the first 1 through 10 wet experiments. |
| `post_aggregation_episodes` | 5,000 episodes on the chosen receiver for each nonempty subset. |
| `process_ids`, `fitting_scheme_ids` | OU and CIR each use exact, Kessler, and Ozaki MLE. Peral–Verhulst uses Kessler and Ozaki MLE. All eight fits share the same trajectories and validation scenarios. |
| `validation` | 10 independent scenarios of 100 rounds each, with a fitness margin sampled uniformly from −10 to 50 each round. |

Every agent is active throughout its local episode block. The barrier releases after the last walker completes its quota. Episode termination and the Gym time limit both end an episode. The training log records full-precision cumulative returns and the number of environment steps per episode. Synchronization and the fitness-margin upload decisions occur after the block. A new global model is broadcast to the eligible receivers. A skipped exchange leaves the walker on its local policy and affects freshness at its next report.

## Fitting and validation

Each wet experiment starts from shared network weights and independently seeded walkers. After warming each walker for `ROUND` episodes, the script averages every nonempty subset and picks a receiver uniformly from the pool. Each continuation uses an independent copy of that receiver's warm-up state and a fresh environment with the same leg geometry. Branches for the same receiver reuse its continuation terrain seed. Warm-up step counts and TD3 update counts are saved, including walkers still within TD3's initial exploration period.

The regression inputs are mean contributor fitness, number of contributors, receiver leg-segment length in pixels, and an intercept. Each fit uses one-episode transitions. Xi predicts the first raw episode return and three log parameters. For OU and CIR these are the mean-reversion rate, long-run return, and volatility coefficient. For Peral–Verhulst they are the competition rate, carrying capacity, and relative volatility. CIR and Peral–Verhulst fits require strictly positive episode returns.

Validation pairs each fitted white box with the held-out reference for the selected mode using the same geometry, candidate schedule, and fitness margins. Each applies the upload rule to its own returns. The script records the overhead in KiB for uploaded online networks, instability, and both increment histories. RMSE and RMSPE compare totals over the full horizon across held-out scenarios. A zero reference total makes the corresponding percentage error undefined.

## Files and paper figures

Paths are relative to this folder. Completed subsets and scenarios are saved individually using atomic replacement.

| Output | Contents |
| --- | --- |
| `trajectory_cache/training/wet_experiments_<id>/` | Warm-up data, per-subset checkpoints, receiver and contributor IDs, geometry, terrain seeds, and ordered return and length trajectories. |
| `trajectory_cache/black_box/` | Full held-out TD3 realizations with per-agent episode returns, timing, synchronization candidates, exchange decisions, increments, and totals. |
| `trajectory_cache/white_box/<process_id>/<fitting_scheme_id>/<fit_id>/` | Full simulated realizations and their paired black-box filenames. |
| `sweep_fits/` | Per-configuration `Xi_matrix.json` and `calibration_fit.pkl` diagnostics. The matrix key is `BipedalWalker-v3`. |
| `model_calibration_results.pkl`, `model_calibration_results.png` | Metrics by method pair and calibration budget, paths to cached results, and the sweep summary figure. |

The **Model calibration** section of `../Paper plots.ipynb` displays one figure per saved method pair. Its two panels show overhead and instability RMSPE. Shading uses pointwise 90% bootstrap intervals over paired validation scenarios when more than two scenarios and a positive bootstrap budget are available.

## Single configuration and standalone boxes

From the project root, `"..\.venv313\Scripts\python.exe" "Bipedal Walker\model_calibration.py"` runs the single configuration in `simulation parameters.json`. Append `collect`, `fit`, or `validate` for one stage. The single fit writes `Xi_matrix.json` here and validation writes `validation_results.pkl`.

Run `"..\.venv313\Scripts\python.exe" "Bipedal Walker\blackbox.py"` for a measured federation. Append `--simulated-rewards` to use the single configuration's fitted matrix. The standalone outputs are `blackbox_results.pkl` and `whitebox_results.pkl`.
