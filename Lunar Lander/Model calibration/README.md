# LunarLander model calibration

## Figure 13 experiment

Edit `setup.json` in this folder to choose the calibration pool sizes, wet experiment counts, episodes per subset, and held-out scenarios. The experiment reads the DQN, episode barrier, flag widths, and synchronization settings from `../simulation parameters.json`. The shared `n_agents` controls the size of the validation federation. Each value in `setup.json`'s `agent_counts` controls a calibration pool.

The default `"synthetic_test": false` uses DQN trajectories. Set it to `true` in `setup.json` to generate episode returns with `../Xi_matrices/Xi_test.json`, fit a new matrix, and validate it on independent scenarios generated from the test matrix. This mode saves trajectories, fits, and results under `synthetic/`. The calibration section of `Paper plots.ipynb` follows this setting.

Run the experiment from the Cosmic Octopi project root in Windows Command Prompt.

```cmd
"Lunar Lander\.venv\Scripts\python.exe" "Lunar Lander\Model calibration\Script.py"
```

`process_ids` selects `ou`, `peral_verhulst`, and `cir`. OU and Cox–Ingersoll–Ross (CIR) each support `exact_mle`, `kessler_mle`, and `ozaki_mle`. Peral–Verhulst supports `kessler_mle` and `ozaki_mle`. All eight pairs use the same calibration trajectories and held-out runs. Use `--plan` to see the selected pairs.

The Peral–Verhulst state is the original positive episode return. Kessler uses PyMLE’s `KesslerDensity` on that scale. Ozaki uses the constant-noise coordinate `log(return)`, its Itô drift, and the change-of-variable Jacobian in the return likelihood. If the Ozaki working coordinate includes zero or negative values, its origin is placed one unit below its observed minimum for the variance formula. Both fits use one episode per transition. [Ozaki equations in Kirkby et al., section 3.3](https://www.jstatsoft.org/article/download/v113i04/4721#page=10)

A Peral–Verhulst path containing nonpositive returns is recorded as ineligible. Its fitted Xi predicts the first raw return and the logarithms of the competition rate, carrying capacity, and relative volatility. The white box simulates on the positive reward scale with four symmetric drift/noise splitting steps per episode. Overhead and instability use the resulting episode returns.

CIR fits strictly positive episode returns on their original scale. Its Xi predicts the first return and the logarithms of the mean-reversion rate, long-run return, and square-root diffusion coefficient. Exact MLE and the white box use the scaled noncentral chi-square transition. Kessler fits on the return scale. Ozaki uses the constant-noise coordinate `2 * sqrt(return)` and includes its Jacobian in the likelihood.

Append `--plan` to display the episode budget for the current setup. A normal launch loads completed DQN runs and trains any missing ones. Append `--cache-only` to fit and evaluate exclusively from saved DQN data. In this mode a missing wet experiment or held-out realization stops the run and displays the required file.

Within a pool size, a fit for M wet experiments uses the first M experiments. Each process–scheme pair reuses its per-path estimates across larger values of M. All fitted matrices are compared against the same references using paired margin sequences, widths, and synchronization decisions.

The experiment writes `model_calibration_results.pkl` and `model_calibration_results.png` in this folder. The pickle's `method_results[(process_id, fitting_scheme_id)]` gives the fitted matrices, scenario seeds and margins, round increments, horizon totals, and separate RMSE and RMSPE values for that pair. A single-pair result also exposes the original top-level fields. The figure has one row per pair with panels for overhead and instability. The shaded regions are pointwise 90% bootstrap intervals over paired validation scenarios when more than two are available. Undefined percentage errors or unsuccessful fits are shown as gaps. Individual calibration matrices and fit diagnostics are stored under `sweep_fits`.

## Saved trajectories

All paths below are relative to this `Model calibration` folder. Completed trajectories are saved as local pickle files as each subset, wet experiment, or validation scenario finishes.

| Folder under `trajectory_cache` | Data available for reuse |
| --- | --- |
| `training/wet_experiments_<id>/` | Each `wet_*.pkl` contains the warm-up returns and timing, pad widths, seeds, and every subset's receiver, features, ordered episode returns, and episode lengths. The `branches_*` folders checkpoint individual subset paths. |
| `black_box/` | Each `measured_validation_*.pkl` contains one held-out DQN realization, including every agent's episode returns in every round, margins, timing, exchange decisions, overhead and instability increments, and totals. |
| `white_box/<process_id>/<fitting_scheme_id>/<fit_id>/` | Each `scenario_*.pkl` contains one full simulated realization in the same round-by-round format, its calibration matrix, and a link to the paired black-box file. An identical fit and validation scenario reuse the saved realization. |

In either validation file, `run["rounds"][r]["episode_returns"][i]` gives agent `i`'s sequence of cumulative rewards per episode in round `r + 1`. Each pair's result indexes the files through `wet_data_directories`, `validation_cases[*]["reference_file"]`, and `surrogate_files[(agent_count, wet_count)]`.

DQN cache keys depend on the data-collection settings and seeds. All calibration methods share those files. The script also checks the previous locations for completed wet experiments, subset checkpoints, and measured validation runs, and copies matching files into the cache on first use.

## Single calibration configuration

Edit `../simulation parameters.json`. Run these commands from the **Cosmic Octopi project root** in Windows Command Prompt, using the LunarLander Python environment.

```cmd
"Lunar Lander\.venv\Scripts\python.exe" -m pip install -r "Lunar Lander\requirements.txt"
"Lunar Lander\.venv\Scripts\python.exe" "Lunar Lander\model_calibration.py"
```

The second command collects wet experiments, fits the matrix, and validates it against separate DQN runs. Append `collect`, `fit`, or `validate` to run a single stage. Each completed wet experiment and measured validation scenario is cached under this folder. Increasing the wet experiment count reuses the previous experiments.

## Simulation parameters

| Parameter | Meaning |
| --- | --- |
| `gamma_learn`, `gamma_break` | Mean durations of independent exponential learning and break periods, in the same simulated time units. Each agent starts active. |
| `gamma_step` | Duration of one Gym step. A learning period of length X supplies floor(X / gamma_step) steps. A flight can span several periods. |
| `mean_flag_distance`, `gamma_flag` | Mean and variance of the Gamma distribution for pad width in percent of screen width. Widths above 100% are redrawn as in the other LunarLander experiments. Zero variance gives a fixed width. |
| `ROUND`, `horizon` | Completed episodes per agent between exchanges and number of scheduled exchanges, respectively. Gym termination and time-limit truncation both complete a flight. |
| `gamma_sync` | Independent probability that a waiting agent participates in the exchange. A missed exchange leaves that agent's local Q-network in place. |
| `temperature`, `scaling_constant` | Paper temperature τ in the freshness factor exp(Δ/τ), and positive magnitude of the negative exponent used for instability. |
| `fitness_margin` | Constant margin for a standalone run. The Python function also accepts one margin per round. Validation draws a margin sequence from the configured interval. |

An agent that reaches its episode quota waits with its learning clock paused. The last arrival opens the exchange. All agents then resume. Learning and break durations determine arrival times. With this episode barrier they leave each agent's episode quota fixed. A participating agent reports the returns earned since its last exchange. Its freshness is −1 after consecutive exchanges, −2 after one missed exchange, and so on.

The first nonempty exchange seeds the global model. Subsequent uploads must pass the fitness-margin test. A new global model is broadcast to exchange participants. If nobody uploads, a returning agent with freshness ≤ −2 can still receive the previous global model under Algorithm 1. FedAvg averages the contributors' online Q-networks equally, as in the LunarLander notebook. Replay, target networks, optimizers, and exploration schedules stay local.

Each round records the candidate, contributor, and receiver IDs, candidate freshness, and the global model version last received by each agent. Round zero identifies the shared initial weights.

## Wet experiments and validation

Each wet experiment starts a new pool and warms up every agent for exactly `ROUND` completed flights. For each nonempty subset, the code averages its models and selects a receiver uniformly from the whole wet pool. Each branch starts from the receiver's warm-up state with the averaged online model. The receiver trains for `post_aggregation_episodes` complete flights on its own pad. Branches for the same receiver use the same continuation seed.

The four regression inputs are the arithmetic mean of the contributors' mean warm-up returns, subset size, receiver pad width, and an intercept. The targets are the first raw episode return and the logarithms of the OU mean-reversion rate, long-term reward, and volatility. The Cosmic Octopi PyMLE estimator fits the episode transitions. The fit report includes convergence and bound hits, including fits at the positive lower bound on the long-term reward. LunarLander returns retain their native signed scale.

The black box records the two increment histories and their totals. Uplink overhead counts the uploaded online parameters in KiB. Instability follows Eqs. 18–22, summing each reporting agent's mean over its complete episodes. The upper reference is the highest return observed so far or zero, whichever is larger. The lower reference uses the current and preceding round. A round with no reports contributes zero to both histories.

Validation runs the measured and simulated boxes on the same widths, candidate schedule, and fitness margins. Each makes its own upload decisions. RMSE and RMSPE compare the two horizon totals separately across scenarios. RMSPE is undefined for an objective when any reference total is zero.

| Output | Contents |
| --- | --- |
| `Xi_matrix.json` | Fitted 4 × 4 matrix, feature and target order, and fit settings |
| `calibration_fit.pkl` | Per-path fit diagnostics and the regression design |
| `validation_results.pkl` | Paired increment histories, horizon totals, and validation errors |

To run a single black box, or use its calibrated white-box mode after fitting, run either command below.

```cmd
"Lunar Lander\.venv\Scripts\python.exe" "Lunar Lander\blackbox.py"
"Lunar Lander\.venv\Scripts\python.exe" "Lunar Lander\blackbox.py" --simulated-rewards
```
