# RL_code

This folder separates the project into two stages:

1. Learn and validate the pump dynamics model.
2. Train and evaluate a DQN controller on that learned model.

## Recommended Run Order

Train the dynamics model:

```powershell
python .\train_dynamics_model.py
```

By default this reads every `.csv`, `.xlsx`, and `.xls` trial file in `.\data`.
Each file is treated as one trial/batch. If you created a merged Excel file
yourself, you can pass it explicitly:

```powershell
python .\train_dynamics_model.py --data .\pump_data.xlsx
```

Optional plots:

```powershell
python .\train_dynamics_model.py --plot
```

This creates:

- `pump_dynamics_model.npz`
- `dynamics_validation_report.csv`
- `pump_dynamics_model_holdout_batch_*.npz` when at least two trial batches exist

Train the DQN controller:

```powershell
python .\train_dqn_controller.py --episodes 800 --plot
```

This creates:

- `dqn_controller.pth`
- `dqn_scenario_trace.csv`

The controller state contains hidden-tank proxies:

- current `h2`, target, error, clipped integral error
- recent pump actions `u_lag_1..u_lag_3`
- recent `h2` lags from the dynamics model
- `u_mean_30s` and `u_mean_60s`

Because of this state design, retrain `dqn_controller.pth` after changing the
dynamics/state code. Older DQN checkpoints with a different state dimension will
not load correctly.

During DQN training, episodes are mixed by default:

- 50% official final scenario: `4.0 -> 5.2` for 10 minutes, then `4.5` for 10 minutes
- 30% random setpoint in `4.0..5.8`
- 20% recovery episodes from low/high water levels

After training, the script also evaluates the policy on
`pump_dynamics_model_holdout_batch_*.npz` if those files exist.

The controller action space is `u = 8..14` by default. If the current dataset
does not contain `u=13` or `u=14`, the dynamics model will extrapolate there, so
collect real data at those speeds before trusting a final hardware run.

Evaluate a saved DQN controller:

```powershell
python .\evaluate_dqn_controller.py --plot
```

Official final-test simulation command:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 200 --phase2-setpoint 4.5 --phase2-steps 200 --plot
```

Because the controller period is 3 seconds, `200` steps is 10 minutes. The
evaluation script checks the random-target style criterion for each phase:

- target band: `target * 0.9 <= h <= target * 1.1`
- settling time: enter and remain inside the band in less than 10 minutes

Run the trained DQN controller on the real camera/pump hardware:

In the submitted folder layout, `data_collecting` is next to `RL_code`, so the
default hardware path already points to `..\data_collecting`. You can also pass
it explicitly:

```powershell
python .\run_real_dqn_controller.py --hardware-dir "..\data_collecting" --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 200 --phase2-setpoint 4.5 --phase2-steps 200
```

Use `--no-display` if the camera preview is not needed. This script loads
`dqn_controller.pth`, reads the current level from the camera, sends a pump
speed every 3 seconds, logs `real_runs/real_dqn_trace_*.csv`, and prints the
same pass/fail band check at the end.

## File Roles

- `settings.py`: shared constants and config dataclasses
- `pump_data.py`: CSV/Excel trial loading, 3-second resampling, lag features
- `dynamics_model.py`: LASSO dynamics model training and saved-model loading
- `dynamics_validation.py`: one-step metrics, recursive rollout, coverage report
- `pump_env.py`: RL environment using the learned pump dynamics
- `dqn_agent.py`: replay buffer, Q-network, DQN agent
- `controller_training.py`: DQN training loop
- `controller_evaluation.py`: scenario rollout, metrics, plots
- `train_dynamics_model.py`: CLI entry point for dynamics model training
- `train_dqn_controller.py`: CLI entry point for DQN training
- `evaluate_dqn_controller.py`: CLI entry point for DQN testing
- `run_real_dqn_controller.py`: real camera/pump DQN runtime loop

## Data Collection Priority

The current data is strongly concentrated around `u=9`. New data should focus on balanced state/action coverage near the final task range.

High priority:

- `h = 4.0 to 5.8 cm`, actions `u = 8, 9, 10, 11`
- `h = 4.0 to 5.8 cm`, faster actions `u = 12, 13, 14`
- recovery data from `h = 3.0 to 4.0 cm`
- recovery data from `h = 5.8 to 6.2 cm`

Avoid spending too much time on very wide random exploration outside the useful operating region unless the final task requires it.
