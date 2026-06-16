# Water Level Control RL Code Explanation

This document explains the reinforcement-learning-based water-level control
code in the `RL_code` folder. The main goal is not to hard-code one successful
path, but to learn the water-tank dynamics from collected data, train a DQN
controller on top of the learned dynamics, and validate the policy across
multiple targets, initial levels, and held-out dynamics models.

Project folder:

```text
.\RL_code
```

## 1. Overall System Design

The code is organized into four major stages.

```text
data/*.csv, *.xlsx
        |
        v
pump_data.py
  - Load multiple trial files automatically
  - Filter valid rows
  - Convert 0.5 s logs into 3 s control steps
  - Build h/u lag features
        |
        v
dynamics_model.py + train_dynamics_model.py
  - Train a LASSO-based pump dynamics model
  - Predict delta_h = h_next - h instead of directly predicting h_next
  - Save pump_dynamics_model.npz
  - Save leave-one-batch-out models
        |
        v
pump_env.py + dqn_agent.py + train_dqn_controller.py
  - Use the learned dynamics model as a simulator
  - Train a DQN to select pump action u every 3 seconds
  - Save dqn_controller.pth
        |
        v
evaluate_dqn_controller.py / evaluate_global_controller.py / run_real_dqn_controller.py
  - Evaluate on the official scenario and random target settings
  - Validate on a global grid and held-out dynamics models
  - Run the trained controller on the real camera/pump hardware
```

Except for `run_real_dqn_controller.py`, the code does not directly move the
real water tank. The DQN is trained and evaluated on a learned dynamics model.
During the real hardware run, the dynamics model does not generate the next
water level; the current level measured by the camera becomes the next
observation.

## 2. File Structure and Roles

### `settings.py`

This file stores shared configuration values. The settings are separated into
two dataclasses, `DynamicsConfig` and `ControllerConfig`, so that the same
values are used consistently across the codebase.

`DynamicsConfig` contains:

- Data path: `data`
- Dynamics model file: `pump_dynamics_model.npz`
- Control period: `3.0 s`
- Number of pump action lags: `8`
- Number of water-level lags: `3`
- Tank height: `8.0 cm`
- Height bins for coverage analysis
- Action range: `8..14`

`ControllerConfig` contains:

- Discount factor `gamma = 0.99`
- Learning rate `3e-4`
- Hidden layer size `128`
- Replay buffer size `50000`
- Batch size `128`
- Target network update period `500`
- Epsilon-greedy schedule: `1.0 -> 0.05`, decay `0.992`
- Default number of episodes: `800`
- Episode length: `400 steps`
- Action range `8..14`
- Training episode mixture:
  - 50% final scenario
  - 30% random setpoint
  - 20% recovery scenario

These settings are centralized because changing the state dimension or action
range affects the dynamics model, the RL environment, and the DQN checkpoint
together. For example, changing the action range from `8..12` to `8..14`
also changes the output dimension of the DQN.

### `pump_data.py`

This file handles data loading and feature construction.

Older experiments used a manually merged Excel file named `pump_data.xlsx`.
The current structure automatically reads every `.csv`, `.xlsx`, and `.xls`
file in the `data` folder. Each file is treated as one trial or batch.

This approach has three advantages:

- New trials can be added without manually merging Excel files.
- Batch-level holdout validation becomes possible.
- It is easier to identify whether the model fails on a specific trial.

The preprocessing flow is:

1. If a `valid` column exists, keep only rows where `valid == 1`.
2. Normalize column names.
   - `time_s -> t`
   - `h2_cm -> h`
   - `u -> u`
   - `batch -> batch_id`
3. Sort each batch by time.
4. If the original data is sampled around every 0.5 seconds, estimate the
   stride corresponding to the 3-second control period and downsample.
5. Build the prediction target.
   - `h_next`
   - `delta_h = h_next - h`
6. Build lag and accumulated-flow proxy features.
   - `u_lag_1..8`
   - `h_lag_1..3`
   - `dh_lag_1`, `dh_lag_2`
   - `u_mean_3`, `u_mean_5`, `u_mean_8`

Lag features are included because the second tank level `h2` alone does not
fully describe the system state. The first tank level and the amount of water
remaining in the pipes are not directly observed, so recent pump inputs and
recent water-level changes are used as proxy features for the hidden state.

### `dynamics_model.py`

This file trains, saves, and loads the pump dynamics model from collected data.
The current dynamics model is LASSO regression. The prediction target is
`delta_h = h_next - h`, not `h_next` itself.

```text
delta_h = f(h, sqrt_h, u, u_lag_1..8, u_mean_3/5/8, h_lag_1..3, dh_lag_1/2)
h_next = h + delta_h
```

Directly predicting `h_next` can make the current level `h` dominate the
regression and produce an artificially high R2 score. From a control
perspective, the more meaningful question is how much the level changes over
the next 3 seconds, which is why the model predicts `delta_h`.

LASSO is used because:

- It can shrink unnecessary feature coefficients toward zero.
- Its linear form supports direct interpretation of feature effects.
- It helps reduce overfitting when the dataset is not very large.

The saved `pump_dynamics_model.npz` file contains:

- Scaler mean and standard deviation
- LASSO coefficients and intercept
- Coefficients converted back to original units
- Residual standard deviation
- Action list
- Height range
- Lag counts
- Coverage table

The coverage table records the number of samples for each `(h bin, action)`
combination. The RL environment uses it to penalize actions in regions where
the dataset has very low coverage.

### `train_dynamics_model.py`

This is the CLI entry point for training the dynamics model.

Command:

```powershell
python .\train_dynamics_model.py
```

By default, it reads all `.csv`, `.xlsx`, and `.xls` files in `.\data`.

Outputs:

- `pump_dynamics_model.npz`
- `dynamics_validation_report.csv`
- `pump_dynamics_model_holdout_batch_*.npz`

When multiple batches exist, the script performs leave-one-batch-out validation.
One batch is held out as the validation set, and the model is retrained on the
remaining batches. These holdout dynamics models are later used to stress-test
the DQN policy.

### `dynamics_validation.py`

This file evaluates the robustness of the dynamics model. It does not only
check one-step R2; it also reports:

- One-step `delta_h` RMSE/MAE/R2
- One-step `h_next` RMSE/MAE/R2
- Recursive rollout RMSE/MAE/final error
- Action coverage summary
- Low-coverage state-action warnings

In the current validation report, one-step `h_next` R2 is generally high,
around `0.988..0.998`. However, `delta_h` R2 is much lower, and recursive
rollout error can accumulate for some batches. For example, the held-out batch
2 rollout RMSE is about `1.90 cm`.

This means:

- The model can look strong under one-step prediction metrics.
- The controller uses the model recursively for hundreds of steps, so rollout
  validation is more important.
- Large rollout drift on some batches indicates that data coverage or hidden
  state representation may still be insufficient.

Therefore, the dynamics model is a useful one-step starting point, but it should
not be described as fully robust for real hardware by itself. Holdout dynamics
evaluation and global controller evaluation were added to reduce this risk.

### `pump_env.py`

This file defines the reinforcement learning environment used by the DQN. It
does not depend on the Gym package, but the internal structure follows the same
idea.

```text
state -> DQN -> action u -> learned dynamics model -> next h -> reward
```

#### State Design

The current state dimension is 12.

```text
state = [
  h2 / tank_height,
  target / tank_height,
  error / tank_height,
  clipped_integral_error / integral_limit,
  u_lag_1,
  u_lag_2,
  u_lag_3,
  h_lag_1,
  h_lag_2,
  h_lag_3,
  u_mean_30s,
  u_mean_60s
]
```

All water levels are normalized by tank height. Pump speed values are
normalized by the action range.

The important parts of this state design are `u_lag` and `u_mean_30s/60s`.
In the real system, the first tank level and remaining water in the pipes are
not directly visible, but they affect future changes in `h2`. Recent pump
actions and moving averages help represent this hidden state indirectly.

#### Action Design

The current action space is a discrete pump-speed set.

```text
u in [8, 9, 10, 11, 12, 13, 14]
```

For each state, the DQN outputs Q-values for these 7 actions and selects the
action with the highest Q-value.

Actions `13` and `14` were included to allow faster upward movement. However,
they may have relatively limited real data coverage. If the dataset does not
cover an action well, the dynamics model must extrapolate, so additional real
trial data is required before relying on those actions.

#### Reward Design

The reward in the main `RL_code` folder is not simply `-error^2`. It uses a
shaping reward aligned with the pass/fail objective.

Components:

- Base tracking penalty: `-(error / tank_height)^2`
- Bonus for entering the target band
- Penalty based on distance from the target band
- Tight-error bonus near the target
- Switching penalty for rapid pump action changes
- Coverage penalty for low-data `(h, u)` combinations

Because of these shaping terms, episode reward can become positive. This does
not violate Q-learning; it only reflects the chosen reward scale. The policy
objective is still to reduce water-level error and band violations.

If a strictly non-positive reward version is needed for comparison, a
negative-only reward variant can be kept separately. The current main code uses
reward shaping because it more directly reflects the final pass/fail objective.

### `dqn_agent.py`

This file implements the DQN agent.

Main components:

- `ReplayBuffer`
  - Stores `(state, action, reward, next_state, done)` transitions
  - Buffer size `50000`
- `QNetwork`
  - Input: state dimension 12
  - Hidden layer: 128 units, ReLU
  - Hidden layer: 128 units, ReLU
  - Output: 7 actions
- `DQNAgent`
  - Epsilon-greedy exploration
  - Online Q-network
  - Target Q-network
  - AdamW optimizer
  - Smooth L1 loss
  - Gradient clipping

The update rule follows standard DQN.

```text
Q_target = reward + gamma * max_a Q_target(next_state, a)
loss = SmoothL1Loss(Q_online(state, action), Q_target)
```

The target network periodically copies weights from the online network to
stabilize Q-learning.

### `controller_training.py`

This file generates training episodes and runs the DQN training loop.

The training set mixes three episode types.

```text
50% final scenario:
  init h = 4.0
  target 5.2 for 200 steps
  target 4.5 for 200 steps

30% random setpoint:
  random initial h
  random target in 4.0..5.8

20% recovery:
  start from low/high water level
  target is 5.2 or 4.5
```

This design is used because:

- Training only on the final scenario can overfit to one path.
- Random targets help address random-target testing.
- Recovery episodes teach the controller to return to the band after leaving it.

The goal is not to memorize one final path, but to learn a controller that can
enter and remain within the target band across different initial levels and
targets.

### `train_dqn_controller.py`

This is the CLI entry point for DQN training.

Command:

```powershell
python .\train_dqn_controller.py --episodes 800 --plot
```

Flow:

1. Load `pump_dynamics_model.npz`.
2. Create `PumpLevelControlEnv`.
3. Train the DQN.
4. Save `dqn_controller.pth`.
5. Evaluate the greedy policy on the final scenario.
6. Save `dqn_scenario_trace.csv`.
7. If `pump_dynamics_model_holdout_batch_*.npz` files exist, evaluate the same
   policy on each held-out dynamics model.

Holdout dynamics evaluation is included because a policy that passes only on
one dynamics model is not necessarily robust to real hardware mismatch. If the
same policy behaves similarly across models trained with one batch removed, the
risk of hardware mismatch is reduced.

### `controller_evaluation.py`

This helper file runs the trained controller in scenarios and computes
performance metrics.

Main functions:

- `run_scenario()`
  - Creates a greedy rollout with phase-specific targets
  - Records `time_s`, `setpoint`, `h`, `u`, `reward`, and `abs_error`
- `summarize_trace()`
  - RMS error
  - Mean error
  - Max error
- `evaluate_pass_fail()`
  - Computes the target +/-10% band
  - Checks whether the level enters and remains inside the band
  - Checks whether settling time is less than 600 seconds
- Plotting functions

The control accuracy criterion is implemented directly here.

```text
low  = target * 0.9
high = target * 1.1
pass = enter_and_remain_in_band and settling_time < 600 s
```

### `evaluate_dqn_controller.py`

This CLI loads the saved `dqn_controller.pth` and runs simulation tests.

Official final scenario simulation:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 200 --phase2-setpoint 4.5 --phase2-steps 200 --plot
```

`200 steps * 3 s = 600 s = 10 min`.

For an evaluation with two random targets, only the target values need to be
changed.

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 4.8 --phase1-steps 200 --phase2-setpoint 5.6 --phase2-steps 200 --plot
```

The simulation trace is saved to `dqn_test_trace.csv`.

### `evaluate_global_controller.py`

This script evaluates whether the policy works over a wider range of conditions,
not only on one specific path.

Evaluation setup:

- Multiple initial water-level grid values
- Multiple target-pair grid values
- Full dynamics model
- Leave-one-batch-out holdout dynamics models
- Optional noisy rollout

Output files:

- `global_controller_report.csv`
- `global_controller_phase_report.csv`
- `global_controller_summary.csv`
- `global_pass_rate_heatmap.csv`
- `global_eval_plots/*.png`

Current results from `global_controller_summary.csv`:

```text
n_cases: 1960
n_phase_cases: 3920
scenario_pass_rate: 1.0
phase_pass_rate: 1.0
rms_error_mean: 0.265 cm
rms_error_p95: 0.510 cm
rms_error_max: 0.627 cm
settling_time_p95: 90 s
settling_time_max: 147 s
low_coverage_fraction_mean: 0.144
```

These results support that, in model-based simulation, the policy passes not
only the final scenario but also a broader set of target and initial-state
combinations. However, the evaluation is still based on learned dynamics, so it
does not guarantee real hardware performance by itself.

### `run_real_dqn_controller.py`

This file runs the DQN controller on the real camera/pump hardware.

Example command:

```powershell
python .\run_real_dqn_controller.py --hardware-dir "..\data_collecting" --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 220 --phase2-setpoint 4.5 --phase2-steps 220
```

`--hardware-dir` points to the data-collection hardware code that provides:

- YOLO model path
- Camera index
- `SecondTankLevelDetector`
- `PwmSpeedPumpController`

Runtime flow:

```text
camera frame
  -> YOLO detector measures h2_cm
  -> Build DQN state
  -> Select action from dqn_controller.pth
  -> pump.set_speed(u)
  -> Repeat every 3 seconds
  -> Save real_runs/real_dqn_trace_*.csv
```

During real runtime, the learned dynamics model does not simulate the water
level. It is loaded only to recover metadata such as state dimension, action
list, history length, tank height, and control period. The real next water
level comes from the camera measurement.

Outputs:

- `real_runs/real_dqn_trace_*.csv`
- `.xlsx` report if `openpyxl` is installed
- Pass/fail table based on the recorded trace at the end

In the current real hardware test, overshoot above 5.8 cm was observed while
tracking the 5.2 cm target. This indicates mismatch between the learned dynamics
model and the physical system.

Possible causes:

- The minimum action is `u=8`, so the pump cannot fully stop or use a weaker
  command within the current action space.
- Tank1 and pipe delay can keep increasing `h2` after the pump command is
  reduced.
- Data coverage for `u=13`, `u=14`, and several height regions is limited.
- Recursive rollout drift was large for some held-out batches.

The main runtime does not overwrite the DQN action with a rule-based safety
guard. It sends the action selected by the DQN based on the camera measurement.
Improving real hardware pass rate would require additional data and action
space redesign, especially including lower or off actions.

## 3. Core Reinforcement Learning Rationale

### Why DQN?

The water-tank control action is a discrete pump speed.

```text
u = 8, 9, 10, 11, 12, 13, 14
```

Since the controller chooses one speed from a small discrete set, DQN is a
natural fit. DQN takes the state as input and outputs the expected return for
each action.

```text
Q(s, u=8), Q(s, u=9), ..., Q(s, u=14)
```

At runtime, the controller selects the action with the highest Q-value.

### Why train a dynamics model first?

Training DQN directly on the real water tank would be risky and slow. The water
level could go too high or too low, and hundreds of real episodes would be
impractical.

The project therefore builds a model-based simulator first.

```text
real data -> learned dynamics model -> simulated RL environment -> DQN training
```

Advantages:

- Many episodes can be trained without repeatedly operating the real hardware.
- Multiple targets and initial conditions can be tested quickly.
- Holdout dynamics models can be used to evaluate policy robustness.

Limitations:

- If the dynamics model is wrong in a region, the DQN may learn a wrong action.
- Extrapolation can occur in low-coverage state/action regions.

Coverage penalties and global evaluation were added to address these risks.

### Is data selection active inside DQN?

The current code is not an active-learning system that collects new real data
while DQN is training. The DQN does not automatically request additional real
experiments in low-data regions.

Instead, the data selection issue is reflected as follows:

1. `pump_data.py` automatically collects multiple trial files.
2. `dynamics_model.py` saves an `(h, u)` coverage table.
3. `pump_env.py` applies a reward penalty when the policy selects low-coverage
   actions.
4. `evaluate_global_controller.py` reports low-coverage fraction and worst-case
   scenarios.

Therefore, the current approach is best described as offline-data-based
model-based RL with coverage-aware policy learning, not active data collection.

## 4. Current Result Interpretation

### Dynamics Model

Based on `dynamics_validation_report.csv`, one-step `h_next` R2 is close to
`0.99` in most cases. However, that metric alone should not be used to claim
full robustness.

More important observations are:

- Predicting `delta_h` is harder, so its R2 is lower.
- Recursive rollout can accumulate error for some held-out batches.
- Batch 2 rollout RMSE is about `1.90 cm`, which is relatively large.

Thus, the dynamics model is strong for local one-step prediction but still has
limitations in long-horizon simulation due to data coverage and hidden-state
representation.

### DQN Simulation Evaluation

Global evaluation results:

```text
1960 scenario pass rate: 100%
3920 phase pass rate: 100%
RMS error mean: 0.265 cm
RMS error p95: 0.510 cm
Max settling time: 147 s
```

Compared with the control criterion of settling within 10 minutes, the
simulation result has a large margin. `147 s` is much shorter than 10 minutes.

This means the learned policy was not only tuned to one official scenario. It
was validated across a grid of initial levels and target pairs in 1960
model-based scenarios, and every scenario entered and remained inside the
target +/-10% band within 10 minutes.

This result should still be distinguished from real hardware performance,
because the simulation uses the learned dynamics model.

### Current Limitations in Real Hardware Testing

In real hardware testing, the water level overshot above 5.8 cm while moving
toward the 5.2 cm target. The DQN controlled the learned simulation well, but
the physical system rose more strongly because of minimum pump speed and tank1
delay.

The better improvement direction is to revise the RL setup rather than add a
rule-based override. A rule-based guard may help the pass rate, but it weakens
the claim that the controller is learned by reinforcement learning.

Improvement directions:

- Include `u=0` or lower pump speeds in the action space.
- Collect low-action data such as `u=0, 4, 6, 8` around 5.0..5.8 cm.
- Add balanced `u=8..14` data across 4.0..5.8 cm.
- Add recovery data after overshoot.
- Retrain the dynamics model and DQN on the new data.
- Revalidate with global evaluation and a short real hardware dry run.

## 5. Evaluation Criteria Alignment

### Control Accuracy (20 pts)

Key explanation points:

- The DQN policy is evaluated using the target +/-10% band.
- Settling time is computed as the first time the level enters the band and
  remains inside it.
- In simulation, the policy achieved 100% pass rate over 1960 scenarios.
- The evaluation includes not only the final scenario, but also random target
  pairs and multiple initial water levels.

Related files:

- `controller_evaluation.py`
- `evaluate_dqn_controller.py`
- `evaluate_global_controller.py`

### Data (20 pts)

Key explanation points:

- Multiple trial files can be placed in the `data` folder and loaded
  automatically.
- Rows are filtered using `valid == 1`.
- Raw logs sampled around every 0.5 seconds are downsampled to the 3-second
  control period.
- `u_lag`, `h_lag`, and `u_mean` features compensate for hidden tank state.
- Leave-one-batch-out validation checks trial-level generalization.
- The coverage table identifies insufficient `(h, u)` combinations.

Related files:

- `pump_data.py`
- `dynamics_validation.py`
- `train_dynamics_model.py`

### Control Code Explanation (40 pts)

Key explanation points:

- The full pipeline is separated into data loading, dynamics modeling, RL
  environment, DQN, evaluation, and real runtime.
- The dynamics model predicts `delta_h` using LASSO.
- The DQN state includes target/error terms and hidden-state proxy features.
- The action is discrete pump speed `8..14`.
- The reward considers tracking error, target-band maintenance, action
  switching, and data coverage.
- Training episodes mix final, random, and recovery scenarios to reduce
  overfitting.
- The saved checkpoint `dqn_controller.pth` is used directly in the real
  runtime.

Related files:

- `settings.py`
- `dynamics_model.py`
- `pump_env.py`
- `dqn_agent.py`
- `controller_training.py`
- `train_dqn_controller.py`
- `run_real_dqn_controller.py`

### Submission Structure (20 pts)

Submission structure:

1. Problem definition: settle to two target levels within 10 minutes and remain
   within the +/-10% band.
2. Data collection: multiple trials, valid filtering, 3-second downsampling.
3. Dynamics model: LASSO `delta_h` model, lag features, validation.
4. RL design: state, action, reward, and DQN structure.
5. Training strategy: final/random/recovery episode mixture.
6. Evaluation: final scenario, holdout dynamics, and global grid.
7. Real hardware connection: camera measurement -> DQN action -> pump command.
8. Limitations and improvement directions: hardware overshoot and need for lower/off
   action data.

## 6. Execution Commands

Move to the working folder:

```powershell
cd .\RL_code
```

Train the dynamics model:

```powershell
python .\train_dynamics_model.py
```

Train the DQN:

```powershell
python .\train_dqn_controller.py --episodes 800 --plot
```

Official scenario simulation:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 200 --phase2-setpoint 4.5 --phase2-steps 200 --plot
```

Random target simulation example:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 4.8 --phase1-steps 200 --phase2-setpoint 5.6 --phase2-steps 200 --plot
```

Global evaluation:

```powershell
python .\evaluate_global_controller.py
```

Real hardware test:

```powershell
python .\run_real_dqn_controller.py --hardware-dir "..\data_collecting" --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 220 --phase2-setpoint 4.5 --phase2-steps 220
```

`200 steps` is exactly 10 minutes, and `220 steps` is 11 minutes. For an
evaluation period specified as exactly 10 minutes, use `200`. For experiments
that record a longer post-settling maintenance period, `220` can be used.
