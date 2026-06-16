# Three-Tank Water Level Control with DQN

This repository contains the final project code for applying reinforcement learning to a three-tank water-level control system.

The project consists of two main parts:

1. **Data collection from real hardware** using a camera-based YOLO detector and Arduino pump control.
2. **DQN-based controller training and evaluation** using a learned pump dynamics model.

## Repository Structure

```text
.
├── data_collecting/
│   ├── collect_h2_speed_data.py      # Real-hardware data collection loop
│   ├── level_detector.py             # YOLO-based water-level detector
│   ├── hardware.py                   # Pump/valve control wrapper
│   ├── py_arduino.py                 # Arduino communication helper
│   ├── sensing(YOLO)_model.pt        # Trained YOLO model for level detection
│   ├── data/                         # Raw water-level response CSV files
│   └── README_data_collection.md
│
├── RL_code/
│   ├── pump_data.py                  # Data loading, resampling, and feature construction
│   ├── dynamics_model.py             # LASSO-based pump dynamics model
│   ├── train_dynamics_model.py       # Dynamics model training entry point
│   ├── pump_env.py                   # Reinforcement learning environment
│   ├── dqn_agent.py                  # DQN agent, replay buffer, and Q-network
│   ├── train_dqn_controller.py       # DQN training entry point
│   ├── evaluate_dqn_controller.py    # Final scenario simulation test
│   ├── evaluate_global_controller.py # Global evaluation over multiple conditions
│   ├── run_real_dqn_controller.py    # Real-hardware DQN runtime loop
│   ├── dqn_controller.pth            # Trained DQN controller checkpoint
│   ├── pump_dynamics_model.npz       # Trained dynamics model
│   └── README.md
│
├── preprocessed_data_3s_interval.xlsx
├── requirements.txt
└── how_to_set_conda_environment.txt
```

## Environment Setup

```bash
conda create -n tank-rl-yolo python=3.10
conda activate tank-rl-yolo
pip install -r requirements.txt
```

The project was prepared for Python 3.10. The `requirements.txt` file includes PyTorch CPU wheels, OpenCV, Ultralytics, scikit-learn, pandas, matplotlib, and Arduino communication packages.

## Recommended Run Order

### 1. Train the pump dynamics model

```bash
cd RL_code
python train_dynamics_model.py
```

Optional validation plots:

```bash
python train_dynamics_model.py --plot
```

This produces or updates:

- `pump_dynamics_model.npz`
- `dynamics_validation_report.csv`
- `pump_dynamics_model_holdout_batch_*.npz`

### 2. Train the DQN controller

```bash
python train_dqn_controller.py --episodes 800 --plot
```

This produces or updates:

- `dqn_controller.pth`
- `dqn_scenario_trace.csv`

### 3. Evaluate the final test scenario in simulation

```bash
python evaluate_dqn_controller.py \
  --init-h 4.0 \
  --phase1-setpoint 5.2 \
  --phase1-steps 200 \
  --phase2-setpoint 4.5 \
  --phase2-steps 200 \
  --plot
```

Because the controller period is 3 seconds, 200 steps correspond to 10 minutes.

### 4. Run the trained controller on real hardware

```bash
python run_real_dqn_controller.py \
  --hardware-dir "../data_collecting" \
  --init-h 4.0 \
  --phase1-setpoint 5.2 \
  --phase1-steps 200 \
  --phase2-setpoint 4.5 \
  --phase2-steps 200
```

Use `--no-display` when the camera preview is not needed.

## Data Collection

For hardware data collection, see:

```text
data_collecting/README_data_collection.md
```

Basic order:

```bash
cd data_collecting
python check_camera.py
python camera_h2_test.py --model "sensing(YOLO)_model.pt"
python pump_pwm_speed_test.py --speed 8 --duration 5
python collect_h2_speed_data.py --model "sensing(YOLO)_model.pt"
```

## Notes

- The DQN action space is `u = 8, 9, 10, 11, 12, 13, 14`.
- The controller state includes the current water level, setpoint, error, clipped integral error, recent pump actions, recent water-level history, and short-term pump-action averages.
- The real-hardware test uses the official target sequence: 5.2 cm followed by 4.5 cm.
- If the dynamics model or state design is changed, the DQN controller should be retrained.

## Suggested Citation / Description

This project implements a modular pipeline for real-hardware water-level control:

```text
open-loop data collection → data preprocessing → learned dynamics model → DQN environment → DQN training → simulation/global evaluation → real-hardware test
```
