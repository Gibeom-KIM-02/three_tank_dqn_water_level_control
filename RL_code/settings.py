"""Shared configuration for pump dynamics and controller training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DynamicsConfig:
    data_path: Path = Path("data")
    model_file: Path = Path("pump_dynamics_model.npz")
    report_file: Path = Path("dynamics_validation_report.csv")
    control_period_s: float = 3.0
    n_u_lags: int = 8
    n_h_lags: int = 3
    tank_height_cm: float = 8.0
    random_seed: int = 42
    h_bins: tuple[float, ...] = (0.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 8.0)
    final_band_low: float = 4.0
    final_band_high: float = 5.8
    min_cell_count: int = 20
    action_min: int = 8
    action_max: int = 14


@dataclass(frozen=True)
class ControllerConfig:
    dqn_model_file: Path = Path("dqn_controller.pth")
    scenario_trace_file: Path = Path("dqn_scenario_trace.csv")
    test_trace_file: Path = Path("dqn_test_trace.csv")
    random_seed: int = 42
    gamma: float = 0.99
    learning_rate: float = 3e-4
    hidden_dims: int = 128
    buffer_size: int = 50000
    batch_size: int = 128
    min_buffer_size: int = 1000
    grad_clip: float = 1.0
    target_update_every: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.992
    default_episodes: int = 800
    steps_per_episode: int = 400
    integral_limit: float = 10.0
    setpoint_low: float = 4.0
    setpoint_high: float = 5.8
    init_h_low: float = 3.0
    init_h_high: float = 6.0
    action_min: int = 8
    action_max: int = 14
    final_phase1_setpoint: float = 5.2
    final_phase2_setpoint: float = 4.5
    final_phase1_steps: int = 200
    final_phase2_steps: int = 200
    final_episode_ratio: float = 0.50
    random_episode_ratio: float = 0.30
    recovery_episode_ratio: float = 0.20
    recovery_low_init: tuple[float, float] = (2.5, 3.5)
    recovery_high_init: tuple[float, float] = (5.8, 6.3)
    state_u_lag_count: int = 3
    u_mean_30s_steps: int = 10
    u_mean_60s_steps: int = 20
    tight_error_cm: float = 0.10
    tight_error_bonus: float = 0.05
    band_bonus: float = 0.03
    out_of_band_penalty: float = 0.40
    action_switch_penalty: float = 0.005
    coverage_min_count: int = 5
    coverage_penalty: float = 0.04
