"""Evaluation helpers for trained DQN controllers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dqn_agent import DQNAgent
from pump_env import PumpLevelControlEnv


def run_scenario(
    agent: DQNAgent,
    env: PumpLevelControlEnv,
    init_h: float = 4.0,
    phases: tuple[tuple[float, int], ...] = ((5.2, 200), (4.5, 200)),
) -> pd.DataFrame:
    first_setpoint = phases[0][0]
    state = env.reset(init_h=init_h, setpoint=first_setpoint)
    rows = []
    step_index = 0

    for phase_idx, (setpoint, n_steps) in enumerate(phases, start=1):
        env.setpoint = float(setpoint)
        for phase_step in range(n_steps):
            action = agent.select_action(state, training=False)
            next_state, reward, h_next, u = env.step(action)
            rows.append(
                {
                    "step": step_index,
                    "time_s": step_index * env.dynamics.control_period_s,
                    "phase": phase_idx,
                    "phase_step": phase_step,
                    "time_in_phase_s": phase_step * env.dynamics.control_period_s,
                    "setpoint": setpoint,
                    "h": h_next,
                    "u": u,
                    "reward": reward,
                    "abs_error": abs(setpoint - h_next),
                }
            )
            state = next_state
            step_index += 1

    return pd.DataFrame(rows)


def summarize_trace(trace: pd.DataFrame) -> dict[str, float]:
    return {
        "rms_error": float(np.sqrt(np.mean(trace["abs_error"].to_numpy() ** 2))),
        "mean_error": float(np.mean(trace["abs_error"])),
        "max_error": float(np.max(trace["abs_error"])),
    }


def _enter_and_remain(values: np.ndarray, low: float, high: float) -> tuple[bool, int | None]:
    in_band = (values >= low) & (values <= high)
    for idx in range(len(values)):
        if bool(np.all(in_band[idx:])):
            return True, idx
    return False, None


def evaluate_pass_fail(
    trace: pd.DataFrame,
    tolerance_ratio: float = 0.10,
    max_settling_time_s: float = 600.0,
) -> pd.DataFrame:
    """Evaluate random-target control criteria.

    A phase passes when the level enters the target band
    `[target * (1 - tolerance), target * (1 + tolerance)]` and remains there
    with settling time strictly below 10 minutes by default.
    """
    if "phase" in trace.columns:
        phase_ids = trace["phase"]
    else:
        phase_ids = trace["setpoint"].ne(trace["setpoint"].shift()).cumsum()

    rows = []
    for interval, (_, segment) in enumerate(trace.groupby(phase_ids, sort=False), start=1):
        segment = segment.copy()
        setpoint = float(segment["setpoint"].iloc[0])
        low = setpoint * (1.0 - tolerance_ratio)
        high = setpoint * (1.0 + tolerance_ratio)
        values = segment["h"].to_numpy(dtype=float)
        if len(values) == 0:
            rows.append({
                "interval": interval,
                "setpoint": setpoint,
                "low": low,
                "high": high,
                "samples": 0,
                "all_in_band": False,
                "enter_and_remain": False,
                "settling_time_s": float("nan"),
                "enter_time_s": float("nan"),
                "min_h": float("nan"),
                "max_h": float("nan"),
                "pass": False,
            })
            continue

        in_band = (values >= low) & (values <= high)
        enter_and_remain, enter_idx = _enter_and_remain(values, low, high)
        if enter_idx is None:
            enter_time = float("nan")
        elif "time_in_phase_s" in segment.columns:
            enter_time = float(segment.iloc[enter_idx]["time_in_phase_s"])
        else:
            enter_time = float(segment.iloc[enter_idx]["time_s"] - segment.iloc[0]["time_s"])
        passed = bool(enter_and_remain and enter_time < max_settling_time_s)
        rows.append({
            "interval": interval,
            "setpoint": setpoint,
            "low": low,
            "high": high,
            "samples": len(values),
            "all_in_band": bool(np.all(in_band)),
            "enter_and_remain": bool(enter_and_remain),
            "settling_time_s": enter_time,
            "enter_time_s": enter_time,
            "min_h": float(np.min(values)),
            "max_h": float(np.max(values)),
            "pass": passed,
        })

    return pd.DataFrame(rows)


def plot_training_and_scenario(
    rewards: list[float],
    losses: list[float],
    scenario: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    fig.suptitle("DQN Pump Controller", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(rewards, color="tab:green", alpha=0.7)
    ax.set_title("Episode reward")
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(losses, color="tab:red", alpha=0.7)
    ax.set_title("Training loss")
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(scenario["time_s"], scenario["h"], label="h", color="tab:blue")
    ax.plot(scenario["time_s"], scenario["setpoint"], "--", label="setpoint", color="tab:red")
    ax.set_title("Greedy scenario tracking")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Level [cm]")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.step(scenario["time_s"], scenario["u"], where="post", color="tab:orange")
    ax.set_title("Greedy action")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pump u")
    ax.grid(alpha=0.3)

    plt.show()


def plot_scenario(trace: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    fig.suptitle("DQN greedy scenario test", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(trace["time_s"], trace["h"], label="Level h", color="tab:blue", linewidth=1.6)
    ax.plot(trace["time_s"], trace["setpoint"], "--", label="Setpoint", color="tab:red", linewidth=1.6)
    ax.set_ylabel("Level [cm]")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.step(trace["time_s"], trace["u"], where="post", color="tab:orange", linewidth=1.4)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pump action u")
    ax.grid(alpha=0.3)

    plt.show()
