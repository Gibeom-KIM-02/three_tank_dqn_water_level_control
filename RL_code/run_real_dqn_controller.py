"""Run the trained DQN controller on the real water-tank hardware.

This script connects the refactored RL code to the existing data-collection
hardware stack:

- camera + YOLO measurement from ``level_detector.py``
- pump speed command from ``hardware.py``

Unlike ``evaluate_dqn_controller.py``, this does not use the learned dynamics
model to simulate the next water level.  The dynamics model is loaded only to
recover the action list, history lengths, tank height, and control period used
when the DQN state was designed.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from controller_evaluation import evaluate_pass_fail
from dqn_agent import DQNAgent
from dynamics_model import PumpDynamicsModel
from settings import ControllerConfig, DynamicsConfig


DEFAULT_HARDWARE_DIR = Path(__file__).resolve().parent.parent / "data_collecting"
DEFAULT_REAL_OUTPUT_DIR = Path("real_runs")
TRACE_COLUMNS = [
    "step",
    "time_s",
    "phase",
    "phase_step",
    "time_in_phase_s",
    "setpoint",
    "target_low",
    "target_high",
    "h",
    "h_measured",
    "abs_error",
    "in_band",
    "valid",
    "used_fallback_h",
    "action_idx",
    "u",
    "tank_conf",
    "liquid_conf",
    "frame_ok",
]


@dataclass
class RuntimeMeasurement:
    h_cm: Optional[float]
    valid: bool
    tank_conf: Optional[float]
    liquid_conf: Optional[float]
    frame_ok: bool
    frame: object | None = None
    raw: object | None = None


class RealDqnControllerRuntime:
    def __init__(
        self,
        dynamics: PumpDynamicsModel,
        agent: DQNAgent,
        controller_config: ControllerConfig,
        invalid_policy: str = "hold",
    ) -> None:
        self.dynamics = dynamics
        self.agent = agent
        self.config = controller_config
        self.invalid_policy = invalid_policy
        self.actions = self._controller_actions(dynamics.actions)
        self.action_mid = 0.5 * (min(self.actions) + max(self.actions))
        self.action_scale = max(1.0, float(max(self.actions) - min(self.actions)))
        self.error_int = 0.0
        self.last_valid_h: Optional[float] = None
        self.last_u = int(np.median(self.actions))
        self.u_history = [float(self.last_u)] * self._u_memory_length
        self.h_history: list[float] = []

    def _controller_actions(self, observed_actions: list[int]) -> list[int]:
        configured = list(range(int(self.config.action_min), int(self.config.action_max) + 1))
        if configured:
            return configured
        return list(observed_actions)

    @property
    def state_dim(self) -> int:
        return 4 + self._state_u_lags + self.dynamics.n_h_lags + 2

    @property
    def _state_u_lags(self) -> int:
        return max(1, int(self.config.state_u_lag_count))

    @property
    def _u_memory_length(self) -> int:
        return max(
            self.dynamics.n_u_lags,
            self._state_u_lags,
            int(self.config.u_mean_30s_steps),
            int(self.config.u_mean_60s_steps),
        )

    def initialize_level(self, h_cm: float) -> None:
        self.last_valid_h = float(h_cm)
        self.h_history = [float(h_cm)] * self.dynamics.n_h_lags
        self.error_int = 0.0

    def build_state(self, h_cm: float, setpoint: float) -> np.ndarray:
        tank = self.dynamics.tank_height_cm
        error = setpoint - h_cm
        u_mean_30s = float(np.mean(self.u_history[: self.config.u_mean_30s_steps]))
        u_mean_60s = float(np.mean(self.u_history[: self.config.u_mean_60s_steps]))
        state = [
            h_cm / tank,
            setpoint / tank,
            error / tank,
            np.clip(self.error_int, -self.config.integral_limit, self.config.integral_limit)
            / self.config.integral_limit,
        ]
        state.extend(self._normalize_u(u) for u in self.u_history[: self._state_u_lags])
        state.extend(h / tank for h in self.h_history)
        state.append(self._normalize_u(u_mean_30s))
        state.append(self._normalize_u(u_mean_60s))
        return np.array(state, dtype=np.float32)

    def select_speed(self, h_cm: Optional[float], setpoint: float) -> tuple[int, int, float, bool]:
        """Return action_idx, u, h_for_state, used_fallback."""
        if h_cm is None:
            if self.last_valid_h is None:
                fallback_u = self._fallback_speed()
                return -1, fallback_u, float("nan"), True
            h_for_state = self.last_valid_h
            used_fallback = True
        else:
            h_for_state = float(h_cm)
            self.last_valid_h = h_for_state
            used_fallback = False

        self.error_int = float(np.clip(
            self.error_int + (setpoint - h_for_state) * self.dynamics.control_period_s,
            -self.config.integral_limit,
            self.config.integral_limit,
        ))
        state = self.build_state(h_for_state, setpoint)
        action_idx = self.agent.select_action(state, training=False)
        u = int(self.actions[action_idx])

        self.h_history = [h_for_state] + self.h_history[:-1]
        self.u_history = [float(u)] + self.u_history[:-1]
        self.last_u = u
        return action_idx, u, h_for_state, used_fallback

    def _fallback_speed(self) -> int:
        if self.invalid_policy == "off":
            return 0
        if self.invalid_policy == "median":
            return int(np.median(self.actions))
        return self.last_u

    def _normalize_u(self, u: float) -> float:
        return (float(u) - self.action_mid) / self.action_scale


def dqn_state_dim(dynamics: PumpDynamicsModel, config: ControllerConfig) -> int:
    return 4 + max(1, int(config.state_u_lag_count)) + dynamics.n_h_lags + 2


def make_output_path(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"real_dqn_trace_{stamp}.csv"


def write_header(writer: csv.writer) -> None:
    writer.writerow(TRACE_COLUMNS)


def csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        return f"{value:.6f}"
    return value


def write_excel_report(trace: pd.DataFrame, pass_fail: pd.DataFrame, csv_path: Path) -> Path | None:
    xlsx_path = csv_path.with_suffix(".xlsx")
    try:
        with pd.ExcelWriter(xlsx_path) as writer:
            trace.to_excel(writer, sheet_name="trace", index=False)
            pass_fail.to_excel(writer, sheet_name="pass_fail", index=False)

            summary = pd.DataFrame(
                [
                    {"metric": "rows", "value": len(trace)},
                    {"metric": "duration_s", "value": float(trace["time_s"].max()) if not trace.empty else 0.0},
                    {"metric": "valid_fraction", "value": float(trace["valid"].mean()) if "valid" in trace else float("nan")},
                    {"metric": "fallback_fraction", "value": float(trace["used_fallback_h"].mean()) if "used_fallback_h" in trace else float("nan")},
                    {"metric": "overall_pass", "value": bool(pass_fail["pass"].all()) if not pass_fail.empty else False},
                    {"metric": "mean_abs_error_cm", "value": float(trace["abs_error"].mean()) if "abs_error" in trace else float("nan")},
                    {"metric": "max_abs_error_cm", "value": float(trace["abs_error"].max()) if "abs_error" in trace else float("nan")},
                ]
            )
            summary.to_excel(writer, sheet_name="summary", index=False)
    except Exception as exc:
        print(f"\n[Warning] Excel export failed: {exc}")
        print("CSV export is still available.")
        return None
    return xlsx_path


def load_hardware_modules(hardware_dir: Path):
    hardware_dir = hardware_dir.resolve()
    if str(hardware_dir) not in sys.path:
        sys.path.insert(0, str(hardware_dir))

    import cv2
    from hardware import PwmSpeedPumpController
    from level_detector import SecondTankLevelDetector

    return cv2, PwmSpeedPumpController, SecondTankLevelDetector


def read_measurement(camera, detector, timeout_s: float, display: bool, cv2, title: str) -> RuntimeMeasurement:
    deadline = time.time() + max(0.05, timeout_s)
    last = RuntimeMeasurement(None, False, None, None, False)

    while time.time() < deadline:
        ok, frame = camera.read()
        if not ok:
            last = RuntimeMeasurement(None, False, None, None, False)
            time.sleep(0.02)
            continue

        measurement = detector.measure(frame)
        last = RuntimeMeasurement(
            h_cm=measurement.h_cm,
            valid=bool(measurement.valid and measurement.h_cm is not None),
            tank_conf=measurement.tank_conf,
            liquid_conf=measurement.liquid_conf,
            frame_ok=True,
            frame=frame,
            raw=measurement,
        )

        if display:
            detector.annotate(frame, measurement)
            cv2.imshow(title, frame)
            cv2.waitKey(1)

        if last.valid:
            return last

    return last


def setpoint_for_step(step: int, phase1_steps: int, phase1_setpoint: float, phase2_setpoint: float) -> tuple[int, float]:
    if step < phase1_steps:
        return 1, phase1_setpoint
    return 2, phase2_setpoint


def parse_args() -> argparse.Namespace:
    dynamics_defaults = DynamicsConfig()
    controller_defaults = ControllerConfig()
    parser = argparse.ArgumentParser(description="Run DQN controller on real pump/camera hardware.")
    parser.add_argument("--hardware-dir", type=Path, default=DEFAULT_HARDWARE_DIR)
    parser.add_argument("--yolo-model", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--dynamics-model", type=Path, default=dynamics_defaults.model_file)
    parser.add_argument("--dqn-model", type=Path, default=controller_defaults.dqn_model_file)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REAL_OUTPUT_DIR)
    parser.add_argument("--control-period", type=float, default=None)
    parser.add_argument("--measurement-timeout", type=float, default=1.5)
    parser.add_argument("--init-h", type=float, default=4.0)
    parser.add_argument("--phase1-setpoint", type=float, default=5.2)
    parser.add_argument("--phase1-steps", type=int, default=200)
    parser.add_argument("--phase2-setpoint", type=float, default=4.5)
    parser.add_argument("--phase2-steps", type=int, default=200)
    parser.add_argument("--no-xlsx", action="store_true", help="Only save CSV, not an Excel .xlsx report.")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--leave-valves-open", action="store_true")
    parser.add_argument(
        "--invalid-policy",
        choices=["hold", "median", "off"],
        default="hold",
        help="Pump command when no valid camera measurement is available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    controller_config = ControllerConfig()
    dynamics = PumpDynamicsModel(args.dynamics_model)
    control_period = float(args.control_period or dynamics.control_period_s)

    agent = DQNAgent(state_dim=dqn_state_dim(dynamics, controller_config), action_dim=len(dynamics.actions), config=controller_config)
    agent.load(args.dqn_model)
    agent.epsilon = 0.0

    cv2, PumpController, Detector = load_hardware_modules(args.hardware_dir)

    if args.yolo_model is None:
        from config import CAMERA_INDEX, DEFAULT_MODEL_PATH
        camera_index = CAMERA_INDEX if args.camera is None else args.camera
        yolo_model = args.hardware_dir / DEFAULT_MODEL_PATH
    else:
        from config import CAMERA_INDEX
        camera_index = CAMERA_INDEX if args.camera is None else args.camera
        yolo_model = args.yolo_model

    detector = Detector(yolo_model)
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    pump = PumpController()
    runtime = RealDqnControllerRuntime(
        dynamics=dynamics,
        agent=agent,
        controller_config=controller_config,
        invalid_policy=args.invalid_policy,
    )
    runtime.initialize_level(args.init_h)

    output_path = make_output_path(args.output_dir)
    total_steps = args.phase1_steps + args.phase2_steps
    display = not args.no_display
    print("=" * 72)
    print("REAL DQN WATER LEVEL CONTROL")
    print("=" * 72)
    print(f"Hardware dir   : {args.hardware_dir}")
    print(f"YOLO model     : {yolo_model}")
    print(f"Camera index   : {camera_index}")
    print(f"Dynamics model : {args.dynamics_model}")
    print(f"DQN model      : {args.dqn_model}")
    print(f"Actions        : {runtime.actions}")
    print(f"Control period : {control_period:.2f} s")
    print(f"Output CSV     : {output_path}")
    if not args.no_xlsx:
        print(f"Output XLSX    : {output_path.with_suffix('.xlsx')}")
    print("Press Ctrl+C to stop. Use --no-display if the camera window is not needed.")

    rows = []
    start_time = time.time()
    next_tick = start_time

    try:
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            write_header(writer)

            for step in range(total_steps):
                now = time.time()
                if now < next_tick:
                    time.sleep(next_tick - now)
                tick_time = time.time()
                elapsed = tick_time - start_time
                phase, setpoint = setpoint_for_step(
                    step,
                    args.phase1_steps,
                    args.phase1_setpoint,
                    args.phase2_setpoint,
                )
                phase_step = step if phase == 1 else step - args.phase1_steps
                time_in_phase_s = phase_step * control_period
                target_low = setpoint * 0.90
                target_high = setpoint * 1.10

                measurement = read_measurement(
                    camera,
                    detector,
                    timeout_s=args.measurement_timeout,
                    display=display,
                    cv2=cv2,
                    title="Real DQN water-level control",
                )
                h_measured = measurement.h_cm if measurement.valid else None
                action_idx, u, h_for_state, used_fallback = runtime.select_speed(h_measured, setpoint)
                actual_u = pump.set_speed(u)
                abs_error = abs(setpoint - h_for_state) if not np.isnan(h_for_state) else float("nan")
                in_band = int(target_low <= h_for_state <= target_high) if not np.isnan(h_for_state) else 0

                row = {
                    "step": step,
                    "time_s": elapsed,
                    "phase": phase,
                    "phase_step": phase_step,
                    "time_in_phase_s": time_in_phase_s,
                    "setpoint": setpoint,
                    "target_low": target_low,
                    "target_high": target_high,
                    "h": h_for_state,
                    "h_measured": h_measured,
                    "abs_error": abs_error,
                    "in_band": in_band,
                    "valid": int(measurement.valid),
                    "used_fallback_h": int(used_fallback),
                    "action_idx": action_idx,
                    "u": actual_u,
                    "tank_conf": measurement.tank_conf,
                    "liquid_conf": measurement.liquid_conf,
                    "frame_ok": int(measurement.frame_ok),
                }
                rows.append(row)
                writer.writerow([csv_value(row[col]) for col in TRACE_COLUMNS])
                f.flush()

                h_text = "nan" if np.isnan(h_for_state) else f"{h_for_state:.2f}"
                print(
                    f"t={elapsed:7.1f}s | phase={phase} | sp={setpoint:.2f} | "
                    f"h={h_text} | u={actual_u:2d} | valid={int(measurement.valid)}",
                    end="\r",
                )
                next_tick += control_period

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        print("\nShutting down hardware.")
        pump.shutdown(close_valves=not args.leave_valves_open)
        camera.release()
        if display:
            cv2.destroyAllWindows()

    if rows:
        trace = pd.DataFrame(rows)
        pass_fail = evaluate_pass_fail(
            trace[["time_s", "phase", "phase_step", "time_in_phase_s", "setpoint", "h"]].dropna()
        )
        print("\nPass/Fail criteria based on recorded trace:")
        print(pass_fail.to_string(index=False))
        if not args.no_xlsx:
            xlsx_path = write_excel_report(trace, pass_fail, output_path)
            if xlsx_path is not None:
                print(f"Saved Excel report: {xlsx_path}")
    print(f"Saved real-run trace: {output_path}")


if __name__ == "__main__":
    main()
