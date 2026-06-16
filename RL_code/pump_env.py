"""RL environment for pump level control using the learned dynamics model."""

from __future__ import annotations

from typing import Optional

import numpy as np

from dynamics_model import PumpDynamicsModel
from pump_data import build_dynamics_feature_vector
from settings import ControllerConfig


class PumpLevelControlEnv:
    def __init__(
        self,
        dynamics: PumpDynamicsModel,
        controller_config: ControllerConfig,
        add_noise: bool = True,
    ):
        self.dynamics = dynamics
        self.config = controller_config
        self.actions = self._controller_actions(dynamics.actions)
        self.add_noise = add_noise
        self.action_mid = 0.5 * (min(self.actions) + max(self.actions))
        self.action_scale = max(1.0, float(max(self.actions) - min(self.actions)))
        self.h = 0.0
        self.setpoint = 0.0
        self.error_int = 0.0
        self.u_history: list[float] = []
        self.h_history: list[float] = []
        self.reset()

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

    def reset(
        self,
        init_h: Optional[float] = None,
        setpoint: Optional[float] = None,
    ) -> np.ndarray:
        if init_h is None:
            low = max(self.config.init_h_low, self.dynamics.h_min)
            high = min(self.config.init_h_high, self.dynamics.h_max)
            if low >= high:
                low, high = self.dynamics.h_min, self.dynamics.h_max
            init_h = float(np.random.uniform(low, high))
        if setpoint is None:
            setpoint = float(np.random.uniform(self.config.setpoint_low, self.config.setpoint_high))

        self.h = float(np.clip(init_h, 0.0, self.dynamics.tank_height_cm))
        self.setpoint = float(setpoint)
        self.error_int = 0.0
        init_u = float(np.median(self.actions))
        self.u_history = [init_u] * self._u_memory_length
        self.h_history = [self.h] * self.dynamics.n_h_lags
        return self.build_state()

    def set_setpoint(self, setpoint: float) -> None:
        self.setpoint = float(setpoint)

    def build_state(self) -> np.ndarray:
        tank = self.dynamics.tank_height_cm
        error = self.setpoint - self.h
        u_mean_30s = float(np.mean(self.u_history[: self.config.u_mean_30s_steps]))
        u_mean_60s = float(np.mean(self.u_history[: self.config.u_mean_60s_steps]))

        state = [
            self.h / tank,
            self.setpoint / tank,
            error / tank,
            np.clip(self.error_int, -self.config.integral_limit, self.config.integral_limit)
            / self.config.integral_limit,
        ]
        state.extend(self._normalize_u(u) for u in self.u_history[: self._state_u_lags])
        state.extend(h / tank for h in self.h_history)
        state.append(self._normalize_u(u_mean_30s))
        state.append(self._normalize_u(u_mean_60s))
        return np.array(state, dtype=np.float32)

    def step(self, action_idx: int) -> tuple[np.ndarray, float, float, int]:
        action_idx = int(np.clip(action_idx, 0, len(self.actions) - 1))
        u = int(self.actions[action_idx])
        h_before = self.h
        prev_u = self.u_history[0]

        features = build_dynamics_feature_vector(
            self.dynamics.feature_cols,
            h=self.h,
            u=float(u),
            u_history=self.u_history,
            h_history=self.h_history,
        )
        delta = self.dynamics.predict_delta(features)
        if self.add_noise and self.dynamics.residual_std > 0:
            delta += float(np.random.normal(0.0, self.dynamics.residual_std))

        h_next = float(np.clip(self.h + delta, 0.0, self.dynamics.tank_height_cm))
        error = self.setpoint - h_next
        self.error_int = float(
            np.clip(
                self.error_int + error * self.dynamics.control_period_s,
                -self.config.integral_limit,
                self.config.integral_limit,
            )
        )

        reward = self._reward(
            h_next=h_next,
            error=error,
            u=float(u),
            prev_u=float(prev_u),
            h_before=h_before,
        )

        self.h_history = [h_before] + self.h_history[:-1]
        self.u_history = [float(u)] + self.u_history[:-1]
        self.h = h_next

        return self.build_state(), float(reward), h_next, u

    def _normalize_u(self, u: float) -> float:
        return (float(u) - self.action_mid) / self.action_scale

    def _target_band(self) -> tuple[float, float]:
        if self.setpoint >= 4.85:
            return 4.6, 5.8
        return 4.0, 5.0

    def _reward(
        self,
        h_next: float,
        error: float,
        u: float,
        prev_u: float,
        h_before: float,
    ) -> float:
        tank = self.dynamics.tank_height_cm
        band_low, band_high = self._target_band()
        reward = -((error / tank) ** 2)

        if band_low <= h_next <= band_high:
            reward += self.config.band_bonus
        else:
            distance_to_band = min(abs(h_next - band_low), abs(h_next - band_high))
            reward -= self.config.out_of_band_penalty * (distance_to_band / tank)

        if abs(error) <= self.config.tight_error_cm:
            reward += self.config.tight_error_bonus

        switch_size = ((u - prev_u) / self.action_scale) ** 2
        reward -= self.config.action_switch_penalty * switch_size

        coverage_count = self.dynamics.coverage_count(h_before, int(u))
        if coverage_count < self.config.coverage_min_count:
            shortage = self.config.coverage_min_count - coverage_count
            reward -= self.config.coverage_penalty * shortage / self.config.coverage_min_count

        return float(reward)
