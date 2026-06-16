"""Minimal pump and valve wrapper for data collection.

The collection scripts intentionally keep hardware control simple:

1. Set pump OFF once at startup.
2. Open valves once at startup.
3. Set pump ON/OFF to the scheduled value.
4. Stop the pump and close valves once at shutdown.

No valve toggling is hidden inside the measurement loop.
"""

from __future__ import annotations

import time

from config import (
    BOARD_TYPE,
    INLET_VALVE_PIN,
    MAX_PWM_PERCENT,
    MAX_PUMP_SPEED,
    MIN_PUMP_SPEED,
    OUTLET_VALVE_PIN,
    PUMP_ENABLE_PIN,
    PUMP_PWM_PIN,
)


class PumpController:
    """Small facade around ``PyArduino`` for pin-9 pump ON/OFF control."""

    def __init__(
        self,
        board_type: str = BOARD_TYPE,
        inlet_valve_pin: int = INLET_VALVE_PIN,
        outlet_valve_pin: int = OUTLET_VALVE_PIN,
        pump_enable_pin: int = PUMP_ENABLE_PIN,
        open_valves_on_start: bool = True,
    ) -> None:
        try:
            from py_arduino import PyArduino
        except ImportError as exc:
            raise ImportError(
                "Could not import py_arduino.py. Put py_arduino.py in this "
                "folder, or run from the folder that contains it."
            ) from exc

        self.pa = PyArduino(board_type)
        self.inlet_valve_pin = inlet_valve_pin
        self.outlet_valve_pin = outlet_valve_pin
        self.pump_enable_pin = pump_enable_pin
        self.current_command = 0

        self.set_speed(0)
        if open_valves_on_start:
            self.open_valves()

    def open_valves(self) -> None:
        """Open inlet and outlet valves once before an experiment."""
        self.pa.run_digital_write(self.inlet_valve_pin, True)
        self.pa.run_digital_write(self.outlet_valve_pin, True)
        print("Valves opened.")

    def close_valves(self) -> None:
        """Close inlet and outlet valves after an experiment."""
        self.pa.run_digital_write(self.inlet_valve_pin, False)
        self.pa.run_digital_write(self.outlet_valve_pin, False)
        print("Valves closed.")

    def set_speed(self, speed: int) -> int:
        """Set pump command using digital pin 9.

        ``0`` writes pin 9 LOW and ``1`` writes pin 9 HIGH. The name stays
        ``set_speed`` so the collection scripts keep a stable interface,
        but this hardware path is digital ON/OFF rather than DAC speed
        control.
        """
        command = 1 if int(speed) else 0
        self.pa.run_digital_write(self.pump_enable_pin, bool(command))
        self.current_command = command
        return command

    def set_on(self, enabled: bool) -> int:
        """Set pump ON/OFF explicitly."""
        return self.set_speed(1 if enabled else 0)

    def hold(self, duration_s: float) -> None:
        """Hold the current pump command without sending extra commands."""
        time.sleep(max(0.0, duration_s))

    def shutdown(self, close_valves: bool = True) -> None:
        """Fail-safe shutdown: stop pump, then optionally close valves."""
        try:
            self.set_speed(0)
            if close_valves:
                self.close_valves()
        finally:
            board = getattr(self.pa, "board", None)
            if board is not None and hasattr(board, "shutdown"):
                board.shutdown()


class PwmSpeedPumpController:
    """Pump controller for the example-code 0..20 PWM speed path.

    Existing final-project code maps logical speed ``u=0..20`` linearly to
    PWM duty ``0..100%`` and writes it to pin 9 with
    ``run_digital_pwm_write``.
    """

    def __init__(
        self,
        board_type: str = BOARD_TYPE,
        inlet_valve_pin: int = INLET_VALVE_PIN,
        outlet_valve_pin: int = OUTLET_VALVE_PIN,
        pump_pwm_pin: int = PUMP_PWM_PIN,
        max_pwm_percent: int = MAX_PWM_PERCENT,
        open_valves_on_start: bool = True,
    ) -> None:
        try:
            from py_arduino import PyArduino
        except ImportError as exc:
            raise ImportError(
                "Could not import py_arduino.py. Put py_arduino.py in this "
                "folder, or run from the folder that contains it."
            ) from exc

        self.pa = PyArduino(board_type)
        self.inlet_valve_pin = inlet_valve_pin
        self.outlet_valve_pin = outlet_valve_pin
        self.pump_pwm_pin = pump_pwm_pin
        self.max_pwm_percent = int(max_pwm_percent)
        self.current_speed = 0
        self.current_pwm_percent = None

        self.set_speed(0)
        if open_valves_on_start:
            self.open_valves()

    def open_valves(self) -> None:
        self.pa.run_digital_write(self.inlet_valve_pin, True)
        self.pa.run_digital_write(self.outlet_valve_pin, True)
        print("Valves opened.")

    def close_valves(self) -> None:
        self.pa.run_digital_write(self.inlet_valve_pin, False)
        self.pa.run_digital_write(self.outlet_valve_pin, False)
        print("Valves closed.")

    def set_speed(self, speed: int) -> int:
        """Set PWM speed in the example-code 0..20 range."""
        bounded = int(max(MIN_PUMP_SPEED, min(MAX_PUMP_SPEED, int(speed))))
        pwm_percent = int(round(bounded / MAX_PUMP_SPEED * self.max_pwm_percent))

        if pwm_percent != self.current_pwm_percent:
            self.pa.run_digital_pwm_write(self.pump_pwm_pin, pwm_percent)
            self.current_pwm_percent = pwm_percent

        self.current_speed = bounded
        return bounded

    def hold(self, duration_s: float) -> None:
        time.sleep(max(0.0, duration_s))

    def shutdown(self, close_valves: bool = True) -> None:
        try:
            self.set_speed(0)
            if close_valves:
                self.close_valves()
        finally:
            board = getattr(self.pa, "board", None)
            if board is not None and hasattr(board, "shutdown"):
                board.shutdown()


DacSpeedPumpController = PwmSpeedPumpController
