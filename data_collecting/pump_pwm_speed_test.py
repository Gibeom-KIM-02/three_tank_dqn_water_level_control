"""Manual PWM pump-speed smoke test.

This tests the final data-collection pump path:
logical speed u=0..20 -> PWM duty 0..100% on pin 9.

Examples:
    python pump_pwm_speed_test.py --speed 8 --duration 5
    python pump_pwm_speed_test.py --speed 10 --duration 5
"""

from __future__ import annotations

import argparse

from config import BOARD_TYPE, MAX_PUMP_SPEED, MIN_PUMP_SPEED
from hardware import PwmSpeedPumpController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=int, required=True)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--board", type=str, default=BOARD_TYPE)
    parser.add_argument(
        "--leave-valves-open",
        action="store_true",
        help="Stop the pump but do not close valves at shutdown.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (MIN_PUMP_SPEED <= args.speed <= MAX_PUMP_SPEED):
        raise ValueError(
            f"--speed must be in [{MIN_PUMP_SPEED}, {MAX_PUMP_SPEED}]"
        )

    pump = PwmSpeedPumpController(board_type=args.board)
    try:
        actual = pump.set_speed(args.speed)
        print(f"Holding PWM speed {actual} for {args.duration:.1f} s")
        pump.hold(args.duration)
    finally:
        pump.shutdown(close_valves=not args.leave_valves_open)


if __name__ == "__main__":
    main()
