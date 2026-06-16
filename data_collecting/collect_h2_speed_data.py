"""Collect H2 data under a 0..20 PWM pump-speed schedule."""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

from config import (
    CAMERA_INDEX,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    MAX_PUMP_SPEED,
    MIN_PUMP_SPEED,
    SAMPLE_PERIOD_S,
)
from hardware import PwmSpeedPumpController
from level_detector import SecondTankLevelDetector


DEFAULT_SPEED_SCHEDULE = [
    (120.0, 0),
    (45.0, 4),
    (120.0, 0),
    (45.0, 8),
    (120.0, 0),
    (30.0, 12),
    (180.0, 0),
]


def parse_schedule(text: str) -> list[tuple[float, int]]:
    """Parse ``duration:speed`` entries separated by commas."""
    schedule = []
    for raw_item in text.split(","):
        item = raw_item.strip()
        if not item:
            continue
        try:
            duration_text, speed_text = item.split(":")
            duration_s = float(duration_text)
            speed = int(speed_text)
        except ValueError as exc:
            raise ValueError(
                "Schedule must look like '120:0,45:4,120:0,45:8'."
            ) from exc

        if duration_s <= 0:
            raise ValueError("Schedule duration must be positive.")
        if not (MIN_PUMP_SPEED <= speed <= MAX_PUMP_SPEED):
            raise ValueError(
                f"Pump speed must be in [{MIN_PUMP_SPEED}, {MAX_PUMP_SPEED}]."
            )
        schedule.append((duration_s, speed))

    if not schedule:
        raise ValueError("Schedule is empty.")
    return schedule


def default_schedule_text() -> str:
    return ",".join(
        f"{duration:g}:{speed}" for duration, speed in DEFAULT_SPEED_SCHEDULE
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-period", type=float, default=SAMPLE_PERIOD_S)
    parser.add_argument("--schedule", type=str, default=default_schedule_text())
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--leave-valves-open",
        action="store_true",
        help="Stop the pump but do not close valves at shutdown.",
    )
    return parser.parse_args()


def make_output_path(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"h2_speed_collection_{stamp}.csv"


def write_header(writer: csv.writer) -> None:
    writer.writerow(
        [
            "time_s",
            "segment_id",
            "segment_elapsed_s",
            "u",
            "pump_on",
            "h2_cm",
            "valid",
            "tank_conf",
            "liquid_conf",
            "frame_ok",
        ]
    )


def main() -> None:
    args = parse_args()
    if args.sample_period <= 0:
        raise ValueError("--sample-period must be positive.")

    schedule = parse_schedule(args.schedule)
    csv_path = make_output_path(args.output_dir)

    detector = SecondTankLevelDetector(args.model)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    pump = PwmSpeedPumpController()
    experiment_start = time.time()
    current_speed = None

    print(f"Writing data to {csv_path}")
    print(f"Schedule: {schedule}")

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            write_header(writer)

            for segment_id, (duration_s, speed) in enumerate(schedule):
                if speed != current_speed:
                    current_speed = pump.set_speed(speed)
                    print(
                        f"\nSegment {segment_id}: "
                        f"u={current_speed}, duration={duration_s:g} s"
                    )

                segment_start = time.time()
                next_sample = segment_start

                while time.time() - segment_start < duration_s:
                    now = time.time()
                    if now < next_sample:
                        time.sleep(min(0.02, next_sample - now))
                        continue

                    ok, frame = camera.read()
                    measurement = None
                    if ok:
                        measurement = detector.measure(frame)

                    elapsed = now - experiment_start
                    segment_elapsed = now - segment_start

                    h2_cm = ""
                    valid = 0
                    tank_conf = ""
                    liquid_conf = ""

                    if measurement is not None:
                        if measurement.h_cm is not None:
                            h2_cm = f"{measurement.h_cm:.6f}"
                        valid = int(measurement.valid)
                        if measurement.tank_conf is not None:
                            tank_conf = f"{measurement.tank_conf:.6f}"
                        if measurement.liquid_conf is not None:
                            liquid_conf = f"{measurement.liquid_conf:.6f}"

                    writer.writerow(
                        [
                            f"{elapsed:.6f}",
                            segment_id,
                            f"{segment_elapsed:.6f}",
                            current_speed,
                            int(current_speed > 0),
                            h2_cm,
                            valid,
                            tank_conf,
                            liquid_conf,
                            int(ok),
                        ]
                    )
                    f.flush()

                    if ok and not args.no_display:
                        detector.annotate(frame, measurement)
                        cv2.putText(
                            frame,
                            f"u: {current_speed}",
                            (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (255, 255, 255),
                            2,
                        )
                        cv2.imshow("H2 speed data collection", frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == 27 or key == ord("q"):
                            print("\nStopped by user.")
                            return

                    if measurement is not None and measurement.valid:
                        print(
                            f"t={elapsed:7.2f}s | u={current_speed:2d} | "
                            f"h2={measurement.h_cm:5.2f} cm",
                            end="\r",
                        )
                    else:
                        print(
                            f"t={elapsed:7.2f}s | u={current_speed:2d} | "
                            "h2=invalid",
                            end="\r",
                        )

                    next_sample += args.sample_period

    finally:
        print("\nShutting down hardware.")
        pump.shutdown(close_valves=not args.leave_valves_open)
        camera.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
