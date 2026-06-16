"""Camera and YOLO test for the second tank water level.

This script does not touch the pump. Use it before running data collection.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from config import CAMERA_INDEX, DEFAULT_MODEL_PATH
from level_detector import SecondTankLevelDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = SecondTankLevelDetector(args.model)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    start = time.time()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame read failed.")
                time.sleep(0.1)
                continue

            measurement = detector.measure(frame)
            if measurement.valid:
                print(f"h2 = {measurement.h_cm:.2f} cm", end="\r")
            else:
                print("h2 = invalid      ", end="\r")

            if not args.no_display:
                detector.annotate(frame, measurement)
                cv2.imshow("Second tank level test", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    break

            if args.seconds > 0 and time.time() - start >= args.seconds:
                break
    finally:
        camera.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print()


if __name__ == "__main__":
    main()
