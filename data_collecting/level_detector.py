"""YOLO-based water-level detector for the second tank."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2

from config import (
    LIQUID_CLASS_ID,
    TANK_CLASS_ID,
    TANK_HEIGHT_CM,
    TARGET_TANK_INDEX,
    YOLO_CONFIDENCE,
)


Box = Tuple[int, int, int, int]


@dataclass
class LevelMeasurement:
    """One detector output for the selected tank."""

    h_cm: Optional[float]
    valid: bool
    tank_box: Optional[Box]
    liquid_line_y: Optional[int]
    tank_conf: Optional[float]
    liquid_conf: Optional[float]


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def box_center_x(box: Box) -> float:
    x1, _, x2, _ = box
    return 0.5 * (x1 + x2)


def point_inside_x_range(x: float, box: Box, margin_px: int = 8) -> bool:
    x1, _, x2, _ = box
    return (x1 - margin_px) <= x <= (x2 + margin_px)


class SecondTankLevelDetector:
    """Detect the second tank and convert its liquid line to cm."""

    def __init__(
        self,
        model_path: str | Path,
        tank_height_cm: float = TANK_HEIGHT_CM,
        tank_class_id: int = TANK_CLASS_ID,
        liquid_class_id: int = LIQUID_CLASS_ID,
        target_tank_index: int = TARGET_TANK_INDEX,
        confidence: float = YOLO_CONFIDENCE,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.tank_height_cm = float(tank_height_cm)
        self.tank_class_id = int(tank_class_id)
        self.liquid_class_id = int(liquid_class_id)
        self.target_tank_index = int(target_tank_index)
        self.confidence = float(confidence)

    def measure(self, frame) -> LevelMeasurement:
        """Return the current water level of the selected tank."""
        results = self.model(frame, conf=self.confidence, verbose=False)[0]

        tanks: list[tuple[Box, float]] = []
        liquids: list[tuple[Box, float]] = []

        for box in results.boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            xyxy = (x1, y1, x2, y2)

            if class_id == self.tank_class_id:
                tanks.append((xyxy, conf))
            elif class_id == self.liquid_class_id:
                liquids.append((xyxy, conf))

        selected_tank = self._select_tank(tanks)
        if selected_tank is None:
            return LevelMeasurement(None, False, None, None, None, None)

        tank_box, tank_conf = selected_tank
        selected_liquid = self._select_liquid(liquids, tank_box)
        if selected_liquid is None:
            return LevelMeasurement(
                None,
                False,
                tank_box,
                None,
                tank_conf,
                None,
            )

        liquid_box, liquid_conf = selected_liquid
        liquid_line_y = liquid_box[1]
        h_cm = self._level_from_line(liquid_line_y, tank_box)

        return LevelMeasurement(
            h_cm,
            h_cm is not None,
            tank_box,
            liquid_line_y,
            tank_conf,
            liquid_conf,
        )

    def annotate(self, frame, measurement: LevelMeasurement):
        """Draw the selected tank, liquid line, and height on a frame."""
        if measurement.tank_box is not None:
            x1, y1, x2, y2 = measurement.tank_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if measurement.liquid_line_y is not None and measurement.tank_box:
            x1, _, x2, _ = measurement.tank_box
            y = measurement.liquid_line_y
            cv2.line(frame, (x1, y), (x2, y), (0, 255, 255), 2)

        label = "h2: invalid"
        color = (0, 0, 255)
        if measurement.valid and measurement.h_cm is not None:
            label = f"h2: {measurement.h_cm:.2f} cm"
            color = (0, 255, 255)

        cv2.putText(
            frame,
            label,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
        )
        return frame

    def _select_tank(
        self, tanks: Sequence[tuple[Box, float]]
    ) -> Optional[tuple[Box, float]]:
        if self.target_tank_index < 0:
            if not tanks:
                return None
            return max(tanks, key=lambda item: item[1])

        if len(tanks) <= self.target_tank_index:
            return None
        return sorted(tanks, key=lambda item: box_center_x(item[0]))[
            self.target_tank_index
        ]

    def _select_liquid(
        self,
        liquids: Sequence[tuple[Box, float]],
        tank_box: Box,
    ) -> Optional[tuple[Box, float]]:
        candidates = []
        for liquid_box, conf in liquids:
            cx = box_center_x(liquid_box)
            if point_inside_x_range(cx, tank_box):
                candidates.append((liquid_box, conf))

        if not candidates:
            return None

        return max(candidates, key=lambda item: item[1])

    def _level_from_line(
        self,
        liquid_line_y: int,
        tank_box: Box,
    ) -> Optional[float]:
        _, tank_top_y, _, tank_bottom_y = tank_box
        if tank_bottom_y <= tank_top_y:
            return None

        tank_pixel_height = float(tank_bottom_y - tank_top_y)
        liquid_pixel_height = float(tank_bottom_y - liquid_line_y)
        ratio = liquid_pixel_height / tank_pixel_height
        return clamp(ratio * self.tank_height_cm, 0.0, self.tank_height_cm)
