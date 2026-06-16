"""Shared configuration for water-level data collection."""

from pathlib import Path


# Paths
DEFAULT_MODEL_PATH = Path("sensing(YOLO)_model.pt")
DEFAULT_OUTPUT_DIR = Path("data")


# Camera / detector
CAMERA_INDEX = 1
TANK_CLASS_ID = 1
LIQUID_CLASS_ID = 0
TANK_HEIGHT_CM = 8.0
YOLO_CONFIDENCE = 0.70
TARGET_TANK_INDEX = -1  # -1 = highest-confidence tank, matching old code


# Arduino / pump
BOARD_TYPE = "minima"
INLET_VALVE_PIN = 7
OUTLET_VALVE_PIN = 5
PUMP_ENABLE_PIN = 9
PUMP_PWM_PIN = 9
MAX_PWM_PERCENT = 100
MIN_PUMP_COMMAND = 0
MAX_PUMP_COMMAND = 1
MIN_PUMP_SPEED = 0
MAX_PUMP_SPEED = 20


# Data collection
SAMPLE_PERIOD_S = 0.20
DEFAULT_SCHEDULE = [
    (120.0, 0),
    (30.0, 1),
    (90.0, 0),
    (30.0, 1),
    (120.0, 0),
]
DUTY_WINDOW_S = 10.0
