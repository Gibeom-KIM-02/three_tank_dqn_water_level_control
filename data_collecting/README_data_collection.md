# H2 Data Collection

## Files

- `config.py`: shared constants.
- `hardware.py`: simple pump and valve wrapper around `py_arduino.py`.
- `level_detector.py`: YOLO detector that selects the second tank.
- `check_camera.py`: list available camera indices.
- `camera_h2_test.py`: camera/YOLO-only test.
- `pump_pwm_speed_test.py`: manual PWM pump-speed test.
- `collect_h2_speed_data.py`: PWM speed schedule plus CSV logging.
- `analyze_h2_response.py`: slope summary for collected CSV files.

## Required local files

Put these files in the same folder, or pass paths with command-line options:

- `py_arduino.py`
- `sensing(YOLO)_model.pt`

## Recommended test order

1. Check the available camera indices.

```bash
python check_camera.py
```

2. Check the camera and YOLO detector.

```bash
python camera_h2_test.py --model "sensing(YOLO)_model.pt"
```

3. Check PWM pump speed.

```bash
python pump_pwm_speed_test.py --speed 8 --duration 5
python pump_pwm_speed_test.py --speed 10 --duration 5
```

4. Collect H2 response data under a PWM speed schedule.

```bash
python collect_h2_speed_data.py --model "sensing(YOLO)_model.pt"
```

Custom speed schedule format:

```bash
python collect_h2_speed_data.py --schedule "120:0,45:8,120:0,30:12,180:0"
```

Each schedule entry is `duration_seconds:pump_speed`, where pump speed is an
integer from `0` to `20`.

5. Analyze the response slopes after collection.

```bash
python analyze_h2_response.py --csv data/h2_speed_collection_YYYYMMDD_HHMMSS.csv
```

## Design rule

During data collection, the loop only changes the pump speed at segment
boundaries. The CSV output is written to `data/` by default and includes the
current speed `u`, measured `h2_cm`, validity flags, and detector confidence.
