"""Analyze collected H2 response slopes by pump-speed segment.

Use this after ``collect_h2_speed_data.py`` to check whether PWM speeds
produce monotonic level response.

Example:
    python analyze_h2_response.py --csv data/h2_speed_collection_....csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--trim-start",
        type=float,
        default=5.0,
        help="Ignore this many seconds at the start of each segment.",
    )
    parser.add_argument(
        "--trim-end",
        type=float,
        default=5.0,
        help="Ignore this many seconds at the end of each segment.",
    )
    return parser.parse_args()


def read_rows(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            if not row.get("h2_cm"):
                continue
            try:
                valid = int(float(row.get("valid", "0")))
                h2 = float(row["h2_cm"])
                time_s = float(row["time_s"])
                seg_elapsed = float(row["segment_elapsed_s"])
                segment_id = int(float(row["segment_id"]))
                u = int(float(row["u"]))
            except (TypeError, ValueError):
                continue
            if not valid:
                continue
            rows.append(
                {
                    "segment_id": segment_id,
                    "time_s": time_s,
                    "segment_elapsed_s": seg_elapsed,
                    "u": u,
                    "h2_cm": h2,
                }
            )
    return rows


def fit_slope(points):
    """Least-squares slope of h2 vs time."""
    n = len(points)
    if n < 2:
        return None
    xs = [p["time_s"] for p in points]
    ys = [p["h2_cm"] for p in points]
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0:
        return None
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom


def main() -> None:
    args = parse_args()
    rows = read_rows(args.csv)
    if not rows:
        raise RuntimeError("No valid h2 rows found.")

    by_segment = defaultdict(list)
    for row in rows:
        by_segment[row["segment_id"]].append(row)

    summaries = []
    print("segment,u,n,h_start,h_end,delta_h_cm,slope_cm_per_s,slope_cm_per_min")
    for segment_id in sorted(by_segment):
        segment_rows = sorted(by_segment[segment_id], key=lambda r: r["time_s"])
        max_elapsed = max(r["segment_elapsed_s"] for r in segment_rows)
        trimmed = [
            r
            for r in segment_rows
            if r["segment_elapsed_s"] >= args.trim_start
            and r["segment_elapsed_s"] <= max_elapsed - args.trim_end
        ]
        if len(trimmed) < 2:
            trimmed = segment_rows

        slope = fit_slope(trimmed)
        u = int(round(median([r["u"] for r in segment_rows])))
        h_start = trimmed[0]["h2_cm"]
        h_end = trimmed[-1]["h2_cm"]
        delta = h_end - h_start
        slope_text = "" if slope is None else f"{slope:.6f}"
        slope_min_text = "" if slope is None else f"{60.0 * slope:.6f}"
        print(
            f"{segment_id},{u},{len(trimmed)},"
            f"{h_start:.6f},{h_end:.6f},{delta:.6f},"
            f"{slope_text},{slope_min_text}"
        )
        if slope is not None:
            summaries.append((u, slope))

    if summaries:
        print("\nMedian slope by u:")
        grouped = defaultdict(list)
        for u, slope in summaries:
            grouped[u].append(slope)
        for u in sorted(grouped):
            slopes = grouped[u]
            med = median(slopes)
            print(f"  u={u:2d}: {med:+.6f} cm/s  ({60.0 * med:+.4f} cm/min)")


if __name__ == "__main__":
    main()
