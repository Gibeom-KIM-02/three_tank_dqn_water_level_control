"""Data loading and feature construction for the pump level dataset."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from settings import DynamicsConfig


SUPPORTED_DATA_SUFFIXES = {".csv", ".xls", ".xlsx"}


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported data file type: {path}")


def _normalize_trial(raw: pd.DataFrame, source_name: str, default_batch_id: int) -> pd.DataFrame:
    if "valid" in raw.columns:
        raw = raw[raw["valid"] == 1].copy()

    df = raw.rename(
        columns={
            "batch": "batch_id",
            "time_s": "t",
            "h2_cm": "h",
            "u": "u",
        }
    )
    required = {"batch_id", "t", "h", "u"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{source_name}: missing required columns: {sorted(missing)}")

    df = df[["batch_id", "t", "h", "u"]].copy()
    if "batch_id" not in df.columns or df["batch_id"].isna().all():
        df["batch_id"] = default_batch_id
    df["batch_id"] = df["batch_id"].astype(int)
    df["u"] = df["u"].astype(int)
    df = df.dropna(subset=["batch_id", "t", "h", "u"])
    df["source_file"] = source_name
    return df.sort_values(["batch_id", "t"]).reset_index(drop=True)


def _load_single_file(path: Path, default_batch_id: int) -> pd.DataFrame:
    raw = _read_table(path)
    if "batch" not in raw.columns and "batch_id" not in raw.columns:
        raw = raw.copy()
        raw["batch"] = default_batch_id
    return _normalize_trial(raw, path.name, default_batch_id)


def load_pump_data(path: Path) -> pd.DataFrame:
    """Load one data file or every supported trial file in a directory.

    Each file without a batch column is treated as one batch/trial. CSV and
    Excel files are both supported because the current `data/` folder contains
    CSV trial logs, while older experiments used a manually merged xlsx file.
    """
    if path.is_dir():
        files = [
            p for p in sorted(path.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_SUFFIXES
        ]
        if not files:
            raise FileNotFoundError(f"No csv/xlsx data files found in {path}")

        trials = []
        for idx, file_path in enumerate(files, start=1):
            trial = _load_single_file(file_path, default_batch_id=idx)
            trial["batch_id"] = idx
            trials.append(trial)
        return pd.concat(trials, ignore_index=True).sort_values(["batch_id", "t"]).reset_index(drop=True)

    if path.exists():
        return _load_single_file(path, default_batch_id=1)

    fallback = Path("pump_data.xlsx")
    if path == Path("data") and fallback.exists():
        print("[Info] data/ folder not found; falling back to pump_data.xlsx")
        return _load_single_file(fallback, default_batch_id=1)

    raise FileNotFoundError(f"Data source not found: {path}")


def infer_stride(group: pd.DataFrame, target_period_s: float) -> int:
    dt = group["t"].diff().dropna()
    if dt.empty:
        return 1
    median_dt = float(dt.median())
    if median_dt <= 0:
        return 1
    return max(1, int(round(target_period_s / median_dt)))


def build_dynamics_dataset(
    df: pd.DataFrame,
    config: DynamicsConfig,
) -> pd.DataFrame:
    batches = []
    for batch_id, group in df.groupby("batch_id"):
        group = group.sort_values("t").reset_index(drop=True)
        stride = infer_stride(group, config.control_period_s)
        group = group.iloc[::stride].copy().reset_index(drop=True)
        group["h_next"] = group["h"].shift(-1)
        group["delta_h"] = group["h_next"] - group["h"]
        group["sqrt_h"] = np.sqrt(np.clip(group["h"], 0.0, None))

        for k in range(1, config.n_u_lags + 1):
            group[f"u_lag_{k}"] = group["u"].shift(k)
        for k in range(1, config.n_h_lags + 1):
            group[f"h_lag_{k}"] = group["h"].shift(k)

        group["dh_lag_1"] = group["h"] - group["h_lag_1"]
        group["dh_lag_2"] = group["h_lag_1"] - group["h_lag_2"]

        u_lag_cols = [f"u_lag_{k}" for k in range(1, config.n_u_lags + 1)]
        group["u_mean_3"] = group[["u"] + u_lag_cols[:2]].mean(axis=1)
        group["u_mean_5"] = group[["u"] + u_lag_cols[:4]].mean(axis=1)
        group["u_mean_8"] = group[["u"] + u_lag_cols[:7]].mean(axis=1)
        group["batch_id"] = batch_id
        batches.append(group)

    return pd.concat(batches, ignore_index=True).dropna().reset_index(drop=True)


def dynamics_feature_columns(config: DynamicsConfig) -> list[str]:
    return (
        ["h", "sqrt_h", "u"]
        + [f"u_lag_{k}" for k in range(1, config.n_u_lags + 1)]
        + ["u_mean_3", "u_mean_5", "u_mean_8"]
        + [f"h_lag_{k}" for k in range(1, config.n_h_lags + 1)]
        + ["dh_lag_1", "dh_lag_2"]
    )


def build_dynamics_feature_vector(
    feature_cols: Iterable[str],
    h: float,
    u: float,
    u_history: list[float],
    h_history: list[float],
) -> np.ndarray:
    values: dict[str, float] = {
        "h": float(h),
        "sqrt_h": float(np.sqrt(max(h, 0.0))),
        "u": float(u),
    }

    for idx, value in enumerate(u_history, start=1):
        values[f"u_lag_{idx}"] = float(value)
    for idx, value in enumerate(h_history, start=1):
        values[f"h_lag_{idx}"] = float(value)

    values["dh_lag_1"] = float(h - h_history[0])
    values["dh_lag_2"] = float(h_history[0] - h_history[1])
    values["u_mean_3"] = float(np.mean([u] + u_history[:2]))
    values["u_mean_5"] = float(np.mean([u] + u_history[:4]))
    values["u_mean_8"] = float(np.mean([u] + u_history[:7]))

    return np.array([[values[col] for col in feature_cols]], dtype=float)
