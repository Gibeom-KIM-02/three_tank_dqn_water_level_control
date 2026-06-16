"""Validation and reporting utilities for pump dynamics models."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dynamics_model import DynamicsModelTrainer, TrainedDynamicsModel
from pump_data import build_dynamics_feature_vector
from settings import DynamicsConfig


def regression_metrics(df: pd.DataFrame, delta_pred: np.ndarray) -> dict[str, float]:
    delta_true = df["delta_h"].to_numpy(dtype=float)
    h_next_true = df["h_next"].to_numpy(dtype=float)
    h_next_pred = df["h"].to_numpy(dtype=float) + delta_pred

    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_true - y_pred)))

    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if denom <= 1e-12:
            return float("nan")
        return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)

    return {
        "delta_rmse": rmse(delta_true, delta_pred),
        "delta_mae": mae(delta_true, delta_pred),
        "delta_r2": r2(delta_true, delta_pred),
        "h_next_rmse": rmse(h_next_true, h_next_pred),
        "h_next_mae": mae(h_next_true, h_next_pred),
        "h_next_r2": r2(h_next_true, h_next_pred),
    }


def recursive_rollout_metrics(
    model: TrainedDynamicsModel,
    test_df: pd.DataFrame,
) -> dict[str, float]:
    actual_all: list[float] = []
    pred_all: list[float] = []
    final_errors: list[float] = []
    config = model.config

    for _, group in test_df.groupby("batch_id"):
        group = group.sort_values("t").reset_index(drop=True)
        if group.empty:
            continue

        first = group.iloc[0]
        h = float(first["h"])
        u_history = [float(first[f"u_lag_{k}"]) for k in range(1, config.n_u_lags + 1)]
        h_history = [float(first[f"h_lag_{k}"]) for k in range(1, config.n_h_lags + 1)]

        last_error = 0.0
        for _, row in group.iterrows():
            u = float(row["u"])
            features = build_dynamics_feature_vector(model.feature_cols, h, u, u_history, h_history)
            feature_df = pd.DataFrame(features, columns=model.feature_cols)
            delta = float(model.regressor.predict(model.scaler.transform(feature_df))[0])
            h_next_pred = float(np.clip(h + delta, 0.0, config.tank_height_cm))

            actual = float(row["h_next"])
            actual_all.append(actual)
            pred_all.append(h_next_pred)
            last_error = abs(actual - h_next_pred)

            h_history = [h] + h_history[:-1]
            u_history = [u] + u_history[:-1]
            h = h_next_pred

        final_errors.append(last_error)

    if not actual_all:
        return {
            "rollout_rmse": float("nan"),
            "rollout_mae": float("nan"),
            "rollout_final_abs_err": float("nan"),
        }

    actual_arr = np.array(actual_all)
    pred_arr = np.array(pred_all)
    return {
        "rollout_rmse": float(np.sqrt(np.mean((actual_arr - pred_arr) ** 2))),
        "rollout_mae": float(np.mean(np.abs(actual_arr - pred_arr))),
        "rollout_final_abs_err": float(np.mean(final_errors)),
    }


def leave_one_batch_out(
    processed: pd.DataFrame,
    feature_cols: list[str],
    config: DynamicsConfig,
) -> pd.DataFrame:
    rows = []
    trainer = DynamicsModelTrainer(config)
    for test_batch in sorted(processed["batch_id"].unique()):
        train_df = processed[processed["batch_id"] != test_batch].copy()
        test_df = processed[processed["batch_id"] == test_batch].copy()
        if train_df.empty or test_df.empty:
            continue

        model = trainer.fit(train_df, feature_cols)
        train_metrics = regression_metrics(train_df, model.predict_delta(train_df))
        test_metrics = regression_metrics(test_df, model.predict_delta(test_df))
        rollout_metrics = recursive_rollout_metrics(model, test_df)
        rows.append(
            {
                "test_batch": int(test_batch),
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "alpha": float(model.regressor.alpha_),
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **rollout_metrics,
            }
        )

    return pd.DataFrame(rows)


def print_dataset_summary(raw: pd.DataFrame, processed: pd.DataFrame, config: DynamicsConfig) -> None:
    print("=" * 72)
    print("DATA SUMMARY")
    print("=" * 72)
    print(f"Raw valid rows      : {len(raw):,}")
    print(f"Processed 3s rows   : {len(processed):,}")
    print(f"Batches             : {[int(x) for x in sorted(processed['batch_id'].unique())]}")
    observed_actions = sorted(int(a) for a in processed["u"].unique())
    configured_actions = list(range(int(config.action_min), int(config.action_max) + 1))
    print(f"Observed actions    : {observed_actions}")
    print(f"Controller actions  : {configured_actions}")
    print(f"h range             : {processed['h'].min():.3f} to {processed['h'].max():.3f} cm")

    by_batch = processed.groupby("batch_id").agg(
        rows=("h", "size"),
        h_min=("h", "min"),
        h_max=("h", "max"),
        h_mean=("h", "mean"),
    )
    print("\n[Processed data by batch]")
    print(by_batch.round(3).to_string())

    print("\n[Action counts after 3s processing]")
    print(processed["u"].value_counts().sort_index().to_string())

    print("\n[State/action coverage table]")
    h_bin = pd.cut(processed["h"], bins=config.h_bins, include_lowest=True)
    coverage = pd.crosstab(h_bin, processed["u"]).reindex(columns=configured_actions, fill_value=0)
    print(coverage.to_string())

    print("\n[Low-coverage cells near final/recovery band]")
    final_rows = coverage.loc[
        [idx for idx in coverage.index if idx.right >= config.final_band_low and idx.left <= config.final_band_high]
    ]
    low_cells = []
    for h_range, row in final_rows.iterrows():
        for action, count in row.items():
            if int(count) < config.min_cell_count:
                low_cells.append((str(h_range), int(action), int(count)))

    if not low_cells:
        print(f"No obvious low-coverage cells for actions {configured_actions}.")
    else:
        for h_range, action, count in low_cells:
            print(f"  h={h_range}, u={action}: {count} samples")


def plot_diagnostics(
    processed: pd.DataFrame,
    model: TrainedDynamicsModel,
    cv_results: pd.DataFrame,
) -> None:
    delta_pred = model.predict_delta(processed)
    plot_df = processed.copy()
    plot_df["h_pred"] = plot_df["h"] + delta_pred
    plot_df["delta_pred"] = delta_pred

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle("Pump Dynamics Model Diagnostics", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.scatter(plot_df["h_next"], plot_df["h_pred"], s=14, alpha=0.6)
    lo = min(plot_df["h_next"].min(), plot_df["h_pred"].min())
    hi = max(plot_df["h_next"].max(), plot_df["h_pred"].max())
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5)
    ax.set_title("One-step h_next prediction")
    ax.set_xlabel("Actual h_next [cm]")
    ax.set_ylabel("Predicted h_next [cm]")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.scatter(plot_df["delta_h"], plot_df["delta_pred"], s=14, alpha=0.6, color="tab:green")
    lo = min(plot_df["delta_h"].min(), plot_df["delta_pred"].min())
    hi = max(plot_df["delta_h"].max(), plot_df["delta_pred"].max())
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5)
    ax.set_title("delta_h prediction")
    ax.set_xlabel("Actual delta_h [cm / 3s]")
    ax.set_ylabel("Predicted delta_h [cm / 3s]")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    h_bin = pd.cut(plot_df["h"], bins=model.config.h_bins, include_lowest=True)
    configured_actions = list(range(int(model.config.action_min), int(model.config.action_max) + 1))
    coverage = pd.crosstab(h_bin, plot_df["u"]).reindex(columns=configured_actions, fill_value=0)
    im = ax.imshow(coverage.to_numpy(), aspect="auto", cmap="Blues")
    ax.set_title("State/action coverage")
    ax.set_xticks(range(len(coverage.columns)))
    ax.set_xticklabels([str(c) for c in coverage.columns])
    ax.set_yticks(range(len(coverage.index)))
    ax.set_yticklabels([str(i) for i in coverage.index])
    ax.set_xlabel("Pump action u")
    ax.set_ylabel("h bin [cm]")
    for i in range(coverage.shape[0]):
        for j in range(coverage.shape[1]):
            ax.text(j, i, int(coverage.iloc[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1, 1]
    if not cv_results.empty:
        ax.bar(cv_results["test_batch"].astype(str), cv_results["rollout_rmse"], color="tab:orange")
    ax.set_title("Recursive rollout RMSE by held-out batch")
    ax.set_xlabel("Held-out batch")
    ax.set_ylabel("RMSE [cm]")
    ax.grid(axis="y", alpha=0.3)

    plt.show()
