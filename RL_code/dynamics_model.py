"""LASSO-based pump dynamics model objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

from settings import DynamicsConfig


@dataclass
class TrainedDynamicsModel:
    scaler: StandardScaler
    regressor: LassoCV
    feature_cols: list[str]
    target_col: str
    residual_std: float
    actions: list[int]
    h_min: float
    h_max: float
    config: DynamicsConfig

    def predict_delta(self, df: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(df[self.feature_cols])
        return self.regressor.predict(x)

    def unscaled_coefficients(self) -> tuple[float, np.ndarray]:
        weights = self.regressor.coef_ / self.scaler.scale_
        intercept = self.regressor.intercept_ - float(
            np.sum(self.regressor.coef_ * self.scaler.mean_ / self.scaler.scale_)
        )
        return intercept, weights

    def save(self, path: Path, training_df: pd.DataFrame | None = None) -> None:
        intercept, weights = self.unscaled_coefficients()
        coverage_h_bins, coverage_actions, coverage_counts = self._coverage_arrays(training_df)
        np.savez(
            path,
            feature_cols=np.array(self.feature_cols),
            target_col=np.array([self.target_col]),
            scaler_mean=self.scaler.mean_,
            scaler_scale=self.scaler.scale_,
            coef=self.regressor.coef_,
            intercept=np.array([self.regressor.intercept_]),
            weights_unscaled=weights,
            intercept_unscaled=np.array([intercept]),
            residual_std=np.array([self.residual_std]),
            actions=np.array(self.actions, dtype=int),
            h_min=np.array([self.h_min]),
            h_max=np.array([self.h_max]),
            n_u_lags=np.array([self.config.n_u_lags]),
            n_h_lags=np.array([self.config.n_h_lags]),
            control_period_s=np.array([self.config.control_period_s]),
            tank_height_cm=np.array([self.config.tank_height_cm]),
            coverage_h_bins=coverage_h_bins,
            coverage_actions=coverage_actions,
            coverage_counts=coverage_counts,
        )

    def _coverage_arrays(
        self,
        training_df: pd.DataFrame | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bins = np.array(self.config.h_bins, dtype=float)
        actions = np.array(self.actions, dtype=int)
        counts = np.zeros((max(0, len(bins) - 1), len(actions)), dtype=int)
        if training_df is None or training_df.empty:
            return bins, actions, counts

        action_to_idx = {int(action): idx for idx, action in enumerate(actions)}
        for h, u in training_df[["h", "u"]].itertuples(index=False):
            action_idx = action_to_idx.get(int(u))
            if action_idx is None:
                continue
            bin_idx = int(np.searchsorted(bins, float(h), side="right") - 1)
            bin_idx = int(np.clip(bin_idx, 0, counts.shape[0] - 1))
            counts[bin_idx, action_idx] += 1
        return bins, actions, counts

    def print_equation(self) -> None:
        intercept, weights = self.unscaled_coefficients()
        print("\n[Final delta_h equation in original units]")
        terms = [f"{intercept:+.5f}"]
        for col, weight in zip(self.feature_cols, weights):
            if abs(weight) > 1e-6:
                print(f"  {col:>10}: {weight:+.6f}")
                terms.append(f"({weight:+.6f} * {col})")
            else:
                print(f"  {col:>10}:  0.000000")
        print("\ndelta_h = " + " + ".join(terms))
        print("h_next  = h + delta_h")


class PumpDynamicsModel:
    """Runtime dynamics model loaded from the saved npz artifact."""

    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Run `python train_dynamics_model.py` first."
            )
        data = np.load(model_path)
        self.feature_cols = [str(x) for x in data["feature_cols"]]
        self.scaler_mean = data["scaler_mean"].astype(float)
        self.scaler_scale = data["scaler_scale"].astype(float)
        self.coef = data["coef"].astype(float)
        self.intercept = float(data["intercept"][0])
        self.residual_std = float(data["residual_std"][0])
        self.actions = [int(x) for x in data["actions"]]
        self.h_min = float(data["h_min"][0])
        self.h_max = float(data["h_max"][0])
        self.n_u_lags = int(data["n_u_lags"][0])
        self.n_h_lags = int(data["n_h_lags"][0])
        self.control_period_s = float(data["control_period_s"][0])
        self.tank_height_cm = float(data["tank_height_cm"][0])
        if {"coverage_h_bins", "coverage_actions", "coverage_counts"}.issubset(data.files):
            self.coverage_h_bins = data["coverage_h_bins"].astype(float)
            self.coverage_actions = [int(x) for x in data["coverage_actions"]]
            self.coverage_counts = data["coverage_counts"].astype(int)
        else:
            self.coverage_h_bins = np.array([], dtype=float)
            self.coverage_actions = []
            self.coverage_counts = np.empty((0, 0), dtype=int)

    def predict_delta(self, features: np.ndarray) -> float:
        x_scaled = (features.reshape(-1) - self.scaler_mean) / self.scaler_scale
        return float(self.intercept + np.dot(x_scaled, self.coef))

    def coverage_count(self, h: float, u: int) -> int:
        if self.coverage_counts.size == 0 or len(self.coverage_h_bins) < 2:
            if int(u) in self.actions:
                return 999999
            return 0
        try:
            action_idx = self.coverage_actions.index(int(u))
        except ValueError:
            return 0
        bin_idx = int(np.searchsorted(self.coverage_h_bins, float(h), side="right") - 1)
        bin_idx = int(np.clip(bin_idx, 0, self.coverage_counts.shape[0] - 1))
        return int(self.coverage_counts[bin_idx, action_idx])


class DynamicsModelTrainer:
    """Fits LASSO dynamics models from preprocessed pump data."""

    def __init__(self, config: DynamicsConfig):
        self.config = config

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "delta_h",
        actions: list[int] | None = None,
    ) -> TrainedDynamicsModel:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(train_df[feature_cols])
        y_train = train_df[target_col].to_numpy(dtype=float)

        cv_folds = min(5, max(2, len(train_df) // 80))
        regressor = LassoCV(
            cv=cv_folds,
            random_state=self.config.random_seed,
            max_iter=50000,
            n_alphas=200,
        )
        regressor.fit(x_train, y_train)
        residual_std = float(np.std(y_train - regressor.predict(x_train)))

        return TrainedDynamicsModel(
            scaler=scaler,
            regressor=regressor,
            feature_cols=feature_cols,
            target_col=target_col,
            residual_std=residual_std,
            actions=sorted(int(a) for a in (actions or train_df["u"].unique())),
            h_min=float(train_df["h"].min()),
            h_max=float(train_df["h"].max()),
            config=self.config,
        )
