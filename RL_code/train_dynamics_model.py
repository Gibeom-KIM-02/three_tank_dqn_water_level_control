"""Train and validate the pump dynamics model."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

from sklearn.exceptions import ConvergenceWarning

from dynamics_model import DynamicsModelTrainer
from dynamics_validation import (
    leave_one_batch_out,
    plot_diagnostics,
    print_dataset_summary,
    regression_metrics,
)
from pump_data import build_dynamics_dataset, dynamics_feature_columns, load_pump_data
from settings import DynamicsConfig


def parse_args() -> argparse.Namespace:
    defaults = DynamicsConfig()
    parser = argparse.ArgumentParser(description="Train and validate the pump dynamics model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=defaults.data_path,
        help="Data source: a folder of csv/xlsx trial files, or one csv/xlsx file.",
    )
    parser.add_argument("--model-out", type=Path, default=defaults.model_file)
    parser.add_argument("--report-out", type=Path, default=defaults.report_file)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--no-save-fold-models",
        action="store_true",
        help="Do not save leave-one-batch-out dynamics model artifacts.",
    )
    return parser.parse_args()


def holdout_model_path(model_path: Path, batch_id: int) -> Path:
    return model_path.with_name(f"{model_path.stem}_holdout_batch_{batch_id}{model_path.suffix}")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    args = parse_args()
    config = DynamicsConfig(
        data_path=args.data,
        model_file=args.model_out,
        report_file=args.report_out,
    )

    raw = load_pump_data(config.data_path)
    processed = build_dynamics_dataset(raw, config)
    feature_cols = dynamics_feature_columns(config)

    print_dataset_summary(raw, processed, config)

    print("\n" + "=" * 72)
    print("LEAVE-ONE-BATCH-OUT VALIDATION")
    print("=" * 72)
    cv_results = leave_one_batch_out(processed, feature_cols, config)
    if cv_results.empty:
        print("Not enough batches for leave-one-batch-out validation.")
    else:
        cols = [
            "test_batch",
            "test_rows",
            "test_delta_rmse",
            "test_delta_r2",
            "test_h_next_rmse",
            "test_h_next_r2",
            "rollout_rmse",
            "rollout_final_abs_err",
        ]
        print(cv_results[cols].round(5).to_string(index=False))
        cv_results.to_csv(config.report_file, index=False)
        print(f"\nSaved validation report: {config.report_file}")

    print("\n" + "=" * 72)
    print("FINAL MODEL FIT ON ALL PROCESSED DATA")
    print("=" * 72)
    trainer = DynamicsModelTrainer(config)
    observed_actions = sorted(int(action) for action in processed["u"].unique())
    configured_actions = list(range(int(config.action_min), int(config.action_max) + 1))
    all_actions = sorted(set(observed_actions).union(configured_actions))
    print(f"Controller action space saved in model: {all_actions}")
    model = trainer.fit(processed, feature_cols, actions=all_actions)
    all_metrics = regression_metrics(processed, model.predict_delta(processed))
    for name, value in all_metrics.items():
        print(f"{name:>15}: {value:.6f}")
    print(f"{'alpha':>15}: {model.regressor.alpha_:.6f}")
    print(f"{'residual_std':>15}: {model.residual_std:.6f}")
    model.print_equation()

    model.save(config.model_file, processed)
    if not config.model_file.exists():
        raise FileNotFoundError(f"Model save failed: {config.model_file.resolve()}")
    print(f"\nSaved model: {config.model_file.resolve()}")

    if not args.no_save_fold_models:
        batch_ids = sorted(int(batch_id) for batch_id in processed["batch_id"].unique())
        if len(batch_ids) >= 2:
            print("\n" + "=" * 72)
            print("SAVING HOLDOUT DYNAMICS MODELS")
            print("=" * 72)
            for batch_id in batch_ids:
                train_df = processed[processed["batch_id"] != batch_id].copy()
                fold_model = trainer.fit(train_df, feature_cols, actions=all_actions)
                fold_path = holdout_model_path(config.model_file, batch_id)
                fold_model.save(fold_path, train_df)
                if not fold_path.exists():
                    raise FileNotFoundError(f"Holdout model save failed: {fold_path.resolve()}")
                print(f"Saved holdout model for excluded batch {batch_id}: {fold_path.resolve()}")

    if args.plot:
        plot_diagnostics(processed, model, cv_results)


if __name__ == "__main__":
    main()
