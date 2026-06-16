"""Global robustness evaluation for a trained DQN water-level controller.

The normal scenario plot answers "does this path pass?"  This script asks a
broader question: "does the same policy pass across many targets, initial
levels, and dynamics-model folds?"

Recommended presentation evidence:
  - scenario pass rate over a target grid
  - settling-time distribution
  - RMS-error performance profile
  - worst-case target pairs
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from controller_evaluation import evaluate_pass_fail, run_scenario, summarize_trace
from dqn_agent import DQNAgent
from dynamics_model import PumpDynamicsModel
from pump_env import PumpLevelControlEnv
from settings import ControllerConfig, DynamicsConfig


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one comma-separated value.")
    return values


def parse_target_pairs(text: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        left, sep, right = item.partition(":")
        if not sep:
            raise argparse.ArgumentTypeError("Target pairs must look like 4.0:5.2,5.2:4.5")
        pairs.append((float(left), float(right)))
    if not pairs:
        raise argparse.ArgumentTypeError("Expected at least one target pair.")
    return pairs


def default_holdout_glob(model_path: Path) -> str:
    return str(model_path.with_name(f"{model_path.stem}_holdout_batch_*{model_path.suffix}"))


def parse_args() -> argparse.Namespace:
    dynamics_defaults = DynamicsConfig()
    controller_defaults = ControllerConfig()
    parser = argparse.ArgumentParser(description="Evaluate DQN controller globally over targets and initial states.")
    parser.add_argument("--dynamics-model", type=Path, default=dynamics_defaults.model_file)
    parser.add_argument("--dqn-model", type=Path, default=controller_defaults.dqn_model_file)
    parser.add_argument("--model-glob", type=str, default=None, help="Extra dynamics models, e.g. holdout folds.")
    parser.add_argument("--no-holdout", action="store_true", help="Only evaluate the full dynamics model.")
    parser.add_argument("--target-low", type=float, default=controller_defaults.setpoint_low)
    parser.add_argument("--target-high", type=float, default=controller_defaults.setpoint_high)
    parser.add_argument("--target-count", type=int, default=7)
    parser.add_argument("--target-values", type=parse_float_list, default=None)
    parser.add_argument("--target-pairs", type=parse_target_pairs, default=None)
    parser.add_argument("--init-low", type=float, default=controller_defaults.init_h_low)
    parser.add_argument("--init-high", type=float, default=controller_defaults.init_h_high)
    parser.add_argument("--init-count", type=int, default=5)
    parser.add_argument("--init-values", type=parse_float_list, default=None)
    parser.add_argument("--steps-per-phase", type=int, default=200)
    parser.add_argument("--noise-rollouts", type=int, default=0, help="0 means one deterministic rollout per case.")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=controller_defaults.random_seed)
    parser.add_argument("--output", type=Path, default=Path("global_controller_report.csv"))
    parser.add_argument("--phase-output", type=Path, default=Path("global_controller_phase_report.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("global_controller_summary.csv"))
    parser.add_argument("--plot-dir", type=Path, default=Path("global_eval_plots"))
    parser.add_argument("--no-save-plots", action="store_true")
    parser.add_argument("--show-plots", action="store_true")
    return parser.parse_args()


def target_pairs(args: argparse.Namespace) -> list[tuple[float, float]]:
    if args.target_pairs is not None:
        return args.target_pairs
    if args.target_values is not None:
        values = args.target_values
    else:
        values = np.linspace(args.target_low, args.target_high, args.target_count).round(3).tolist()
    return [(float(a), float(b)) for a in values for b in values]


def init_values(args: argparse.Namespace) -> list[float]:
    if args.init_values is not None:
        return [float(v) for v in args.init_values]
    return np.linspace(args.init_low, args.init_high, args.init_count).round(3).tolist()


def dynamics_paths(args: argparse.Namespace) -> list[Path]:
    paths = [args.dynamics_model]
    if not args.no_holdout:
        pattern = args.model_glob or default_holdout_glob(args.dynamics_model)
        paths.extend(Path(path) for path in sorted(glob.glob(pattern)))
    unique: list[Path] = []
    seen = set()
    for path in paths:
        key = str(path.resolve())
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def bootstrap_rate_ci(values: np.ndarray, n_bootstrap: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if n_bootstrap <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    rates = values[idx].mean(axis=1)
    return float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))


def coverage_stats(trace: pd.DataFrame, dynamics: PumpDynamicsModel, min_count: int) -> tuple[int, float]:
    counts = [
        dynamics.coverage_count(float(row.h), int(row.u))
        for row in trace[["h", "u"]].itertuples(index=False)
    ]
    low_steps = int(sum(count < min_count for count in counts))
    low_fraction = float(low_steps / max(1, len(counts)))
    return low_steps, low_fraction


def action_stats(trace: pd.DataFrame) -> dict[str, float]:
    actions = trace["u"].to_numpy(dtype=int)
    if len(actions) <= 1:
        switch_rate = 0.0
        switches = 0
    else:
        switches = int(np.sum(actions[1:] != actions[:-1]))
        switch_rate = float(switches / (len(actions) - 1))
    return {
        "action_switches": switches,
        "action_switch_rate": switch_rate,
        "u13_steps": int(np.sum(actions == 13)),
        "u14_steps": int(np.sum(actions == 14)),
        "high_action_steps": int(np.sum(actions >= 13)),
    }


def evaluate_global(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = ControllerConfig()
    pairs = target_pairs(args)
    initials = init_values(args)
    model_paths = dynamics_paths(args)
    rollout_ids = list(range(args.noise_rollouts)) if args.noise_rollouts > 0 else [-1]

    case_rows: list[dict[str, object]] = []
    phase_rows: list[dict[str, object]] = []

    for model_idx, model_path in enumerate(model_paths):
        dynamics = PumpDynamicsModel(model_path)
        base_env = PumpLevelControlEnv(dynamics, cfg, add_noise=False)
        agent = DQNAgent(state_dim=base_env.state_dim, action_dim=len(base_env.actions), config=cfg)
        agent.load(args.dqn_model)
        agent.epsilon = 0.0

        for init_h in initials:
            for target_1, target_2 in pairs:
                for rollout_id in rollout_ids:
                    noisy = args.noise_rollouts > 0
                    if noisy:
                        np.random.seed(args.seed + 100000 * model_idx + 1000 * rollout_id)
                    env = PumpLevelControlEnv(dynamics, cfg, add_noise=noisy)
                    trace = run_scenario(
                        agent,
                        env,
                        init_h=float(init_h),
                        phases=((float(target_1), args.steps_per_phase), (float(target_2), args.steps_per_phase)),
                    )
                    summary = summarize_trace(trace)
                    pass_fail = evaluate_pass_fail(trace)
                    low_cov_steps, low_cov_fraction = coverage_stats(trace, dynamics, cfg.coverage_min_count)
                    act_stats = action_stats(trace)
                    scenario_pass = bool(pass_fail["pass"].all())
                    max_settling = float(pass_fail["settling_time_s"].max())

                    case_id = len(case_rows)
                    case_rows.append(
                        {
                            "case_id": case_id,
                            "model": model_path.name,
                            "init_h": float(init_h),
                            "target_1": float(target_1),
                            "target_2": float(target_2),
                            "rollout_id": rollout_id,
                            "noisy": noisy,
                            "pass": scenario_pass,
                            "rms_error": summary["rms_error"],
                            "mean_error": summary["mean_error"],
                            "max_error": summary["max_error"],
                            "max_settling_time_s": max_settling,
                            "low_coverage_steps": low_cov_steps,
                            "low_coverage_fraction": low_cov_fraction,
                            **act_stats,
                        }
                    )

                    for phase in pass_fail.to_dict("records"):
                        phase_rows.append(
                            {
                                "case_id": case_id,
                                "model": model_path.name,
                                "init_h": float(init_h),
                                "target_1": float(target_1),
                                "target_2": float(target_2),
                                "rollout_id": rollout_id,
                                "noisy": noisy,
                                **phase,
                            }
                        )

    return pd.DataFrame(case_rows), pd.DataFrame(phase_rows)


def build_summary(report: pd.DataFrame, phase_report: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    pass_values = report["pass"].astype(float).to_numpy()
    phase_pass_values = phase_report["pass"].astype(float).to_numpy()
    pass_ci = bootstrap_rate_ci(pass_values, args.bootstrap_samples, args.seed)
    phase_ci = bootstrap_rate_ci(phase_pass_values, args.bootstrap_samples, args.seed + 1)
    rows = [
        ("n_cases", len(report)),
        ("n_phase_cases", len(phase_report)),
        ("scenario_pass_rate", float(np.mean(pass_values))),
        ("scenario_pass_rate_ci95_low", pass_ci[0]),
        ("scenario_pass_rate_ci95_high", pass_ci[1]),
        ("phase_pass_rate", float(np.mean(phase_pass_values))),
        ("phase_pass_rate_ci95_low", phase_ci[0]),
        ("phase_pass_rate_ci95_high", phase_ci[1]),
        ("rms_error_mean", float(report["rms_error"].mean())),
        ("rms_error_median", float(report["rms_error"].median())),
        ("rms_error_p90", float(report["rms_error"].quantile(0.90))),
        ("rms_error_p95", float(report["rms_error"].quantile(0.95))),
        ("rms_error_max", float(report["rms_error"].max())),
        ("max_error_p95", float(report["max_error"].quantile(0.95))),
        ("max_error_max", float(report["max_error"].max())),
        ("settling_time_p95_s", float(phase_report["settling_time_s"].quantile(0.95))),
        ("settling_time_max_s", float(phase_report["settling_time_s"].max())),
        ("action_switch_rate_mean", float(report["action_switch_rate"].mean())),
        ("low_coverage_fraction_mean", float(report["low_coverage_fraction"].mean())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def print_report(summary: pd.DataFrame, report: pd.DataFrame) -> None:
    metric = dict(summary.to_records(index=False))
    print("=" * 72)
    print("GLOBAL CONTROLLER EVALUATION")
    print("=" * 72)
    print(f"Cases evaluated       : {int(metric['n_cases'])}")
    print(
        "Scenario pass rate    : "
        f"{metric['scenario_pass_rate']:.3f} "
        f"(95% bootstrap CI {metric['scenario_pass_rate_ci95_low']:.3f}.."
        f"{metric['scenario_pass_rate_ci95_high']:.3f})"
    )
    print(
        "Phase pass rate       : "
        f"{metric['phase_pass_rate']:.3f} "
        f"(95% bootstrap CI {metric['phase_pass_rate_ci95_low']:.3f}.."
        f"{metric['phase_pass_rate_ci95_high']:.3f})"
    )
    print(f"RMS error mean/p95/max: {metric['rms_error_mean']:.4f} / {metric['rms_error_p95']:.4f} / {metric['rms_error_max']:.4f} cm")
    print(f"Settling p95/max      : {metric['settling_time_p95_s']:.1f} / {metric['settling_time_max_s']:.1f} s")
    print(f"Switch rate mean      : {metric['action_switch_rate_mean']:.3f}")
    print(f"Low coverage mean     : {metric['low_coverage_fraction_mean']:.3f}")

    worst = report.sort_values(["pass", "rms_error", "max_error"], ascending=[True, False, False]).head(10)
    print("\n[Worst cases]")
    cols = ["model", "init_h", "target_1", "target_2", "pass", "rms_error", "max_error", "max_settling_time_s", "action_switch_rate"]
    print(worst[cols].round(4).to_string(index=False))


def save_plots(report: pd.DataFrame, args: argparse.Namespace) -> None:
    args.plot_dir.mkdir(parents=True, exist_ok=True)

    heat = report.groupby(["target_1", "target_2"])["pass"].mean().unstack("target_2")
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    im = ax.imshow(heat.to_numpy(dtype=float), origin="lower", vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_title("Pass rate over target grid")
    ax.set_xlabel("target 2 [cm]")
    ax.set_ylabel("target 1 [cm]")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels([f"{x:.2f}" for x in heat.columns], rotation=45)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels([f"{x:.2f}" for x in heat.index])
    fig.colorbar(im, ax=ax, label="pass rate")
    fig.savefig(args.plot_dir / "global_pass_rate_heatmap.png", dpi=160)

    rms = report.groupby(["target_1", "target_2"])["rms_error"].mean().unstack("target_2")
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    im = ax.imshow(rms.to_numpy(dtype=float), origin="lower", cmap="magma")
    ax.set_title("Mean RMS error over target grid")
    ax.set_xlabel("target 2 [cm]")
    ax.set_ylabel("target 1 [cm]")
    ax.set_xticks(range(len(rms.columns)))
    ax.set_xticklabels([f"{x:.2f}" for x in rms.columns], rotation=45)
    ax.set_yticks(range(len(rms.index)))
    ax.set_yticklabels([f"{x:.2f}" for x in rms.index])
    fig.colorbar(im, ax=ax, label="RMS error [cm]")
    fig.savefig(args.plot_dir / "global_rms_error_heatmap.png", dpi=160)

    values = np.sort(report["rms_error"].to_numpy(dtype=float))
    thresholds = np.linspace(0.0, max(values.max(), 1e-6), 200)
    fractions = [(values <= threshold).mean() for threshold in thresholds]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(thresholds, fractions, linewidth=2.0)
    ax.set_title("RMS-error performance profile")
    ax.set_xlabel("RMS error threshold [cm]")
    ax.set_ylabel("Fraction of cases with RMS <= threshold")
    ax.grid(alpha=0.3)
    fig.savefig(args.plot_dir / "global_rms_performance_profile.png", dpi=160)

    if args.show_plots:
        plt.show()
    else:
        plt.close("all")


def main() -> None:
    args = parse_args()
    report, phase_report = evaluate_global(args)
    summary = build_summary(report, phase_report, args)

    report.to_csv(args.output, index=False)
    phase_report.to_csv(args.phase_output, index=False)
    summary.to_csv(args.summary_output, index=False)

    heat = report.groupby(["target_1", "target_2"])["pass"].mean().unstack("target_2")
    heat.to_csv(args.output.with_name("global_pass_rate_heatmap.csv"))

    print_report(summary, report)
    print("\nSaved:")
    print(f"  {args.output}")
    print(f"  {args.phase_output}")
    print(f"  {args.summary_output}")
    print(f"  {args.output.with_name('global_pass_rate_heatmap.csv')}")

    if not args.no_save_plots:
        save_plots(report, args)
        print(f"  {args.plot_dir}")


if __name__ == "__main__":
    main()
