"""Train a DQN controller on the saved pump dynamics model."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from controller_evaluation import evaluate_pass_fail, plot_training_and_scenario, run_scenario, summarize_trace
from controller_training import train_controller
from dqn_agent import set_random_seed
from dynamics_model import PumpDynamicsModel
from pump_env import PumpLevelControlEnv
from settings import ControllerConfig, DynamicsConfig


def parse_args() -> argparse.Namespace:
    dynamics_defaults = DynamicsConfig()
    controller_defaults = ControllerConfig()
    parser = argparse.ArgumentParser(description="Train DQN pump controller.")
    parser.add_argument("--dynamics-model", type=Path, default=dynamics_defaults.model_file)
    parser.add_argument("--output", type=Path, default=controller_defaults.dqn_model_file)
    parser.add_argument("--episodes", type=int, default=controller_defaults.default_episodes)
    parser.add_argument("--steps", type=int, default=controller_defaults.steps_per_episode)
    parser.add_argument(
        "--eval-model-glob",
        type=str,
        default=None,
        help="Optional glob for extra dynamics models used to stress-test the trained policy.",
    )
    parser.add_argument("--skip-fold-eval", action="store_true")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def default_fold_glob(model_path: Path) -> str:
    return str(model_path.with_name(f"{model_path.stem}_holdout_batch_*{model_path.suffix}"))


def print_scenario_result(label: str, scenario) -> None:
    summary = summarize_trace(scenario)
    pass_fail = evaluate_pass_fail(scenario)
    passed = bool(pass_fail["pass"].all())
    print(f"\n[{label}]")
    print(f"RMS abs error : {summary['rms_error']:.4f} cm")
    print(f"Mean abs error: {summary['mean_error']:.4f} cm")
    print(f"Max abs error : {summary['max_error']:.4f} cm")
    print(f"Pass          : {passed}")
    print("Action counts:")
    print(scenario["u"].value_counts().sort_index().to_string())
    print("\nPass/Fail criteria:")
    print(pass_fail.to_string(index=False))


def main() -> None:
    args = parse_args()
    controller_config = ControllerConfig(dqn_model_file=args.output)
    set_random_seed(controller_config.random_seed)

    dynamics = PumpDynamicsModel(args.dynamics_model)
    env = PumpLevelControlEnv(dynamics, controller_config, add_noise=True)
    print("=" * 72)
    print("DQN CONTROLLER TRAINING CONFIG")
    print("=" * 72)
    print(f"Dynamics model    : {args.dynamics_model}")
    print(f"Controller actions: {env.actions}")
    print(f"State dim         : {env.state_dim}")
    print(f"Setpoint range    : {controller_config.setpoint_low:.1f} to {controller_config.setpoint_high:.1f} cm")
    print(f"Episodes x steps  : {args.episodes} x {args.steps}")
    print(f"Dynamics residual : {dynamics.residual_std:.5f} cm / step")

    agent, rewards, losses = train_controller(env, args.episodes, args.steps)
    agent.save(args.output, actions=env.actions)
    print(f"\nSaved DQN checkpoint: {args.output}")

    eval_env = PumpLevelControlEnv(dynamics, controller_config, add_noise=False)
    scenario = run_scenario(agent, eval_env)
    scenario.to_csv(controller_config.scenario_trace_file, index=False)
    print_scenario_result("Greedy scenario on full dynamics: 5.2 cm then 4.5 cm", scenario)
    print(f"Saved scenario trace: {controller_config.scenario_trace_file}")

    if not args.skip_fold_eval:
        pattern = args.eval_model_glob or default_fold_glob(args.dynamics_model)
        fold_paths = [Path(path) for path in sorted(glob.glob(pattern))]
        if fold_paths:
            print("\n" + "=" * 72)
            print("POLICY STRESS TEST ON HOLDOUT DYNAMICS MODELS")
            print("=" * 72)
            for fold_path in fold_paths:
                fold_dynamics = PumpDynamicsModel(fold_path)
                if fold_dynamics.actions != env.actions:
                    print(f"Skipping {fold_path}: action list mismatch {fold_dynamics.actions} != {env.actions}")
                    continue
                fold_env = PumpLevelControlEnv(fold_dynamics, controller_config, add_noise=False)
                fold_scenario = run_scenario(agent, fold_env)
                print_scenario_result(f"Holdout dynamics {fold_path.name}", fold_scenario)
        else:
            print(f"\nNo holdout dynamics models found for policy stress test: {pattern}")

    if args.plot:
        plot_training_and_scenario(rewards, losses, scenario)


if __name__ == "__main__":
    main()
