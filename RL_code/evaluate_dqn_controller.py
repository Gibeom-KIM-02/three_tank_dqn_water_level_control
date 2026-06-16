"""Evaluate a saved DQN controller on the final scenario."""

from __future__ import annotations

import argparse
from pathlib import Path

from controller_evaluation import evaluate_pass_fail, plot_scenario, run_scenario, summarize_trace
from dqn_agent import DQNAgent
from dynamics_model import PumpDynamicsModel
from pump_env import PumpLevelControlEnv
from settings import ControllerConfig, DynamicsConfig


def parse_args() -> argparse.Namespace:
    dynamics_defaults = DynamicsConfig()
    controller_defaults = ControllerConfig()
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN pump controller.")
    parser.add_argument("--dynamics-model", type=Path, default=dynamics_defaults.model_file)
    parser.add_argument("--dqn-model", type=Path, default=controller_defaults.dqn_model_file)
    parser.add_argument("--init-h", type=float, default=4.0)
    parser.add_argument("--phase1-setpoint", type=float, default=5.2)
    parser.add_argument("--phase1-steps", type=int, default=200)
    parser.add_argument("--phase2-setpoint", type=float, default=4.5)
    parser.add_argument("--phase2-steps", type=int, default=200)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    controller_config = ControllerConfig()
    dynamics = PumpDynamicsModel(args.dynamics_model)
    env = PumpLevelControlEnv(dynamics, controller_config, add_noise=False)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=len(env.actions), config=controller_config)
    agent.load(args.dqn_model)
    agent.epsilon = 0.0

    phases = (
        (args.phase1_setpoint, args.phase1_steps),
        (args.phase2_setpoint, args.phase2_steps),
    )
    trace = run_scenario(agent, env, init_h=args.init_h, phases=phases)
    summary = summarize_trace(trace)
    pass_fail = evaluate_pass_fail(trace)

    print("=" * 72)
    print("DQN GREEDY SCENARIO TEST")
    print("=" * 72)
    print(f"Dynamics model : {args.dynamics_model}")
    print(f"DQN model      : {args.dqn_model}")
    print(f"Actions        : {env.actions}")
    print(f"RMS error      : {summary['rms_error']:.4f} cm")
    print(f"Mean error     : {summary['mean_error']:.4f} cm")
    print(f"Max error      : {summary['max_error']:.4f} cm")
    print("\nAction counts:")
    print(trace["u"].value_counts().sort_index().to_string())
    print("\nPass/Fail criteria:")
    print(pass_fail.to_string(index=False))

    trace.to_csv(controller_config.test_trace_file, index=False)
    print(f"\nSaved trace: {controller_config.test_trace_file}")

    if args.plot:
        plot_scenario(trace)


if __name__ == "__main__":
    main()
