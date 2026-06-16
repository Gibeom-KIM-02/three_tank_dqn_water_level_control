"""Training loop for the DQN pump controller."""

from __future__ import annotations

import numpy as np

from dqn_agent import DQNAgent
from pump_env import PumpLevelControlEnv


def _sample_episode_kind(env: PumpLevelControlEnv) -> str:
    ratios = np.array(
        [
            env.config.final_episode_ratio,
            env.config.random_episode_ratio,
            env.config.recovery_episode_ratio,
        ],
        dtype=float,
    )
    if float(ratios.sum()) <= 0:
        ratios = np.array([0.0, 1.0, 0.0], dtype=float)
    ratios = ratios / ratios.sum()
    return str(np.random.choice(["final", "random", "recovery"], p=ratios))


def _bounded_uniform(env: PumpLevelControlEnv, low: float, high: float) -> float:
    low = max(float(low), 0.0)
    high = min(float(high), env.dynamics.tank_height_cm)
    if low >= high:
        low, high = env.config.init_h_low, env.config.init_h_high
    return float(np.random.uniform(low, high))


def _reset_episode(env: PumpLevelControlEnv, kind: str) -> np.ndarray:
    if kind == "final":
        return env.reset(
            init_h=4.0,
            setpoint=env.config.final_phase1_setpoint,
        )

    if kind == "recovery":
        if np.random.rand() < 0.5:
            low, high = env.config.recovery_low_init
            init_h = _bounded_uniform(env, low, high)
            setpoint = env.config.final_phase1_setpoint
        else:
            low, high = env.config.recovery_high_init
            init_h = _bounded_uniform(env, low, high)
            setpoint = env.config.final_phase2_setpoint
        return env.reset(init_h=init_h, setpoint=setpoint)

    return env.reset()


def _apply_episode_schedule(env: PumpLevelControlEnv, kind: str, step: int) -> None:
    if kind != "final":
        return
    if step < env.config.final_phase1_steps:
        env.set_setpoint(env.config.final_phase1_setpoint)
    else:
        env.set_setpoint(env.config.final_phase2_setpoint)


def train_controller(
    env: PumpLevelControlEnv,
    episodes: int,
    steps_per_episode: int,
) -> tuple[DQNAgent, list[float], list[float]]:
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=len(env.actions),
        config=env.config,
    )
    episode_rewards: list[float] = []
    episode_losses: list[float] = []
    episode_kind_counts = {"final": 0, "random": 0, "recovery": 0}

    for ep in range(episodes):
        episode_kind = _sample_episode_kind(env)
        episode_kind_counts[episode_kind] += 1
        state = _reset_episode(env, episode_kind)
        total_reward = 0.0
        losses = []

        for step in range(steps_per_episode):
            previous_setpoint = env.setpoint
            _apply_episode_schedule(env, episode_kind, step)
            if env.setpoint != previous_setpoint:
                state = env.build_state()

            action = agent.select_action(state, training=True)
            next_state, reward, _, _ = env.step(action)
            done = step == steps_per_episode - 1
            agent.buffer.push(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        agent.episodes_done += 1
        episode_rewards.append(float(total_reward))
        episode_losses.append(float(np.mean(losses)) if losses else 0.0)

        if (ep + 1) % 50 == 0:
            print(
                f"Episode {ep + 1:4d}/{episodes} | "
                f"reward={total_reward:8.3f} | "
                f"loss={episode_losses[-1]:8.5f} | "
                f"epsilon={agent.epsilon:.3f} | "
                f"buffer={len(agent.buffer)} | "
                f"episodes={episode_kind_counts}"
            )

    return agent, episode_rewards, episode_losses
