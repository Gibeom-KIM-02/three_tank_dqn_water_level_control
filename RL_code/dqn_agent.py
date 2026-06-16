"""DQN agent and replay buffer."""

from __future__ import annotations

import collections
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from settings import ControllerConfig


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


Transition = collections.namedtuple(
    "Transition",
    ("state", "action", "reward", "next_state", "done"),
)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims),
            nn.ReLU(),
            nn.Linear(hidden_dims, hidden_dims),
            nn.ReLU(),
            nn.Linear(hidden_dims, output_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, config: ControllerConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.q_net = QNetwork(state_dim, action_dim, config.hidden_dims)
        self.target_net = QNetwork(state_dim, action_dim, config.hidden_dims)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.AdamW(self.q_net.parameters(), lr=config.learning_rate)
        self.buffer = ReplayBuffer(config.buffer_size)
        self.epsilon = config.epsilon_start
        self.grad_steps = 0
        self.episodes_done = 0

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            return int(self.q_net(state_tensor).argmax(dim=1).item())

    def train_step(self) -> Optional[float]:
        if len(self.buffer) < self.config.min_buffer_size:
            return None

        batch = self.buffer.sample(self.config.batch_size)
        states = torch.tensor(np.array([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor([t.action for t in batch], dtype=torch.int64)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_states = torch.tensor(np.array([t.next_state for t in batch]), dtype=torch.float32)
        dones = torch.tensor([float(t.done) for t in batch], dtype=torch.float32)

        q_pred = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target_net(next_states).max(dim=1).values
            target = rewards + self.config.gamma * q_next * (1.0 - dones)

        loss = F.smooth_l1_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.grad_clip)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % self.config.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)

    def save(self, path, actions: list[int]) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "episodes_done": self.episodes_done,
                "grad_steps": self.grad_steps,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "actions": actions,
            },
            path,
        )

    def load(self, path) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        try:
            self.q_net.load_state_dict(checkpoint.get("q_net", checkpoint.get("qNet")))
            self.target_net.load_state_dict(checkpoint["target_net"])
        except RuntimeError as exc:
            raise RuntimeError(
                "Saved DQN model shape is not compatible with this code. "
                "Run `python train_dqn_controller.py` to train a new controller."
            ) from exc
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = float(checkpoint.get("epsilon", self.config.epsilon_end))
        self.episodes_done = int(checkpoint.get("episodes_done", 0))
        self.grad_steps = int(checkpoint.get("grad_steps", 0))
