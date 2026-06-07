from __future__ import annotations

import random

import numpy as np

from .network import QNetwork


class ReplayBuffer:
    def __init__(self, capacity: int, state_size: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.index = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        i = self.index
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = done
        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )


class DQNAgent:
    def __init__(
        self,
        state_size: int,
        action_size: int,
        *,
        improved: bool = False,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        replay_capacity: int = 50_000,
        warmup_steps: int = 1000,
        target_update: int = 500,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 10_000,
        exploration_flap_probability: float = 0.15,
        seed: int = 0,
    ) -> None:
        self.action_size = action_size
        self.improved = improved
        self.gamma = gamma
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.target_update = target_update
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.exploration_flap_probability = exploration_flap_probability
        self.total_steps = 0
        self.rng = random.Random(seed)
        hidden = (128, 128) if improved else (64, 64)
        self.online = QNetwork(
            state_size,
            action_size,
            hidden_sizes=hidden,
            dueling=improved,
            learning_rate=learning_rate,
            seed=seed,
        )
        self.target = QNetwork(
            state_size,
            action_size,
            hidden_sizes=hidden,
            dueling=improved,
            learning_rate=learning_rate,
            seed=seed + 1,
        )
        self.target.copy_from(self.online)
        self.replay = ReplayBuffer(replay_capacity, state_size, seed=seed)

    @property
    def epsilon(self) -> float:
        fraction = min(1.0, self.total_steps / self.epsilon_decay_steps)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def act(self, state: np.ndarray, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            # A flap has a multi-step effect, so uniform random actions flap far
            # too often. This prior still explores both actions while producing
            # useful trajectories near the first pipe.
            return 1 if self.rng.random() < self.exploration_flap_probability else 0
        q_values = self.online.forward(state[None, :])
        return int(np.argmax(q_values[0]))

    def observe(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float | None:
        self.replay.add(state, action, reward, next_state, done)
        self.total_steps += 1
        loss = None
        if self.replay.size >= max(self.batch_size, self.warmup_steps):
            loss = self._learn()
        if self.total_steps % self.target_update == 0:
            self.target.copy_from(self.online)
        return loss

    def _learn(self) -> float:
        states, actions, rewards, next_states, dones = self.replay.sample(
            self.batch_size
        )
        q_values = self.online.forward(states, cache=True)
        chosen_q = q_values[np.arange(self.batch_size), actions]

        if self.improved:
            next_actions = np.argmax(self.online.forward(next_states), axis=1)
            target_next = self.target.forward(next_states)[
                np.arange(self.batch_size), next_actions
            ]
        else:
            target_next = np.max(self.target.forward(next_states), axis=1)
        targets = rewards + self.gamma * (1.0 - dones) * target_next
        error = chosen_q - targets

        if self.improved:
            abs_error = np.abs(error)
            losses = np.where(abs_error <= 1.0, 0.5 * error**2, abs_error - 0.5)
            grad_selected = np.where(abs_error <= 1.0, error, np.sign(error))
        else:
            losses = 0.5 * error**2
            grad_selected = error

        grad_q = np.zeros_like(q_values)
        grad_q[np.arange(self.batch_size), actions] = grad_selected / self.batch_size
        self.online.backward(grad_q, max_grad_norm=10.0 if self.improved else None)
        return float(np.mean(losses))
