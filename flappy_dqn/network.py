from __future__ import annotations

from pathlib import Path

import numpy as np


class QNetwork:
    """Two-layer MLP with optional dueling value/advantage heads."""

    def __init__(
        self,
        input_size: int,
        action_size: int,
        hidden_sizes: tuple[int, int] = (64, 64),
        dueling: bool = False,
        learning_rate: float = 1e-3,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        h1, h2 = hidden_sizes
        self.dueling = dueling
        self.learning_rate = learning_rate
        self.step_count = 0

        def init(fan_in: int, fan_out: int) -> np.ndarray:
            return (
                rng.standard_normal((fan_in, fan_out)).astype(np.float32)
                * np.sqrt(2.0 / fan_in)
            )

        self.params = {
            "w1": init(input_size, h1),
            "b1": np.zeros(h1, dtype=np.float32),
            "w2": init(h1, h2),
            "b2": np.zeros(h2, dtype=np.float32),
        }
        if dueling:
            self.params.update(
                {
                    "wv": init(h2, 1),
                    "bv": np.zeros(1, dtype=np.float32),
                    "wa": init(h2, action_size),
                    "ba": np.zeros(action_size, dtype=np.float32),
                }
            )
        else:
            self.params.update(
                {
                    "wq": init(h2, action_size),
                    "bq": np.zeros(action_size, dtype=np.float32),
                }
            )
        self.m = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.v = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.cache: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray, cache: bool = False) -> np.ndarray:
        z1 = x @ self.params["w1"] + self.params["b1"]
        h1 = np.maximum(z1, 0)
        z2 = h1 @ self.params["w2"] + self.params["b2"]
        h2 = np.maximum(z2, 0)
        if self.dueling:
            value = h2 @ self.params["wv"] + self.params["bv"]
            advantage = h2 @ self.params["wa"] + self.params["ba"]
            q = value + advantage - advantage.mean(axis=1, keepdims=True)
        else:
            q = h2 @ self.params["wq"] + self.params["bq"]
        if cache:
            self.cache = {"x": x, "z1": z1, "h1": h1, "z2": z2, "h2": h2}
        return q

    def backward(self, grad_q: np.ndarray, max_grad_norm: float | None = None) -> None:
        c = self.cache
        grads: dict[str, np.ndarray] = {}
        if self.dueling:
            grad_value = grad_q.sum(axis=1, keepdims=True)
            grad_advantage = grad_q - grad_q.mean(axis=1, keepdims=True)
            grads["wv"] = c["h2"].T @ grad_value
            grads["bv"] = grad_value.sum(axis=0)
            grads["wa"] = c["h2"].T @ grad_advantage
            grads["ba"] = grad_advantage.sum(axis=0)
            grad_h2 = (
                grad_value @ self.params["wv"].T
                + grad_advantage @ self.params["wa"].T
            )
        else:
            grads["wq"] = c["h2"].T @ grad_q
            grads["bq"] = grad_q.sum(axis=0)
            grad_h2 = grad_q @ self.params["wq"].T

        grad_z2 = grad_h2 * (c["z2"] > 0)
        grads["w2"] = c["h1"].T @ grad_z2
        grads["b2"] = grad_z2.sum(axis=0)
        grad_h1 = grad_z2 @ self.params["w2"].T
        grad_z1 = grad_h1 * (c["z1"] > 0)
        grads["w1"] = c["x"].T @ grad_z1
        grads["b1"] = grad_z1.sum(axis=0)

        if max_grad_norm is not None:
            norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if norm > max_grad_norm:
                scale = max_grad_norm / (norm + 1e-8)
                grads = {key: value * scale for key, value in grads.items()}
        self._adam_step(grads)

    def _adam_step(self, grads: dict[str, np.ndarray]) -> None:
        self.step_count += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for key, grad in grads.items():
            self.m[key] = beta1 * self.m[key] + (1 - beta1) * grad
            self.v[key] = beta2 * self.v[key] + (1 - beta2) * (grad * grad)
            m_hat = self.m[key] / (1 - beta1**self.step_count)
            v_hat = self.v[key] / (1 - beta2**self.step_count)
            self.params[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def copy_from(self, other: "QNetwork") -> None:
        for key in self.params:
            self.params[key][...] = other.params[key]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.params)

    def load(self, path: str | Path) -> None:
        with np.load(path) as data:
            for key in self.params:
                self.params[key][...] = data[key]
