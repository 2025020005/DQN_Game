from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional

import numpy as np


@dataclass
class Pipe:
    x: float
    gap_y: float
    passed: bool = False


class FlappyBirdEnv:
    """A compact Flappy Bird environment with a Gym-like API.

    Coordinates are normalized to [0, 1]. Action 0 does nothing and action 1
    applies an upward impulse.
    """

    observation_size = 6
    action_size = 2

    def __init__(
        self,
        seed: Optional[int] = None,
        gap_size: float = 0.30,
        pipe_speed: float = 0.012,
        max_steps: int = 5000,
    ) -> None:
        self.rng = random.Random(seed)
        self.gap_size = gap_size
        self.pipe_speed = pipe_speed
        self.max_steps = max_steps
        self.bird_x = 0.22
        self.bird_radius = 0.025
        self.pipe_width = 0.12
        self.gravity = 0.0025
        self.flap_velocity = -0.040
        self.max_fall_velocity = 0.035
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng.seed(seed)
        self.bird_y = 0.50
        self.bird_vy = 0.0
        self.steps = 0
        self.score = 0
        self.pipes = [self._new_pipe(0.72), self._new_pipe(1.32)]
        return self._observation()

    def _new_pipe(self, x: float) -> Pipe:
        margin = self.gap_size / 2 + 0.08
        return Pipe(x=x, gap_y=self.rng.uniform(margin, 1.0 - margin))

    def _next_pipe(self) -> Pipe:
        for pipe in self.pipes:
            if pipe.x + self.pipe_width >= self.bird_x - self.bird_radius:
                return pipe
        return self.pipes[-1]

    def _observation(self) -> np.ndarray:
        pipe = self._next_pipe()
        gap_top = pipe.gap_y - self.gap_size / 2
        gap_bottom = pipe.gap_y + self.gap_size / 2
        return np.asarray(
            [
                self.bird_y,
                self.bird_vy / self.max_fall_velocity,
                pipe.x - self.bird_x,
                gap_top,
                gap_bottom,
                pipe.gap_y - self.bird_y,
            ],
            dtype=np.float32,
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if action not in (0, 1):
            raise ValueError(f"action must be 0 or 1, got {action}")

        self.steps += 1
        if action == 1:
            self.bird_vy = self.flap_velocity
        self.bird_vy = min(self.bird_vy + self.gravity, self.max_fall_velocity)
        self.bird_y += self.bird_vy

        reward = 0.1
        for pipe in self.pipes:
            pipe.x -= self.pipe_speed
            if not pipe.passed and pipe.x + self.pipe_width < self.bird_x:
                pipe.passed = True
                self.score += 1
                reward += 5.0

        if self.pipes[0].x + self.pipe_width < 0:
            self.pipes.pop(0)
            self.pipes.append(self._new_pipe(self.pipes[-1].x + 0.60))

        done = self._collided() or self.steps >= self.max_steps
        if done and self.steps < self.max_steps:
            reward = -10.0

        return self._observation(), reward, done, {
            "score": self.score,
            "steps": self.steps,
            "truncated": self.steps >= self.max_steps,
        }

    def _collided(self) -> bool:
        if self.bird_y - self.bird_radius <= 0:
            return True
        if self.bird_y + self.bird_radius >= 1:
            return True

        for pipe in self.pipes:
            overlaps_x = (
                self.bird_x + self.bird_radius > pipe.x
                and self.bird_x - self.bird_radius < pipe.x + self.pipe_width
            )
            if overlaps_x:
                gap_top = pipe.gap_y - self.gap_size / 2
                gap_bottom = pipe.gap_y + self.gap_size / 2
                if (
                    self.bird_y - self.bird_radius < gap_top
                    or self.bird_y + self.bird_radius > gap_bottom
                ):
                    return True
        return False

    def ascii_frame(self, width: int = 50, height: int = 20) -> str:
        grid = [[" " for _ in range(width)] for _ in range(height)]
        bx = min(width - 1, max(0, int(self.bird_x * width)))
        by = min(height - 1, max(0, int(self.bird_y * height)))
        grid[by][bx] = "@"
        for pipe in self.pipes:
            left = int(pipe.x * width)
            right = int((pipe.x + self.pipe_width) * width)
            top = int((pipe.gap_y - self.gap_size / 2) * height)
            bottom = int((pipe.gap_y + self.gap_size / 2) * height)
            for x in range(max(0, left), min(width, right + 1)):
                for y in range(height):
                    if y < top or y > bottom:
                        grid[y][x] = "#"
        border = "+" + "-" * width + "+"
        return "\n".join([border] + ["|" + "".join(row) + "|" for row in grid] + [border])
