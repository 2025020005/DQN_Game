from __future__ import annotations

import argparse
import os
import time

from flappy_dqn.agent import DQNAgent
from flappy_dqn.env import FlappyBirdEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a trained agent in the terminal")
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", choices=["baseline", "improved"], required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    env = FlappyBirdEnv(seed=args.seed)
    agent = DQNAgent(
        env.observation_size,
        env.action_size,
        improved=args.variant == "improved",
    )
    agent.online.load(args.model)

    for episode in range(args.episodes):
        state = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            action = agent.act(state, training=False)
            state, _, done, info = env.step(action)
            os.system("cls" if os.name == "nt" else "clear")
            print(env.ascii_frame())
            print(
                f"episode={episode + 1} score={info['score']} "
                f"step={info['steps']} action={'FLAP' if action else 'WAIT'}"
            )
            time.sleep(1.0 / args.fps)
        time.sleep(0.6)


if __name__ == "__main__":
    main()
