from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from flappy_dqn.agent import DQNAgent
from flappy_dqn.env import FlappyBirdEnv


def evaluate(
    agent: DQNAgent,
    episodes: int,
    seed: int,
    *,
    gap_size: float,
    pipe_speed: float,
    max_steps: int,
) -> dict[str, float]:
    rewards: list[float] = []
    scores: list[int] = []
    lengths: list[int] = []
    for episode in range(episodes):
        env = FlappyBirdEnv(
            seed=seed + 10_000 + episode,
            gap_size=gap_size,
            pipe_speed=pipe_speed,
            max_steps=max_steps,
        )
        state = env.reset()
        total_reward = 0.0
        done = False
        info = {"score": 0, "steps": 0}
        while not done:
            action = agent.act(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
        scores.append(info["score"])
        lengths.append(info["steps"])
    return {
        "mean_reward": float(np.mean(rewards)),
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "mean_length": float(np.mean(lengths)),
    }


def run_training(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    improved = args.variant == "improved"
    env = FlappyBirdEnv(
        seed=args.seed,
        gap_size=args.gap_size,
        pipe_speed=args.pipe_speed,
        max_steps=args.max_steps,
    )
    agent = DQNAgent(
        env.observation_size,
        env.action_size,
        improved=improved,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        batch_size=args.batch_size,
        replay_capacity=args.replay_capacity,
        warmup_steps=args.warmup_steps,
        target_update=args.target_update,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        seed=args.seed,
    )

    rows: list[dict] = []
    started = time.time()
    for episode in range(1, args.episodes + 1):
        state = env.reset(seed=args.seed + episode)
        done = False
        episode_reward = 0.0
        losses: list[float] = []
        info = {"score": 0, "steps": 0}
        while not done:
            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step(action)
            loss = agent.observe(state, action, reward, next_state, done)
            if loss is not None:
                losses.append(loss)
            state = next_state
            episode_reward += reward

        row = {
            "episode": episode,
            "reward": round(episode_reward, 6),
            "score": info["score"],
            "length": info["steps"],
            "epsilon": round(agent.epsilon, 6),
            "mean_loss": round(float(np.mean(losses)), 6) if losses else "",
            "total_steps": agent.total_steps,
        }
        rows.append(row)
        if episode == 1 or episode % args.log_interval == 0:
            recent = rows[-min(20, len(rows)) :]
            mean_score = np.mean([item["score"] for item in recent])
            mean_reward = np.mean([item["reward"] for item in recent])
            print(
                f"[{args.variant}] episode={episode:4d} "
                f"reward20={mean_reward:7.2f} score20={mean_score:6.2f} "
                f"epsilon={agent.epsilon:.3f} steps={agent.total_steps}"
            )

    model_path = output_dir / f"{args.variant}_model.npz"
    metrics_path = output_dir / f"{args.variant}_training.csv"
    summary_path = output_dir / f"{args.variant}_summary.json"
    agent.online.save(model_path)
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    evaluation = evaluate(
        agent,
        args.eval_episodes,
        args.seed,
        gap_size=args.gap_size,
        pipe_speed=args.pipe_speed,
        max_steps=args.max_steps,
    )
    summary = {
        "variant": args.variant,
        "seed": args.seed,
        "episodes": args.episodes,
        "training_steps": agent.total_steps,
        "elapsed_seconds": round(time.time() - started, 3),
        "last_50_train_mean_score": float(
            np.mean([row["score"] for row in rows[-50:]])
        ),
        "last_50_train_max_score": int(
            np.max([row["score"] for row in rows[-50:]])
        ),
        "evaluation": evaluation,
        "configuration": {
            "learning_rate": args.learning_rate,
            "gamma": args.gamma,
            "batch_size": args.batch_size,
            "target_update": args.target_update,
            "epsilon_decay_steps": args.epsilon_decay_steps,
            "gap_size": args.gap_size,
            "pipe_speed": args.pipe_speed,
            "max_steps": args.max_steps,
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DQN on lightweight Flappy Bird")
    parser.add_argument("--variant", choices=["baseline", "improved"], default="baseline")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--target-update", type=int, default=500)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=10_000)
    parser.add_argument("--gap-size", type=float, default=0.30)
    parser.add_argument("--pipe-speed", type=float, default=0.012)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--log-interval", type=int, default=10)
    return parser


if __name__ == "__main__":
    run_training(build_parser().parse_args())
