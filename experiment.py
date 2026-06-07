from __future__ import annotations

import argparse
import json
from pathlib import Path

from train import build_parser, run_training


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run baseline and improved DQN under the same settings"
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()

    summaries = {}
    for variant in ("baseline", "improved"):
        train_args = build_parser().parse_args(
            [
                "--variant",
                variant,
                "--episodes",
                str(args.episodes),
                "--eval-episodes",
                str(args.eval_episodes),
                "--seed",
                str(args.seed),
                "--output-dir",
                args.output_dir,
                "--max-steps",
                str(args.max_steps),
            ]
        )
        summaries[variant] = run_training(train_args)

    base_score = summaries["baseline"]["evaluation"]["mean_score"]
    improved_score = summaries["improved"]["evaluation"]["mean_score"]
    comparison = {
        "baseline": summaries["baseline"],
        "improved": summaries["improved"],
        "mean_score_absolute_change": improved_score - base_score,
        "mean_score_relative_change_percent": (
            None
            if base_score == 0
            else 100.0 * (improved_score - base_score) / base_score
        ),
    }
    path = Path(args.output_dir) / "comparison.json"
    path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Comparison saved to {path}")


if __name__ == "__main__":
    main()
