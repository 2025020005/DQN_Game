from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    episodes = np.asarray([int(row["episode"]) for row in rows])
    scores = np.asarray([float(row["score"]) for row in rows])
    return episodes, scores


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return np.full_like(values, np.mean(values), dtype=float)
    result = np.convolve(values, np.ones(window) / window, mode="valid")
    return np.concatenate([np.full(window - 1, np.nan), result])


def save_svg(series: list[tuple[str, np.ndarray, np.ndarray, str]], output: Path) -> None:
    width, height = 900, 500
    left, right, top, bottom = 75, 25, 40, 60
    plot_w, plot_h = width - left - right, height - top - bottom
    max_episode = max(float(np.max(episodes)) for _, episodes, _, _ in series)
    finite_scores = np.concatenate(
        [scores[np.isfinite(scores)] for _, _, scores, _ in series]
    )
    y_min = min(0.0, float(np.min(finite_scores)))
    y_max = max(1.0, float(np.max(finite_scores)))

    def point(episode: float, score: float) -> tuple[float, float]:
        x = left + episode / max_episode * plot_w
        y = top + (y_max - score) / (y_max - y_min) * plot_h
        return x, y

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        '<text x="450" y="24" text-anchor="middle" font-family="sans-serif" font-size="18">DQN on Flappy Bird</text>',
        f'<text x="450" y="{height - 15}" text-anchor="middle" font-family="sans-serif">Episode</text>',
        f'<text x="18" y="250" transform="rotate(-90 18 250)" text-anchor="middle" font-family="sans-serif">Score (moving average)</text>',
    ]
    for i in range(6):
        value = y_min + (y_max - y_min) * i / 5
        _, y = point(0, value)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>'
        )
        lines.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.1f}</text>'
        )
    for label, episodes, scores, color in series:
        points = " ".join(
            f"{x:.1f},{y:.1f}"
            for episode, score in zip(episodes, scores)
            if np.isfinite(score)
            for x, y in [point(float(episode), float(score))]
        )
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
    for i, (label, _, _, color) in enumerate(series):
        y = 48 + i * 22
        lines.append(f'<line x1="735" y1="{y}" x2="765" y2="{y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="772" y="{y + 4}" font-family="sans-serif" font-size="13">{label}</text>')
    lines.append("</svg>")
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot baseline/improved score curves")
    parser.add_argument("--input-dir", default="outputs")
    parser.add_argument("--output", default="outputs/training_curves.svg")
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()

    series = []
    found = False
    for variant, color in (("baseline", "#4472C4"), ("improved", "#ED7D31")):
        path = Path(args.input_dir) / f"{variant}_training.csv"
        if not path.exists():
            continue
        episodes, scores = load_csv(path)
        series.append((variant, episodes, moving_average(scores, args.window), color))
        found = True
    if not found:
        raise SystemExit("No training CSV files found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".svg":
        save_svg(series, output)
    else:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise SystemExit(
                "matplotlib is required for PNG/PDF; use an .svg output instead"
            ) from exc
        plt.figure(figsize=(9, 5))
        for label, episodes, scores, color in series:
            plt.plot(episodes, scores, color=color, label=label)
        plt.xlabel("Episode")
        plt.ylabel(f"Score (moving average, window={args.window})")
        plt.title("DQN on Flappy Bird")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
