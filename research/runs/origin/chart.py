"""Draw a training run's chart: Elo, self-play balance and game length, losses, the value
loss against a no-board baseline, and minutes per generation.

Usage, from the repository's root, with a run's raw data in RUN:
    uv run --with matplotlib python research/runs/origin/chart.py RUN OUT.png

chart.png next to this script is its output for origin, generations 1–110.

The no-board baseline predicts every datapoint in a generation's training window as the mean
result of its group: the side to move, and the game phase in buckets of 4 marks. Its loss is the
variance of the results within each group. See issue #66.
"""

import json
import sys
import tomllib
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (after choosing the backend)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def group_stats(run: Path, generation: int) -> dict[int, tuple[int, float, float]]:
    """For each (side, phase) group in a generation's datapoints: the count, the sum of the
    results and the sum of their squares."""
    data = np.load(run / "generations" / f"{generation:04d}" / "datapoints.npz")
    marks = (data["boards"] != 0).sum(axis=1)
    groups = (marks % 2) * 100 + np.minimum(marks // 4, 40)
    values = data["values"].astype(float)
    stats = {}
    for group in np.unique(groups):
        chosen = values[groups == group]
        stats[int(group)] = (len(chosen), chosen.sum(), (chosen**2).sum())
    return stats


def baseline_loss(stats: dict, generation: int, window: int) -> float:
    """The no-board baseline's loss over the generations a generation trained on."""
    totals: dict[int, tuple[int, float, float]] = {}
    for j in range(max(1, generation - window + 1), generation + 1):
        for group, (count, total, squares) in stats[j].items():
            n, s1, s2 = totals.get(group, (0, 0.0, 0.0))
            totals[group] = (n + count, s1 + total, s2 + squares)
    datapoints = sum(n for n, _, _ in totals.values())
    return sum(s2 - s1 * s1 / n for n, s1, s2 in totals.values()) / datapoints


def main(run: Path, out: Path) -> None:
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    ratings = json.loads((run / "ratings.json").read_text())
    window = tomllib.loads((run / "config.toml").read_text())["window"]
    generations = [entry["generation"] for entry in log]

    stats = {k: group_stats(run, k) for k in generations}
    baseline = [baseline_loss(stats, k, window) for k in generations]
    value_loss = [entry["value_loss"] for entry in log]

    rated = sorted(int(k) for k in ratings)
    elo = [ratings[str(k)]["elo"] for k in rated]
    elo_band = ([ratings[str(k)]["low"] for k in rated], [ratings[str(k)]["high"] for k in rated])
    games = [sum(entry["self_play"][r] for r in ("x_wins", "o_wins", "draws")) for entry in log]
    x_share = [100 * entry["self_play"]["x_wins"] / n for entry, n in zip(log, games, strict=True)]
    minutes = [
        (entry["self_play_seconds"] + entry["train_seconds"] + entry["evaluate_seconds"]) / 60
        for entry in log
    ]

    # Each panel: title, x values, y values, colour, an optional (low, high) band.
    panels = [
        ("Elo (generation 0 = 0), with 95% interval", rated, elo, BLUE, elo_band),
        ("Self-play: X's share of wins (%)", generations, x_share, ORANGE, None),
        (
            "Self-play: mean plies per game",
            generations,
            [entry["self_play"]["mean_plies"] for entry in log],
            AQUA,
            None,
        ),
        ("Policy loss", generations, [entry["policy_loss"] for entry in log], BLUE, None),
        ("Value loss, and the no-board baseline (dashed)", generations, value_loss, ORANGE, None),
        (
            "Value loss below the baseline (baseline − value loss)",
            generations,
            [b - v for b, v in zip(baseline, value_loss, strict=True)],
            BLUE,
            None,
        ),
        ("Minutes per generation", generations, minutes, AQUA, None),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(12, 14.5), dpi=130)
    fig.patch.set_facecolor("white")
    for ax, (title, x, y, color, band) in zip(axes.flat, panels, strict=False):
        if band:
            ax.fill_between(x, band[0], band[1], color=color, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2)
        ax.plot(
            x[-1], y[-1], "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=2
        )
        label = f"{y[-1]:.0f}" if abs(y[-1]) >= 10 else f"{y[-1]:.2f}"
        ax.annotate(
            label, (x[-1], y[-1]), textcoords="offset points", xytext=(6, 4), color=TEXT, fontsize=9
        )
        if title.startswith("Value loss, and"):
            ax.plot(x, baseline, color=MUTED, linewidth=1.5, linestyle="--")
            ax.annotate(
                "baseline",
                (x[-1], baseline[-1]),
                textcoords="offset points",
                xytext=(6, 4),
                color=MUTED,
                fontsize=9,
            )
        if title.startswith("Self-play: X's share"):
            ax.axhline(50, color=MUTED, linewidth=1, linestyle="--")
            ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_xlabel("generation", color=MUTED, fontsize=9)
    axes.flat[-1].axis("off")  # 7 panels on a 4×2 grid
    fig.suptitle(
        f"{run.name}: generations 1–{generations[-1]}", x=0.01, ha="left", color=TEXT, fontsize=14
    )
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
