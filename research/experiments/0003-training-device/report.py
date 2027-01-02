r"""Print the experiment's tables and draw its chart of heat against speed.

Usage, from the repository's root:
    uv run --with matplotlib python \
        research/experiments/0003-training-device/report.py RESULTS OUT.png
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (after choosing the backend)
from run import speed  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BIN = 15  # seconds per point of the speed line


def print_tables(log: list) -> None:
    """The median and range of every short measurement, the long runs and the learning check."""
    short: dict = {}
    for entry in log:
        if entry["part"] == "short":
            setup = (*entry["size"], entry["device"], entry["processes"], entry["whole"])
            short.setdefault(setup, []).append(entry["steps_per_second"])
        elif entry["part"] == "long":
            print({k: v for k, v in entry.items() if k != "workers"})
        else:
            print(entry)
    print("blocks channels device processes whole: median (lowest to highest) steps per second")
    for setup, values in short.items():
        low, high = min(values), max(values)
        print(*setup, f"{statistics.median(values):.2f} ({low:.2f} to {high:.2f})")


def draw(log: list, thermal: list, out: Path) -> None:
    """Temperature, thermal pressure and speed over the two long runs."""
    runs = [entry for entry in log if entry["part"] == "long"]
    zero = runs[0]["workers"][0]["started"]
    end = max(w["started"] + w["chunks"][-1][0] for w in runs[-1]["workers"])
    thermal = [t for t in thermal if zero <= t["time"] <= end]
    minutes = [(t["time"] - zero) / 60 for t in thermal]

    fig, (heat, pressure, rate) = plt.subplots(
        3, 1, figsize=(10, 8), dpi=130, sharex=True, height_ratios=[3, 1, 3]
    )
    for key, name, color in (("cpu_temp", "CPU", BLUE), ("gpu_temp", "GPU", ORANGE)):
        heat.plot(minutes, [t[key] for t in thermal], color=color, linewidth=2, label=name)
    heat.legend(frameon=False, labelcolor=TEXT, fontsize=9, ncols=2, loc="upper right")
    heat.set_title("Chip temperature (°C)", loc="left", color=TEXT, fontsize=11)

    levels = [t["pressure"] for t in thermal]
    pressure.step(minutes, levels, color=MUTED, linewidth=1.5, where="post")
    pressure.set_yticks([0, 1, 2])
    pressure.set_ylim(-0.3, 2.3)
    pressure.set_title("macOS thermal pressure level", loc="left", color=TEXT, fontsize=11)

    for run in runs:
        workers = run["workers"]
        offset = (workers[0]["started"] - zero) / 60
        last = min(w["chunks"][-1][0] for w in workers)
        starts = range(0, int(last) - BIN + 1, BIN)
        speeds = [sum(speed(w["chunks"], s, s + BIN) for w in workers) for s in starts]
        rate.plot([offset + (s + BIN / 2) / 60 for s in starts], speeds, color=BLUE, linewidth=2)
        count = run["processes"]
        name = "one training" if count == 1 else f"{count} trainings side by side, in total"
        rate.annotate(name, (offset + 0.1, 118), color=TEXT, fontsize=9)
    rate.set_ylim(0, 130)
    rate.set_title("Training speed on the GPU (steps per second)", loc="left", color=TEXT, size=11)
    rate.set_xlabel("minutes since the first long run started", color=MUTED, fontsize=9)

    for ax in (heat, pressure, rate):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvline((runs[1]["workers"][0]["started"] - zero) / 60, color=MUTED, lw=1, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.tight_layout()
    fig.savefig(out)


def main(results: Path, out: Path) -> None:
    """Read the results, print the tables and draw the chart."""
    log, thermal = (
        [json.loads(line) for line in (results / name).read_text().splitlines()]
        for name in ("log.jsonl", "thermal.jsonl")
    )
    print_tables(log)
    draw(log, thermal, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
