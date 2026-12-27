"""Search all five ring-1 openings and check every plan found.

Usage, from the repository's root:
    uv run python research/experiments/0001-ring-1/run.py OUT [--minutes M] [--workers W]

Each opening is searched in three regions, one deeper k at a time, for at most M minutes per region,
W searches at once. A checked plan settles its opening and stops the opening's other searches.
OUT gets one JSON line per finished depth in log.jsonl, and every accepted plan as
plan-1-COL.REGION.json.
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

from check import check
from search import OutOfTime, Search

N = 12
COLUMNS = range(1, 6)
REGIONS = ("small", "medium", "whole")


def region(name: str, col: int) -> list[int]:
    """The cells O may use against the opening 1,col."""
    rows, reach = {"small": (4, 2), "medium": (6, 3), "whole": (N, N)}[name]
    return [
        row * N + c
        for row in range(rows)
        for c in range(max(0, col - reach), min(N, col + reach + 1))
    ]


def search_region(job: tuple[str, int, float, Path]) -> None:
    """Search one opening in one region, deeper and deeper, until a win or the time limit."""
    name, col, minutes, out = job
    deadline = time.monotonic() + minutes * 60
    opening = N + col

    def solved() -> bool:
        return any(out.glob(f"plan-1-{col}.*.json"))

    def stop() -> bool:
        return time.monotonic() > deadline or solved()

    def log(**entry) -> None:
        line = json.dumps({"opening": f"1,{col}", "region": name, **entry})
        with (out / "log.jsonl").open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)

    k = 1
    while not stop():
        search = Search(N, region(name, col), opening, stop)
        started = time.monotonic()
        try:
            plan = search.solve(k)
        except OutOfTime:
            break
        seconds = round(time.monotonic() - started, 1)
        log(k=k, win=plan is not None, nodes=search.nodes, seconds=seconds)
        if plan:
            checks = {
                "grouped": check(N, opening, plan, literal=False),
                "literal": check(N, opening, plan, literal=True),
            }
            partial = out / f"plan-1-{col}.{name}.partial"
            partial.write_text(json.dumps({"opening": opening, "plan": plan, "checks": checks}))
            partial.rename(partial.with_suffix(".json"))
            log(proven=True, k=k, checks=checks)
            return
        k += 1
    log(stopped=True, during_k=k, reason="solved elsewhere" if solved() else "time limit")


def main() -> None:
    """Read the arguments and run every search."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--minutes", type=float, default=4)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True)  # never mixes two runs
    jobs = [(name, col, args.minutes, args.out) for name in REGIONS for col in COLUMNS]
    with multiprocessing.Pool(args.workers) as pool:
        for _ in pool.imap_unordered(search_region, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()
