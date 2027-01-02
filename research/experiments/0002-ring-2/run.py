"""Search all four ring-2 openings and check every plan found, with 0001's search and checker.

Usage, from the repository's root:
    uv run python research/experiments/0002-ring-2/run.py OUT [--minutes M] [--workers W]

Each opening is searched in three regions, one deeper k at a time, for at most M minutes per region,
W searches at once. A checked plan settles its opening and stops the opening's other searches.
OUT gets one JSON line per finished depth in log.jsonl, and every accepted plan as
plan-ROW-COL.REGION.json.
"""

import argparse
import json
import multiprocessing
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "0001-ring-1"))

from check import PlanError, check  # noqa: E402 (0001's folder has to be on the path first)
from search import OutOfTime, Search  # noqa: E402

N = 12
ROW = 2
COLUMNS = range(2, 6)
REGIONS = ("small", "medium", "whole")
LITERAL_SECONDS = 600


def region(name: str, col: int) -> list[int]:
    """The cells O may use against the opening 2,col."""
    rows, reach = {"small": (5, 2), "medium": (7, 3), "whole": (N, N)}[name]
    columns = range(max(0, col - reach), min(N, col + reach + 1))
    return [row * N + c for row in range(rows) for c in columns]


def literal_check(opening: int, plan: dict, seconds: float = LITERAL_SECONDS) -> dict | None:
    """The check that plays every legal X move, or None if it doesn't finish in time."""

    def give_up(*_) -> None:
        raise TimeoutError

    signal.signal(signal.SIGALRM, give_up)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return check(N, opening, plan, literal=True)
    except TimeoutError:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def search_region(job: tuple[str, int, int, float, Path]) -> None:
    """Search one opening in one region, deeper and deeper, until a win or the time limit."""
    name, row, col, minutes, out = job
    deadline = time.monotonic() + minutes * 60
    opening = row * N + col

    def solved() -> bool:
        return any(out.glob(f"plan-{row}-{col}.*.json"))

    def stop() -> bool:
        return time.monotonic() > deadline or solved()

    def log(**entry) -> None:
        line = json.dumps({"opening": f"{row},{col}", "region": name, **entry})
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
            try:
                checks = {
                    "grouped": check(N, opening, plan, literal=False),
                    "literal": literal_check(opening, plan),
                }
            except PlanError as error:  # a bug in the search: record it, let the others go on
                log(rejected=str(error), k=k, plan=plan)
                return
            partial = out / f"plan-{row}-{col}.{name}.partial"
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
    parser.add_argument("--minutes", type=float, default=210)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True)  # never mixes two runs
    jobs = [(name, ROW, col, args.minutes, args.out) for name in REGIONS for col in COLUMNS]
    with multiprocessing.Pool(args.workers) as pool:
        for _ in pool.imap_unordered(search_region, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()
