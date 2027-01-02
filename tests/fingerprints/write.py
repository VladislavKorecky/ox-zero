"""Write a new engine's fingerprint: its answers to fixed positions, seeds and simulation counts.

    uv run python tests/fingerprints/write.py ENGINE

Run once, when an engine is named. It refuses to overwrite a fingerprint: an engine whose
answers change is a new engine with a new name (docs/engines/README.md).
"""

import json
import sys
from pathlib import Path

from oxox import empty_position, parse_move, parse_position, play, to_row_col

from ox_zero.ai import ENGINES, Engine
from ox_zero.ai.engine import UnsupportedBoardError

# Each case is a position (None for the empty 12×12 board), moves on top of it, a seed and a
# number of simulations. They cover the opening, a forced win and small boards. An engine that
# doesn't play a case's board size, such as a network engine, records its refusal instead.
CASES = [
    (None, [], 0, 1000),
    (None, ["5,5", "5,6"], 1, 1000),
    (None, ["5,6", "5,7"], 2, 400),
    ("XO_/___/___", [], 3, 300),
    ("X_O_/_X__/__O_/____", [], 4, 300),
]


def fingerprint(engine: Engine) -> list[dict]:
    """The engine's answer to every case."""
    return [answer(engine, *case) for case in CASES]


def answer(engine: Engine, position_text: str | None, moves: list[str], seed: int, sims: int):
    """One case with the engine's snapshot after `sims` simulations, or its refusal of the
    board size. Moves are `row,col`."""
    position = empty_position(12) if position_text is None else parse_position(position_text)
    for move in moves:
        position = play(position, parse_move(move, position.n))
    case = {"position": position_text, "moves": moves, "seed": seed, "sims": sims}
    try:
        search = engine.start(position, seed)
    except UnsupportedBoardError:
        return case | {"error": "unsupported_board"}
    for _ in range(sims):
        search.step()
    snapshot = search.snapshot()

    def text(move: int) -> str:
        return "{},{}".format(*to_row_col(move, position.n))

    return case | {
        "best": text(snapshot.best),
        "value": snapshot.value,
        "line": [text(move) for move in snapshot.line],
        "visits": {text(move): count for move, count in sorted(snapshot.visits.items())},
    }


def main(name: str) -> None:
    """Write the named engine's fingerprint next to this script, unless it exists."""
    path = Path(__file__).with_name(f"{name}.json")
    if path.exists():
        raise SystemExit(f"{path} exists: a fingerprint is never rewritten; name a new engine")
    path.write_text(json.dumps({"engine": name, "cases": fingerprint(ENGINES[name])}, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1])
