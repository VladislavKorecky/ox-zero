"""A stand-in engine for match runner tests, run as `python fake_engine.py MODE <ox-zero args>`.

MODE picks its behaviour: `first` plays the first legal move, `occupied` answers 0,0 every
time, `offboard` answers 12,0, `error` answers an illegal_move error, `crash` dies without an
answer and `garbage` prints something that isn't JSON. Only `first` answers --version.
"""

import json
import sys

from ox_zero.game import empty_position, legal_moves, parse_move, play, to_row_col

mode, *args = sys.argv[1:]
if args == ["--version"]:
    if mode == "first":
        print("fake 1.0")
        sys.exit(0)
    print("? usage_error: unrecognized arguments: --version\n")
    sys.exit(2)

moves = args[args.index("--moves") + 1 : args.index("--seed")]
position = empty_position(12)
for move in moves:
    position = play(position, parse_move(move, 12))

if mode == "first":
    print(json.dumps({"final": True, "best": list(to_row_col(legal_moves(position)[0], 12))}))
elif mode == "occupied":
    print(json.dumps({"final": True, "best": [0, 0]}))
elif mode == "offboard":
    print(json.dumps({"final": True, "best": [12, 0]}))
elif mode == "error":
    print(json.dumps({"final": True, "error": {"code": "illegal_move", "message": "nope"}}))
    sys.exit(4)
elif mode == "crash":
    sys.exit(1)
elif mode == "garbage":
    print("hello")
