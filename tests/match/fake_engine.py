"""A stand-in engine for match runner tests, run as `python fake_engine.py MODE <ox-zero args>`.

MODE picks how it plays: `first` plays the first legal move, `occupied` answers 0,0 every
time, `offboard` answers 12,0, `error` answers an illegal_move error, `crash` dies without an
answer and `garbage` prints something that isn't JSON.

Every mode answers `info` as ox-zero 1.0.0 with the engine `fake-1`, except `next`, which
is 2.0.0, and `old`, a build from before `info` existed.
"""

import json
import sys

from ox_zero.game import legal_moves, parse_position, to_row_col

mode, *args = sys.argv[1:]
if args[:1] == ["info"]:
    if mode == "old":
        print("? usage_error: invalid choice: 'info'\n")
        sys.exit(2)
    version = "2.0.0" if mode == "next" else "1.0.0"
    print(json.dumps({"final": True, "version": version, "engines": ["fake-1"]}))
    sys.exit(0)

position = parse_position(args[args.index("--position") + 1])

if mode in ("first", "next"):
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
