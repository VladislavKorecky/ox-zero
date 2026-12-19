"""The training command: `python -m ox_zero_train start|resume` (docs/training.md#runs)."""

import argparse
import secrets
import sys
from pathlib import Path

from ox_zero_train.config import ConfigError, RunConfig, read_overrides
from ox_zero_train.run import RunError, resume, start


def main(argv: list[str] | None = None) -> int:
    """Start or resume a run. Returns the exit code: 0 when the target generation is reached,
    1 for a run that can't start or resume, 130 for an interruption. Usage errors exit with 2."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "start":
            overrides = read_overrides(args.config) if args.config else {}
            overrides.setdefault("seed", secrets.randbits(63))
            start(args.directory, RunConfig(**overrides), args.generations)
        else:
            resume(args.directory, args.generations)
    except (ConfigError, RunError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"stopped; continue with: resume {args.directory}", file=sys.stderr)
        return 130
    return 0


def _parser() -> argparse.ArgumentParser:
    """The command-line parser for both subcommands."""
    parser = argparse.ArgumentParser(prog="python -m ox_zero_train")
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("start", help="start a new run")
    begin.add_argument("directory", type=Path, help="the run directory; must not exist yet")
    begin.add_argument("--config", type=Path, help="a TOML file overriding default settings")
    proceed = commands.add_parser("resume", help="continue a run from its last generation")
    proceed.add_argument("directory", type=Path, help="the run directory")
    for command in (begin, proceed):
        command.add_argument(
            "--generations",
            type=_count,
            help="stop once this many generations are trained (default: run until stopped)",
        )
    return parser


def _count(text: str) -> int:
    """A non-negative integer argument."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, not {value}")
    return value
