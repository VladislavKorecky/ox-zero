"""Reading a request from the command line, as specified in docs/design/cli.md#inputs."""

import argparse
from collections.abc import Collection
from importlib.metadata import version
from typing import NoReturn

FORMATS = ("text", "json")


class UsageError(Exception):
    """An unknown command or bad flags."""


class _StoreOnce(argparse.Action):
    """Stores a flag's value like argparse's default action, but refuses a repeated flag."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        """Store the value, or report a usage error if this flag was already given."""
        given = namespace.__dict__.setdefault("_given", set())
        if self.dest in given:
            parser.error(f"{option_string} given more than once")
        given.add(self.dest)
        setattr(namespace, self.dest, values)


class _Parser(argparse.ArgumentParser):
    """Raises UsageError instead of printing to stderr and exiting, takes no abbreviations
    and refuses repeated flags."""

    def __init__(self, **kwargs) -> None:
        super().__init__(allow_abbrev=False, **kwargs)
        self.register("action", "store", _StoreOnce)
        self.register("action", None, _StoreOnce)

    def error(self, message: str) -> NoReturn:
        """Raise the problem as a UsageError instead of printing it and exiting."""
        raise UsageError(message)


def read_format(argv: list[str]) -> str:
    """The requested output format, read before anything else so usage errors can use it.

    Falls back to text when the format is missing or invalid.
    """
    parser = _Parser(add_help=False)
    parser.add_argument("--format", action="append", default=[])  # a repeat is reported later
    try:
        known, _ = parser.parse_known_args(argv)
    except UsageError:
        return "text"
    return known.format[-1] if known.format and known.format[-1] in FORMATS else "text"


def build_parser(engines: Collection[str]) -> argparse.ArgumentParser:
    """The parser for every command and its flags, as listed in docs/design/cli.md#flags.

    `--engine` takes the names in `engines`.
    """
    parser = _Parser(
        prog="ox-zero", description="Answers questions about OXOX positions, one call at a time."
    )
    parser.add_argument("--version", action="version", version=f"ox-zero {version('ox-zero')}")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    move = commands.add_parser("move", help="find a move to play")
    analyse = commands.add_parser("analyse", help="search until stopped, reporting progress")
    info = commands.add_parser("info", help="this build's version and engines")

    for command in (move, analyse, info):
        command.add_argument("--format", choices=FORMATS, default="text", help="output format")

    for command in (move, analyse):
        command.add_argument(
            "--engine", required=True, choices=sorted(engines), help="the engine that searches"
        )
        command.add_argument("--position", help="starting position, cells in flat-index order")
        command.add_argument(
            "--moves", nargs="*", default=[], metavar="M", help="moves played on top of it"
        )
        command.add_argument("--seed", type=int, help="seed for every random choice in the search")
        command.add_argument("--verbosity", type=int, choices=(0, 1, 2), default=1)

    move.add_argument("--sims", type=_positive, help="simulation limit")
    move.add_argument("--time", type=_positive, metavar="MS", help="time limit in milliseconds")
    analyse.add_argument(
        "--interval",
        type=_positive,
        default=100,
        metavar="MS",
        help="milliseconds between progress reports",
    )
    return parser


def parse(argv: list[str], engines: Collection[str]) -> argparse.Namespace:
    """The parsed request. Raises UsageError, or SystemExit(0) after printing help."""
    return build_parser(engines).parse_args(argv)


def _positive(text: str) -> int:
    """An argparse type for limits that must be at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value
