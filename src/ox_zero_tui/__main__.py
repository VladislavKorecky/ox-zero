"""Starts the TUI: `ox-zero-tui` or `python -m ox_zero_tui`."""

import argparse
import shlex
import sys

DEFAULT_ENGINE = "ox-zero"


def engine_command(argv: list[str]) -> list[str]:
    """The engine command from the flags, split like a shell line.

    An empty or malformed command, or an unknown flag, is a usage error: argparse prints it
    and exits with code 2.
    """
    parser = argparse.ArgumentParser(
        prog="ox-zero-tui",
        description="An open analysis board for OXOX.",
        allow_abbrev=False,  # flags must be spelled in full: `--eng` is an unknown flag
    )
    parser.add_argument(
        "--engine",
        default=DEFAULT_ENGINE,
        metavar="CMD",
        help=f"the engine's command, split like a shell line (default {DEFAULT_ENGINE})",
    )
    text = parser.parse_args(argv).engine
    try:
        command = shlex.split(text)
    except ValueError as error:
        parser.error(f"--engine: {error}")
    if not command:
        parser.error("--engine: the command is empty")
    return command


def main(argv: list[str] | None = None) -> None:
    """Run the TUI against the engine command given by the flags in `argv`.

    The flags are read before Textual is imported, so `--help` works without it. The
    `ox-zero-tui` command is installed with the engine even without the `tui` extra, so a
    missing Textual gets an explanation rather than a traceback.
    """
    command = engine_command(sys.argv[1:] if argv is None else argv)
    try:
        from ox_zero_tui.app import OxZeroApp
    except ModuleNotFoundError as error:
        if error.name is None or error.name.partition(".")[0] != "textual":
            raise
        print(
            f"ox-zero-tui needs the `tui` extra ({error}). Install `ox-zero[tui]`.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error
    OxZeroApp(command).run()


if __name__ == "__main__":
    main()
