"""Starts the TUI: `ox-zero-tui` or `python -m ox_zero_tui`."""

import argparse
import os
import sys
from pathlib import Path

from ox_zero_tui.releases import (
    ReleaseError,
    cache_folder,
    install_release,
    is_installed,
    release_version,
)

DEFAULT_ENGINE = "ox-zero"


def engine_command(argv: list[str]) -> list[str]:
    """The engine command from the flags (docs/design/tui.md#starting-it).

    `--engine` names an existing file, run as the engine, or else a release version, which
    is installed into the cache on first use. Without it, `ox-zero` from the PATH runs.

    A value that is neither, a file that isn't executable or an unknown flag is a usage
    error: argparse prints it and exits with code 2. A release that can't be installed
    exits with code 1.
    """
    parser = argparse.ArgumentParser(
        prog="ox-zero-tui",
        description="An open analysis board for OXOX.",
        allow_abbrev=False,  # flags must be spelled in full: `--eng` is an unknown flag
    )
    parser.add_argument(
        "--engine",
        metavar="PATH|VERSION",
        help=(
            "the engine: a program file, or a release such as 0.2.0, downloaded once "
            f"(default {DEFAULT_ENGINE} from the PATH)"
        ),
    )
    text = parser.parse_args(argv).engine
    if text is None:
        return [DEFAULT_ENGINE]
    path = Path(text).expanduser()
    if path.is_file():
        if not os.access(path, os.X_OK):
            parser.error(f"--engine: {text} is not executable")
        # Absolute, so a bare name such as `my-build` runs this file, not one on the PATH.
        return [str(path.absolute())]
    version = release_version(text)
    if version is None:
        parser.error(f"--engine: {text!r} is neither an existing file nor a version such as 0.2.0")
    cache = cache_folder()
    if not is_installed(version, cache):
        print(f"installing ox-zero {version} into {cache / version} …", file=sys.stderr)
    try:
        return [str(install_release(version, cache))]
    except ReleaseError as error:
        print(f"ox-zero-tui: {error}", file=sys.stderr)
        raise SystemExit(1) from error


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
