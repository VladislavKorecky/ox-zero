"""Starts the TUI: `ox-zero-tui` or `python -m ox_zero_tui`."""

import sys


def main() -> None:
    """Run the TUI against the `ox-zero` command on the PATH.

    The `ox-zero-tui` command is installed with the engine even without the `tui` extra,
    so a missing Textual gets an explanation rather than a traceback.
    """
    try:
        from ox_zero_tui.app import OxZeroApp
    except ImportError as error:
        print(
            f"ox-zero-tui needs the `tui` extra ({error}). Install `ox-zero[tui]`.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error
    OxZeroApp(["ox-zero"]).run()


if __name__ == "__main__":
    main()
