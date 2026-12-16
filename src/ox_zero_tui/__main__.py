"""Starts the TUI: `python -m ox_zero_tui`."""

from ox_zero_tui.app import OxZeroApp


def main() -> None:
    """Run the TUI against the `ox-zero` command on the PATH."""
    OxZeroApp(["ox-zero"]).run()


if __name__ == "__main__":
    main()
