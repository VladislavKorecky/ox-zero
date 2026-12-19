"""Building CLI requests for tests that register their engine under the name `test`."""


def with_engine(argv: tuple[str, ...] | list[str]) -> list[str]:
    """The request with `--engine test` after a search command, unless it names an engine."""
    if argv and argv[0] in ("move", "analyse") and "--engine" not in argv:
        return [argv[0], "--engine", "test", *argv[1:]]
    return list(argv)
