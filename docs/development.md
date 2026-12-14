# Development

How to set up the repository and check changes. What the engine is and why is in [design](design/README.md).

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` and every dependency in `uv.lock`. One command installs both, plus the package itself in editable mode:

```
uv sync
```

## Layout

- `src/ox_zero/`: the package, one subpackage per layer of the [architecture](design/architecture.md#layers): `game`, `ai` and `cli`.
- `tests/`: the pytest suite.

## Tests

```
uv run pytest
```

## Lint and format

[Ruff](https://docs.astral.sh/ruff/) does both. Its configuration lives in `pyproject.toml`.

```
uv run ruff check          # lint
uv run ruff format         # format in place
```

## CI

GitHub Actions runs the tests on Linux and macOS, plus lint and a format check, for every pull request and every push to `main`. It installs with `uv sync --locked`, so it fails when `uv.lock` is out of date with `pyproject.toml`; `uv lock` fixes that.
