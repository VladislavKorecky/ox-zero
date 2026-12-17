# Development

How to set up the repository and check changes. What the engine is and why is in [design](design/README.md).

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` and every dependency in `uv.lock`. One command installs both, plus the package itself in editable mode:

```
uv sync
```

## Layout

- `src/ox_zero/`: the engine, one subpackage per layer of the [architecture](design/architecture.md#layers): `game`, `ai` and `cli`.
- `src/ox_zero_tui/`: the [TUI](design/tui.md), a separate package that talks to the engine only through the `ox-zero` command.
- `src/ox_zero_match/`: the [match runner](design/match-runner.md), which plays engine builds against each other. It isn't shipped in the distribution.
- `tests/`: the pytest suite.

## Running the TUI

The dev environment includes the `tui` extra, and the TUI runs the editable `ox-zero` from the environment:

```
uv run python -m ox_zero_tui
```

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

## Releases

Releases follow [SemVer](https://semver.org). A release is the merge commit on `main` that raises the version in `pyproject.toml`, tagged with that version as `vMAJOR.MINOR.PATCH`.

A release is made only when the shipped engine changes; changes to docs or tooling alone aren't releases.

- **Major:** a breaking change to the [CLI](design/cli.md) protocol: its flags, output fields or error codes.
- **Minor:** a compatible addition or improvement, including a stronger algorithm behind the same interface.
- **Patch:** a bug fix.

While the major version is 0, the protocol is unstable and any release may break it. `1.0.0` declares it stable.

To release, merge a pull request that raises the version, then tag its merge commit and push the tag:

```
git tag -a v0.2.0 <merge-commit> -m "v0.2.0"
git push origin v0.2.0
```

The tag starts the Release workflow (`.github/workflows/release.yml`). It checks that the tag matches the version in `pyproject.toml`, builds the wheel and the sdist with `uv build`, smoke-tests the wheel and attaches both to the GitHub release. If the release doesn't exist yet, the workflow creates it as a draft, and the notes are written by hand before publishing it.
