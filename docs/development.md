# Development

How to set up the repository and check changes. What the engine is and why is in the [README](../README.md) and the docs it lists.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` and every dependency in `uv.lock`. One command installs both, plus the package itself in editable mode:

```
uv sync
```

## Layout

- `src/ox_zero/`: the engine, one subpackage per layer of the [architecture](architecture.md#layers) it implements itself: `ai` and `cli`. The rules come from [oxox-lib](https://github.com/VladislavKorecky/oxox-lib), imported as `oxox`.
- `src/ox_zero_match/`: the [match runner](match-runner.md), which plays engine builds against each other. It isn't shipped in the distribution.
- `src/ox_zero_train/`: [training](training.md). It isn't shipped in the distribution either.
- `tests/`: the pytest suite. `tests/fingerprints/` holds each engine's [fingerprint](engines/README.md#fingerprints) and the script that writes them.
- `research/`: the records of [experiments and training runs](../research/README.md). It isn't shipped in the distribution.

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

Releases follow [SemVer](https://semver.org). One version covers the [CLI](cli.md) protocol and the set of [engines](engines/README.md) a build ships: within a major version, every request that worked still works. Engines have names, not versions, so a release number says nothing about strength.

- **Major:** a breaking change to the CLI (its commands, flags, output fields or error codes), or an engine retired.
- **Minor:** a compatible addition to the CLI, or a new engine.
- **Patch:** a fix that leaves every engine's [fingerprint](engines/README.md#fingerprints) passing.

A release is the merge commit on `main` that raises the version in `pyproject.toml`, tagged with that version as `vMAJOR.MINOR.PATCH`. A release is made only when the shipped program changes; changes to docs or tooling alone aren't releases.

To release, merge a pull request that raises the version, then tag its merge commit and push the tag:

```
git tag -a v1.1.0 <merge-commit> -m "v1.1.0"
git push origin v1.1.0
```

The tag starts the Release workflow (`.github/workflows/release.yml`). It checks that the tag matches the version in `pyproject.toml`, builds the wheel and the sdist with `uv build`, smoke-tests the wheel and attaches both to the GitHub release. If the release doesn't exist yet, the workflow creates it as a draft, and the notes are written by hand before publishing it.
