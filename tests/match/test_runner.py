"""The match runner end to end, with fake engines (docs/match-runner.md)."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

import ox_zero_match.runner as runner
from ox_zero_match.builds import BuildError, RefError
from ox_zero_match.runner import main

FAKE = Path(__file__).with_name("fake_engine.py")


def commit_of(ref: str) -> str:
    return hashlib.sha1(ref.encode()).hexdigest()


@pytest.fixture(autouse=True)
def fake_builds(tmp_path, monkeypatch) -> dict:
    """Refs name fake engine modes (see fake_engine.py): resolving gives a made-up commit and
    installing gives a script running the fake engine in that mode. `bad…` refs name no
    commit, `unbuildable` can't be installed and `vanished` installs a missing program."""
    refs: dict[str, str] = {}
    state = {"uncommitted_head": None, "installs": []}

    def resolve(repo, ref):
        if ref.startswith("bad"):
            raise RefError(f"{ref!r} names no commit")
        refs[commit_of(ref)] = ref
        return commit_of(ref)

    def install(repo, commit, builds):
        state["installs"].append((repo, commit, builds))
        mode = refs[commit]
        if mode == "unbuildable":
            raise BuildError("uv sync failed: no solution")
        program = tmp_path / "programs" / mode
        if mode != "vanished":
            program.parent.mkdir(exist_ok=True)
            program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" {mode} "$@"\n')
            program.chmod(0o755)
        return program

    monkeypatch.setattr(runner, "repo_root", lambda path: tmp_path / "repo")
    monkeypatch.setattr(runner, "resolve", resolve)
    monkeypatch.setattr(runner, "install", install)
    monkeypatch.setattr(runner, "uncommitted_head", lambda repo: state["uncommitted_head"])
    return state


def run(
    tmp_path, capsys, *, a="first", b="first", pairs=2, seed=3, budget=("--sims", "1")
) -> tuple[int, list, str, str]:
    """Run a match between fake engine modes `a` and `b`, each playing its engine `fake-1`."""
    out = tmp_path / f"match-{a}-{b}-{seed}-{len(list(tmp_path.iterdir()))}.jsonl"
    code = main(
        [
            "--engine-a", f"{a}:fake-1", "--engine-b", f"{b}:fake-1",
            "--pairs", str(pairs), *budget, "--seed", str(seed), "--out", str(out),
        ]
    )  # fmt: skip
    captured = capsys.readouterr()
    records = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    return code, records, captured.out, captured.err


def usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(argv)
    assert exit_.value.code == 2


def test_records_the_match_and_every_game(tmp_path, capsys) -> None:
    code, records, out, _ = run(tmp_path, capsys)
    assert code == 0
    header, *games = records
    assert header["type"] == "match"
    assert header["seed"] == 3 and header["pairs"] == 2 and header["budget"] == {"sims": 1}
    assert header["engines"]["A"] == {
        "ref": "first", "commit": commit_of("first"), "engine": "fake-1", "version": "1.0.0"
    }  # fmt: skip
    assert set(header["runner"]) == {"commit", "dirty", "oxox_lib"}
    assert header["runner"]["oxox_lib"] == version("oxox-lib")
    assert [(g["type"], g["pair"], g["x"], g["o"]) for g in games] == [
        ("game", 0, "A", "B"),
        ("game", 0, "B", "A"),
        ("game", 1, "A", "B"),
        ("game", 1, "B", "A"),
    ]
    for game in games:
        assert game["moves"][:2] == game["opening"]
        assert len(game["seeds"]) == len(game["moves"]) - 2
        assert game["result"] in ("x_wins", "o_wins", "draw")
    assert "Verdict" in out


def test_the_seed_reproduces_openings_and_seeds(tmp_path, capsys) -> None:
    _, first, _, _ = run(tmp_path, capsys, seed=9)
    _, again, _, _ = run(tmp_path, capsys, seed=9)
    _, other, _, _ = run(tmp_path, capsys, seed=10)
    assert first[1:] == again[1:]
    assert [g["opening"] for g in first[1:]] != [g["opening"] for g in other[1:]]


def test_an_engine_failure_aborts_and_keeps_finished_games(tmp_path, capsys) -> None:
    code, records, _, err = run(tmp_path, capsys, b="crash")
    assert code == 1
    assert [r["type"] for r in records] == ["match"]
    assert "engine B" in err and "crash" in err


def test_more_pairs_than_openings_is_a_usage_error(tmp_path) -> None:
    try:
        main(
            [
                "--engine-a",
                "x:e",
                "--engine-b",
                "y:e",
                "--pairs",
                "19713",
                "--out",
                str(tmp_path / "m"),
            ]
        )
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("expected a usage error")


def test_an_engine_that_cannot_start_aborts_cleanly(tmp_path, capsys) -> None:
    code, _, _, err = run(tmp_path, capsys, a="vanished")
    assert code == 1
    assert f"engine A (vanished:fake-1 at {commit_of('vanished')[:7]})" in err


def test_refs_are_installed_in_the_builds_folder_of_the_checkout(tmp_path, capsys, fake_builds):
    run(tmp_path, capsys, a="first", b="occupied", pairs=1)
    assert fake_builds["installs"] == [
        (tmp_path / "repo", commit_of(ref), tmp_path / "repo" / "builds")
        for ref in ("first", "occupied")
    ]


def test_each_engine_is_shown_with_its_ref_and_commit(tmp_path, capsys) -> None:
    _, _, out, err = run(tmp_path, capsys, pairs=1)
    label = f"first:fake-1 at {commit_of('first')[:7]}"
    assert f"engine A: {label}\n" in err
    assert f"A        ox-zero 1.0.0  ({label})\n" in out


def test_a_ref_that_names_no_commit_is_a_usage_error(tmp_path, capsys) -> None:
    usage_error(["--engine-a", "first:fake-1", "--engine-b", "bad-ref:fake-1", "--pairs", "1",
                 "--out", str(tmp_path / "m.jsonl")])  # fmt: skip
    assert "--engine-b: 'bad-ref' names no commit" in capsys.readouterr().err
    assert not (tmp_path / "m.jsonl").exists()


def test_outside_a_git_checkout_is_a_usage_error(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(runner, "repo_root", lambda path: None)
    usage_error(["--engine-a", "first:fake-1", "--engine-b", "first:fake-1", "--pairs", "1",
                 "--out", str(tmp_path / "m.jsonl")])  # fmt: skip
    assert "git checkout" in capsys.readouterr().err


def test_an_engine_that_cannot_be_built_aborts_before_the_record(tmp_path, capsys) -> None:
    code, records, _, err = run(tmp_path, capsys, b="unbuildable")
    assert code == 1
    assert records == []
    assert f"engine B (unbuildable:fake-1 at {commit_of('unbuildable')[:7]})" in err
    assert "no solution" in err


def test_head_with_uncommitted_changes_is_warned_about(tmp_path, capsys, fake_builds) -> None:
    fake_builds["uncommitted_head"] = commit_of("occupied")
    code, _, _, err = run(tmp_path, capsys, a="first", b="occupied", pairs=1)
    assert "warning: engine B is the checked-out commit" in err
    assert "engine A is" not in err
    fake_builds["uncommitted_head"] = None
    _, _, _, err = run(tmp_path, capsys, a="first", b="occupied", pairs=1)
    assert "warning" not in err


def test_an_existing_record_is_never_overwritten(tmp_path) -> None:
    out = tmp_path / "m.jsonl"
    out.write_text("keep me")
    try:
        main(["--engine-a", "x:e", "--engine-b", "y:e", "--pairs", "1", "--out", str(out)])
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("expected a usage error")
    assert out.read_text() == "keep me"


def test_bad_seeds_and_record_paths_are_usage_errors(tmp_path) -> None:
    (tmp_path / "file").write_text("")
    for extra in [["--seed", "-5"], ["--out", str(tmp_path / "file" / "m.jsonl")]]:
        argv = ["--engine-a", "first:fake-1", "--engine-b", "first:fake-1", "--pairs", "1", *extra]
        if "--out" not in extra:
            argv += ["--out", str(tmp_path / "m.jsonl")]
        try:
            main(argv)
        except SystemExit as exit_:
            assert exit_.code == 2
        else:
            raise AssertionError(f"expected a usage error for {extra}")


def test_a_record_that_cannot_be_written_aborts_with_1(tmp_path, capsys, monkeypatch) -> None:
    def full_disk(records, record) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(runner, "_write", full_disk)
    code = main(["--engine-a", "first:fake-1", "--engine-b", "first:fake-1", "--pairs", "1",
                 "--sims", "1", "--out", str(tmp_path / "m.jsonl")])  # fmt: skip
    assert code == 1
    assert "No space left" in capsys.readouterr().err


def test_progress_is_cut_to_the_terminal_width(monkeypatch, capsys) -> None:
    import os

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "fileno", lambda: 2)
    monkeypatch.setattr(runner.os, "get_terminal_size", lambda fd: os.terminal_size((20, 5)))
    runner._show_progress("x" * 50)
    assert capsys.readouterr().err == "\r" + "x" * 19 + "\033[K"


def test_no_blank_line_when_no_progress_was_drawn(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    runner._end_progress(drawn=False)
    assert capsys.readouterr().err == ""
    runner._end_progress(drawn=True)
    assert capsys.readouterr().err == "\n"


def test_time_and_sims_together_are_both_recorded(tmp_path, capsys) -> None:
    code, records, _, _ = run(tmp_path, capsys, pairs=1, budget=("--sims", "1", "--time", "50"))
    assert code == 0
    assert records[0]["budget"] == {"time": 50, "sims": 1}


def test_without_a_budget_the_default_is_time(tmp_path, capsys) -> None:
    _, records, _, _ = run(tmp_path, capsys, pairs=1, budget=())
    assert records[0]["budget"] == {"time": 1000}


# --- Engines in builds ---------------------------------------------------------------------


@pytest.mark.parametrize("spec", ["first", ":fake-1", "first:"])
def test_a_contestant_must_be_ref_colon_engine(tmp_path, capsys, spec) -> None:
    usage_error(["--engine-a", spec, "--engine-b", "first:fake-1", "--pairs", "1",
                 "--out", str(tmp_path / "m.jsonl")])  # fmt: skip
    assert "--engine-a" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("HEAD:mcts-1", ("HEAD", "mcts-1")),
        ("HEAD~1:large-2", ("HEAD~1", "large-2")),
        ("refs/tags/v1.0.0:mcts-1", ("refs/tags/v1.0.0", "mcts-1")),
        ("main@{2026-12-01 10:00}:mcts-1", ("main@{2026-12-01 10:00}", "mcts-1")),
        (":/fix: bug:mcts-1", (":/fix: bug", "mcts-1")),
    ],
)
def test_the_ref_may_be_any_git_expression(spec, expected) -> None:
    assert runner._contestant(spec) == expected


def test_an_engine_the_build_lacks_aborts_before_the_record(tmp_path, capsys) -> None:
    out = tmp_path / "m.jsonl"
    code = main(["--engine-a", "first:large-9", "--engine-b", "first:fake-1", "--pairs", "1",
                 "--sims", "1", "--out", str(out)])  # fmt: skip
    err = capsys.readouterr().err
    assert code == 1
    assert not out.exists()
    assert "large-9" in err and "fake-1" in err


def test_a_build_from_before_info_aborts_before_the_record(tmp_path, capsys) -> None:
    code, records, _, err = run(tmp_path, capsys, b="old")
    assert code == 1
    assert records == []
    assert "engine B" in err and "no `info`" in err


def test_a_build_of_another_major_version_is_warned_about_but_plays(tmp_path, capsys) -> None:
    code, records, _, err = run(tmp_path, capsys, b="next", pairs=1)
    assert code == 0
    assert "warning: engine B is ox-zero 2.0.0" in err
    assert "engine A is ox-zero" not in err
    assert records[0]["engines"]["B"]["version"] == "2.0.0"
