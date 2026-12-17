"""The match runner end to end, with fake engines (docs/design/match-runner.md)."""

import json
import sys
from pathlib import Path

from ox_zero_match.runner import main

FAKE = f"{sys.executable} {Path(__file__).with_name('fake_engine.py')}"


def run(
    tmp_path, capsys, *, a="first", b="first", pairs=2, seed=3, budget=("--sims", "1")
) -> tuple[int, list, str, str]:
    out = tmp_path / f"match-{a}-{b}-{seed}-{len(list(tmp_path.iterdir()))}.jsonl"
    code = main(
        [
            "--engine-a", f"{FAKE} {a}", "--engine-b", f"{FAKE} {b}",
            "--pairs", str(pairs), *budget, "--seed", str(seed), "--out", str(out),
        ]
    )  # fmt: skip
    captured = capsys.readouterr()
    records = [json.loads(line) for line in out.read_text().splitlines()]
    return code, records, captured.out, captured.err


def test_records_the_match_and_every_game(tmp_path, capsys) -> None:
    code, records, out, _ = run(tmp_path, capsys)
    assert code == 0
    header, *games = records
    assert header["type"] == "match"
    assert header["seed"] == 3 and header["pairs"] == 2 and header["budget"] == {"sims": 1}
    assert header["engines"]["A"] == {"command": [*FAKE.split(), "first"], "version": "fake 1.0"}
    assert set(header["runner"]) == {"commit", "dirty"}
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
    assert records[0]["engines"]["B"]["version"] is None


def test_more_pairs_than_openings_is_a_usage_error(tmp_path) -> None:
    try:
        main(
            ["--engine-a", "x", "--engine-b", "y", "--pairs", "19713", "--out", str(tmp_path / "m")]
        )
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("expected a usage error")


def test_an_engine_that_cannot_start_aborts_cleanly(tmp_path, capsys) -> None:
    out = tmp_path / "m.jsonl"
    code = main(["--engine-a", "no-such-ox-zero-binary", "--engine-b", FAKE + " first",
                 "--pairs", "1", "--sims", "1", "--out", str(out)])  # fmt: skip
    assert code == 1
    assert "engine A" in capsys.readouterr().err


def test_an_existing_record_is_never_overwritten(tmp_path) -> None:
    out = tmp_path / "m.jsonl"
    out.write_text("keep me")
    try:
        main(["--engine-a", "x", "--engine-b", "y", "--pairs", "1", "--out", str(out)])
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("expected a usage error")
    assert out.read_text() == "keep me"


def test_a_malformed_or_empty_engine_command_is_a_usage_error(tmp_path) -> None:
    for command in ['uvx "ox-zero', "", "   "]:
        try:
            main(["--engine-a", command, "--engine-b", "y", "--pairs", "1",
                  "--out", str(tmp_path / "m.jsonl")])  # fmt: skip
        except SystemExit as exit_:
            assert exit_.code == 2
        else:
            raise AssertionError(f"expected a usage error for {command!r}")


def test_bad_seeds_and_record_paths_are_usage_errors(tmp_path) -> None:
    (tmp_path / "file").write_text("")
    for extra in [["--seed", "-5"], ["--out", str(tmp_path / "file" / "m.jsonl")]]:
        argv = ["--engine-a", "x", "--engine-b", "y", "--pairs", "1", *extra]
        if "--out" not in extra:
            argv += ["--out", str(tmp_path / "m.jsonl")]
        try:
            main(argv)
        except SystemExit as exit_:
            assert exit_.code == 2
        else:
            raise AssertionError(f"expected a usage error for {extra}")


def test_a_record_that_cannot_be_written_aborts_with_1(tmp_path, capsys, monkeypatch) -> None:
    import ox_zero_match.runner as runner

    def full_disk(records, record) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(runner, "_write", full_disk)
    code = main(["--engine-a", f"{FAKE} first", "--engine-b", f"{FAKE} first", "--pairs", "1",
                 "--sims", "1", "--out", str(tmp_path / "m.jsonl")])  # fmt: skip
    assert code == 1
    assert "No space left" in capsys.readouterr().err


def test_progress_is_cut_to_the_terminal_width(monkeypatch, capsys) -> None:
    import os

    import ox_zero_match.runner as runner

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "fileno", lambda: 2)
    monkeypatch.setattr(runner.os, "get_terminal_size", lambda fd: os.terminal_size((20, 5)))
    runner._show_progress("x" * 50)
    assert capsys.readouterr().err == "\r" + "x" * 19 + "\033[K"


def test_no_blank_line_when_no_progress_was_drawn(monkeypatch, capsys) -> None:
    import ox_zero_match.runner as runner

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
