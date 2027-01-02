"""Tests of the runner. Run: uv run pytest research/experiments/0002-ring-2"""

import json
import time


def test_regions(runner):
    assert set(runner.region("small", 2)) == {r * 12 + c for r in range(5) for c in range(5)}
    assert set(runner.region("medium", 5)) == {r * 12 + c for r in range(7) for c in range(2, 9)}
    assert set(runner.region("whole", 3)) == set(range(144))


def test_a_known_win_is_found_checked_and_recorded(runner, tmp_path):
    """1,1 is lost within 3 moves, as 0001 proved."""
    runner.search_region(("small", 1, 1, 1.0, tmp_path))
    saved = json.loads((tmp_path / "plan-1-1.small.json").read_text())
    assert saved["checks"]["grouped"]["o_moves"] == 3
    assert saved["checks"]["literal"]["o_moves"] == 3


def test_the_time_limit_ends_a_search_without_a_win(runner, tmp_path):
    started = time.monotonic()
    runner.search_region(("whole", 2, 5, 0.02, tmp_path))
    assert time.monotonic() - started < 10
    last = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])
    assert last["stopped"] and last["reason"] == "time limit"


def test_the_literal_check_gives_up_at_its_limit(runner, monkeypatch):
    monkeypatch.setattr(runner, "check", lambda *args, **options: time.sleep(5))
    assert runner.literal_check(0, {}, seconds=0.1) is None


def test_a_rejected_plan_is_logged_and_never_saved(runner, tmp_path, monkeypatch):
    def reject(*args, **options):
        raise runner.PlanError("no answer")

    monkeypatch.setattr(runner, "check", reject)
    runner.search_region(("small", 1, 1, 1.0, tmp_path))
    last = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])
    assert last["rejected"] == "no answer"
    assert not list(tmp_path.glob("plan-*"))
