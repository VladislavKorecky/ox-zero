"""History tests. Expected behaviour comes from docs/design/tui.md#history."""

from ox_zero_tui.history import History


def test_new_history_is_empty_and_shows_the_start() -> None:
    history = History()
    assert history.moves == ()
    assert history.cursor == 0
    assert history.shown == ()


def test_playing_appends_and_shows_the_new_move() -> None:
    history = History().play((5, 5)).play((5, 6))
    assert history.moves == ((5, 5), (5, 6))
    assert history.cursor == 2
    assert history.shown == ((5, 5), (5, 6))


def test_stepping_back_and_forward_keeps_the_moves() -> None:
    history = History().play((5, 5)).play((5, 6)).back()
    assert history.cursor == 1
    assert history.shown == ((5, 5),)
    assert history.moves == ((5, 5), (5, 6))
    assert history.forward().cursor == 2


def test_stepping_stops_at_both_ends() -> None:
    history = History().play((5, 5))
    assert history.forward().cursor == 1
    assert history.back().back().cursor == 0


def test_jumping_to_start_end_and_a_ply() -> None:
    history = History().play((5, 5)).play((5, 6)).play((6, 6))
    assert history.start().cursor == 0
    assert history.start().end().cursor == 3
    assert history.go(1).shown == ((5, 5),)


def test_jumping_clamps_to_the_history() -> None:
    history = History().play((5, 5))
    assert history.go(-3).cursor == 0
    assert history.go(9).cursor == 1


def test_playing_after_stepping_back_truncates_the_rest() -> None:
    history = History().play((5, 5)).play((5, 6)).play((6, 6)).go(1).play((0, 0))
    assert history.moves == ((5, 5), (0, 0))
    assert history.cursor == 2


def test_last_move_is_the_one_that_led_to_the_shown_position() -> None:
    history = History().play((5, 5)).play((5, 6))
    assert history.last_move == (5, 6)
    assert history.back().last_move == (5, 5)
    assert history.start().last_move is None
