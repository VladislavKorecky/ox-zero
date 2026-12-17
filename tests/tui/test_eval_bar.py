"""Eval bar tests. The bar fills from the bottom with X's share: (eval + 1) / 2 of its height."""

import pytest

from ox_zero_tui.eval_bar import x_rows


@pytest.mark.parametrize(
    ("value", "height", "rows"),
    [(1.0, 12, 12), (-1.0, 12, 0), (0.0, 12, 6), (0.5, 12, 9), (-0.5, 12, 3), (None, 12, 6)],
)
def test_x_fills_its_share_of_the_bar(value, height, rows) -> None:
    assert x_rows(value, height) == rows


def test_out_of_range_evaluations_are_clamped() -> None:
    assert x_rows(1.5, 10) == 10
    assert x_rows(-3.0, 10) == 0
