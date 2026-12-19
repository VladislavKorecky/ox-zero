"""Answers as format-independent messages, and the text and JSON notations for them.

A message is an ordered list of fields, so both formats carry the same fields in the same
order (docs/design/cli.md#formats).
"""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    """A cell as the output shows it, zero-indexed from the top left."""

    row: int
    col: int


@dataclass(frozen=True)
class Eval:
    """An evaluation in −1 … +1 from X's perspective."""

    value: float


@dataclass(frozen=True)
class MoveStats:
    """One legal move's share of the search: the engine's probability and its visit count."""

    move: Move
    prob: float
    visits: int


# Every kind of value a field can hold; each format has one notation per kind.
type Value = (
    str | int | None | Move | Eval | tuple[str, ...] | tuple[Move, ...] | tuple[MoveStats, ...]
)


@dataclass(frozen=True)
class Answer:
    """A successful answer. The first field is the main answer.

    An answer that isn't final is a progress report of `analyse` (cli.md#progress-reports).
    """

    fields: tuple[tuple[str, Value], ...]
    final: bool = True


@dataclass(frozen=True)
class Error:
    """A failed request's answer: a stable code from cli.md#errors and a message for people."""

    code: str
    message: str


def render(answer: Answer | Error, output_format: str) -> str:
    """The answer as the engine prints it: a text block or a JSON line, newlines included."""
    if output_format == "json":
        return _json(answer)
    return _text(answer)


def _text(answer: Answer | Error) -> str:
    """The answer as a text block for people: `= …`, `~ …` or `? …`, closed by a blank line."""
    if isinstance(answer, Error):
        # Messages can echo arguments, which may hold line breaks; a block has none.
        message = " ".join(answer.message.splitlines())
        return f"? {answer.code}: {message}\n\n"

    (_, head), *rest = answer.fields
    lines = [f"{'=' if answer.final else '~'} {_text_value(head)}"]
    for name, value in rest:
        if name == "moves":
            # One line per move rather than one long field.
            lines += [f"  move {_text_value(stats)}" for stats in value]
            continue
        lines.append(f"  {name} {_text_value(value)}")
    return "\n".join(lines) + "\n\n"


def _text_value(value: Value | MoveStats) -> str:
    """A field's value in text notation, as listed in docs/design/cli.md#formats."""
    if value is None or value == ():
        return "none"
    if isinstance(value, Move):
        return f"{value.row},{value.col}"
    if isinstance(value, Eval):
        # Adding 0.0 turns the −0.0 that rounding a slightly negative number gives into 0.0.
        return f"{round(value.value, 2) + 0.0:+.2f}"
    if isinstance(value, MoveStats):
        return f"{_text_value(value.move)} prob {value.prob:.3f} visits {value.visits}"
    if isinstance(value, tuple):
        return " ".join(_text_value(item) for item in value)
    return str(value)


def _json(answer: Answer | Error) -> str:
    """The answer as one JSON line for programs, marked as final or as a progress report."""
    if isinstance(answer, Error):
        error = {"code": answer.code, "message": answer.message}
        return json.dumps({"final": True, "error": error}) + "\n"

    fields = {name: _json_value(value) for name, value in answer.fields}
    return json.dumps({"final": answer.final} | fields) + "\n"


def _json_value(value: Value | MoveStats) -> object:
    """A field's value as something json.dumps writes in the notation of cli.md#formats."""
    if isinstance(value, Move):
        return [value.row, value.col]
    if isinstance(value, Eval):
        return value.value
    if isinstance(value, MoveStats):
        return {"move": _json_value(value.move), "prob": value.prob, "visits": value.visits}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value
