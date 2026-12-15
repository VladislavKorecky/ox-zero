"""Answers as format-independent messages, and the text and JSON notations for them.

A message is an ordered list of fields, so both formats carry the same fields in the same
order (docs/design/cli.md#formats).
"""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    row: int
    col: int


@dataclass(frozen=True)
class Eval:
    """An evaluation in −1 … +1 from X's perspective."""

    value: float


@dataclass(frozen=True)
class MoveStats:
    move: Move
    prob: float
    visits: int


type Value = str | int | None | Move | Eval | tuple[Move, ...] | tuple[MoveStats, ...]


@dataclass(frozen=True)
class Answer:
    """A successful final answer. The first field is the main answer."""

    fields: tuple[tuple[str, Value], ...]


@dataclass(frozen=True)
class Error:
    code: str
    message: str


def render(answer: Answer | Error, output_format: str) -> str:
    if output_format == "json":
        return _json(answer)
    return _text(answer)


def _text(answer: Answer | Error) -> str:
    if isinstance(answer, Error):
        # Messages can echo arguments, which may hold line breaks; a block has none.
        message = " ".join(answer.message.splitlines())
        return f"? {answer.code}: {message}\n\n"
    (_, head), *rest = answer.fields
    lines = [f"= {_text_value(head)}"]
    for name, value in rest:
        if name == "moves":
            lines += [f"  move {_text_value(stats)}" for stats in value]
        else:
            lines.append(f"  {name} {_text_value(value)}")
    return "\n".join(lines) + "\n\n"


def _text_value(value: Value | MoveStats) -> str:
    match value:
        case None | ():
            return "none"
        case Move(row, col):
            return f"{row},{col}"
        case Eval(number):
            # Adding 0.0 turns the −0.0 that rounding a slightly negative number gives into 0.0.
            return f"{round(number, 2) + 0.0:+.2f}"
        case MoveStats(move, prob, visits):
            return f"{_text_value(move)} prob {prob:.3f} visits {visits}"
        case tuple():
            return " ".join(_text_value(item) for item in value)
        case _:
            return str(value)


def _json(answer: Answer | Error) -> str:
    if isinstance(answer, Error):
        body = {"final": True, "error": {"code": answer.code, "message": answer.message}}
    else:
        body = {"final": True} | {name: _json_value(value) for name, value in answer.fields}
    return json.dumps(body) + "\n"


def _json_value(value: Value | MoveStats) -> object:
    match value:
        case Move(row, col):
            return [row, col]
        case Eval(number):
            return float(number)
        case MoveStats(move, prob, visits):
            return {"move": _json_value(move), "prob": prob, "visits": visits}
        case tuple():
            return [_json_value(item) for item in value]
        case _:
            return value
