"""Minimal parser for Paradox script files (history/states, colors.txt, country files...).

A file parses into a Block: a list of (key, value) pairs, where key is None for bare
values (e.g. the numbers in `provinces = { 1 2 3 }`) and value is a str, a Block, or a
Color for `rgb { ... }` / `hsv { ... }`.
"""
from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Union

_TOKEN = re.compile(r'#[^\n]*|"(?:[^"\\]|\\.)*"|[{}]|[<>!]?=|[<>]|[^\s{}=<>"#]+')
_COLOR_KINDS = {"rgb", "hsv", "hsv360"}


@dataclass
class Color:
    kind: str
    values: list[float]

    def to_rgb(self) -> tuple[int, int, int] | None:
        return color_to_rgb(self.kind, self.values)


Value = Union[str, "Block", Color]


class Block(list):
    """List of (key | None, value) pairs with lookup helpers."""

    def get(self, key: str, default=None):
        for k, v in self:
            if k == key:
                return v
        return default

    def get_all(self, key: str) -> Iterator[Value]:
        return (v for k, v in self if k == key)

    def values(self) -> list[Value]:
        return [v for k, v in self if k is None]

    def items(self) -> Iterator[tuple[str, Value]]:
        return ((k, v) for k, v in self if k is not None)


def color_to_rgb(kind: str, values: list[float]) -> tuple[int, int, int] | None:
    if len(values) < 3:
        return None
    a, b, c = values[:3]
    if kind == "hsv":
        r, g, bl = colorsys.hsv_to_rgb(a, b, c)
        return round(r * 255), round(g * 255), round(bl * 255)
    if kind == "hsv360":
        r, g, bl = colorsys.hsv_to_rgb(a / 360, b / 100, c / 100)
        return round(r * 255), round(g * 255), round(bl * 255)
    clamp = lambda x: max(0, min(255, round(x)))  # noqa: E731
    return clamp(a), clamp(b), clamp(c)


def block_to_rgb(value: Value) -> tuple[int, int, int] | None:
    """Turn `color = rgb { r g b }`, `color = hsv {..}` or `color = { r g b }` into RGB."""
    if isinstance(value, Color):
        return value.to_rgb()
    if isinstance(value, Block):
        try:
            return color_to_rgb("rgb", [float(v) for v in value.values()])
        except (TypeError, ValueError):
            return None
    return None


class Quoted(str):
    """A value that was written in quotes (kept so it's written back the same way)."""


class Key(str):
    """A key with a comparison operator other than '=' (e.g. `num_of_factories > 5`)."""
    op = "="


def _unquote(token: str) -> str:
    return Quoted(token[1:-1]) if len(token) >= 2 and token[0] == '"' else token


def _key(token: str, op: str) -> str:
    key = _unquote(token)
    if op == "=":
        return key
    k = Key(key)
    k.op = op
    return k


def parse(text: str) -> Block:
    tokens = [t for t in _TOKEN.findall(text) if not t.startswith("#")]
    pos = 0

    def parse_value() -> Value:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "{":
            return parse_block()
        if tok.lower() in _COLOR_KINDS and pos < len(tokens) and tokens[pos] == "{":
            pos += 1
            inner = parse_block()
            try:
                return Color(tok.lower(), [float(v) for v in inner.values()])
            except (TypeError, ValueError):
                return inner
        return _unquote(tok)

    def parse_block() -> Block:
        nonlocal pos
        block = Block()
        while pos < len(tokens):
            tok = tokens[pos]
            if tok == "}":
                pos += 1
                return block
            if pos + 1 < len(tokens) and tokens[pos + 1] in ("=", "<", ">", "<=", ">=", "!="):
                op = tokens[pos + 1]
                pos += 2
                if pos >= len(tokens):
                    break
                block.append((_key(tok, op), parse_value()))
            else:
                block.append((None, parse_value()))
        return block

    return parse_block()


def parse_file(path: Path) -> Block:
    # Paradox files are usually UTF-8 with BOM; some older ones are cp1252.
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return parse(text)


# ---- Writing --------------------------------------------------------------------

_BARE = re.compile(r'^[^\s{}=<>"#]+$')


def _fmt_scalar(value) -> str:
    text = str(value)
    if isinstance(value, Quoted) or not _BARE.match(text):
        return '"' + text.replace('"', '\\"') + '"'
    return text


def _fmt_number(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _fmt_value(value, indent: int) -> str:
    if isinstance(value, Color):
        return f"{value.kind} {{ {' '.join(_fmt_number(v) for v in value.values)} }}"
    if isinstance(value, Block):
        if not value:
            return "{ }"
        if all(k is None and not isinstance(v, (Block, Color)) for k, v in value):
            return "{ " + " ".join(_fmt_scalar(v) for _, v in value) + " }"
        pad = "\t" * (indent + 1)
        lines = [pad + _fmt_pair(k, v, indent + 1) for k, v in value]
        return "{\n" + "\n".join(lines) + "\n" + "\t" * indent + "}"
    return _fmt_scalar(value)


def _fmt_pair(key, value, indent: int) -> str:
    if key is None:
        return _fmt_value(value, indent)
    return f"{_fmt_scalar(key)} {getattr(key, 'op', '=')} {_fmt_value(value, indent)}"


def dump(block: Block) -> str:
    """Write a Block back as Paradox script (comments and original layout aren't kept)."""
    return "\n".join(_fmt_pair(k, v, 0) for k, v in block) + "\n"
