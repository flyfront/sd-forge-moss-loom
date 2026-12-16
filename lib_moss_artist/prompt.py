"""find `@name` in a prompt and take it out of the text"""

import re
from typing import Container

from .tables import name_key

_AT = re.compile(r"(?<![\w@])@")
_STOP = re.compile(r"[,\n|\"<>{}\[\]:@]")
_WORD = re.compile(r"[\w-]")
_MARK = "\0"
_WRAPPED = re.compile(r"\(\s*\0\s*(?::\s*([+-]?[\d.]+)\s*)?\)")
_MAX_NAME = 120


def _match(text: str, start: int, names: Container[str]) -> tuple[int, str] | None:
    """the longest known name right after the `@` at start - 1: (end, key)"""
    stop = _STOP.search(text, start)
    limit = min(stop.start() if stop else len(text), start + _MAX_NAME)
    for end in range(limit, start, -1):
        if text[end - 1].isspace():
            continue
        # not in the middle of a word: @name must not match inside @name2
        if end < len(text) and _WORD.match(text[end]) and _WORD.match(text[end - 1]):
            continue
        key = name_key(text[start:end])
        if key and key in names:
            return end, key
    return None


def extract(text: str, names: Container[str]) -> tuple[str, list[str], list[str]]:
    """
    (text without the known @names, their keys in order without repeats, the
    weights that were written on them and are not supported)

    Unknown @names stay in the text.
    """
    if "@" not in text:
        return text, [], []
    parts, keys, pos = [], [], 0
    for at in _AT.finditer(text):
        if at.start() < pos:
            continue
        found = _match(text, at.end(), names)
        if found is None:
            continue
        end, key = found
        parts += [text[pos : at.start()], _MARK]
        pos = end
        if key not in keys:
            keys.append(key)
    if not keys:
        return text, [], []
    out = "".join(parts) + text[pos:]

    weights = []
    while match := _WRAPPED.search(out):
        if match[1] is not None and match[1] not in ("1", "1.0"):
            weights.append(match[1])
        out = out[: match.start()] + _MARK + out[match.end() :]
    out = re.sub(r"\0[ \t]*,[ \t]*", "", out)
    out = re.sub(r"[ \t]*,?[ \t]*\0", "", out)
    return out.strip(), keys, weights
