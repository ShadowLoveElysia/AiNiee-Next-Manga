"""Conservative Japanese OCR text and working-page glyph alignment."""

import re
from dataclasses import dataclass
from math import isfinite
from unicodedata import category, normalize

from .chinese import KANA
from .linebreak import ELLIPSES, _clusters
from .quality import Box, _intersection

JAPANESE = frozenset({"ja", "ja-jp", "japanese", "日本語", "日語", "日语"})
_MARKS = dict.fromkeys("ﾞ゛\u3099", "\u3099") | dict.fromkeys("ﾟ゜\u309a", "\u309a")
_ASCII_WIDTH = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}
_LITERAL = re.compile(
    r"```.*?```|`[^`\r\n]*`|<[^<>\r\n]*>|\{[^{}\r\n]*\}"
    r"|(?:https?://|ftp://|www\.|[a-z]:[/\\]|\.\.?[/\\]|(?<!\S)/)[^\s<>\"「」『』，。！？、]+"
    r"|(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}(?!\w)|(?<![a-z0-9])[a-z0-9]+\.{2,}[a-z0-9]+",
    re.I | re.S,
)
_PAUSES = (*ELLIPSES, "･･･", "．．．")
_MAX_ALIGNMENT_CELLS = 65536


def japanese(source: str, detected: str | None = None) -> bool:
    value = (source or "").strip().casefold()
    if value == "auto":
        value = (detected or "").strip().casefold()
    return value.replace("_", "-") in JAPANESE


@dataclass(frozen=True, slots=True)
class _Unit:
    start: int
    end: int
    text: str
    literal: bool = False


def _units(text, boxes=None):
    # Only the delimiter scan sees ASCII width folding. All ranges refer to the unmodified input.
    spans = {m.start(): m.end() for m in _LITERAL.finditer(text.translate(_ASCII_WIDTH))}
    # Keep emoji sequences together without allowing a stray joiner to hide a kana or a code delimiter.
    ends = {
        start: end
        for start, end in _clusters(text)
        if end > start + 1 and all(c == "\u200d" or category(c)[0] in "SM" for c in text[start + 1 : end])
    }
    pos = len(text) - len(text.lstrip(" \t"))
    limit = len(text.rstrip(" \t"))
    while pos < limit:
        if pos in spans:
            end = spans[pos]
            yield _Unit(pos, end, text[pos:end], True)
        elif text[pos : pos + 3] in _PAUSES:
            end = pos + 3
            yield _Unit(pos, end, text[pos:end])
        else:
            end = ends.get(pos, pos + 1)
            base = text[pos]
            half = "ｦ" <= base <= "ﾝ"
            if half or KANA.fullmatch(base):
                if half:
                    base = normalize("NFKC", base)
                mark = text[pos + 1 : pos + 2]
                if mark in _MARKS:
                    end = pos + 1
                    if boxes is None or boxes[pos] == boxes[end]:
                        end += 1
                        combined = normalize("NFC", base + _MARKS[mark])
                        base = combined if len(combined) == 1 else text[pos:end]
                else:
                    base += text[pos + 1 : end]
                yield _Unit(pos, end, base)
            else:
                yield _Unit(pos, end, text[pos:end])
        pos = end


def prepare(text: str, language: str) -> str:
    """Keep typography, spacing and literal content intact in the translation source."""
    if not japanese(language):
        return text
    return "".join(unit.text for unit in _units(text))


def _alignment(left, right):
    """Return the unique minimum-edit path, or abstain on ties and large grids."""
    if left == right:
        return [(i, i) for i in range(len(left))]
    n, m = len(left), len(right)
    if (n + 1) * (m + 1) > _MAX_ALIGNMENT_CELLS:
        return None
    steps = [bytearray([2]) * (m + 1)]
    costs = list(range(m + 1))
    for i, a in enumerate(left, 1):
        row, step = [i], bytearray([1])
        for j, b in enumerate(right, 1):
            choices = (costs[j - 1] + (a != b), costs[j] + 1, row[-1] + 1)
            best = min(choices)
            row.append(best)
            step.append(choices.index(best) if choices.count(best) == 1 else 3)
        steps.append(step)
        costs = row
    path = []
    i, j = n, m
    while i or j:
        step = steps[i][j]
        if step == 3:
            return None
        i -= step != 2
        j -= step != 1
        path.append((None if step == 2 else i, None if step == 1 else j))
    return reversed(path)


def _evidence(text, glyphs, page_box):
    owners, boxes, scores = [], [], []
    for index, glyph in enumerate(glyphs):
        if not isinstance(glyph, dict):
            return None
        char, box, score = glyph.get("char"), glyph.get("box"), glyph.get("score")
        if not isinstance(char, str) or not char or not text.startswith(char, len(owners)):
            return None
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            return None
        if not all(isinstance(n, (int, float)) and isfinite(n) for n in (*box, score)):
            return None
        clipped = _intersection(box, page_box)
        if not clipped:
            return None
        owners.extend([index] * len(char))
        boxes.append(list(clipped))
        scores.append(score)
    if len(owners) != len(text):
        return None
    units = list(_units(text, [glyphs[owner]["box"] for owner in owners]))
    groups, reverse = [], [None] * len(owners)
    by_glyph = [[] for _ in glyphs]
    offset = 0
    for unit in units:
        indices = list(dict.fromkeys(owners[unit.start : unit.end]))
        reverse[unit.start : unit.end] = [len(groups)] * (unit.end - unit.start)
        for index in indices:
            by_glyph[index].append(len(groups))
        groups.append(
            dict(
                raw=[unit.start, unit.end],
                normalized=[offset, offset + len(unit.text)],
                text=unit.text,
                glyphs=indices,
                boxes=[boxes[i] for i in indices],
                scores=[scores[i] for i in indices],
                primary=None,
            )
        )
        offset += len(unit.text)
    return units, groups, reverse, by_glyph


def _keys(units):
    from .autocheck import _printed_text

    keys = []
    for unit in units:
        value = unit.text
        if not unit.literal and value in _PAUSES:
            value = "…"
        elif not unit.literal and category(value[0]).startswith("P"):
            value = _printed_text(value)
        keys.append(value)
    return keys


def _display_keys(units, keys):
    # Compare ASCII widths only after glyph grouping. Literal content remains exact.
    return [
        key if unit.literal else key.translate(_ASCII_WIDTH)
        for unit, key in zip(units, keys, strict=True)
    ]


def same_display(primary, alternate):
    """Compare two local reads without inventing glyph locations for the second crop."""

    def key(text):
        units = list(_units(text))
        return _display_keys(units, _keys(units))

    return primary == alternate or key(primary) == key(alternate)


def display_spans(primary, alignment):
    """Project both sides of a unique diff onto the exact normalized strings shown for adoption."""
    differences = alignment["differences"]
    if not 0 < len(differences) <= 128 or any(d["scope"] != "glyph" for d in differences):
        return None
    offsets = {}
    offset = 0
    for unit in _units(primary):
        offsets[unit.start] = offset
        offset += len(unit.text)
        offsets[unit.end] = offset
    secondary = {tuple(g["raw"]): tuple(g["normalized"]) for g in alignment["groups"]}
    left = []
    right = []
    for difference in differences:
        a, b = difference["primary"]
        span = secondary.get(tuple(difference["secondary"]))
        if a not in offsets or b not in offsets or not span:
            return None
        left.append((offsets[a], offsets[b]))
        right.append(span)
    return left, right


def compare(primary: str, secondary: str, glyphs: list[dict], page_box: Box) -> dict:
    """Align raw OCR readings. Positions are half-open code point ranges, never token indices."""
    first = list(_units(primary))
    left = _keys(first)
    data = _evidence(secondary, glyphs, page_box)
    second, groups, reverse, by_glyph = data or ([], [], [], [])
    right = _keys(second)
    differences = []
    result = dict(
        equivalent=data is not None and left == right,
        same_display=data is not None and _display_keys(first, left) == _display_keys(second, right),
        groups=groups,
        raw_to_group=reverse,
        glyph_to_groups=by_glyph,
        primary_key="".join(left),
        secondary_key="".join(right) if data is not None else None,
        differences=differences,
    )
    path = _alignment(left, right) if data is not None and (right or not left) else None
    if path is None:
        differences.append(
            dict(
                kind="unmapped" if data is None else "ambiguous" if right else "delete",
                scope="line",
                primary=[0, len(primary)],
                secondary=[0, len(secondary)],
                boxes=[list(page_box)],
            )
        )
        return result
    a = first[0].start if first else 0
    b = second[0].start if second else 0
    for i, j in path:
        if i is None:
            primary_span = [a, a]
        else:
            a = first[i].end
            primary_span = [first[i].start, a]
        if j is None:
            differences.append(
                dict(
                    kind="delete",
                    scope="line",
                    primary=primary_span,
                    secondary=[b, b],
                    boxes=[list(page_box)],
                )
            )
            continue
        group = groups[j]
        b = second[j].end
        group["primary"] = primary_span
        if i is None or left[i] != right[j]:
            differences.append(
                dict(
                    kind="insert" if i is None else "replace",
                    scope="glyph",
                    primary=primary_span,
                    secondary=group["raw"],
                    boxes=group["boxes"],
                )
            )
    return result
