"""Paragraph breaking shared by rectangular and variable-width lines."""

import re
from dataclasses import dataclass
from unicodedata import category

_OPEN = frozenset("（《〈「『【“‘([{︵﹁﹃")
_CLOSE = frozenset(
    "—―–，。、？！：；…）》〉」』】”’!?.:;,)]}︐︒︑︕︖︓︔︶﹂﹄ーぁぃぅぇぉっゃゅょァィゥェォッャュョ"
)
_KEEP = re.compile(
    r"\d+(?:[.,:/]\d+)*(?:[ \u00a0]?(?:[a-zA-Z°]+|[%％℃]|公里|公斤|千米|厘米|分钟|小時|小时|[年月日时時分秒岁歳元円人個个米克話话]))?"
    r"|[^\W\d_]+(?:['’.-][^\W\d_]+)*",
    re.UNICODE,
)
_LATIN = re.compile(r"[A-Za-z]+|[0-9０-９]+|[!?！？]{2}")
_VALUE = re.compile(
    r"\d+(?:[.,]\d+)*(?:[ \t]*[/／][ \t]*\d+)?[％%]?"
    r"(?:[ \t]*[(（][+＋−-]?\d+[％%]?[)）])?"
)
_FIELD = re.compile(r"(?<![^\s/／])[^\s\d:：/／，。、]{1,10}[：:][ \t]*")
_RANK = re.compile(r"[(（][A-Za-z]{1,3}[+＋-]?[级級]?[)）]")


def structured(text):
    """Recognize lists of attributes or ranks without depending on the translated labels."""
    fields = len(_FIELD.findall(text))
    return (fields >= 2 and (len(_VALUE.findall(text)) >= 2 or "\n" in text)) or (
        len(_RANK.findall(text)) >= 2 and (fields > 0 or "/" in text or "／" in text)
    )


@dataclass(frozen=True, slots=True)
class Unit:
    start: int
    end: int
    turn: bool = False
    pair: bool = False


def _clusters(text):
    i = 0
    while i < len(text):
        start = i
        i += 1
        if text[start] == "\r" and text[i : i + 1] == "\n":
            i += 1
        elif (
            "\U0001f1e6" <= text[start] <= "\U0001f1ff"
            and i < len(text)
            and "\U0001f1e6" <= text[i] <= "\U0001f1ff"
        ):
            i += 1
        while i < len(text) and text[i] not in "\r\n":
            c = text[i]
            if category(c).startswith("M") or "\U0001f3fb" <= c <= "\U0001f3ff":
                i += 1
            elif c == "\u200d" and i + 1 < len(text) and text[i + 1] not in "\r\n":
                i += 2
            else:
                break
        yield start, i


def _units(text, vertical):
    ends = dict(_clusters(text))
    pos = 0
    while pos < len(text):
        match = _LATIN.match(text, pos) if vertical else None
        if match and (match.end() in ends or match.end() == len(text)):
            group = match[0]
            if len(group) == 2 and not group.isalpha():
                yield Unit(pos, match.end(), pair=True)
            elif len(group) > 1 and not (group.isupper() and len(group) <= 4):
                yield Unit(pos, match.end(), turn=True)
            else:
                for i in range(pos, match.end()):
                    yield Unit(i, i + 1)
            pos = match.end()
        else:
            yield Unit(pos, ends[pos])
            pos = ends[pos]


def _costs(text, protected):
    costs = {}
    # Penalize breaks within names, numbers with units and alphabetic words. Keep
    # unsegmented ideographs as candidates, favouring punctuation and phrase edges.
    for match in _KEEP.finditer(text):
        if match[0][0].isdigit():
            costs.update(dict.fromkeys(range(match.start() + 1, match.end()), 60))
        else:
            for i in range(match.start() + 1, match.end()):
                if all(ord(c) < 0x2E80 or "\uac00" <= c <= "\ud7a3" for c in text[i - 1 : i + 1]):
                    costs[i] = 60
    if structured(text):
        for match in _RANK.finditer(text):
            costs.update(dict.fromkeys(range(match.start(), match.end()), 80))
        for match in _FIELD.finditer(text):
            costs.update(dict.fromkeys(range(match.start() + 1, match.end() + 1), 80))
    for token in protected:
        if token:
            for match in re.finditer(re.escape(token), text):
                costs.update(dict.fromkeys(range(match.start() + 1, match.end()), 80))
    for match in _VALUE.finditer(text):
        if any(c in match[0] for c in "/／(（"):
            costs.update(dict.fromkeys(range(match.start() + 1, match.end()), 90))
    return costs


class Paragraph:
    def __init__(self, text, vertical=False, protected=()):
        self.text = text
        self.units = list(_units(text, vertical))
        self.costs = _costs(text, protected)
        self.vertical = vertical
        self.fields = set()
        if not vertical and structured(text):
            for match in _FIELD.finditer(text):
                if _VALUE.match(text, match.end()):
                    self.fields.add(match.start())
        self.split_fields = len(self.fields) >= 2 and "\n" not in text and "\r" not in text
        self.penalties = [None] + [self.penalty(i) for i in range(1, len(self.units) + 1)]

    def penalty(self, end):
        if end == len(self.units):
            return 0
        i = self.units[end].start
        a, b = self.text[i - 1], self.text[i]
        if b in _CLOSE or a in _OPEN or b.isspace() or a in "\u00a0\u2060":
            return None
        if i in self.costs:
            return self.costs[i]
        if a.isspace() or a in _CLOSE or b in _OPEN:
            return 0
        if a in "的了和与在去到是就也都把被" or b in "看听说想要让给从向对但却又还再":
            return 0.08
        return 0.35

    def wrap(self, measure, widths, *, exact=False, emergency=False):
        """Find the minimum cost path through legal breaks, respecting hard newlines."""
        units, text = self.units, self.text
        count = len(units)
        # Each state stores just the best predecessor for a given next start.
        states = {0: (0, None)}
        best = None
        for row, width in enumerate(widths):
            if not states or width <= 0:
                break
            following = {}
            for start, (score, prev) in states.items():
                if best and score >= best[0]:
                    continue
                while start < count and text[units[start].start] in " \t":
                    start += 1
                for end in range(start, count + 1):
                    hard = end < count and text[units[end].start] in "\r\n"
                    if not hard and end == start and start < count:
                        continue
                    cut = end
                    while cut > start and text[units[cut - 1].start] in " \t":
                        cut -= 1
                    length = measure(start, cut) if cut > start else 0
                    if length > width:
                        break
                    if not hard and end < count and cut > start:
                        first = units[start].start
                        if text[first] in _CLOSE and all(
                            c in _CLOSE for c in text[first : units[cut - 1].end]
                        ):
                            continue
                    cost = 0 if hard else self.penalties[end]
                    if cost is None or cost >= 90 or (cost >= 60 and not emergency):
                        continue
                    slack = 1 - length / width
                    tail = (end == count or hard) and start and text[units[start - 1].start] not in "\r\n"
                    value = score + 1 + cost + slack**2 + (1.8 if tail and slack > 0.67 else 0)
                    if end == count:
                        if (not exact or row == len(widths) - 1) and (best is None or value < best[0]):
                            best = value, (prev, start, cut)
                    else:
                        nxt = end + int(hard)
                        if nxt not in following or value < following[nxt][0]:
                            following[nxt] = value, (prev, start, cut)
                    if hard or (
                        self.split_fields and start < end < count and units[end].start in self.fields
                    ):
                        break
            # Bound per-keystroke work for unusually long, unbroken input.
            beam = 8 if count > 320 else 48
            if len(following) > beam:
                farthest = max(following)
                following = dict(
                    sorted(following.items(), key=lambda it: it[1][0] - it[0] / count)[: beam - 1]
                    + [(farthest, following[farthest])]
                )
            states = following
        if not best:
            return None
        score, last = best
        rows = []
        while last:
            last, start, end = last
            rows.append((start, end))
        return score, rows[::-1]
