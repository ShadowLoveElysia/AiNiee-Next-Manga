"""Paragraph breaking shared by rectangular and variable-width lines."""

import re
from dataclasses import dataclass
from unicodedata import category

from .chinese import dialogue_marks, word_penalties

_OPEN = frozenset("（《〈「『【“‘([{︵﹁﹃︽︿︻")
_CLOSE = frozenset(
    "—―–，。、？！：；…）》〉」』】”’!?.:;,)]}︐︒︑︕︖︓︔︶﹂﹄︾﹀︼ー〜～ぁぃぅぇぉっゃゅょァィゥェォッャュョ"
)
_KEEP = re.compile(
    r"\d+(?:[.,:/]\d+)*(?:[ \u00a0]?(?:[a-zA-Z°]+|[%％℃]|[万萬亿億](?:日元|美元|元|円|人)?"
    r"|公里|公斤|千米|厘米|分钟|小時|小时|[年月日时時分秒岁歳元円人個个米克話话]))?"
    r"|[^\W\d_]+(?:['’.-][^\W\d_]+)*",
    re.UNICODE,
)
_LATIN = re.compile(r"[A-Za-z]+|[0-9０-９]+|[!?！？]{2}")
_TRIPLE = re.compile(r"[!?！？]{3}(?![!?！？])")
ELLIPSES = ("・・・", "...", "···")
_VALUE = re.compile(
    r"\d+(?:[.,]\d+)*(?:[ \t]*[/／][ \t]*\d+)?[％%]?"
    r"(?:[ \t]*[(（][+＋−-]?\d+[％%]?[)）])?"
)
_FIELD = re.compile(r"(?<![^\s/／])[^\s\d:：/／，。、]{1,10}[：:][ \t]*")
_RANK = re.compile(r"[(（][A-Za-z]{1,3}[+＋-]?[级級]?[)）]")
_LIST_ITEM = re.compile(r"^[ \t]*[·・•●▪◆][ \t]*\S", re.MULTILINE)
_PAUSE = frozenset("，。、！？：；…‥!?;:")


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
    combined: bool = False

    @property
    def pair(self):
        return self.combined and self.end - self.start == 2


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


def _units(text, vertical, chinese=False):
    ends = dict(_clusters(text))
    pos = 0
    while pos < len(text):
        if vertical and chinese and text[pos : pos + 3] in ELLIPSES and ends[pos + 2] == pos + 3:
            yield Unit(pos, pos + 3)
            pos += 3
            continue
        # Use pairs with one final triplet for odd runs. A lone closing
        # exclamation below a pair reads as a second, unrelated mark.
        match = _TRIPLE.match(text, pos) if vertical and chinese else None
        if vertical and not match:
            match = _LATIN.match(text, pos)
        if match and (match.end() in ends or match.end() == len(text)):
            group = match[0]
            if (len(group) == 2 and not group.isalpha()) or group[0] in "!?！？":
                yield Unit(pos, match.end(), combined=True)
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


_COMPOUND = re.compile(r"可[㐀-鿿]{1,2}性|(?:叫做?|名为|稱為|称为)([㐀-鿿]{2,4})(?=的)")
_SHORT_TITLE = re.compile(r"[“「『《〈【][㐀-鿿A-Za-z0-9]{1,5}[”」』》〉】]")
_SUFFIX = re.compile(r"[㐀-鿿]{2}[机機器性化者员員奖獎]")


def _phrase_words(text, costs):
    """Keep a short quoted label or a derived noun together when the dictionary misses it."""
    for pattern, weight in ((_COMPOUND, 3.0), (_SHORT_TITLE, 5.0)):
        for match in pattern.finditer(text):
            start, end = match.span(1 if match.lastindex else 0)
            for position in range(start + 1, end):
                costs[position] = max(costs.get(position, 0), weight)
    for match in _SUFFIX.finditer(text):
        position = match.end() - 1
        if position - 1 in costs and position + 1 not in costs:
            costs[position] = max(costs.get(position, 0), 2.8)


class Paragraph:
    def __init__(
        self,
        text,
        vertical=False,
        protected=(),
        *,
        measured=False,
        chinese=False,
        punctuation="original",
        source_text=None,
        columns=(),
    ):
        self.text = text
        self.units = list(_units(text, vertical, chinese))
        self.costs = _costs(text, protected)
        self.vertical = vertical
        self.measured = measured
        self.chinese = chinese
        self.dialogue = chinese and source_text is not None and not structured(text)
        self.display = (
            dialogue_marks(text) if vertical and self.dialogue and punctuation != "original" else text
        )
        self.words = word_penalties(text, source_text) if self.dialogue else {}
        self.hidden = set()
        if chinese and punctuation != "original":
            last = len(text.rstrip())
            for i, unit in enumerate(self.units, 1):
                c = self.display[unit.start : unit.end]
                if unit.start == 0:
                    continue
                prev = text[unit.start - 1]
                if not prev.isalnum() and prev not in "）》〉」』】”’)]}︶﹂﹄︾﹀︼～〜~…︙⋯":
                    continue
                if c in ("，", ",", "︐") and unit.end < last:
                    if not (prev.isdigit() and text[unit.end].isdigit()):
                        self.hidden.add(i)
                if punctuation == "compact" and unit.end == last and c in ("，", ",", "。", "︐", "︒"):
                    self.hidden.add(i)
        self.fields = set()
        if not vertical and structured(text):
            for match in _FIELD.finditer(text):
                if _VALUE.match(text, match.end()):
                    self.fields.add(match.start())
        self.split_fields = len(self.fields) >= 2 and "\n" not in text and "\r" not in text
        self.align_left = len(self.fields) >= 2 or len(_LIST_ITEM.findall(text)) >= 2
        self.cjk = bool(re.search(r"[ぁ-ヿ㐀-鿿]", text))
        self.content = [0]
        for unit in self.units:
            count = sum(c.isalnum() for c in text[unit.start : unit.end])
            self.content.append(self.content[-1] + count)
        self.pauses = {
            i
            for i, unit in enumerate(self.units, 1)
            if (self.display[unit.end - 1] in _PAUSE or i in self.hidden)
            and 0 < self.content[i] < self.content[-1]
        }
        self.columns = ()
        self.cues = set()
        if (
            self.dialogue
            and vertical
            and punctuation == "compact"
            and not self.align_left
            and not re.search(r"[\r\n]", text)
            and len(self.units) <= 80
        ):
            # Numeric separators stay visible and cannot become a column boundary.
            for number in re.finditer(r"\d+(?:[，,.:：．]\d+)+", text):
                self.costs.update(dict.fromkeys(range(number.start() + 1, number.end()), 90))
            self.cues = {
                i
                for i in self.hidden
                if text[self.units[i - 1].start] == "，"
                and i < len(self.units)
                and (text[self.units[i].start].isalnum() or text[self.units[i].start] in "《〈“「『【（")
            }
            if 2 <= len(columns) <= 8 and min(columns) > 0 and self.content[-1] >= 4:
                self.columns = columns
            if self.cues or self.columns:
                _phrase_words(text, self.words)
        self.penalties = [None] + [self.penalty(i) for i in range(1, len(self.units) + 1)]

    def flow_cost(self, rows):
        """Keep the source rhythm as a soft preference after Chinese word boundaries."""
        # Reward usable pauses without promoting a one-character interjection to its own column.
        missed = sum(
            2 <= self.content[cue] <= self.content[-1] - 2 and all(end != cue for _, end in rows)
            for cue in self.cues
        )
        pause_cost = 2.8 * missed if self.content[-1] >= 6 else 0
        if not self.columns:
            return pause_cost
        count = len(rows)
        goal = min(len(self.columns), max(1, round(self.content[-1] / 3.2)))
        if len(self.columns) == 2 and self.content[-1] >= 5:
            goal = 2
        cost = pause_cost + 1.9 * abs(count - goal)
        if count < goal:
            cost += 0.35 * (goal - count)
        for start, end in rows:
            if self.content[end] - self.content[start] < 2 and end not in self.pauses:
                cost += 1.4
        return cost

    def phrase_cost(self, end, row, count):
        if not self.columns and not self.cues:
            return 0
        cost = 0
        if row < count - 1:
            if self.cues and end not in self.pauses:
                cost += 0.62
            if self.columns:
                k = (row + 1) * len(self.columns) / count
                i = int(k)
                target = (sum(self.columns[:i]) + (k - i) * self.columns[i]) / sum(self.columns)
                cost += min(0.85, abs(self.content[end] - target * self.content[-1]) * 0.21)
            if 0 < end < len(self.units):
                pos = self.units[end].start
                head = self.text[pos]
                if head in "的們们" or (head in "地得" and pos + 1 not in self.words):
                    cost += 2.1
                if head in "了吧啊吗嗎嘛呀呢啦哦" and (
                    pos + 1 == len(self.text) or not self.text[pos + 1].isalnum()
                ):
                    cost += 2
                if pos in self.words:
                    cost += 2
            if (
                row == count - 2
                and self.content[-1] >= 4 * count
                and self.content[-1] - self.content[end] < 3
                and end not in self.pauses
            ):
                cost += 1.5
        return cost

    def penalty(self, end):
        if end == len(self.units):
            return 0
        i = self.units[end].start
        a, b = self.text[i - 1], self.text[i]
        if b in _CLOSE or a in _OPEN or b.isspace() or a in "\u00a0\u2060":
            return None
        if self.dialogue and (
            b in "·・⋯︙~" or (a in "·・" and self.units[end - 1].start == i - 1 and b.isalnum())
        ):
            return None
        if i in self.costs:
            return self.costs[i]
        if i in self.words:
            return self.words[i]
        if self.measured and a in "っッ":
            return 1.5
        if a.isspace() or a in _CLOSE or b in _OPEN or end in self.pauses:
            return 0
        if self.isolates_character(end):
            return 1.6
        if b in "们們的吧啊吗嗎嘛呀呢啦哦" or (
            b == "了" and (i + 1 == len(self.text) or self.text[i + 1] in _CLOSE)
        ):
            return 1.2
        if self.dialogue and b in "地得着著过過" and i + 1 not in self.words:
            return 0.95
        if self.cjk and (a == "一" or (i + 1 < len(self.text) and self.text[i + 1] in _PAUSE)):
            return 0.75
        if a in "们們的了和与在去到是就也都把被" or b in "看听说想要让给从向对但却又还再":
            return 0.08
        return 0.35

    def isolates_character(self, end):
        """Avoid leaving one character between a column break and a nearby pause."""
        if not self.chinese or end == len(self.units) or end in self.pauses:
            return False
        return (end + 2 in self.pauses and self.content[end + 1] > self.content[end]) or (
            end - 1 in self.pauses and self.content[end] > self.content[end - 1]
        )

    def weak_line(self, start, end):
        if not self.cjk or self.content[end] - self.content[start] != 1:
            return False
        # A leading exclamation can stand alone. A final particle usually cannot.
        first, last = self.units[start].start, self.units[end - 1].end
        if self.text[last - 1] in "ー―—":
            return False
        return start > 0 or not any(c in "!?！？…‥" for c in self.text[first:last])

    def break_quality(self, rows):
        """Rank short dialogue layouts by isolated characters and unbroken clauses."""
        if len(rows) < 2:
            return 0, 0, 0
        splits = sum(self.words.get(self.units[b].start, 0) for _, b in rows[:-1])
        weak = sum(self.weak_line(a, b) for a, b in rows)
        weak += sum(self.isolates_character(b) for _, b in rows[:-1])
        pauses = sum(b in self.pauses for _, b in rows[:-1])
        missed = min(len(self.pauses), len(rows) - 1) - pauses
        return splits, weak, missed + int(len(self.units) <= 5 and self.text[-1] not in "ー―—")

    def wrap(self, measure, widths, *, exact=False, emergency=False, selected_pair=False):
        """Find the minimum cost path through legal breaks, respecting hard newlines."""
        units, text = self.units, self.text
        count = len(units)
        weight = 1.6 if self.dialogue and exact else 1
        balance_pair = (
            self.dialogue
            and self.vertical
            and exact
            and len(widths) == 2
            and 6 <= self.content[-1] <= (16 if selected_pair else 8)
            and not self.pauses
            and not re.search(r"[\r\n]", text)
        )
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
                    if exact:
                        cost += self.phrase_cost(end, row, len(widths))
                    # Compare only ordinary word boundaries. Keep stronger linguistic constraints intact.
                    if balance_pair and row == 0 and end < count and cost < 1:
                        difference = abs(2 * self.content[end] - self.content[-1])
                        weight_per_char = 0.10 if self.content[-1] <= 8 else 0.16
                        cost += min(0.8, weight_per_char * difference)
                    slack = 1 - length / width
                    tail = (end == count or hard) and start and text[units[start - 1].start] not in "\r\n"
                    value = score + 1 + cost + weight * slack**2 + (1.8 if tail and slack > 0.67 else 0)
                    if self.weak_line(start, cut):
                        value += 1.5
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
