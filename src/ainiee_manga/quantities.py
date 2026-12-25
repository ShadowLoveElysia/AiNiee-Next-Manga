"""Corroborate compact numeric cells in Japanese vertical type using the local recognition head."""

import re
from collections import Counter
from unicodedata import normalize

from PIL import Image, ImageOps

from . import local_ocr
from .errors import DomainError


_NUMBER = re.compile(r"[0-9]+(?:[.,:/][0-9]+)*")
_CELL = re.compile(r"(?<![0-9.,:/])[0-9]{2,4}(?![0-9]|[.,:/][0-9])")
_UNITS = {
    "cc": ("cc", "ml", "毫升", "立方厘米"),
    "kg": ("kg", "公斤", "千克"),
    "g": ("g", "克"),
    "mg": ("mg", "毫克"),
    "l": ("l", "升"),
    "cm": ("cm", "厘米", "公分"),
    "km": ("km", "公里", "千米"),
    "mm": ("mm", "毫米"),
    "%": ("%",),
    "°c": ("°c",),
    "年": ("年",),
    "月": ("月",),
    "日": ("日", "号", "號", "天"),
}
_UNIT_NAMES = {name: unit for unit, names in _UNITS.items() for name in names}
_UNIT = re.compile(
    r"\s*(" + "|".join(map(re.escape, sorted(_UNIT_NAMES, key=len, reverse=True))) + r")(?![a-z])",
    re.I | re.ASCII,
)
_CHINESE = re.compile(r"[零〇一二两兩三四五六七八九十百千]+")
_DIGITS = "零一二三四五六七八九"


def _chinese_number(match):
    value = match[0].replace("〇", "零").replace("两", "二").replace("兩", "二")
    if all(c in _DIGITS for c in value):
        return "".join(str(_DIGITS.index(c)) for c in value)
    total = current = 0
    for c in value:
        if c in _DIGITS:
            current = _DIGITS.index(c)
        else:
            total += (current or 1) * {"十": 10, "百": 100, "千": 1000}[c]
            current = 0
    return str(total + current)


def mismatch(source, target):
    """Accept spelled-out counts and localized units. Never replace the translation."""
    source = normalize("NFKC", source)
    if not _NUMBER.search(source):
        return False
    target = normalize("NFKC", target)
    target = re.sub(r"百分之([零〇一二两兩三四五六七八九十百千]+|\d+(?:\.\d+)?)", r"\1%", target)
    expected = Counter(_NUMBER.findall(source))
    actual = Counter(_NUMBER.findall(target))
    if actual - expected:
        return True
    available = Counter(_chinese_number(m) for m in _CHINESE.finditer(target))
    if expected - actual - available:
        return True
    required = _measures(source)
    if not required:
        return False
    translated = _CHINESE.sub(_chinese_number, target)
    translated = re.sub(r"摄氏(\d+)度|攝氏(\d+)度", r"\1\2°C", translated)
    return bool(required - _measures(translated))


def _measures(text):
    return Counter(
        (match[0], _UNIT_NAMES[unit[1].lower()])
        for match in _NUMBER.finditer(text)
        if (unit := _UNIT.match(text, match.end()))
        and not text.startswith(("日元", "日本", "日语", "日語"), unit.start(1))
    )


def _bands(mask):
    import numpy as np

    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def _cell_boxes(crop, lengths):
    """Consecutive same-height components are the side-by-side digits in a vertical cell."""
    import cv2
    import numpy as np

    dark = np.asarray(crop) < 140
    projection = dark.sum(axis=0)
    if dark.mean() > 0.38:
        return
    for left, right in reversed(_bands(projection > projection.max() / 10)):
        width = right - left
        if not 14 <= width <= 112:
            continue
        strip = dark[:, left:right]
        for top, bottom in _bands(strip.any(axis=1)):
            h = bottom - top
            if not 0.52 * width <= h <= 1.35 * width:
                continue
            parts = cv2.connectedComponentsWithStats(strip[top:bottom].astype("uint8"))[2][1:]
            parts = parts[parts[:, 4] >= 5]
            if len(parts) not in lengths or not (parts[:, 3] >= 0.8 * h).all():
                continue
            if max(parts[:, 2]) > width * 0.68 or max(parts[:, 2]) > 2.5 * min(parts[:, 2]):
                continue
            yield (left, top, right, bottom), len(parts)


def _read(tile, scale):
    with tile.resize((tile.width * scale, tile.height * scale), Image.Resampling.LANCZOS) as large:
        with ImageOps.expand(large, 4 * scale, "white") as framed:
            word, confidence = local_ocr.read_token(framed)
    return normalize("NFKC", word).lower(), confidence


def _double_c(crop, box, checkpoint):
    import numpy as np

    left, _, right, bottom = box
    width = right - left
    with crop.crop((left, bottom, right, min(crop.height, bottom + round(width * 1.6)))) as band:
        dark = np.asarray(band) < 140
        rows = _bands(dark.any(axis=1))
        if not rows:
            return False
        a, b = rows[0]
        cells = _bands(dark[a:b].any(axis=0))
        if len(cells) != 2 or not width * 0.3 <= b - a <= width * 0.85:
            return False
        (x, r), (y, s) = cells
        if r - x != s - y or np.mean(dark[a:b, x:r] != dark[a:b, y:s]) > 0.11:
            return False
        with band.crop((0, a, width, b)) as tile:
            checkpoint()
            first, score = _read(tile, 1)
            return first == "cc" and score >= 0.9 and _read(tile, 2)[0] == "cc"


def corroborate(image, box, text, checkpoint):
    """Only change a unique, tightly matched token independently recognized at two scales."""
    x, y, r, b = box
    if (
        min(r - x, b - y) < 14
        or (r - x) * (b - y) > 1_000_000
        or len(text) > 320
        or not any(c.isdecimal() for c in text)
    ):
        return text
    plain = normalize("NFKC", text)
    if len(plain) != len(text):
        return text
    matches = list(_CELL.finditer(plain))
    if not matches or len(matches) > 8:
        return text
    lengths = Counter(len(m[0]) for m in matches)
    replacements = []
    try:
        with image.crop(box).convert("L") as crop:
            cells = []
            for index, (bounds, count) in enumerate(_cell_boxes(crop, lengths)):
                if index >= 16:
                    return text
                checkpoint()
                with crop.crop(bounds) as tile:
                    word, score = _read(tile, 1)
                    if score >= 0.97 and word.isdecimal() and len(word) == count:
                        cells.append((bounds, word))
            if [len(s) for _, s in cells] != [len(m[0]) for m in matches]:
                return text
            for m, (bounds, word) in zip(matches, cells, strict=True):
                if m[0] != word and sum(a != b for a, b in zip(m[0], word, strict=True)) == 1:
                    checkpoint()
                    with crop.crop(bounds) as tile:
                        check, score = _read(tile, 2)
                    if check == word and score >= 0.97 and lengths[len(word)] == 1:
                        replacements.append((m.start(), m.end(), word))
                unit = re.match(r"(?i)\s*c(?![a-z])", plain[m.end() :])
                if unit and word == m[0] and _double_c(crop, bounds, checkpoint):
                    end = m.end() + unit.end()
                    replacements.append((end, end, text[end - 1]))
    except DomainError as exc:
        if exc.code not in {"OCR_FAILED", "OCR_MISSING"}:
            raise
        return text
    for a, b, value in reversed(replacements):
        text = text[:a] + value + text[b:]
    return text


def review_observations(image, observed, checkpoint):
    if not local_ocr.available():
        return observed
    items = []
    for line in observed.items:
        if not line.is_mark and line.block_type != "sfx":
            text = corroborate(image, line.approx_bbox, line.source_text, checkpoint)
            if text != line.source_text:
                line = line.model_copy(update={"source_text": text})
        items.append(line)
    return observed.model_copy(update={"items": items})
