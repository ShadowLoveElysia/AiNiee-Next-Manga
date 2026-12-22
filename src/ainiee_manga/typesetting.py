"""Fit complete paragraphs in manual boxes or safe balloon bands."""

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unicodedata import east_asian_width

from PIL import Image, ImageDraw, ImageFont

from .errors import DomainError
from .linebreak import Paragraph

_VERTICAL = str.maketrans("，。、！？：；（）「」『』…—", "︐︒︑︕︖︓︔︵︶﹁﹂﹃﹄︙︱")
_BOLD_FACES = {
    "msyh.ttc": "msyhbd.ttc",
    "YuGothM.ttc": "YuGothB.ttc",
    "NotoSansCJK-Regular.ttc": "NotoSansCJK-Bold.ttc",
    "malgun.ttf": "malgunbd.ttf",
}


@dataclass(frozen=True, slots=True)
class SourceTypography:
    size: int
    bold: bool
    column_gap: float


@lru_cache(maxsize=1)
def _fonts():
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    paths = [
        windows / name for name in ("msyh.ttc", "YuGothM.ttc", "msgothic.ttc", "malgun.ttf", "arial.ttf")
    ]
    paths += [
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    override = os.environ.get("AINIEE_MANGA_FONT")
    if override:
        paths.insert(0, Path(override))
    return [path for path in paths if path.is_file()]


@lru_cache(maxsize=96)
def _font(path: Path, size: int):
    return ImageFont.truetype(str(path), size)


@lru_cache(maxsize=16)
def _font_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=8192)
def _missing(path: Path, char: str) -> bool:
    font = _font(path, 24)
    return bytes(font.getmask(char)) == bytes(font.getmask("\U0010ffff"))


def _choose(text: str, *, bold=False):
    chars = {c for c in text if not c.isspace()}
    choices = _fonts()
    if not os.environ.get("AINIEE_MANGA_FONT") and re.search(r"[ぁ-ヿ]", text):
        choices = sorted(choices, key=lambda p: p.name not in {"YuGothM.ttc", "msgothic.ttc"})
    if bold and not os.environ.get("AINIEE_MANGA_FONT"):
        weighted = []
        for path in choices:
            variant = _BOLD_FACES.get(path.name)
            if variant and path.with_name(variant).is_file():
                weighted.append(path.with_name(variant))
            weighted.append(path)
        choices = weighted
    for path in choices:
        try:
            if not any(_missing(path, c) for c in chars):
                return path
        except (OSError, ValueError):
            continue
    raise DomainError("FONT_MISSING", "No local font covers this text", 422)


def _bands(mask, inner, vertical, step, gap, count, shift, *, measured):
    """Intersect every scanline in a band around the same alignment axis."""
    import numpy as np

    x, y, r, b = inner
    if vertical:
        mask = mask.T
        x, y, r, b = y, x, b, r
    center = (x + r) // 2
    top = (y + b - count * (step + gap) + gap) // 2 + shift
    if top < 1 or top + count * (step + gap) - gap >= len(mask):
        return []
    lines = []
    for i in range(count):
        pos = top + i * (step + gap)
        valid = mask[pos - 1 : pos + step + 1].all(axis=0)
        if not valid[center]:
            return []
        a, z = np.flatnonzero(~valid[:center]), np.flatnonzero(~valid[center:])
        left = int(a[-1]) + 1 if len(a) else 0
        right = int(z[0]) + center if len(z) else len(valid)
        if vertical and measured:
            if right - left < 3:
                return []
            lines.append((left + 1, pos, right - left - 2))
            continue
        half = min(center - left, right - center) - 1
        if half < 1:
            return []
        lines.append((center - half, pos, half * 2))
    return lines[::-1] if vertical else lines


def _break_lines(paragraph, measure, frame, step, gap, size, contour, prefer_columns=False):
    x, y, w, h = frame
    vertical = paragraph.vertical
    if vertical:
        x, y, w, h = y, x, h, w
    limit = min(len(paragraph.units) + 1, (h + gap) // (step + gap))
    if not limit:
        return None
    if not contour:
        result = paragraph.wrap(measure, [w] * limit, emergency=size == 7)
        if not result:
            return None
        score, rows = result
        top = y + (h - len(rows) * (step + gap) + gap) // 2
        bands = [(x, top + i * (step + gap), w) for i in range(len(rows))]
        return (score, rows, bands[::-1] if vertical else bands)
    mask, inner = contour
    best = None
    minimum = max(1, int(measure(0, len(paragraph.units)) // w))
    for count in range(minimum, min(limit, minimum + 8) + 1):
        if best and count >= best[0]:
            break
        offset = max(1, size // 4)
        for shift in (0, -offset, offset):
            bands = _bands(mask, inner, vertical, step, gap, count, shift, measured=paragraph.measured)
            if not bands:
                continue
            # A vertical paragraph has one shared head. Reserve it while
            # solving the breaks, before picking the best layout.
            if vertical and paragraph.measured:
                head = max(a for a, _, _ in bands)
                widths = [a + span - head for a, _, span in bands]
            else:
                widths = [span for _, _, span in bands]
            result = paragraph.wrap(measure, widths, exact=True, emergency=size == 7)
            if result:
                score, rows = result
                score += abs(shift) / size
                if prefer_columns and count == 1:
                    score += 2.2
                if not best or score < best[0]:
                    best = (score, rows, bands)
    return best


def _vertical_glyph(path, font, unit, chunk, japanese):
    display = chunk if unit.pair else chunk.translate(_VERTICAL)
    if display != chunk and any(_missing(path, c) for c in display):
        display = chunk
    left, t, r, b = font.getbbox(display)
    turn = unit.turn or (display in "ー―—…‥" and r - left > 2 * (b - t))
    punct = display in "、。，︐︒︑" and (japanese or chunk in "、。，")
    return display, font, turn, punct


def _metrics(paragraph, path, size, japanese):
    font = _font(path, size)
    units, text = paragraph.units, paragraph.text
    advances = [0]
    glyphs = []
    step = size
    top, bottom = font.getmetrics()[0], 0
    for unit in units:
        chunk = text[unit.start : unit.end].replace("\t", " ")
        if chunk.startswith(("\r", "\n")):
            glyphs.append(None)
            advances.append(advances[-1])
            continue
        if paragraph.vertical:
            display, face, rotate, punct = _vertical_glyph(path, font, unit, chunk, japanese)
            if unit.pair:
                while face.size > 4 and face.getlength(display) > size:
                    face = _font(path, face.size - 1)
            left, t, r, b = face.getbbox(display)
            glyphs.append((display, face, rotate, punct))
            step = max(step, b - t if rotate else r - left)
            length = max(size, r - left if rotate else b - t)
            if punct:
                visible = face.getmask(display, mode="L").getbbox()
                if visible:
                    length = max((size + 1) // 2, visible[3] - visible[1] + size // 5)
        else:
            _, t, _, b = font.getbbox(chunk)
            if b > t:
                top, bottom = min(top, t), max(bottom, b)
            length = font.getlength(chunk)
        advances.append(advances[-1] + length)
    if not paragraph.vertical:
        step = max(size, bottom - top)

    def measure(a, b):
        return advances[b] - advances[a]

    return step, measure, glyphs, (step - bottom - top) // 2


def _draw(paragraph, path, size, bounds, metrics, plan):
    step, measure, glyphs, baseline = metrics
    _, rows, bands = plan
    alpha = Image.new("L", bounds)
    lines = []
    units, text = paragraph.units, paragraph.text
    tallest = max(measure(a, b) for a, b in rows)
    if paragraph.vertical:
        center = sum(2 * start + span for start, _, span in bands) // (2 * len(bands))
        last = min(y + w - measure(a, b) for (a, b), (y, _, w) in zip(rows, bands, strict=True))
        start_y = max(min(last, center - tallest // 2), max(y for y, _, _ in bands))
        if any(start_y + measure(a, b) > y + w for (a, b), (y, _, w) in zip(rows, bands, strict=True)):
            return None
    for (a, b), (along, cross, space) in zip(rows, bands, strict=True):
        if a == b:
            continue
        start, end = units[a].start, units[b - 1].end
        if paragraph.vertical:
            x, y = cross, start_y
            strip = Image.new("L", (step, int(measure(a, b))))
            for j in range(a, b):
                chunk, font, rotate, punct = glyphs[j]
                left, t, r, bot = font.getbbox(chunk)
                if r == left or bot == t:
                    continue
                glyph = Image.new("L", (r - left, bot - t))
                ImageDraw.Draw(glyph).text((-left, -t), chunk, fill=255, font=font)
                if rotate:
                    glyph = glyph.transpose(Image.Transpose.ROTATE_270)
                # Font bearings may include the full baseline below a short
                # horizontal stroke. Centre the painted glyph in its cell.
                visible = glyph.getbbox() if paragraph.measured or punct else None
                if visible:
                    glyph = glyph.crop(visible)
                height = int(measure(j, j + 1))
                if glyph.height > height or glyph.width > step:
                    return None
                dx, dy = (step - glyph.width) // 2, (height - glyph.height) // 2
                if punct:
                    dx, dy = max(0, step - glyph.width - size // 10), min(size // 10, height - glyph.height)
                strip.paste(glyph, (dx, int(measure(a, j)) + dy))
        else:
            chunk = text[start:end].replace("\t", " ")
            font = _font(path, size)
            left, t, r, bot = font.getbbox(chunk)
            if r - left > space or t + baseline < 0 or bot + baseline > step:
                return None
            if paragraph.align_left and space >= tallest:
                x = along + (space - max(r - left, round(tallest))) // 2
            else:
                x = along + (space - r + left) // 2
            y = cross
            strip = Image.new("L", (r - left, step))
            ImageDraw.Draw(strip).text((-left, baseline), chunk, fill=255, font=font)
        if not (0 <= x <= bounds[0] - strip.width and 0 <= y <= bounds[1] - strip.height):
            return None
        box = strip.getbbox()
        if box:
            alpha.paste(strip, (x, y))
            lines.append(
                {
                    "start": start,
                    "end": end,
                    "origin": (x, y),
                    "ink": (x + box[0], y + box[1], x + box[2], y + box[3]),
                }
            )
    if not lines:
        raise DomainError("FONT_MISSING", "No visible glyphs", 422)
    alpha.info.update(
        font_size=size,
        direction="vertical" if paragraph.vertical else "horizontal",
        lines=lines,
        font=path.name,
        font_hash=_font_hash(path),
    )
    return alpha


def lettering(
    text: str,
    bounds: tuple[int, int],
    direction: str,
    preferred: int | None = None,
    *,
    spacing: int = 0,
    fixed=False,
    language="",
    protected=(),
    contour=None,
    source: SourceTypography | None = None,
    balance=False,
) -> Image.Image:
    w, h = bounds
    if fixed and not preferred:
        raise DomainError("FIXED_SIZE_OVERFLOW", "Specify a fixed size", 422)
    if not text.strip() or len(text) > 2048 or min(w, h) < 9 or w * h > 8_000_000:
        raise DomainError("TEXT_OVERFLOW", "Adjust the text or region", 422)
    vertical = direction == "vertical" or (
        direction == "auto" and h > w * 1.35 and any(east_asian_width(c) in "WF" for c in text)
    )
    path = _choose(text, bold=bool(source and source.bold))
    japanese = language.casefold() in {"ja", "ja-jp", "japanese", "日本語", "日语", "日語"} or bool(
        re.search(r"[ぁ-ヿ]", text)
    )
    paragraph = Paragraph(text, vertical, protected, measured=source is not None)
    balance = balance and not fixed and paragraph.cjk and len(text) <= 80 and not re.search(r"[\r\n]", text)
    source_gap = source.column_gap if source and vertical and contour else 0
    prefer_columns = balance and source_gap > 0 and paragraph.content[-1] >= 6
    inset = 1 if contour else max(1, min(w, h) // 24)
    frame = (inset, inset, w - 2 * inset, h - 2 * inset)
    low, high = preferred if fixed else 7, min(180, *frame[2:], preferred or 180)
    best = None

    def attempt(size):
        metrics = _metrics(paragraph, path, size, japanese)
        gap = max(1, (round(size * 0.20) if vertical else size // 8) + spacing)
        plan = _break_lines(paragraph, metrics[1], frame, metrics[0], gap, size, contour, prefer_columns)
        if plan and source_gap > 0.2 and not spacing and len(plan[1]) == 2:
            wider = round(size * min(0.45, source_gap))
            if wider > gap:
                alternative = _break_lines(
                    paragraph, metrics[1], frame, metrics[0], wider, size, contour, prefer_columns
                )
                if alternative and alternative[1] == plan[1]:
                    plan = alternative
        alpha = _draw(paragraph, path, size, bounds, metrics, plan) if plan else None
        return alpha, plan

    while low <= high:
        # Most short captions already fit at the requested cap.
        size = high if best is None and preferred and high == preferred else (low + high) // 2
        alpha, plan = attempt(size)
        if alpha:
            if best:
                best.close()
            best = alpha
            rows = plan[1]
            low = size + 1
        else:
            high = size - 1
    if not best:
        raise DomainError(
            "FIXED_SIZE_OVERFLOW" if fixed else "TEXT_OVERFLOW",
            "Translation cannot fit without clipping",
            422,
        )
    largest = best.info["font_size"]
    if balance and largest > 10:
        quality = paragraph.break_quality(rows)
        floor = max(10, largest * 9 // 10)
        for size in sorted({largest - 1, round(largest * 0.95), floor}, reverse=True):
            if quality == (0, 0):
                break
            if not floor <= size < largest:
                continue
            alpha, plan = attempt(size)
            if alpha:
                candidate = paragraph.break_quality(plan[1])
                if candidate < quality and not (prefer_columns and len(plan[1]) == 1):
                    best.close()
                    best, quality = alpha, candidate
                else:
                    alpha.close()
    best.info["fit_size"] = largest
    return best
