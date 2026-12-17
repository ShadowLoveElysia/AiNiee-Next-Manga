"""Fit a complete translation inside its editable rectangle without truncating text."""

import os
import re
from functools import lru_cache
from pathlib import Path
from unicodedata import east_asian_width

from PIL import Image, ImageDraw, ImageFont

from .errors import DomainError

_CLOSING = frozenset("，。、？！：；…）》」』】”’!?.:;,)]}")
_OPENING = frozenset("（《「『【“‘([{")
_VERTICAL = str.maketrans("，。、！？：；（）「」『』…—", "︐︒︑︕︖︓︔︵︶﹁﹂﹃﹄︙︱")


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


@lru_cache(maxsize=8192)
def _missing(path: Path, char: str) -> bool:
    font = _font(path, 24)
    return bytes(font.getmask(char)) == bytes(font.getmask("\U0010ffff"))


def _choose(text: str):
    chars = {c for c in text if not c.isspace()}
    choices = _fonts()
    if not os.environ.get("AINIEE_MANGA_FONT") and re.search(r"[ぁ-ヿ]", text):
        choices = sorted(choices, key=lambda p: p.name not in {"YuGothM.ttc", "msgothic.ttc"})
    for path in choices:
        try:
            if not any(_missing(path, c) for c in chars):
                return path
        except (OSError, ValueError):
            continue
    raise DomainError("FONT_MISSING", "No local font covers this text", 422)


def _horizontal(text, font, width):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for token in re.findall(r"[a-zA-Z0-9]+(?:['’.-][a-zA-Z0-9]+)*[.,!:;?…—]*|.", paragraph):
            if not line and token.isspace():
                continue
            if font.getlength(token) > width:
                if font.size > 7 or len(token) < 2:
                    return None
                if line.strip():
                    lines.append(line.rstrip())
                line = ""
                for char in token:
                    if font.getlength(line + char) > width:
                        if not line:
                            return None
                        lines.append(line)
                        line = ""
                    line += char
                continue
            if font.getlength(line + token) > width:
                split = len(line)
                if token in _CLOSING or line[-1:] in _OPENING:
                    split -= 1
                if split < 1:
                    return None
                lines.append(line[:split].rstrip())
                line = line[split:] + token.lstrip()
            else:
                line += token
        lines.append(line.rstrip())
    return lines


def _balanced(lines, font, width):
    # Move whole words only when both neighbouring lines become more even.
    for index in range(len(lines) - 1, 0, -1):
        while " " in lines[index - 1]:
            prev, last = lines[index - 1].rsplit(" ", 1)
            merged = last + " " + lines[index]
            if font.getlength(merged) > width or not prev:
                break
            if abs(font.getlength(prev) - font.getlength(merged)) >= abs(
                font.getlength(lines[index - 1]) - font.getlength(lines[index])
            ):
                break
            lines[index - 1], lines[index] = prev, merged
    return lines


def _runs(text, font, size, width, height, vertical, spacing=0):
    gap = max(1, (round(size * 0.20) if vertical else size // 8) + spacing)
    if vertical:
        glyphs = [font.getbbox(c) for c in set(text) if c != "\n"]
        advance = max(size, max(max(r - left, b - t) for left, t, r, b in glyphs))
        count = height // advance
        if not count:
            return None
        columns = []
        for part in text.split("\n"):
            while part:
                remaining = (len(part) + count - 1) // count
                n = (len(part) + remaining - 1) // remaining
                while (
                    n > 0
                    and n < len(part)
                    and (
                        part[n] in _CLOSING
                        or part[n] in "︐︒︑︕︖︓︔︶﹂﹄"
                        or part[n - 1] in _OPENING
                        or part[n - 1] in "︵﹁﹃"
                    )
                ):
                    n -= 1
                if n == 0:
                    return None
                columns.append(part[:n])
                part = part[n:]
        total = len(columns) * (advance + gap) - gap
        if total > width:
            return None
        return [
            (
                c,
                (width - total) // 2 + (len(columns) - 1 - i) * (advance + gap),
                (height - len(column) * advance) // 2 + j * advance,
                advance,
                advance,
            )
            for i, column in enumerate(columns)
            for j, c in enumerate(column)
        ]
    lines = _horizontal(text, font, width)
    if not lines:
        return None
    if "\n" not in text and " " in text and len(text) <= 320:
        lines = _balanced(lines, font, width)
    boxes = [font.getbbox(line) for line in lines]
    line_height = max(size, max(b - t for _, t, _, b in boxes))
    total = len(lines) * (line_height + gap) - gap
    if total > height or any(r - left > width for left, _, r, _ in boxes):
        return None
    return [
        (line, 0, (height - total) // 2 + i * (line_height + gap), width, line_height)
        for i, line in enumerate(lines)
    ]


def lettering(
    text: str, bounds: tuple[int, int], direction: str, preferred: int | None = None, *, spacing: int = 0
) -> Image.Image:
    text = text.strip().replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    w, h = bounds
    if not text or len(text) > 2048 or min(w, h) < 9 or w * h > 8_000_000:
        raise DomainError("TEXT_OVERFLOW", "Adjust the text or region", 422)
    vertical = direction == "vertical" or (
        direction == "auto" and h > w * 1.35 and any(east_asian_width(c) in "WF" for c in text)
    )
    path = _choose(text)
    if vertical:
        text = "".join(v if not _missing(path, v) else c for c in text for v in [c.translate(_VERTICAL)])
    inset = max(1, min(w, h) // 24)
    width, height = w - 2 * inset, h - 2 * inset
    low, high = 7, min(180, width, height, preferred or 180)
    best = None
    while low <= high:
        size = (low + high) // 2
        font = _font(path, size)
        runs = _runs(text, font, size, width, height, vertical, spacing)
        if runs and all(
            (box := font.getbbox(s))[2] - box[0] <= cw and box[3] - box[1] <= ch for s, _, _, cw, ch in runs
        ):
            best = (font, runs)
            low = size + 1
        else:
            high = size - 1
    if not best:
        raise DomainError("TEXT_OVERFLOW", "Translation cannot fit without clipping", 422)
    font, runs = best
    alpha = Image.new("L", bounds)
    draw = ImageDraw.Draw(alpha)
    for chunk, x, y, cw, ch in runs:
        left, t, r, b = font.getbbox(chunk)
        if r - left > cw or b - t > ch:
            raise DomainError("TEXT_OVERFLOW", "Glyph exceeds region", 422)
        px, py = inset + x + (cw - r + left) // 2, inset + y + (ch - b + t) // 2
        if px < 0 or py < 0 or px + r - left > w or py + b - t > h:
            raise DomainError("TEXT_OVERFLOW", "Glyph would be clipped", 422)
        if vertical and chunk in "、。，︐︒︑":
            px = inset + x + cw - (r - left) - max(0, size // 10)
            py = inset + y + size // 10
        if vertical and chunk in "ー―—…‥" and r - left > 2 * (b - t):
            glyph = Image.new("L", (r - left, b - t))
            ImageDraw.Draw(glyph).text((-left, -t), chunk, fill=255, font=font)
            rotated = glyph.transpose(Image.Transpose.ROTATE_270)
            alpha.paste(
                rotated, (inset + x + (cw - rotated.width) // 2, inset + y + (ch - rotated.height) // 2)
            )
        else:
            draw.text((px - left, py - t), chunk, fill=255, font=font)
    if not alpha.getbbox():
        raise DomainError("FONT_MISSING", "No visible glyphs", 422)
    alpha.info.update(font_size=font.size, direction="vertical" if vertical else "horizontal")
    return alpha
