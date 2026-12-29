"""Fit complete paragraphs in manual boxes or safe balloon bands."""

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unicodedata import east_asian_width

from PIL import Image, ImageDraw, ImageFont

from .chinese import KANA as _KANA
from .errors import DomainError
from .lettering_style import preferred_fonts
from .linebreak import ELLIPSES, Paragraph

_VERTICAL = str.maketrans(
    "，。、！？：；（）「」『』…—《》〈〉【】", "︐︒︑︕︖︓︔︵︶﹁﹂﹃﹄︙︱︽︾︿﹀︻︼"
)
_NARROW_MARKS = str.maketrans("！？", "!?")
_WAVES = {"～", "〜", "~"}
_YAHEI = {"msyh.ttc", "msyhbd.ttc", "msyhl.ttc"}
_MARK_INSET = 0.16
_COLUMN_AIR = 0.45
_BOLD_FACES = {
    "msyh.ttc": "msyhbd.ttc",
    "YuGothM.ttc": "YuGothB.ttc",
    "NotoSansCJK-Regular.ttc": "NotoSansCJK-Bold.ttc",
    "malgun.ttf": "malgunbd.ttf",
}


@dataclass(frozen=True, slots=True)
class SourceTypography:
    size: int | None
    bold: bool
    column_gap: float
    handwritten: bool = False
    weight: float | None = None
    emphasis: bool | None = None
    columns: tuple[int, ...] = ()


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


def _choose(text: str, *, bold=False, style="", bundled=False):
    chars = {c for c in text if not c.isspace()}
    choices = _fonts()
    override = os.environ.get("AINIEE_MANGA_FONT")
    if not override and _KANA.search(text):
        choices = sorted(choices, key=lambda p: p.name not in {"YuGothM.ttc", "msgothic.ttc"})
    if bold and not override:
        weighted = []
        for path in choices:
            variant = _BOLD_FACES.get(path.name)
            if variant and path.with_name(variant).is_file():
                weighted.append(path.with_name(variant))
            weighted.append(path)
        choices = weighted
    if override and Path(override).is_file():
        choices = [Path(override), *choices]
    elif style or bundled:
        choices = [*preferred_fonts(style, bundled), *choices]
    for path in dict.fromkeys(choices):
        try:
            if not any(_missing(path, c) for c in chars):
                return path
        except (OSError, ValueError):
            continue
    raise DomainError("FONT_MISSING", "No local font covers this text", 422)


def _bands(mask, inner, vertical, step, gap, count, shift, *, full_span):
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
        if full_span:
            if right - left < 3:
                return []
            lines.append((left + 1, pos, right - left - 2))
            continue
        half = min(center - left, right - center) - 1
        if half < 1:
            return []
        lines.append((center - half, pos, half * 2))
    return lines[::-1] if vertical else lines


def _column_head(rows, bands, measure):
    """Centre the longest column while keeping a shared head inside every band."""
    lengths = [measure(a, b) for a, b in rows]
    first = max(y for y, _, _ in bands)
    last = min(y + span - length for (y, _, span), length in zip(bands, lengths, strict=True))
    middle = sum(2 * y + span for y, _, span in bands) // (2 * len(bands))
    ideal = middle - max(lengths) // 2
    head = max(first, min(last, ideal))
    return head, min(head - first, last - head), abs(head - ideal)


def _column_widths(bands):
    head = max(a for a, _, _ in bands)
    return [a + span - head for a, _, span in bands]


def _break_lines(paragraph, measure, frame, step, gap, size, contour, prefer_columns=False, *, expand=False):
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
    dialogue = vertical and paragraph.dialogue and paragraph.measured
    full_span = (vertical and paragraph.measured) or expand
    best = None
    minimum = max(1, int(measure(0, len(paragraph.units)) // w))
    for count in range(minimum, min(limit, minimum + 8) + 1):
        if best and count >= best[0]:
            break
        offset = max(1, size // 4)
        shifts = (0, -offset, offset, -2 * offset, 2 * offset) if dialogue or expand else (0, -offset, offset)
        for shift in shifts:
            bands = _bands(mask, inner, vertical, step, gap, count, shift, full_span=full_span)
            if not bands:
                continue
            # A vertical paragraph has one shared head. Reserve it while
            # solving the breaks, before picking the best layout.
            if vertical and full_span:
                widths = _column_widths(bands)
            else:
                widths = [span for _, _, span in bands]
            result = paragraph.wrap(measure, widths, exact=True, emergency=size == 7)
            if result:
                score, rows = result
                score += abs(shift) / size
                if dialogue:
                    _, air, drift = _column_head(rows, bands, measure)
                    score += 3 * max(0, _COLUMN_AIR - air / size) + drift / size
                if prefer_columns and count == 1:
                    score += 1.2 if dialogue else 2.2
                score += paragraph.flow_cost(rows)
                if not best or score < best[0]:
                    best = (score, rows, bands)
    return best


@lru_cache(maxsize=64)
def _comma_face(path, size):
    """Use a distinct comma head and tail in place of YaHei's slash-shaped glyph."""
    for name in ("NotoSansSC-VF.ttf", "simhei.ttf", "simsun.ttc"):
        candidate = path.with_name(name)
        try:
            if not candidate.is_file() or _missing(candidate, "，"):
                continue
            font = ImageFont.truetype(str(candidate), size)
            if name == "NotoSansSC-VF.ttf":
                font.set_variation_by_axes([700 if path.name == "msyhbd.ttc" else 400])
            return font
        except (OSError, ValueError, AttributeError):
            continue
    return None


def _vertical_glyph(path, font, unit, chunk, japanese, chinese):
    display = chunk if unit.combined else chunk.translate(_VERTICAL)
    if chunk in _WAVES and (chinese or japanese):
        # The font's horizontal wave keeps its shape when rotated. An em dash
        # or a wavy underline would change the character and its bearings.
        return chunk, font, True, False
    if chinese and chunk in ELLIPSES:
        if not _missing(path, "︙"):
            return "︙", font, False, False
        return "…" if not _missing(path, "…") else chunk, font, True, False
    if chinese and chunk == "⋯":
        return chunk, font, True, False
    if chinese and unit.combined:
        display = chunk.translate(_NARROW_MARKS)
    elif chinese and chunk in ("!", "?"):
        display = ("！" if chunk == "!" else "？").translate(_VERTICAL)
    if chinese and chunk in ("，", "︐") and path.name in _YAHEI and not os.environ.get("AINIEE_MANGA_FONT"):
        comma = _comma_face(path, round(font.size * 0.88))
        if comma:
            return "，", comma, False, True
    if display != chunk and any(_missing(path, c) for c in display):
        display = chunk
    left, t, r, b = font.getbbox(display)
    turn = unit.turn or (display in "ー―—…‥" and r - left > 2 * (b - t))
    punct = display in "、。，︐︒︑" and (japanese or chinese or chunk in "、。，")
    return display, font, turn, punct


def _vertical_spacing(face, display, punct, advance, paragraph, size):
    """Return cell advance and removable space at the head and foot of a column."""
    if paragraph.dialogue and display and all(c in "!?！？︕︖" for c in display):
        visible = face.getmask(display, mode="L").getbbox()
        if visible:
            ink = visible[3] - visible[1]
            advance = max(round(size * 0.82), ink + 2 * max(1, round(size * 0.06)))
        return advance, 0, 0
    if punct or (paragraph.dialogue and display in "︵﹁﹃︽︿︻︶﹂﹄︾﹀︼"):
        visible = face.getmask(display, mode="L").getbbox()
        if visible:
            ink = visible[3] - visible[1]
            if not paragraph.chinese:
                return max((size + 1) // 2, ink + size // 5), 0, 0
            compact = max((size + 1) // 2, ink + round(size * _MARK_INSET))
            if punct:
                if paragraph.dialogue:
                    advance = max(compact + max(1, round(size * 0.05)), round(size * 0.58))
                else:
                    advance = max(compact, round(size * 0.82))
            trim = max(0, advance - compact)
            return (advance, trim, 0) if display in "︵﹁﹃︽︿︻" else (advance, 0, trim)
    return advance, 0, 0


def _metrics(paragraph, path, size, japanese):
    font = _font(path, size)
    # Preserve the em advance, including at zero tracking. Full-bleed YaHei
    # glyphs need a small bearing at the head and foot of each upright cell.
    body = font
    if paragraph.vertical and paragraph.chinese and path.name in _YAHEI:
        body = _font(path, round(size * 0.93))
    units, text = paragraph.units, paragraph.text
    advances = [0]
    trims = [0] * (len(units) + 1)
    heads = [0] * (len(units) + 1)
    glyphs = []
    step = size
    top, bottom = font.getmetrics()[0], 0
    for index, unit in enumerate(units):
        chunk = text[unit.start : unit.end].replace("\t", " ")
        if chunk.startswith(("\r", "\n")):
            glyphs.append(None)
            advances.append(advances[-1])
            continue
        if paragraph.vertical:
            display = paragraph.display[unit.start : unit.end]
            if display != chunk and len(display) == 1 and chunk != " " and not _missing(path, display):
                chunk = display
            if paragraph.dialogue and chunk == "," and not _missing(path, "，"):
                before, after = text[unit.start - 1 : unit.start], text[unit.end : unit.end + 1]
                if not (before.isdigit() and after.isdigit()):
                    chunk = "，"
            upright = body if chunk.isalpha() and east_asian_width(chunk[0]) in "WF" else font
            display, face, rotate, punct = _vertical_glyph(
                path, upright, unit, chunk, japanese, paragraph.chinese
            )
            if unit.combined:
                while face.size > 4 and face.getlength(display) > size:
                    face = _font(path, face.size - 1)
            left, t, r, b = face.getbbox(display)
            glyphs.append((display, face, rotate, punct))
            step = max(step, b - t if rotate else r - left)
            length = max(size, r - left if rotate else b - t)
            length, heads[index], trims[index + 1] = _vertical_spacing(
                face, display, punct, length, paragraph, size
            )
        else:
            _, t, _, b = font.getbbox(chunk)
            if b > t:
                top, bottom = min(top, t), max(bottom, b)
            length = font.getlength(chunk)
        if index + 1 in paragraph.cues:
            length = max(1, round(size * 0.24))
            glyphs[-1] = None
            heads[index] = 0
        if index + 1 in paragraph.hidden:
            trims[index + 1] = length
        advances.append(advances[-1] + length)
    if not paragraph.vertical:
        step = max(size, bottom - top)

    def measure(a, b):
        return advances[b] - advances[a] - (heads[a] + trims[b] if b > a else 0)

    return step, measure, glyphs, (step - bottom - top) // 2, advances, heads


def _draw(paragraph, path, size, bounds, metrics, plan):
    step, measure, glyphs, baseline, advances, heads = metrics
    _, rows, bands = plan
    alpha = Image.new("L", bounds)
    lines = []
    units, text = paragraph.units, paragraph.text
    if paragraph.vertical:
        start_y, air, _ = _column_head(rows, bands, measure)
        if air < 0:
            return None
    else:
        tallest = max(measure(a, b) for a, b in rows)
    for (a, b), (along, cross, space) in zip(rows, bands, strict=True):
        if a == b:
            continue
        start, end = units[a].start, units[b - 1].end
        visible_end = units[b - 1].start if b in paragraph.hidden else end
        if paragraph.vertical:
            x, y = cross, start_y
            strip = Image.new("L", (step, int(measure(a, b))))
            for j in range(a, b - int(b in paragraph.hidden)):
                if j + 1 in paragraph.cues:
                    continue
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
                visible = glyph.getbbox() if paragraph.measured or paragraph.chinese or punct else None
                if visible:
                    glyph = glyph.crop(visible)
                offset = advances[j] - advances[a] - (heads[a] if j > a else 0)
                end_y = min(strip.height, advances[j + 1] - advances[a] - heads[a])
                height = end_y - offset
                if glyph.height > height or glyph.width > step:
                    return None
                dx, dy = (step - glyph.width) // 2, (height - glyph.height) // 2
                if punct:
                    inset = round(size * _MARK_INSET) if paragraph.chinese else size // 10
                    dx, dy = max(0, step - glyph.width - inset), min(inset, height - glyph.height)
                strip.paste(glyph, (dx, offset + dy))
        else:
            chunk = text[start:visible_end].replace("\t", " ")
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
            if paragraph.chinese and not paragraph.vertical and not paragraph.align_left:
                # A full-width closing mark often leaves half a cell of blank
                # space. Centre on ink without leaving the fitted band.
                centered = along + (space - box[0] - box[2]) // 2
                x = max(along, min(centered, along + space - strip.width))
            alpha.paste(strip, (x, y))
            lines.append(
                {
                    "start": start,
                    "end": end,
                    **({"display_end": visible_end} if visible_end != end else {}),
                    **(
                        {"skip": [units[i - 1].start for i in sorted(paragraph.cues) if a < i < b]}
                        if any(a < i < b for i in paragraph.cues)
                        else {}
                    ),
                    "origin": (x, y),
                    "ink": (x + box[0], y + box[1], x + box[2], y + box[3]),
                }
            )
    if not lines:
        raise DomainError("FONT_MISSING", "No visible glyphs", 422)
    alpha.info.update(
        font_size=size,
        auto_dialogue=paragraph.dialogue,
        direction="vertical" if paragraph.vertical else "horizontal",
        lines=lines,
        font=path.name,
        font_hash=_font_hash(path),
    )
    return alpha


def _column_offset(mask, lines, box, size):
    """Slide intact columns together. Prefer the body's central axis over a balloon tail."""
    import cv2
    import numpy as np

    left, top, right, bottom = box
    height, width = mask.shape
    mid_x, mid_y = (left + right) // 2, (top + bottom) // 2
    side = min(size, width // 4)
    rise = min(size, height // 4)
    xs = np.arange(
        max(1 - left, -side, -min(line["origin"][0] for line in lines)), min(width - right, side + 1)
    )
    ys = np.arange(
        max(1 - top, -rise, -min(line["origin"][1] for line in lines)), min(height - bottom, rise + 1)
    )
    if not xs.size or not ys.size:
        return 0, 0

    def axis(valid, middle):
        before = np.flatnonzero(~valid[:middle])
        after = np.flatnonzero(~valid[middle:])
        lo = int(before[-1]) + 1 if before.size else 0
        hi = int(after[0]) + middle if after.size else len(valid)
        return (lo + hi) / 2 if lo < middle < hi else middle

    half = max(1, size // 2)
    middle = mask[max(0, mid_y - half) : mid_y + half].all(axis=0)
    target_x = axis(middle, mid_x)
    # Measure the middle of the outline across a glyph-wide band at each
    # possible horizontal position, independently of the outer columns.
    mask = (mask != 0).astype(np.uint8)
    strip = cv2.erode(mask, np.ones((1, 2 * half + 1), np.uint8))
    targets = np.array([axis(strip[:, mid_x + dx] != 0, mid_y) for dx in xs])
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    clearance = np.full((len(ys), len(xs)), size, np.float32)
    for line in lines:
        x, y, r, b = line["ink"]
        # A rectangular minimum checks all offsets at once, including notches
        # and interior artwork that an outline alone cannot exclude.
        area = distance[y + ys[0] : b + ys[-1], x + xs[0] : r + xs[-1]]
        room = cv2.erode(area, np.ones((b - y, r - x), np.uint8), anchor=(0, 0))
        np.minimum(clearance, room[: len(ys), : len(xs)], out=clearance)
    dx = (left + right) / 2 + xs - target_x
    dy = (top + bottom) / 2 + ys[:, None] - targets
    # Where the normal margin cannot fit, stay within half a pixel of the
    # best available clearance. Otherwise prioritize centring the block.
    minimum = max(2, min(_COLUMN_AIR * size, clearance.max() - 0.5))
    score = dx**2 + dy**2
    score[clearance < minimum] = np.inf
    row, col = np.unravel_index(score.argmin(), score.shape)
    return (int(xs[col]), int(ys[row])) if np.isfinite(score[row, col]) else (0, 0)


def move_ink(alpha, dx, dy):
    """Translate a prevalidated glyph layer and its measured editor coordinates together."""
    bounds = alpha.getbbox()
    with alpha.crop(bounds) as ink:
        alpha.paste(0, bounds)
        alpha.paste(ink, (bounds[0] + dx, bounds[1] + dy))
    for line in alpha.info["lines"]:
        x, y = line["origin"]
        a, t, r, b = line["ink"]
        line.update(origin=(x + dx, y + dy), ink=(a + dx, t + dy, r + dx, b + dy))


def _center_ink(alpha, mask, *, columns=False):
    """Move the ink and editor hit boxes together, keeping all chosen breaks."""
    import numpy as np

    left, top, right, bottom = alpha.getbbox()
    limit = round(alpha.info["font_size"] * 0.4)

    def offset(axis, midpoint):
        profile = np.count_nonzero(mask, axis=axis)
        center = np.average(np.arange(len(profile)), weights=profile) + 0.5
        return max(-limit, min(limit, round(center - midpoint)))

    lines = alpha.info["lines"]
    if columns:
        dx, dy = _column_offset(mask, lines, (left, top, right, bottom), alpha.info["font_size"])
    else:
        dx = offset(0, (left + right) / 2)
        dy = offset(1, (top + bottom) / 2)
    while dx or dy:
        for line in lines:
            x, y = line["origin"]
            a, t, r, b = line["ink"]
            if min(x + dx, y + dy, a + dx - 1, t + dy - 1) < 0:
                break
            if r + dx >= alpha.width or b + dy >= alpha.height:
                break
            if not mask[t + dy - 1 : b + dy + 1, a + dx - 1 : r + dx + 1].all():
                break
        else:
            move_ink(alpha, dx, dy)
            return
        dx, dy = int(dx / 2), int(dy / 2)


def _balance_pair(paragraph, path, bounds, plan, best):
    """Refine the chosen pair only after sizing so one break cannot change the page median."""
    size = best.info["font_size"]
    _, rows, bands = plan
    metrics = _metrics(paragraph, path, size, False)
    balanced = paragraph.wrap(metrics[1], _column_widths(bands), exact=True, selected_pair=True)
    if (
        not balanced
        or rows == balanced[1]
        or paragraph.break_quality(balanced[1]) > paragraph.break_quality(rows)
    ):
        return best
    if _column_head(balanced[1], bands, metrics[1])[1] < 0.18 * size:
        return best
    result = _draw(paragraph, path, size, bounds, metrics, (*balanced, bands))
    if result is None:
        return best
    best.close()
    return result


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
    source_text: str | None = None,
    balance=False,
    face_style="",
    punctuation="original",
    bundled=False,
) -> Image.Image:
    w, h = bounds
    if fixed and not preferred:
        raise DomainError("FIXED_SIZE_OVERFLOW", "Specify a fixed size", 422)
    if not text.strip() or len(text) > 2048 or min(w, h) < 9 or w * h > 8_000_000:
        raise DomainError("TEXT_OVERFLOW", "Adjust the text or region", 422)
    vertical = direction == "vertical" or (
        direction == "auto" and h > w * 1.35 and any(east_asian_width(c) in "WF" for c in text)
    )
    japanese = language.casefold() in {"ja", "ja-jp", "japanese", "日本語", "日语", "日語"} or bool(
        _KANA.search(text)
    )
    zh_target = language.casefold().replace("_", "-").split("-")[0] in {
        "zh",
        "chinese",
        "traditional chinese",
        "中文",
        "简体中文",
        "繁體中文",
    }
    chinese = (
        not japanese
        and not re.search(r"[가-힣]", text)
        and (bool(re.search(r"[㐀-鿿]", text)) or (zh_target and not any(c.isalpha() for c in text)))
    )
    paragraph = Paragraph(
        text,
        vertical,
        protected,
        measured=source is not None,
        chinese=chinese,
        punctuation=punctuation,
        source_text=source_text if balance and not fixed and len(text) <= 320 else None,
        columns=source.columns if source and contour else (),
    )
    style = face_style if paragraph.chinese else ""
    path = _choose(
        text,
        bold=style == "emphasis"
        or bool(source and source.bold and (not style or source.emphasis is not False)),
        style=style,
        bundled=bundled and chinese,
    )
    balance = balance and not fixed and paragraph.cjk and len(text) <= 80 and not re.search(r"[\r\n]", text)
    source_gap = source.column_gap if source and vertical and contour else 0
    prefer_columns = balance and source_gap > 0 and paragraph.content[-1] >= (7 if paragraph.dialogue else 6)
    inset = 1 if contour else max(1, min(w, h) // 24)
    frame = (inset, inset, w - 2 * inset, h - 2 * inset)
    low, high = preferred if fixed else 7, min(180, *frame[2:], preferred or 180)
    best = None

    def attempt(size):
        metrics = _metrics(paragraph, path, size, japanese)
        leading = round(size * 0.20) if vertical else size // 8
        if paragraph.chinese:
            leading = round(size * 1.20) - metrics[0]
        gap = max(1, leading + spacing)
        plan = _break_lines(paragraph, metrics[1], frame, metrics[0], gap, size, contour, prefer_columns)
        # Adapted from Amster-Ilvil/Folirina, ocr_review_lettering.py (MIT, see LICENSE.Folirina).
        # Try each band's full safe span before shrinking. Measured columns already use it.
        if not plan and contour and paragraph.dialogue and not (vertical and paragraph.measured):
            plan = _break_lines(paragraph, metrics[1], frame, metrics[0], gap, size, contour, expand=True)
        if plan and source_gap > 0.2 and not spacing and len(plan[1]) == 2:
            wider = round(size * min(0.32 if paragraph.dialogue else 0.45, source_gap))
            if wider > gap:
                alternative = _break_lines(
                    paragraph, metrics[1], frame, metrics[0], wider, size, contour, prefer_columns
                )
                if (
                    alternative
                    and alternative[1] == plan[1]
                    and (not paragraph.dialogue or alternative[0] <= plan[0] + 0.2)
                ):
                    plan = alternative
        alpha = _draw(paragraph, path, size, bounds, metrics, plan) if plan else None
        quality = None
        if alpha and balance:
            tight = False
            if contour and vertical and paragraph.dialogue and paragraph.measured:
                _, air, drift = _column_head(plan[1], plan[2], metrics[1])
                tight = air < size * 0.18 or drift > size * 0.25
            quality = (*paragraph.break_quality(plan[1]), tight)
        return alpha, plan, quality

    while low <= high:
        # Most short captions already fit at the requested cap.
        size = high if best is None and preferred and high == preferred else (low + high) // 2
        alpha, plan, candidate = attempt(size)
        if alpha:
            if best:
                best.close()
            best, chosen = alpha, plan
            quality = candidate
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
        floor = max(10, largest * 9 // 10)
        for size in sorted({largest - 1, round(largest * 0.95), floor}, reverse=True):
            if not any(quality):
                break
            if not floor <= size < largest:
                continue
            alpha, plan, candidate = attempt(size)
            if alpha:
                improves = candidate < quality and (candidate[:-1] < quality[:-1] or size >= largest * 0.94)
                if improves and not (prefer_columns and len(plan[1]) == 1):
                    best.close()
                    best, quality, chosen = alpha, candidate, plan
                else:
                    alpha.close()
    if (
        balance
        and contour
        and vertical
        and paragraph.dialogue
        and len(chosen[1]) == 2
        and 9 <= paragraph.content[-1] <= 16
        and not paragraph.pauses
    ):
        best = _balance_pair(paragraph, path, bounds, chosen, best)
    best.info["fit_size"] = largest
    if balance and paragraph.chinese and contour and not paragraph.align_left:
        _center_ink(best, contour[0], columns=vertical and paragraph.dialogue)
    return best
