"""Bounded local checks for text that is easy to lose between detection and translation."""

import re
from collections import Counter

from PIL import Image, ImageOps

from .errors import DomainError
from . import highres, local_ocr
from .margins import peripheral
from .models import Observation

_BULLETS = "・·●•▪"
_LIST_PREFIX = re.compile(r"^[・·●•▪][㐀-鿿](?:入り|風|味|付き|添え|仕立て)")
_JAPANESE = {"ja", "ja-jp", "japanese", "日本語", "日語", "日语"}


def _bullet_offset(crop):
    """Find a small leading dot separated by white space from the first glyph."""
    import numpy as np

    h = crop.height
    mask = np.asarray(crop.convert("L"))[:, : 2 * h] < 155
    starts = np.flatnonzero(mask.any(axis=0))
    breaks = np.flatnonzero(np.diff(starts) >= max(3, h // 6))
    if not len(breaks):
        return None
    last = int(starts[breaks[0]])
    ys = np.flatnonzero(mask[:, : last + 1].any(axis=1))
    if last >= h // 2 or len(ys) > h * 0.35 or not 0.22 * h < ys.mean() < 0.8 * h:
        return None
    return max(last + 1, int(starts[breaks[0] + 1]) - max(2, h // 7))


def _ingredient(crop, start, text, read_crop):
    """Require a second recognizer to agree at both character and phrase scales."""
    h = crop.height
    if not _LIST_PREFIX.match(text) or not 14 <= h <= 76:
        return text
    with crop.crop((start, 0, crop.width, h)) as body:
        with ImageOps.expand(
            body.resize((body.width * 2, h * 2), Image.Resampling.LANCZOS), 8, "white"
        ) as large:
            alternate = read_crop(large).strip()
        if len(alternate) < 3 or alternate[0] == text[1] or alternate[1:] != text[2:]:
            return text
        choices = []
        for width in (h, round(2.5 * h)):
            with body.crop((0, 0, min(width, body.width), h)) as segment:
                big = segment.resize((segment.width * 3, h * 3), Image.Resampling.LANCZOS)
                with ImageOps.expand(big, 12, "white") as padded:
                    value, confidence = local_ocr.read_token(padded)
            if not value or not re.fullmatch(r"[㐀-鿿]", value[0]):
                return text
            choices.append((value, confidence))
    (char, score), (prefix, context_score) = choices
    if (
        len(char) == 1
        and score >= 0.9
        and context_score >= 0.75
        and len(prefix) >= 2
        and prefix.startswith(char + text[2])
        and (char + text[2:]).startswith(prefix)
    ):
        return text[0] + char + text[2:]
    return text


def review_list(image, rows, text, read_crop, checkpoint):
    lines = text.splitlines()
    if len(lines) != len(rows) or len(lines) < 3:
        return text
    counts = Counter(s[0] for s in lines if s and s[0] in _BULLETS)
    if not counts or max(counts.values()) < max(2, len(lines) - 1):
        return text
    bullet = counts.most_common(1)[0][0]
    attempts = 0
    for i, (line, box) in enumerate(zip(lines, rows, strict=True)):
        if not line or not (_LIST_PREFIX.match(line) or line[0] in '"“”‘’'):
            continue
        if checkpoint:
            checkpoint()
        with image.crop(box) as crop:
            offset = _bullet_offset(crop)
            if not offset:
                continue
            if line[0] in '"“”‘’' and not any(c in line[1:] for c in '"“”‘’'):
                line = bullet + line[1:]
            if _LIST_PREFIX.match(line) and attempts < 2 and crop.width <= 1024:
                attempts += 1
                try:
                    line = _ingredient(crop, offset, line, read_crop)
                except DomainError as exc:
                    if exc.code not in {"OCR_MISSING", "OCR_FAILED", "HAYAI_FAILED", "HAYAI_MISSING"}:
                        raise
        lines[i] = line
    return "\n".join(lines)


def protected_art(image, instance, text):
    """Avoid treating a large, densely inked logo as an ordinary short caption."""
    if instance is None or instance.mask is None or len(text.strip()) > 12:
        return False
    x, y, r, b = instance.bounds
    if min(r - x, b - y) < 0.14 * min(image.size) or max(r - x, b - y) > 1.6 * min(r - x, b - y):
        return False
    if instance.mask.histogram()[0] > 0.5 * (r - x) * (b - y):
        return False
    from .traditional import _ink_style

    with image.crop(instance.bounds) as tile:
        try:
            _ink_style(tile)
        except DomainError as exc:
            if exc.code != "BACKGROUND_COMPLEX":
                raise
            return True
    return False


def ruby_body(image, box, language):
    """Exclude a separate ruby band from recognition only. Keep the full erasure bounds."""
    import numpy as np

    if language.casefold() not in _JAPANESE:
        return box
    x, y, r, b = box
    w, h = r - x, b - y
    if min(w, h) < 30 or max(w, h) < 2.4 * min(w, h) or w * h > 1_000_000:
        return box
    with image.crop(box) as crop:
        ink = np.asarray(crop.convert("L")) < 155
    # Orient the projection so that annotation always precedes the main text.
    grid = ink if w > h else ink.T[::-1]
    profile = grid.sum(axis=1)
    bands = np.flatnonzero(np.diff(np.r_[False, profile > 0, False])).reshape(-1, 2)
    if len(bands) != 2:
        return box
    (a, t), (u, d) = bands.tolist()
    if not (7 <= t - a <= 0.48 * (d - u) and 1 <= u - t <= 0.28 * (d - u) and d - u >= 0.55 * len(profile)):
        return box
    if profile[a:t].max() > 0.55 * profile[u:d].max() or grid[a:t].any(axis=0).mean() < 0.12:
        return box
    return (x, y + u, r, b) if w > h else (x, y, r - u, b)


def _note_text(image, box, checkpoint):
    from .hayai import read_crop

    with image.crop(box) as crop:
        readings = []
        for scale in (1, 2):
            checkpoint()
            with crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS) as tile:
                with ImageOps.expand(tile, 5 * scale, "white") as padded:
                    s = read_crop(padded).strip()
            if not 2 <= len(s) <= 36 or not re.search(r"[ぁ-ん]", s):
                return ""
            if not re.search(r"[㐀-鿿]|(?:です|ます|だよ|だね|だぞ|だって|かな|なの)[！？!?。～〜]*$", s):
                return ""
            readings.append(s)
        return s if readings[0] == readings[1] else ""


def recover_notes(image, language, observed, instances, checkpoint):
    """Recheck uncovered panel lettering at local scale without lowering global thresholds."""
    from .repair import note_mask

    if language.casefold() not in _JAPANESE or not observed.items or len(observed.items) >= 1000:
        return observed
    panels = [it.bounds for it in instances if it.role == "panel"]
    occupied = [it.bounds for it in instances if it.role in {"text", "sfx"}]
    occupied.extend(it.approx_bbox for it in observed.items)
    extra = []
    attempts = 0
    budget = min(12_000_000, 2 * image.width * image.height)
    for panel in sorted(panels, key=highres._area)[:12]:
        x, y, r, b = panel
        if (
            highres._area(panel) > budget
            or min(r - x, b - y) < 100
            or highres._area(panel) > 0.85 * image.width * image.height
        ):
            continue
        budget -= highres._area(panel)
        with image.crop(panel) as tile:
            rows = local_ocr._regions(tile, language, checkpoint, regions_only=True)
        for (a, t, c, d), _ in rows:
            box = (a + x, t + y, c + x, d + y)
            w, h = c - a, d - t
            if (
                min(w, h) < 13
                or min(w, h) > 96
                or max(w, h) < 36
                or max(w, h) > 640
                or min(a, t, r - x - c, b - y - d) < 3
                or peripheral(box, image.size)
                or any(highres._overlap(box, other) for other in occupied)
            ):
                continue
            if attempts >= 12 or len(extra) + len(observed.items) >= 1000:
                break
            attempts += 1
            text = _note_text(image, box, checkpoint)
            if text and note_mask(image, box) is not None:
                extra.append(Observation(approx_bbox=box, source_text=text, reading_order=1, tone="手写"))
                occupied.append(box)
    if not extra:
        return observed
    items = [*observed.items, *extra]
    boxes = [highres.Instance("text", i.approx_bbox, None, None) for i in items]
    order = {
        box: i
        for i, (box, _) in enumerate(
            highres.ordered_blocks([*(it for it in instances if it.role == "panel"), *boxes], language), 1
        )
    }
    items.sort(key=lambda it: order[it.approx_bbox])
    return observed.model_copy(
        update={"items": [it.model_copy(update={"reading_order": i}) for i, it in enumerate(items, 1)]}
    )
