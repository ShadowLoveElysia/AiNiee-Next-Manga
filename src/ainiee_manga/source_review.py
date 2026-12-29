"""Bounded local checks for text that is easy to lose between detection and translation."""

import re
from collections import Counter
from statistics import median

from PIL import Image, ImageOps

from .errors import DomainError
from . import highres, local_ocr
from .margins import peripheral
from .models import Observation
from .ocr_text import JAPANESE, japanese

_LINE_ASPECT = 1.25
_JAPANESE = JAPANESE
_SINGLE_LINE_IOU = 0.70
MAX_EFFECT_PROBES = 6
_BULLETS = "・·●•▪"
_LIST_PREFIX = re.compile(r"^[・·●•▪][㐀-鿿](?:入り|風|味|付き|添え|仕立て)")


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

    if not japanese(language):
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


def _note_text(image, box, checkpoint, *, cross=None):
    from .hayai import read_crop

    with image.crop(box) as crop:
        readings = []
        for scale in (1, 2):
            checkpoint()
            with crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS) as tile:
                with ImageOps.expand(tile, 5 * scale, "white") as padded:
                    s = cross.read(padded, box, role="note", margin=5) if cross else read_crop(padded).strip()
            if not 2 <= len(s) <= 36 or not re.search(r"[ぁ-ん]", s):
                return ""
            if not re.search(r"[㐀-鿿]|(?:です|ます|だよ|だね|だぞ|だって|かな|なの)[！？!?。～〜]*$", s):
                return ""
            readings.append(s)
        return s if readings[0] == readings[1] else ""


def leading_kana(image, box, instances, checkpoint):
    """Look for an isolated kana just outside the first column, strictly inside a white balloon."""
    from .hayai import read_crop
    import numpy as np
    from .information import _contains_center

    x, y, r, b = box
    if not instances or not 28 <= r - x <= 210 or not 1.4 * (r - x) <= b - y <= 550:
        return None
    bubble = next(
        (it for it in instances if it.role == "bubble" and it.mask and _contains_center(it, box)), None
    )
    if not bubble:
        return None
    left, top, right, bottom = bubble.bounds
    size = min(56, (r - x) // 2)
    strip = (r, y, min(right - 4, r + size + 2), min(bottom - 3, y + size + 4))
    if strip[2] - r < 14 or strip[3] - y < 14 or y < top + 2 or r < left:
        return None
    if any(
        highres._overlap(strip, it.bounds)
        for it in instances
        if it.role in {"text", "sfx"} and it.bounds != box
    ):
        return None
    with image.crop(strip) as tile:
        if tile.getextrema()[3][0] != 255:
            return None
        gray = np.asarray(tile.convert("L"))
        yy, xx = np.where(gray < 130)
        if not len(xx) or (gray > 243).mean() < 0.69:
            return None
        a, t, c, d = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
        if (
            min(a, t, tile.width - c, tile.height - d) < 2
            or min(c - a, d - t) < 12
            or not 0.48 <= (c - a) / (d - t) <= 1.25
        ):
            return None
        if a > d - t or t > size // 2 or not 0.16 <= len(xx) / ((c - a) * (d - t)) <= 0.58:
            return None
        scope = bubble.mask.crop((r + a - left - 1, y + t - top - 1, r + c - left + 1, y + d - top + 1))
        if scope.getextrema()[0] == 0:
            return None
        values = []
        with tile.crop((a, t, c, d)) as glyph:
            for scale in (1, 2):
                checkpoint()
                with glyph.resize(
                    (glyph.width * scale, glyph.height * scale), Image.Resampling.LANCZOS
                ) as large:
                    with ImageOps.expand(large, 8 * scale, "white") as padded:
                        values.append(read_crop(padded).strip())
        if values[0] == values[1] and re.fullmatch("[ぁ-ん]", values[0]):
            return values[0], (r + a, y + t, r + c, y + d)
    return None


def corner_for_item(image, item, instances, checkpoint):
    """Only inspect a HighRes detection, never a user-drawn extension or an effect."""
    from .hayai import available

    if not instances or item.is_mark or item.block_type != "dialogue" or not available():
        return None
    x, y, r, b = item.approx_bbox
    region = next(
        (
            it
            for it in instances
            if it.role == "text"
            and it.mask
            and it.bounds[:2] == (x, y)
            and it.bounds[3] == b
            and it.bounds[2] <= r
        ),
        None,
    )
    if region is None:
        return None
    try:
        return leading_kana(image, region.bounds, instances, checkpoint)
    except DomainError as exc:
        if exc.code not in {"HAYAI_MISSING", "HAYAI_FAILED", "OCR_LIMIT"}:
            raise
    return None


def recover_corners(image, observed, instances, checkpoint):
    if not instances:
        return observed
    lines = observed.items.copy()
    for i, item in enumerate(lines):
        corner = corner_for_item(image, item, instances, checkpoint)
        if not corner:
            continue
        char, (_, _, right, _) = corner
        x, y, r, b = item.approx_bbox
        if item.source_text.startswith(char) or r >= right or len(item.source_text) >= 16384:
            continue
        new = (x, y, right + 2, b)
        if any(highres._overlap(new, line.approx_bbox) for j, line in enumerate(lines) if i != j):
            continue
        lines[i] = item.model_copy(update={"approx_bbox": new, "source_text": char + item.source_text})
    return observed.model_copy(update={"items": lines})


def _bubble_pitch(lines, bubbles, effects, glyphs=()):
    """Give each balloon one vote and keep effect lettering out of the reference scale."""
    from .information import _contains_center

    if not bubbles:
        return None
    sizes = {}
    for glyph in glyphs:
        if not any(c.isalnum() for c in glyph["char"]):
            continue
        box = tuple(glyph["box"])
        x, y, r, b = box
        if min(r - x, b - y) > 0 and max(r - x, b - y) <= 3 * min(r - x, b - y):
            sizes[box] = max(r - x, b - y)
    samples = {}
    for line in (*sizes, *lines):
        x, y, r, b = line
        short, long = sorted((r - x, b - y))
        if line not in sizes and long < _LINE_ASPECT * short:
            continue
        owner = min(
            (it for it in bubbles if _contains_center(it, line)),
            key=lambda it: highres._area(it.bounds),
            default=None,
        )
        area = highres._area(line)
        if not owner or highres._overlap(owner.bounds, line) < 0.55 * area:
            continue
        if not any(highres._overlap(line, art) >= 0.5 * area for art in effects):
            heights, anchors = samples.setdefault(owner.bounds, ([], set()))
            if line in sizes:
                if sizes[line] < 0.75 * min(owner.bounds[2] - owner.bounds[0], owner.bounds[3] - owner.bounds[1]):
                    anchors.add(line)
            else:
                heights.append(short)
    pitches = [median(sizes[key] for key in anchors) for _, anchors in samples.values() if anchors]
    if not pitches:
        pitches = [median(heights) for heights, _ in samples.values() if heights]
    return median(pitches) if pitches else None


def _effect_line(art, lines):
    """Ignore incidental touching. Multiple distinct lines cannot establish a single crop."""
    matches = []
    area = highres._area(art)
    for line in lines:
        overlap = highres._overlap(art, line)
        if overlap < 0.035 * area or overlap < 0.25 * highres._area(line):
            continue
        union = highres._area(line) + area - overlap
        matches.append((overlap / union, line))
    if not matches:
        return None
    score, best = max(matches)
    if score < 0.50 or any(
        highres._overlap(best, other) < 0.85 * max(highres._area(best), highres._area(other))
        for _, other in matches
    ):
        return None
    return score, best


def _independent_effect(size, instances, rows, effect, line, prior):
    """A second label needs its own ink, outside the line already attributed to its neighbour."""
    from .ocr_review import _line_mask, protected_bounds
    from .region_review import _shared_ink

    art = effect.bounds
    neighbors = [(a, b) for a, b in prior if highres._overlap(art, b)]
    if len(neighbors) != 1:
        return False
    parent, used = neighbors[0]
    if not any(it.role == "sfx" and it.bounds == parent and it.mask is not None for it in instances):
        return False
    common = highres._overlap(line, used)
    if not 0 < common < 0.5 * min(highres._area(line), highres._area(used)):
        return False
    panel = highres.panel_for(instances, art)
    if not panel or highres.panel_for(instances, parent) != panel:
        return False
    bounds = protected_bounds(art, line)
    if highres._overlap(panel, bounds) < 0.90 * highres._area(bounds):
        return False
    for region in instances:
        if region is effect or not highres._overlap(region.bounds, bounds):
            continue
        if region.role == "panel" and region.bounds == panel:
            continue
        if region.role != "sfx" or region.bounds != parent:
            return False
    quads = [quad for box, _, quad in rows if box == line]
    if len(quads) != 1 or any(
        box not in (line, used) and highres._overlap(bounds, box) for box, _, _ in rows
    ):
        return False
    try:
        import cv2
    except ImportError:
        return False
    try:
        polygon = _line_mask(size, line, quads[0])
    except (cv2.error, ImportError, ValueError):
        return False
    if polygon is None:
        return False
    with polygon:
        x, y = line[:2]
        free = highres.Instance("text", line, None, polygon)
        if _shared_ink(effect, [free]) < 0.65:
            return False
        polygon.paste(0, (used[0] - x, used[1] - y, used[2] - x, used[3] - y))
        return _shared_ink(effect, [free]) >= 0.35 and _shared_ink(free, [effect]) >= 0.10


def effect_probes(
    size, instances, rows, *, limit=MAX_EFFECT_PROBES, eligible=None, checkpoint=None, glyphs=()
):
    """Rank local read-only SFX probes. Neither the crop nor its scale grants erasure."""
    from math import hypot

    if not rows or not instances or limit <= 0:
        return []
    width, height = size

    def valid(box):
        x, y, r, b = box
        return 0 <= x < r <= width and 0 <= y < b <= height

    regions = [it for it in instances if it.role == "sfx" and valid(it.bounds)]
    effects = [it.bounds for it in regions]
    if not effects:
        return []
    lines = sorted({tuple(box) for box, _, _ in rows if valid(box)})
    bubbles = [it for it in instances if it.role == "bubble" and valid(it.bounds)]
    line_pitch = _bubble_pitch(lines, bubbles, effects)
    glyph_pitch = _bubble_pitch((), bubbles, effects, glyphs) if glyphs else None
    ranked = []
    unresolved = []
    for index, effect in enumerate(regions):
        art = effect.bounds
        if checkpoint and index % 16 == 0:
            checkpoint()
        match = _effect_line(art, lines)
        if not match:
            if effect.mask is not None:
                unresolved.append(effect)
            continue
        score, line = match
        if eligible is not None and not eligible(line):
            continue
        x, y, r, b = art
        panel = highres.panel_for(instances, art) or (0, 0, width, height)
        gap = min(
            (
                hypot(max(x - c, a - r, 0), max(y - d, t - b, 0))
                for a, t, c, d in (it.bounds for it in bubbles if highres._overlap(it.bounds, panel))
            ),
            default=float("inf"),
        )
        short, long = sorted((line[2] - line[0], line[3] - line[1]))
        # Without text anchors use panel scale only to prioritize probes, never to discard oversized ink.
        reference = line_pitch or min(panel[2] - panel[0], panel[3] - panel[1]) / 24
        near = gap <= 0.5 * reference
        aligned = long >= _LINE_ASPECT * short
        strong = score >= _SINGLE_LINE_IOU
        if not (strong or near or aligned):
            continue
        # A convincing match survives even if its lettering is much larger than ordinary dialogue.
        # Character sizes rank already eligible probes. They must not suppress a nearby line.
        reference = glyph_pitch or reference
        scale = min(reference, short) / max(reference, short)
        ranked.append(((strong, near, aligned, score * scale, score), art, line))
    result = []
    for _, art, line in sorted(ranked, reverse=True):
        if any(
            highres._overlap(line, prev) >= 0.75 * min(highres._area(line), highres._area(prev))
            for _, prev in result
        ):
            continue
        result.append((art, line))
        if len(result) >= limit:
            return result
    if not result or not unresolved:
        return result

    # Only remove rows with an existing owner. Ambiguous unassigned neighbours remain a veto.
    used = {line for _, line in result}
    remaining = [line for line in lines if line not in used]
    for index, effect in enumerate(unresolved):
        if checkpoint and index % 16 == 0:
            checkpoint()
        if not any(highres._overlap(effect.bounds, line) for line in used):
            continue
        match = _effect_line(effect.bounds, remaining)
        if not match or match[0] < _SINGLE_LINE_IOU:
            continue
        line = match[1]
        if eligible is not None and not eligible(line):
            continue
        if _independent_effect(size, instances, rows, effect, line, result):
            result.append((effect.bounds, line))
            if len(result) >= limit:
                break
    return result


def handwritten_groups(image, instances, checkpoint):
    """Flag clusters of handwritten dialogue for review. Never authorize erasure from an SFX box."""
    from .hayai import read_crop

    effects = [it.bounds for it in instances if it.role == "sfx"]
    if len(effects) < 3:
        return []
    found = []
    for panel in sorted((it.bounds for it in instances if it.role == "panel"), key=highres._area)[:12]:
        boxes = [b for b in effects if highres._overlap(panel, b) >= 0.85 * highres._area(b)]
        if not 3 <= len(boxes) <= 14:
            continue
        x, y, r, b = zip(*boxes, strict=True)
        bounds = min(x), min(y), max(r), max(b)
        if highres._area(bounds) > 480_000 or any(highres._overlap(bounds, q) for q in found):
            continue
        if any(
            it.role == "text" and highres._overlap(bounds, it.bounds) > 0.1 * highres._area(it.bounds)
            for it in instances
        ):
            continue
        with image.crop(bounds) as tile:
            checkpoint()
            with ImageOps.expand(tile, 5, "white") as framed:
                text = read_crop(framed).strip()
            if (
                6 <= len(text) <= 48
                and len(re.findall("[ぁ-ん]", text)) >= 4
                and re.search("[㐀-鿿]|さい|です|ます|だよ", text)
            ):
                found.append(bounds)
        if len(found) == 3:
            break
    return found


def recover_notes(image, language, observed, instances, checkpoint, *, cross=None):
    """Recheck uncovered panel lettering at local scale without lowering global thresholds."""
    from .repair import note_mask

    if not japanese(language) or not observed.items or len(observed.items) >= 1000:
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
            text = _note_text(image, box, checkpoint, cross=cross)
            if text and note_mask(image, box) is not None:
                pending = cross is not None and box in cross.pending
                if pending:
                    cross.counts["ocr_pending"] += 1
                extra.append(
                    Observation(
                        approx_bbox=box, source_text=text, reading_order=1, tone="手写",
                        is_mark=pending, block_type="other" if pending else "dialogue",
                    )
                )
                if pending:
                    cross.bind(extra[-1], box, "note", instances)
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
