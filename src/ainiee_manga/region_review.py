"""Keep local OCR context independent of edit bounds and protect competing detections."""

import re
from dataclasses import replace
from unicodedata import normalize

from PIL import Image, ImageChops

from . import highres
from .information import _contains_center
from .quality import _area, _intersection

# Require visual evidence as well. Katakana alone can be a name or dialogue.
_IMPACT = re.compile(
    r"(?:パタン|バタン|パタパタ|バタバタ|ガタン|ガチャ|カチャ|パチン|バチン|ピンポン|"
    r"ドン|ドカン|ゴトン|コトン|ドサ|バサ|カタン|パッ|バッ|ガッ|ドッ|ザッ|ビクッ)[ッー!！…・]*"
)


def _shared_ink(region, others):
    """Measure overlap on the actual masks. Two intersecting rectangles need not share ink."""
    if region.mask is None:
        return 0.0
    mask = region.mask
    ink = mask.width * mask.height - mask.histogram()[0]
    if not ink:
        return 0.0
    x, y = region.bounds[:2]
    with Image.new("L", mask.size) as covered:
        for other in others:
            if other.mask is not None:
                covered.paste(255, (other.bounds[0] - x, other.bounds[1] - y), other.mask)
        with ImageChops.darker(mask, covered) as common:
            return (mask.width * mask.height - common.histogram()[0]) / ink


def _ruled_rows(image, block, instances):
    """A printed divider below a recovered heading can separate two more rows."""
    import numpy as np

    x, y, r, b = block.bounds
    w, h = r - x, b - y
    if not (w >= 4 * h and 32 <= h <= 180 and block.mask):
        return ()
    panel = highres.panel_for(instances, block.bounds)
    if (
        not panel
        or b + 3 > panel[3]
        or any(_intersection((x, b, r, b + 3), it.bounds) for it in instances if it.role in ("text", "sfx"))
    ):
        return ()
    with image.crop((x, y, r, b + 3)) as crop:
        gray = np.asarray(crop.convert("L"))
    dark = np.mean(gray < 170, axis=1)
    rules = np.flatnonzero(dark[:h] > 0.93)
    if not 1 <= len(rules) <= 3 or np.ptp(rules) != len(rules) - 1:
        return ()
    end, start = int(rules[0]), int(rules[-1]) + 1
    if min(end, h - start) < 14 or dark[start : start + 3].min() > 0.01:
        return ()
    if dark[start] < 0.02 and np.median(gray[start]) < 220:
        start += 1
    if dark[h + 1 :].max() > 0.01:
        return ()
    rows = []
    for a, t in ((0, end), (start, h + 3)):
        mask = block.mask.crop((0, a, w, t))
        bounds = mask.getbbox()
        if not bounds or bounds[2] - bounds[0] < 0.4 * w or bounds[3] - bounds[1] < 0.45 * (t - a):
            return ()
        rows.append(replace(block, bounds=(x, y + a, r, y + t), mask=mask))
    return rows


def separate_stacks(image, instances, checkpoint):
    """Give shared ink to one block when a full-width gap separates two stacked captions."""
    import numpy as np

    entries = [it for it in instances if it.role == "text" and it.mask and not it.bullets and not it.lines]
    if len(entries) < 2 or len(entries) > 200:
        return instances
    result = {}
    divided = set()
    occupied = {it.bounds for it in instances if it.role == "text"}
    for block in entries:
        x, y, r, b = block.bounds
        if min(r - x, b - y) < 24 or _area(block.bounds) > 1_000_000:
            continue
        neighbors = [it for it in entries if it is not block and _intersection(it.bounds, block.bounds)]
        if len(neighbors) != 1:
            continue
        peer = neighbors[0]
        if peer.bounds in result or _area(peer.bounds) >= _area(block.bounds):
            continue
        if any(
            it is not block
            and it is not peer
            and it.role in ("text", "sfx")
            and (_intersection(it.bounds, peer.bounds) or _intersection(it.bounds, block.bounds))
            for it in instances
        ):
            continue
        if highres._overlap(peer.bounds, block.bounds) < 0.60 * _area(peer.bounds):
            continue
        if checkpoint:
            checkpoint()
        if _shared_ink(peer, [block]) < 0.70 or _shared_ink(block, [peer]) < 0.32:
            continue
        # Require the other detection to explain a complete end of the stack.
        _, top, _, bottom = peer.bounds
        ends_first = abs(y - top) <= 0.10 * (b - y) and b - bottom >= 0.25 * (b - y)
        ends_last = abs(b - bottom) <= 0.10 * (b - y) and top - y >= 0.25 * (b - y)
        if not (ends_first or ends_last):
            continue
        edge = (bottom if ends_first else top) - y
        ink = np.asarray(block.mask) > 0
        rows = np.flatnonzero(ink.any(axis=1))
        gaps = [(a + 1, t) for a, t in zip(rows, rows[1:]) if t - a >= 5 and a < edge <= t]
        if len(gaps) != 1:
            continue
        lo, hi = map(int, gaps[0])
        with image.crop((x, y + lo, r, y + hi)) as gap:
            dark = np.mean(np.asarray(gap.convert("L")) < 175, axis=1)
        if not (dark < 0.015).any() or np.any((dark >= 0.015) & (dark < 0.90)):
            continue
        # Keep a printed separator out of both new boxes.
        rules = np.flatnonzero(dark >= 0.90)
        start = hi - 2 if not rules.size else lo + int(rules[-1]) + 1
        stop = lo + 2 if not rules.size else lo + int(rules[0])
        a, t = (max(edge, start), b - y) if ends_first else (0, min(edge, stop))
        bounds = (x, y + a, r, y + t)
        if t - a < 16 or bounds in occupied or not ink[a:t].any():
            continue
        result[block.bounds] = replace(block, bounds=bounds, mask=block.mask.crop((0, a, r - x, t)))
        if ends_last and rules.size:
            divided.add(peer.bounds)
    if not result:
        return instances
    final = []
    for it in instances:
        if it.role != "text":
            final.append(it)
            continue
        rows = _ruled_rows(image, it, instances) if it.bounds in divided else ()
        final.extend(rows or [result.get(it.bounds, it)])
    return tuple(final)


def effect_overlap(region, instances):
    if not region or not region.mask:
        return None
    box = region.bounds
    effects = [
        it
        for it in instances
        if it.role == "sfx"
        and it.mask
        and highres._overlap(box, it.bounds) >= 0.20 * min(_area(box), _area(it.bounds))
    ]
    if not effects:
        return None
    shared = _shared_ink(region, effects)
    if shared < 0.15 or max(it.score or 0.0 for it in effects) < 0.55:
        return None
    if any(it.role == "bubble" and _contains_center(it, box) for it in instances):
        return None
    # Ignore small competing labels when one large effect occupies an end of a sign.
    # Several smaller labels together can also describe the strokes of ordinary dialogue.
    major = [it for it in effects if (it.score or 0) >= 0.55 and _shared_ink(region, [it]) >= 0.20]
    if len(major) == 1:
        dominant = major[0]
        dominant_ratio = _shared_ink(region, [dominant])
        if _area(dominant.bounds) >= 0.25 * _area(box) and dominant_ratio < 0.65:
            effects = major
        elif shared >= 0.65:
            return "sfx", box
    elif shared >= 0.65:
        return "sfx", box
    # Read the unobstructed portion for inspection while protecting the mixed crop.
    x, y, r, b = box
    if all(it.bounds[1] > y + (b - y) * 0.46 for it in effects):
        return "other", (x, y, r, min(it.bounds[1] for it in effects))
    if all(it.bounds[3] < y + (b - y) * 0.54 for it in effects):
        return "other", (x, max(it.bounds[3] for it in effects), r, b)
    if all(it.bounds[0] > x + (r - x) * 0.46 for it in effects):
        return "other", (x, y, min(it.bounds[0] for it in effects), b)
    if all(it.bounds[2] < x + (r - x) * 0.54 for it in effects):
        return "other", (max(it.bounds[2] for it in effects), y, r, b)
    return ("sfx", box) if shared >= 0.65 else None


def effect_remainder(box, crop, instances):
    """Keep the excluded effect as its own protected region."""
    x, y, r, b = box
    a, t, c, d = crop
    if a > x:
        rest = (x, y, a, b)
    elif t > y:
        rest = (x, y, r, t)
    elif c < r:
        rest = (c, y, r, b)
    else:
        rest = (x, d, r, b)
    effect = max(
        (it for it in instances if it.role == "sfx" and not _intersection(it.bounds, crop)),
        key=lambda it: highres._overlap(it.bounds, rest),
        default=None,
    )
    if effect and highres._overlap(effect.bounds, rest) >= 0.30 * _area(rest):
        return effect.bounds
    return rest


def impact(text, box, instances, *, corroborated=False):
    if not instances:
        return False
    value = normalize("NFKC", text.strip())
    if any(it.role == "bubble" and _contains_center(it, box) for it in instances):
        return False
    if corroborated and re.fullmatch(r"[ァ-ヺーッ!?.…・〜~]{1,12}", value):
        return True
    if not _IMPACT.fullmatch(value):
        return False
    x, y, r, b = box
    return min(r - x, b - y) >= 24 and max(r - x, b - y) >= 64


def _trailing_dots(gray, edge):
    """An isolated vertical ellipsis must have regular spacing on otherwise empty paper."""
    import cv2
    import numpy as np

    ink = (gray[:, :edge] < 155).astype(np.uint8)
    count, _, stats, points = cv2.connectedComponentsWithStats(ink)
    if count - 1 not in (3, 6, 9):
        return None
    x, y, w, h, size = stats[1:].T
    if x.min() < 3 or (x + w).max() > edge - 2 or size.min() < 5 or size.max() > 2 * size.min():
        return None
    centers = points[1:]
    pitch = np.diff(np.sort(centers[:, 1]))
    if (
        np.ptp(centers[:, 0]) > 1.5
        or np.ptp(pitch) > 0.18 * np.mean(pitch)
        or pitch.min() < 6
        or pitch.max() > 24
        or min(w.min(), h.min()) < 0.18 * pitch.min()
        or max(w.max(), h.max()) > 0.65 * pitch.min()
        or y.min() > 2 * pitch.max()
        or (y + h).max() >= gray.shape[0] - 1
    ):
        return None
    return ink


def _exclamation(gray, edge, support):
    """A clipped dot may belong to a detached, inclined stem just outside the right edge."""
    import cv2
    import numpy as np

    left = edge - 10
    if not support[:, -3:].any():
        return None
    ink = (gray[:, left:] < 155).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ink)
    if count > 64:
        return None
    for dot, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (7 <= x < 10 and 2 <= w <= 7 and 3 <= h <= 9 and 7 <= area <= 45 and y > 0.45 * len(ink)):
            continue
        if not np.any((labels[:, :10] == dot) & support[:, -10:]):
            continue
        for j, (a, t, width, height, size) in enumerate(stats[1:], 1):
            if not (a >= 10 and a + width < ink.shape[1] - 2 and t > 2 and 16 <= height <= 68):
                continue
            if not (
                width < height * 0.45
                and 1.5 <= size / height <= 5
                and 0.06 <= (y - t - height) / height <= 0.4
            ):
                continue
            py, px = np.where(labels == j)
            slope, origin = np.polyfit(py, px, 1)
            if (
                abs(slope * centers[dot, 1] + origin - centers[dot, 0]) <= max(2, w)
                and np.std(px - slope * py) < 1.8
            ):
                return np.isin(labels, [dot, j]).astype(np.uint8)
    return None


def complete_punctuation(image, item, instances):
    """Recover side punctuation only when it lies in the owning balloon and clear of other text."""
    import numpy as np

    if item.role != "text" or item.mask is None or item.lines or item.bullets:
        return item
    x, y, r, b = item.bounds
    w, h = r - x, b - y
    if w < 24 or h < max(65, w) or h > 640:
        return item
    bubble = next(
        (v for v in instances if v.role == "bubble" and v.mask and _contains_center(v, item.bounds)), None
    )
    if not bubble:
        return item
    pad = min(26, max(12, h // 6), x, image.width - r)
    if pad < 6:
        return item
    with image.crop((x - pad, y, r + pad, b)) as tile:
        gray = np.asarray(tile.convert("L"))
    ink = _trailing_dots(gray, pad)
    if ink is not None:
        origin = x - pad
    else:
        ink = _exclamation(gray, w + pad, np.asarray(item.mask) > 0)
        origin = r - 10
    if ink is None:
        return item
    yy, xx = np.where(ink)
    bx, by, br, bb = bubble.bounds
    u, v = xx + origin, yy + y
    if u.min() < bx or u.max() >= br or v.min() < by or v.max() >= bb:
        return item
    if np.mean(np.asarray(bubble.mask)[v - by, u - bx] > 0) < 0.90:
        return item
    left, right = min(x, int(u.min()) - 2), max(r, int(u.max()) + 3)
    bounds = (left, y, right, b)
    side = (left, y, x, b) if left < x else (r, y, right, b)
    panel = highres.panel_for(instances, item.bounds)
    if panel and _intersection(bounds, panel) != bounds:
        return item
    if any(o.role in ("text", "sfx") and _intersection(side, o.bounds) for o in instances):
        return item
    mask = Image.new("L", (right - left, h))
    mask.paste(item.mask, (x - left, 0))
    with Image.fromarray(ink * 255) as extra:
        mask.paste(255, (origin - left, 0), extra)
    return replace(item, bounds=bounds, mask=mask)


def context_box(image, box, instances, *, search_margin=None):
    """Pad local recognition only, stopping at adjacent ink and panel edges."""
    x, y, r, b = box
    width, height = r - x, b - y
    margin = search_margin or min(12, max(6, round(min(width, height) * 0.09)))
    # Preserve the local reader's narrow context for balloons and nested
    # detections. A wider margin here often admits a rim or a second column.
    if (
        search_margin is None
        and margin > 6
        and any(
            (it.role == "bubble" and _contains_center(it, box))
            or (
                it.role == "text"
                and _area(it.bounds) < 0.75 * _area(box)
                and highres._overlap(it.bounds, box) > 0.7 * _area(it.bounds)
            )
            for it in instances or ()
        )
    ):
        margin = 6
    left, top, right, bottom = highres.panel_for(instances, box) or (0, 0, *image.size)
    left, top = max(left, x - margin), max(top, y - margin)
    right, bottom = min(right, r + margin), min(bottom, b + margin)
    for it in instances or ():
        if it.role not in ("text", "sfx"):
            continue
        a, t, c, d = it.bounds
        if y < d and b > t:
            if c <= x:
                left = max(left, c)
            if a >= r:
                right = min(right, a)
        if x < c and r > a:
            if d <= y:
                top = max(top, d)
            if t >= b:
                bottom = min(bottom, t)
    return left, top, right, bottom


def _recrop_size(box):
    x, y, r, b = box
    return min(r - x, b - y) >= 8 and max(r - x, b - y) <= 2048 and _area(box) <= 350_000


def _safe_extension(box, bounds, instances):
    """Check partial overlaps and corners that axial context limits cannot exclude."""
    for it in instances or ():
        if it.role not in {"text", "sfx", "bubble", "panel"}:
            continue
        overlap = highres._overlap(it.bounds, bounds)
        if not overlap:
            continue
        if overlap == highres._overlap(it.bounds, box) and not (
            it.role == "bubble" and overlap >= 0.6 * _area(box)
        ):
            continue
        if it.role in {"text", "sfx"} or overlap != _area(bounds):
            return False
        if it.role == "bubble" and it.mask is not None:
            # A rectangular balloon prediction can include panel art in its corners.
            x, y, r, b = bounds
            a, t = it.bounds[:2]
            with it.mask.crop((x - a, y - t, r - a, b - t)) as scope:
                scope.paste(255, (box[0] - x, box[1] - y, box[2] - x, box[3] - y))
                if not scope.getextrema()[0]:
                    return False
    return True


def _cut_strokes(ink, core, support):
    """Only follow closed components owned by this detection, never an entering rule or frame."""
    import cv2
    import numpy as np

    from .repair import ink_components

    inside = np.zeros(ink.shape, bool)
    inside[core] = True
    labels, owned, covered = ink_components(ink.astype(np.uint8), inside)
    if len(owned) > 1024:
        return None
    if support is not None:
        owned &= np.bincount(labels[core][np.asarray(support) > 0], minlength=len(owned)) > 0
    owned[labels[[0, -1], :]] = False
    owned[labels[:, [0, -1]]] = False
    extra = owned[labels] & ~inside
    if not extra.any():
        return None
    crossing = np.unique(labels[extra])
    if len(crossing) > 12:
        return None
    for key in crossing:
        component = (labels == key).astype(np.uint8)
        _, _, w, h = cv2.boundingRect(component)
        if covered[key] < 5 or min(w, h) * 6 < max(w, h) or not 0.13 <= component.sum() / (w * h) <= 0.94:
            return None
    return extra


def recrop_box(image, box, instances, *, lines=()):
    """Propose one local OCR crop in working coordinates, without changing edit or erase bounds."""
    import numpy as np

    x, y, r, b = box
    if not (0 <= x < r <= image.width and 0 <= y < b <= image.height):
        return None
    if not _recrop_size(box):
        return None
    # Search on both sides of a possible cut at the working scale. Only actual
    # stroke tips determine the new crop, never the full search margin.
    margin = min(32, max(6, round(min(r - x, b - y) * 0.15)))
    a, t, c, d = context_box(image, box, instances, search_margin=margin)
    if (a, t, c, d) == box:
        return None
    with image.crop((a, t, c, d)) as tile:
        if "A" in tile.getbands() and tile.getextrema()[-1][0] < 255:
            return None
        with tile.convert("L") as gray:
            pixels = np.asarray(gray)
    core = np.s_[y - t : b - t, x - a : r - a]
    if (pixels[core] >= 232).mean() >= 0.65:
        ink = pixels < 155
    elif (pixels[core] <= 23).mean() >= 0.65:
        ink = pixels > 100
    else:
        return None
    if not (ink[[y - t, b - t - 1], x - a : r - a].any() or ink[y - t : b - t, [x - a, r - a - 1]].any()):
        return None
    support = highres.support(instances, box)
    try:
        extra = _cut_strokes(ink, core, support)
    finally:
        if support is not None:
            support.close()
    if extra is None:
        return None
    yy, xx = np.where(extra)
    left, top, right, bottom = (
        int(xx.min()) + a,
        int(yy.min()) + t,
        int(xx.max()) + a + 1,
        int(yy.max()) + t + 1,
    )
    reach = max(x - left, y - top, right - r, bottom - b)
    # A couple of pixels at the edge need independent evidence from a matching line.
    if reach < 3 and not any(
        0 < 0.6 * _area(line) <= highres._overlap(line, box)
        and (hit := _intersection(line, (left, top, right, bottom)))
        and extra[hit[1] - t : hit[3] - t, hit[0] - a : hit[2] - a].any()
        for line in lines
    ):
        return None
    bounds = (
        left - 1 if left < x else x,
        top - 1 if top < y else y,
        right + 1 if right > r else r,
        bottom + 1 if bottom > b else b,
    )
    if (
        not _recrop_size(bounds)
        or bounds == (0, 0, *image.size)
        or not _safe_extension(box, bounds, instances)
    ):
        return None
    nx, ny, nr, nb = bounds
    # A different component in the added strip would admit a neighboring glyph.
    ink[core] = False
    if np.any((ink & ~extra)[ny - t : nb - t, nx - a : nr - a]):
        return None
    return bounds


def _effect_conflict(instances, box, bounds, mask):
    """Only block added strokes that actually reach another effect's mask."""
    effects = [
        v
        for v in instances
        if v.role == "sfx" and _intersection(bounds, v.bounds) != _intersection(box, v.bounds)
    ]
    if not effects:
        return False
    x, y, r, b = bounds
    with mask.copy() as extra:
        extra.paste(0, (box[0] - x, box[1] - y, box[2] - x, box[3] - y))
        for effect in effects:
            if not effect.mask:
                return True
            a, t = effect.bounds[:2]
            with effect.mask.crop((x - a, y - t, r - a, b - t)) as ink, ImageChops.darker(extra, ink) as hit:
                if not hit.getbbox():
                    continue
                # Handwritten dialogue is sometimes also labeled as an effect. A weak,
                # duplicate label inside the same balloon may cover a punctuation tip.
                if (
                    (effect.score or 0) >= 0.55
                    or highres._overlap(box, effect.bounds) < 0.85 * _area(effect.bounds)
                    or max(box[0] - x, box[1] - y, r - box[2], b - box[3]) > 3
                    or not any(
                        it.role == "bubble"
                        and _contains_center(it, box)
                        and _contains_center(it, effect.bounds)
                        for it in instances
                    )
                ):
                    return True
    return False


def extend_notes(image, items, instances, checkpoint):
    """Only new, auto-recognized handwriting can claim a small, connected stroke beyond its box."""
    from . import repair
    from .layout import measure_source
    from .lettering_style import handwritten_source

    result = list(items)
    for index, item in enumerate(items):
        if item.is_mark or item.block_type != "dialogue" or item.tone or len(item.source_text) < 2:
            continue
        box = item.approx_bbox
        x, y, r, b = box
        if max(r - x, b - y) > 640 or min(r - x, b - y) < 24:
            continue
        support = highres.support(instances, box)
        if not support:
            continue
        with support, image.crop(box) as tile:
            if checkpoint:
                checkpoint()
            _, style = measure_source(tile, support)
            if not handwritten_source(item, style):
                continue
            patch = repair.isolated_note(image, box, support)
        if patch is None:
            continue
        bounds, mask = patch
        with mask:
            if bounds == box or any(
                _intersection(bounds, other.approx_bbox) for i, other in enumerate(result) if i != index
            ):
                continue
            panel = highres.panel_for(instances, box)
            if panel and _intersection(bounds, panel) != bounds:
                continue
            if _effect_conflict(instances, box, bounds, mask):
                continue
        result[index] = item.model_copy(update={"approx_bbox": bounds})
    return result


def _words(text):
    return "".join(c for c in normalize("NFKC", text) if c.isalnum())


def deduplicate(items, regions):
    """Consolidate nested local detections only if both geometry and transcript agree."""
    candidates = [
        (item, regions[item.approx_bbox])
        for item in items
        if item.approx_bbox in regions
        and not item.is_mark
        and item.block_type == "dialogue"
        and regions[item.approx_bbox].mask is not None
    ]
    if len(candidates) < 2:
        return items
    candidates.sort(key=lambda pair: _area(pair[1].bounds))
    removed, merged = set(), {}
    for i, (child, inner) in enumerate(candidates):
        if child.reading_order in merged:
            continue
        for parent, outer in candidates[i + 1 :]:
            if parent.reading_order in merged or _area(inner.bounds) > 0.75 * _area(outer.bounds):
                continue
            if highres._overlap(inner.bounds, outer.bounds) < 0.70 * _area(inner.bounds):
                continue
            short, full = _words(child.source_text), _words(parent.source_text)
            if len(short) < 3 or short not in full or _shared_ink(inner, [outer]) < 0.75:
                continue
            x, y, r, b = child.approx_bbox
            a, t, c, d = parent.approx_bbox
            union = min(x, a), min(y, t), max(r, c), max(b, d)
            if _area(union) > min(8_000_000, 1.25 * _area(outer.bounds)):
                continue
            if any(
                _intersection(union, it.approx_bbox) for it in items if it is not child and it is not parent
            ):
                continue
            removed.add(child.reading_order)
            merged[parent.reading_order] = parent.model_copy(update={"approx_bbox": union})
            break
    if not removed:
        return items
    kept = [merged.get(it.reading_order, it) for it in items if it.reading_order not in removed]
    return [it.model_copy(update={"reading_order": i}) for i, it in enumerate(kept, 1)]
