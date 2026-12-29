"""Compute conservative inscribed areas independently of the ink-removal mask."""

from .errors import DomainError
from .lettering_style import handwritten_ink, text_style
from .linebreak import structured
from .quality import _area, _intersection
from .typesetting import SourceTypography, lettering
from .vision_models import balloons
from .strips import plan_strips, iter_strips

_MAX_SHARED_ITEMS = 12


def _contains(rect, x, y):
    return rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


def _inscribed(mask, anchor, corners, paper, *, split=False):
    import cv2
    import numpy as np

    h, w = mask.shape
    x, y = anchor
    if not (0 <= x < w and 0 <= y < h and mask[y, x]):
        return None
    radius = max(3, min(18, min(w, h) // 16))
    # Keep the balloon tail, panel rules, outlines and illustrated edges out of usable space.
    safe = cv2.erode(
        mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    gray = np.array(paper.convert("L"))
    background = int(np.median(gray[safe > 0])) if safe.any() else 0
    if background < 160:
        return None
    # Average halftone dots at the scale of a glyph stroke. Still reject dark line art.
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    safe[gray < min(160, background - 48)] = 0
    if not safe[y, x]:
        return None
    best = _inner_box(safe, x, y, split)
    if split:
        other = _inner_box(safe.T, y, x, split)
        if other and (not best or _area(other) > _area(best)):
            best = other[1], other[0], other[3], other[2]
    if not best:
        return None
    return tuple(v + corners[i % 2] for i, v in enumerate(best)), safe


def _inner_box(safe, x, y, split):
    import numpy as np

    h, w = safe.shape
    row = safe[:, x]
    before, after = np.flatnonzero(~row[:y].astype(bool)), np.flatnonzero(~row[y:].astype(bool))
    top, bottom = (int(before[-1]) + 1 if len(before) else 0), (int(after[0]) + y if len(after) else h)
    best = None
    for fraction in (1, 0.92, 0.84, 0.76, 0.68, 0.60, 0.52):
        margin = round((bottom - top) * (1 - fraction) / 2)
        height = bottom - top - 2 * margin
        starts = [top + margin]
        if split:
            # A diagonal neck can pull the midpoint away from the body of the balloon.
            starts.append(max(top, min(y - height // 2, bottom - height)))
        for t in starts:
            b = t + height
            if height < 10 or not t <= y < b:
                continue
            valid = safe[t:b].all(axis=0)
            a, z = np.flatnonzero(~valid[:x]), np.flatnonzero(~valid[x:])
            left, right = (int(a[-1]) + 1 if len(a) else 0), (int(z[0]) + x if len(z) else w)
            box = (left, t, right, b)
            if right - left >= 10 and (not best or _area(box) > _area(best)):
                best = box
    return best


def _balloons(original, checkpoint, instances):
    import numpy as np
    from .vision_models import _model

    if instances is not None:
        for it in instances:
            if it.role == "bubble" and it.mask is not None:
                yield it.bounds, np.asarray(it.mask), (0, original.height)
    elif _model("bubble-seg"):
        strips = plan_strips(original, max_height=2048, overlap=128)
        for part, tile in zip(strips, iter_strips(original, strips), strict=True):
            checkpoint()
            with tile:
                regions = balloons(tile)
            for (x, y, r, b), mask in regions:
                yield (x, y + part.top, r, b + part.top), mask, (part.keep_top, part.keep_bottom)


def _contour_rooms(outer, mask, selected):
    """Separate touching balloons only when each dialogue owns a distinct core."""
    if not 2 <= len(selected) <= _MAX_SHARED_ITEMS or any(
        item.locked or item.layout or item.block_type != "dialogue" for item, _, _ in selected
    ):
        return None
    import cv2
    import numpy as np

    # Adapted from KeeE-dor/manga-remake-ui, scripts/layout/mask.py
    # (_extract_bubble_rooms and _split_touching_bubble, MIT, see LICENSE.manga-remake-ui).
    x, y = outer[:2]
    centers = [(cy - y, cx - x) for _, cx, cy in selected]
    clearance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    # Leave a quarter of the shallowest anchor's clearance inside its core.
    inset = 0.75 * min(clearance[pt] for pt in centers)
    owners = cv2.distanceTransformWithLabels(
        (clearance <= inset).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
    )[1]
    labels = [int(owners[pt]) for pt in centers]
    if len(set(labels)) != len(selected) or owners.max() != len(selected):
        return None
    owners[mask == 0] = 0
    rooms = []
    for row, label in zip(selected, labels, strict=True):
        box = row[0].approx_bbox
        a, t, r, b = box
        if _intersection(outer, box) != box or not np.all(owners[t - y : b - y, a - x : r - x] == label):
            return None
        part = cv2.compare(owners, label, cv2.CMP_EQ)
        # Nearest-core assignment can pick up disconnected scraps of a detector mask.
        seed = row[1] - x, row[2] - y
        _, _, _, (left, top, width, height) = cv2.floodFill(part, None, seed, 1)
        bounds = (x + left, y + top, x + left + width, y + top + height)
        connected = cv2.compare(part[top : top + height, left : left + width], 1, cv2.CMP_EQ)
        rooms.append((bounds, connected, row))
    return rooms


def _rooms(outer, mask, selected):
    """Split shared balloons only along gaps that keep both source boxes intact."""
    if len(selected) == 1:
        yield outer, mask, selected[0]
    elif 1 < len(selected) <= _MAX_SHARED_ITEMS:
        cuts = []
        for axis in (0, 1):
            ordered = sorted(selected, key=lambda row: row[0].approx_bbox[axis])
            end = 0
            for i in range(1, len(ordered)):
                end = max(end, ordered[i - 1][0].approx_bbox[axis + 2])
                start = ordered[i][0].approx_bbox[axis]
                if start >= end:
                    cuts.append((start - end, axis, (end + start) // 2, ordered[:i], ordered[i:]))
        if cuts:
            _, axis, cut, first, second = max(cuts, key=lambda c: c[0])
            x, y, r, b = outer
            if axis:
                yield from _rooms((x, y, r, cut), mask[: cut - y], first)
                yield from _rooms((x, cut, r, b), mask[cut - y :], second)
            else:
                yield from _rooms((x, y, cut, b), mask[:, : cut - x], first)
                yield from _rooms((cut, y, r, b), mask[:, cut - x :], second)


def _covers_text(bounds, shape, box):
    import numpy as np

    overlap = _intersection(bounds, box)
    if not overlap:
        return False
    x, y = bounds[:2]
    a, t, r, b = overlap
    return np.count_nonzero(shape[t - y : b - y, a - x : r - x]) >= 0.10 * _area(box)


def _room_areas(clean, rooms, pending, checkpoint, *, split=False):
    import cv2

    areas = {}
    for outer, mask, (item, cx, cy) in rooms:
        if item.item_id not in pending:
            continue
        checkpoint()
        x, y = outer[:2]
        with clean.crop(outer) as paper:
            inside = _inscribed(mask, (cx - x, cy - y), outer, paper, split=split)
        if not inside:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = []
        if contours:
            curve = max(contours, key=cv2.contourArea)
            simplified = cv2.approxPolyDP(curve, max(1, cv2.arcLength(curve, True) * 0.006), True)
            outline = [(int(a) + x, int(b) + y) for a, b in simplified.reshape(-1, 2)[:160]]
        areas[item.item_id] = (outer, inside[0], outline, inside[1])
    return areas


def plan_areas(clean, original, items, checkpoint, *, instances=None, outside=None):
    areas = {}
    centers = []
    observed, covered = set(), set()
    for it in items:
        x, y, r, b = it.approx_bbox
        centers.append((it, (x + r) // 2, (y + b) // 2))
    for bounds, shape, (start, end) in _balloons(original, checkpoint, instances):
        if not shape.any():
            continue
        selected = []
        for it, cx, cy in centers:
            if _contains(bounds, cx, cy) and shape[cy - bounds[1], cx - bounds[0]]:
                selected.append((it, cx, cy))
                covered.add(it.item_id)
            elif outside is not None and start <= cy < end and it.item_id not in covered:
                observed.add(it.item_id)
                if _covers_text(bounds, shape, it.approx_bbox):
                    covered.add(it.item_id)
        pending = {it.item_id for it, _, cy in selected if start <= cy < end and it.item_id not in areas}
        if not pending:
            continue
        rooms = None
        if len(pending) == len(selected) and len(selected) > 1:
            checkpoint()
            rooms = _contour_rooms(bounds, shape, selected)
        planned = _room_areas(clean, rooms, pending, checkpoint, split=True) if rooms else {}
        # Keep the whole group on one partition if a core fails the clean-paper check.
        if planned.keys() != pending:
            planned = _room_areas(clean, _rooms(bounds, shape, selected), pending, checkpoint)
        areas.update(planned)
    if outside is not None:
        # A failed inset or a missing detector is not evidence of an exterior note.
        outside.update(observed - covered)
    return areas


def _profile(ink, *, columns=None):
    """Measure typical line width, length and inter-line gap, discounting ruby and specks."""
    import numpy as np

    projection = ink.sum(axis=0)
    # Koharu's profile threshold separates columns joined by a few edge pixels.
    present = projection > projection.max() / 8
    edges = np.flatnonzero(np.diff(np.r_[False, present, False]))
    starts, ends = edges[::2], edges[1::2]
    widths = ends - starts
    weights = np.add.reduceat(projection * present, starts)
    order = widths.argsort()
    # A second ink-weighted median over the broader runs discounts narrow kana.
    for _ in range(2):
        cumulative = weights[order].cumsum()
        typical = widths[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]
        order = order[widths[order] >= typical]
    main = widths > max(1, typical / 2)
    starts, ends = starts[main], ends[main]
    if not len(starts):
        return 0, 0, 0
    lengths = []
    for a, b in zip(starts, ends, strict=True):
        positions = np.flatnonzero(ink[:, a:b].any(axis=1))
        lengths.append(positions[-1] - positions[0] + 1)
        if columns is not None and b - a >= 0.62 * typical and lengths[-1] >= 0.8 * typical:
            columns.append(int(lengths[-1]))
    gap = np.median(starts[1:] - ends[:-1]) if len(starts) > 1 else 0
    return int(typical), float(np.median(lengths)), float(gap)


def measure_source(tile, support=None, *, annotation=False):
    """Read direction and character scale before removing the source lettering."""
    import numpy as np

    gray = np.asarray(tile.convert("L"))
    ink = gray > 178 if np.median(gray) < 125 else gray < 155
    if support is not None:
        ink &= np.asarray(support) > 0
    if not ink.any() or ink.mean() > 0.50:
        return "auto", None
    ys, xs = np.where(ink)
    w, h = 1 + int(xs.max() - xs.min()), 1 + int(ys.max() - ys.min())
    columns = []
    cw, ch, cg = _profile(ink, columns=columns)
    rh, rw, rg = _profile(ink.T)
    # In a short single column, a narrow ruby run can look like two long rows.
    ruby = cg == 0 and h >= 1.2 * w and ch >= 1.8 * cw and 1.25 * cw <= w <= 1.8 * cw
    if h >= 3.5 * w or ruby or (cw and ch >= 3 * cw and cg > rg and cg >= 1.5 * rg):
        direction = "vertical"
    elif rh and rw >= 3 * rh and rg > cg and rg >= 1.5 * cg:
        direction = "horizontal"
    elif h >= w * 1.2:
        direction = "vertical"
    elif w >= h * 1.2:
        direction = "horizontal"
    else:
        direction = "auto"

    width, length = (cw, ch) if direction == "vertical" else (rh, rw)
    if support is None:
        return direction, None
    handwritten = handwritten_ink(gray, ink, annotation=annotation)
    if direction == "auto" or length < 1.8 * width:
        # A compact note can have a clear pen style but no reliable size or column grid.
        return direction, SourceTypography(None, False, 0, handwritten=True) if handwritten else None
    if width < 16:
        # Several long, separate columns can establish a compact label's
        # size even when its strokes are too thin to infer font weight.
        if direction == "vertical" and width >= 10 and cg > 0 and ch >= 3 * width:
            return direction, SourceTypography(16, False, cg / width)
        return direction, None
    # Twice the ink area divided by its perimeter estimates stroke thickness.
    padded = np.pad(ink, 1)
    edges = sum(np.count_nonzero(np.diff(padded, axis=axis)) for axis in (0, 1))
    thickness = 2 * len(xs) / int(edges)
    weight = (thickness - 0.55) / width
    bold = weight >= 0.085
    return direction, SourceTypography(
        round(width * 1.1),
        bold,
        cg / width if direction == "vertical" else 0,
        handwritten=handwritten,
        weight=weight,
        columns=tuple(reversed(columns)) if direction == "vertical" else (),
    )


def writing_direction(tile, support=None):
    return measure_source(tile, support)[0]


def _auto_direction(item, hint, language):
    original = item.approx_bbox
    from unicodedata import east_asian_width

    letters = [c for c in item.target_text if c.isalnum()]
    cjk = sum(east_asian_width(c) in "WF" for c in letters)
    target = language.casefold().replace("_", "-").split("-")[0]
    if (
        structured(item.target_text)
        or structured(item.source_text)
        or (item.block_type == "narration" and item.source_text.count("\n") >= 2)
    ):
        return "horizontal"
    if target in {"ko", "korean", "한국어", "韩语", "韓語", "en", "english", "英语", "英語"}:
        return "horizontal"
    elif (
        letters
        and cjk * 2 < len(letters)
        and target not in {"ja", "zh", "japanese", "chinese", "traditional chinese", "日本語", "中文"}
    ):
        return "horizontal"
    # In short reactions a row of spaced dots can look like several tall, narrow glyphs.
    elif (
        hint == "vertical"
        and item.block_type == "dialogue"
        and not (item.locked or item.layout)
        and 0 < len(letters) <= 2
        and cjk
        and original[2] - original[0] >= 2 * (original[3] - original[1])
        and any(c in item.target_text for c in "…⋯!?！？")
    ):
        return "horizontal"
    elif hint != "auto":
        return hint
    elif original[3] - original[1] >= 1.2 * (original[2] - original[0]):
        return "vertical"
    else:
        return "horizontal"


def trim_art(clean, box):
    """Leave clearance above line art entering an exterior caption from below."""
    import cv2
    import numpy as np

    x, y, r, b = box
    w, h = r - x, b - y
    if not 30 <= w <= 420 or not 50 <= h <= 640:
        return None
    with clean.crop(box) as tile:
        gray = np.asarray(tile.convert("L"))
    if np.mean(gray >= 210) < 0.83:
        return None
    _, _, parts, _ = cv2.connectedComponentsWithStats((gray < 115).astype("uint8"))
    tops = [
        int(t)
        for _, t, width, height, area in parts[1:]
        if t + height >= h - 1 and 0.62 * h <= t <= 0.94 * h and width >= 0.12 * w and area >= 20
    ]
    if tops:
        return (x, y, r, y + min(tops) - 3)
    return None


def fit(
    item,
    region,
    direction,
    preferred,
    size,
    hint="auto",
    *,
    language="",
    page_size=None,
    trial_size=None,
    source=None,
    lettering_options=None,
    outside=False,
    inset=None,
):
    x, y, r, b = item.approx_bbox
    original = (x, y, r, b)
    balloon = None
    if region:
        balloon, safe = region[:2]
        if len(region) > 3 or (safe[2] - safe[0]) * (safe[3] - safe[1]) >= 0.85 * (r - x) * (b - y):
            x, y, r, b = safe
    style = item.layout
    automatic = not item.locked and not (style and (style.bounds or style.font_size))
    face_style = text_style(item, source, lettering_options, outside=outside) if automatic else ""
    auto_dialogue = automatic and item.block_type == "dialogue"
    if not auto_dialogue or (source and source.size is None):
        source = None
    typical = max(14, round(size[0] / 39))
    if region and item.block_type == "dialogue":
        # A source block spanning several columns overestimates the original glyph size.
        preferred = max(round(0.85 * typical), min(preferred or typical, round(1.12 * typical)))
        if source and source.size <= 1.85 * typical:
            preferred = max(round(0.9 * typical), min(source.size, round(1.6 * typical)))
        else:
            source = None
    else:
        if source and hint == "vertical":
            preferred = min(preferred or source.size, source.size, round(1.12 * typical))
        source = None
    if page_size is not None:
        preferred = min(preferred or page_size, page_size)
    if trial_size is not None and auto_dialogue and not style:
        preferred = trial_size
    if inset and not region and automatic:
        x, y, r, b = inset
    if style:
        if style.bounds:
            x, y, r, b = style.bounds
        preferred = style.font_size or preferred
        direction = style.direction if style.direction != "auto" else direction
    if not (0 <= x < r <= size[0] and 0 <= y < b <= size[1]):
        raise DomainError("TEXT_OVERFLOW", "Layout is outside the page")
    if direction == "auto":
        direction = _auto_direction(item, hint, language)
    fixed = bool(style and style.font_size_mode == "fixed")
    manual = bool(style and style.bounds)
    options = dict(
        spacing=style.spacing if style else 0,
        fixed=fixed,
        language=language,
        protected=(item.speaker,),
        face_style=face_style,
        punctuation=lettering_options.punctuation if lettering_options and auto_dialogue else "original",
        bundled=lettering_options is not None,
        source=source,
        source_text=item.source_text if auto_dialogue else None,
        balance=auto_dialogue,
    )
    bounds = x, y, r, b
    flow = "manual" if manual else "rectangle"
    alpha = None
    has_shape = region and len(region) > 3 and not manual and len(item.target_text) <= 320
    if has_shape:
        a, t, right, bottom = balloon
        inner = (x - a, y - t, r - a, b - t)
        try:
            alpha = lettering(
                item.target_text,
                (right - a, bottom - t),
                direction,
                preferred,
                contour=(region[3], inner),
                **options,
            )
        except DomainError as exc:
            if exc.code not in {"TEXT_OVERFLOW", "FIXED_SIZE_OVERFLOW"}:
                raise
    if alpha:
        flow = "contour"
    if not alpha or alpha.info["fit_size"] < (preferred or 180):
        try:
            rect = lettering(item.target_text, (r - x, b - y), direction, preferred, **options)
        except DomainError as exc:
            if not alpha or exc.code not in {"TEXT_OVERFLOW", "FIXED_SIZE_OVERFLOW"}:
                raise
        else:
            if not alpha or rect.info["fit_size"] > alpha.info["fit_size"]:
                if alpha:
                    alpha.close()
                alpha = rect
                flow = "manual" if manual else "rectangle"
            else:
                rect.close()
    if flow == "contour":
        bounds = balloon
    return (
        bounds,
        alpha,
        {
            "detected": original,
            "balloon": balloon,
            "outline": region[2] if region and len(region) > 2 else [],
            "safe": region[1] if region else original,
            "bounds": bounds,
            "size": alpha.info["font_size"],
            "direction": alpha.info["direction"],
            "font": alpha.info["font"],
            "font_hash": alpha.info["font_hash"],
            "flow": flow,
            "requested_size": style.font_size if style else None,
            "size_mode": "fixed" if fixed else "limit" if style and style.font_size else "auto",
            "fallback": None if flow != "rectangle" else "inscribed" if region else "no_safe_contour",
        },
    )
