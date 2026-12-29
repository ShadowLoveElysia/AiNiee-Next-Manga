"""Match line polygons and recover tilted text from a single local page."""

from dataclasses import dataclass, replace
from math import atan2, degrees, hypot
from statistics import median

from . import highres, local_ocr
from .autocheck import OCR_ERRORS
from .errors import DomainError
from .information import _contains_center
from .quality import _area, _intersection


@dataclass(frozen=True, slots=True)
class Row:
    corners: tuple
    width: int
    height: int
    angle: float
    skew: float = 0.0
    aligned: bool = False
    size: int | None = None


def candidate(item):
    return (
        not item.locked
        and not item.layout
        and not item.is_mark
        and not item.keep_original
        and item.block_type in ("dialogue", "narration")
        and not item.tone
        and _line_box(item.approx_bbox)
    )


def _line_box(box):
    x, y, r, b = box
    return 80 <= r - x <= 1600 and 15 <= b - y <= 560 and r - x >= 1.65 * (b - y) and _area(box) <= 350_000


def _measure(corners):
    a, b, c, d = corners
    dx, dy = (b - a + c - d) / 2
    width = round(hypot(dx, dy))
    height = round((hypot(*(d - a)) + hypot(*(c - b))) / 2)
    return width, height, degrees(atan2(dy, dx))


def _match(box, quads):
    import cv2
    import numpy as np

    for quad in quads:
        if len(quad) != 4:
            continue
        xs, ys = zip(*quad, strict=True)
        rect = min(xs), min(ys), max(xs), max(ys)
        overlap = _intersection(box, rect)
        if not overlap or _area(overlap) < 0.84 * max(_area(box), _area(rect)):
            continue
        corners = np.float32(quad)
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
            continue
        if min(xs) < box[0] - 1 or min(ys) < box[1] - 1 or max(xs) > box[2] + 1 or max(ys) > box[3] + 1:
            continue
        width, height, angle = _measure(corners)
        if 15 <= height <= 180 and width >= 3.2 * height and abs(angle) <= 38:
            return Row(tuple(quad), width, height, angle)
    return None


def validated_quad(size, box, quad):
    """Accept a finite convex polygon only for its exact PP-OCR floor/ceil owner on the page."""
    import cv2
    import numpy as np

    x, y, r, bottom = box
    if not (0 <= x < r <= size[0] and 0 <= y < bottom <= size[1]) or _area(box) > 350_000:
        return None
    try:
        points = np.asarray(quad, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return None
    inset = np.concatenate((points.min(axis=0) - box[:2], box[2:] - points.max(axis=0)))
    if inset.min() < 0 or inset.max() >= 1 or not cv2.isContourConvex(np.float32(points)):
        return None
    return points


def supplement_row(size, box, quad):
    """Accept only oriented line detections that can be rectified without changing the reading axis."""
    import numpy as np

    points = validated_quad(size, box, quad)
    if points is None:
        return None
    # PP-OCR may start on a vertical edge. Rotate the index, never mirror or transpose the text.
    edges = np.roll(points, -1, axis=0) - points
    directions = np.degrees(np.arctan2(edges[:, 1], edges[:, 0]))
    start = int(np.argmin(abs(directions)))
    tilts = (np.roll(directions, -start) - (0, 90, 180, 270) + 180) % 360 - 180
    if np.max(abs(tilts)) >= 45 or np.ptp(tilts) > 15:
        return None
    lengths = np.linalg.norm(edges, axis=1).reshape(2, 2)
    if np.any(lengths.max(axis=0) > 1.35 * lengths.min(axis=0)):
        return None

    corners = np.roll(points, -start, axis=0)
    width, height, angle = _measure(corners)
    if min(width, height) < 7 or not 14 <= max(width, height) <= 1600 or width * height > 350_000:
        return None
    if height > width:
        a, b, c, d = corners
        dx, dy = d - a + c - b
        angle = degrees(atan2(-dx, dy))
    if max(width, height) < 1.25 * min(width, height) or not 5 <= round(abs(angle), 6) <= 38:
        return None
    return Row(tuple(map(tuple, corners.tolist())), width, height, angle)


def _align(row, rows):
    """Estimate character slant from the displacement of neighbouring line starts."""
    import numpy as np

    quad = np.float32(row.corners)
    axis = (quad[1] - quad[0]) / np.linalg.norm(quad[1] - quad[0])
    slopes = []
    heights = [row.height]
    for other in rows:
        if other is row or abs(other.angle - row.angle) > 3:
            continue
        if not 0.7 <= other.height / row.height <= 1.4:
            continue
        v = np.float32(other.corners[0]) - quad[0]
        down = float(v @ (-axis[1], axis[0]))
        if 0.75 * row.height <= abs(down) <= 5 * row.height:
            slope = float(v @ axis) / down
            if abs(slope) <= 0.42:
                slopes.append(slope)
                heights.append(other.height)
    if len(slopes) >= 2 and max(slopes) - min(slopes) < 0.19:
        return replace(row, skew=median(slopes), aligned=True, size=round(median(heights)))
    return row


def detect(image, active, checkpoint, instances=None):
    bubbles = [r for r in instances or () if r.role in ("bubble", "sfx")]
    candidates = [
        it for it in active if candidate(it) and not any(_contains_center(b, it.approx_bbox) for b in bubbles)
    ]
    if not candidates or len(candidates) > 100 or not local_ocr.available():
        return {}
    try:
        quads = local_ocr.line_quads(image, checkpoint=checkpoint)
    except DomainError as exc:
        if exc.code in OCR_ERRORS:
            return {}
        raise
    rows = {}
    for item in candidates:
        checkpoint()
        row = _match(item.approx_bbox, quads)
        if row:
            rows[item.item_id] = row
    return _plan(rows)


def _plan(rows):
    aligned = {key: _align(row, rows.values()) for key, row in rows.items()}
    for key, row in aligned.items():
        if row.aligned:
            continue
        # A separated header may share a plane with the rows below it.
        nearby = [
            other
            for other in aligned.values()
            if other.aligned
            and abs(other.angle - row.angle) < 2
            and 0.7 < row.height / other.height < 1.35
            and abs(other.corners[0][0] - row.corners[0][0]) < row.width * 0.55
            and abs(other.corners[0][1] - row.corners[0][1]) < row.height * 16
        ]
        if len(nearby) >= 2:
            aligned[key] = replace(row, skew=median(s.skew for s in nearby))
    return {key: r for key, r in aligned.items() if abs(r.angle) >= 2.5 or abs(r.skew) >= 0.06}


def project_glyphs(glyphs, quad, size, margin):
    """Map a padded, rectified row back to its page. Invalid geometry forces line-level review."""
    import cv2
    import numpy as np

    if not glyphs:
        return []
    w, h = size[0] - margin, size[1] - margin
    rect = np.float32([[margin, margin], [w, margin], [w, h], [margin, h]])
    try:
        transform = cv2.getPerspectiveTransform(rect, np.float32(quad))
        corners = np.float32([
            [(x, y), (r, y), (r, b), (x, b)] for x, y, r, b in (g["box"] for g in glyphs)
        ])
        projected = cv2.perspectiveTransform(corners, transform)
    except (cv2.error, ValueError):
        return []
    if not np.isfinite(projected).all():
        return []
    boxes = np.concatenate((projected.min(axis=1), projected.max(axis=1)), axis=1)
    return [dict(glyph, box=box) for glyph, box in zip(glyphs, boxes.tolist(), strict=True)]


def _warp(image, box, row, scale):
    import cv2
    import numpy as np

    quad = np.float32(row.corners) - np.float32(box[:2])
    w, h = row.width * scale, row.height * scale
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(quad, rect)
    with image.crop(box) as crop, crop.convert("RGB") as rgb:
        return cv2.warpPerspective(
            np.asarray(rgb),
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )


def _pad(flat, pixels):
    import numpy as np
    from PIL import ImageOps

    rim = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    color = tuple(map(int, np.median(rim, axis=0)))
    margin = max(2, min(6, min(flat.size) // 10))
    return ImageOps.expand(flat, margin, fill=color), margin


def supplement_crop(image, box, row):
    """Use the same 2× scale as the rectangular supplement, with only one resampling pass."""
    from PIL import Image

    pixels = _warp(image, box, row, 2)
    with Image.fromarray(pixels) as flat:
        return _pad(flat, pixels)


def _read_line(image, box, row, language, read_crop, *, cross=None):
    from PIL import Image
    from .bridge.translator import _chinese

    pixels = _warp(image, box, row, 1)
    with Image.fromarray(pixels) as flat:
        if _chinese(language):
            text, score = local_ocr.read_token(flat)
            if score >= 0.90:
                return text
        padded, margin = _pad(flat, pixels)
        with padded:
            if cross:
                return cross.read(padded, box, role="scene", margin=margin, quad=row.corners)
            return read_crop(padded).strip()


def _stack_rows(image, instances, checkpoint):
    # Only add text in a single panel. Disallow balloons, sound effects, lists
    # with bullets and any stack not supported by multiple parallel baselines.
    protected = [it for it in instances if it.role in ("bubble", "sfx") or it.bullets]
    groups = {}
    for box, _, quad in local_ocr._detected_lines(image, checkpoint, regions_only=True):
        if not _line_box(box) or any(_contains_center(it, box) for it in protected):
            continue
        panel = highres.panel_for(instances, box)
        if panel is None:
            continue
        row = _match(box, [quad])
        if row:
            groups.setdefault(panel, {})[box] = row
    for rows in groups.values():
        if not 2 <= len(rows) <= 32:
            continue
        plan = _plan(rows)
        if sum(row.aligned for row in plan.values()) < 3:
            yield from _paired_rows(plan, instances)
            continue
        # Keep isolated labels only if they share the group's slant.
        group = {box: row for box, row in plan.items() if row.aligned or row.skew}
        if 3 <= len(group) <= 16:
            yield group


def _paired_rows(plan, instances):
    # A weak detection can cover only the right ends of two oblique lines.
    # Require matching angles and a common owner before expanding either.
    for text in instances:
        if text.role != "text" or text.bullets or text.lines or (text.score or 1.0) > 0.65:
            continue
        group = {
            box: row
            for box, row in plan.items()
            if abs(row.angle) >= 5 and highres._overlap(text.bounds, box) > 0.30 * _area(box)
        }
        if len(group) != 2:
            continue
        first, second = sorted(group.values(), key=lambda row: row.corners[0][1])
        gap = second.corners[0][1] - first.corners[0][1]
        if (
            abs(first.angle - second.angle) < 4
            and 0.7 <= first.height / second.height <= 1.4
            and 0.70 * first.height <= gap <= 1.7 * first.height
            and 0.70 <= first.width / second.width <= 1.4
            and abs(first.corners[0][0] - second.corners[0][0]) <= first.height
        ):
            yield group


def _owners(group, instances):
    replaced = set()
    for region in instances:
        if region.role == "panel":
            continue
        hits = [box for box in group if highres._overlap(box, region.bounds)]
        if not hits:
            continue
        if region.role == "bubble" and not any(_contains_center(region, box) for box in hits):
            continue
        if region.role != "text" or region.bullets:
            return None
        x, y, r, b = zip(*hits, strict=True)
        enclosing = min(x), min(y), max(r), max(b)
        if len(group) == len(hits) == 2:
            if highres._overlap(region.bounds, enclosing) < 0.90 * _area(region.bounds):
                return None
            if _area(enclosing) > 2.75 * _area(region.bounds):
                return None
        else:
            if highres._overlap(region.bounds, enclosing) < 0.80 * max(
                _area(region.bounds), _area(enclosing)
            ):
                return None
            if any(highres._overlap(region.bounds, box) < 0.70 * _area(box) for box in hits):
                return None
        replaced.add(region.bounds)
    return replaced


def recover(image, language, instances, checkpoint, read_crop, *, cross=None):
    from .margins import peripheral

    if not local_ocr.available() or not any(it.role == "panel" for it in instances):
        return instances, {}
    readings = {}
    remaining = 32
    try:
        for group in _stack_rows(image, instances, checkpoint):
            replaced = _owners(group, instances)
            if replaced is None or remaining < len(group) or any(box in readings for box in group):
                continue
            remaining -= len(group)
            proposals = {}
            for box, row in group.items():
                if checkpoint:
                    checkpoint()
                text = _read_line(image, box, row, language, read_crop, cross=cross)
                if not 2 <= len(text) <= 80 or sum(c.isalnum() for c in text) < 2:
                    break
                if peripheral(box, image.size, text) or local_ocr._margin_label(image, box, text):
                    break
                proposals[box] = text
            else:
                # Replace only complete groups; a failed line must never discard its siblings.
                instances = tuple(it for it in instances if it.role != "text" or it.bounds not in replaced)
                instances += tuple(highres.Instance("text", box, None, None) for box in proposals)
                readings.update(proposals)
    except DomainError as exc:
        if exc.code not in OCR_ERRORS:
            raise
    return instances, readings
