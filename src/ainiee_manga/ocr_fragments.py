"""Recover fragmented columns and overlooked outlined headings for local review."""

from collections.abc import Iterator
from functools import reduce
from statistics import median

from .errors import DomainError
from .highres import _overlap
from .information import _supplement
from .margins import V6_REVIEW_TONE, peripheral
from .models import Observation
from .ocr_review import MAX_SUPPLEMENTS, protected_bounds
from .planning import digest
from .quality import Box, _area, _intersection
from .region_review import _recrop_size


def _isolated(bounds, instances, occupied):
    if any(_intersection(bounds, box) for box in occupied):
        return False
    for region in instances:
        overlap = _intersection(bounds, region.bounds)
        if overlap and (region.role != "panel" or overlap != bounds):
            return False
    return True


def _column(stack, cells, boxes):
    # _supplement clips rows at their seams. Recover original owners, including any competing detections.
    bounds = stack.bounds
    group = []
    for box in boxes:
        common = _intersection(bounds, box)
        if common:
            if common != box or box not in cells:
                return ()
            group.append(box)
    if len(group) != len(stack.lines):
        return ()
    group.sort(key=lambda b: b[1])
    width = median(r - x for x, _, r, _ in group)
    centers = [(x + r) / 2 for x, _, r, _ in group]
    if max(centers) - min(centers) > 0.3 * width:
        return ()
    # A close baseline peer can indicate a table of horizontal labels.
    x, y, r, b = bounds
    band = x - 0.5 * width, y, r + 0.5 * width, b
    if any(box not in group and _intersection(band, box) for box in boxes):
        return ()
    return tuple(group)


def vertical_groups(image, rows, instances, occupied) -> Iterator[tuple[Box, ...]]:
    """Yield original boxes in reading order. A proposed group never grants permission to erase."""
    from .scene_detection import validated_quad

    if len(rows) < 3:
        return
    try:
        import cv2
    except ImportError:
        return

    boxes = []
    cells = set()
    for box, _, quad in rows:
        box = tuple(box)
        boxes.append(box)
        x, y, r, b = box
        w, h = r - x, b - y
        if min(w, h) <= 0 or max(w, h) > 1.4 * min(w, h):
            continue
        points = validated_quad(image.size, box, quad)
        if points is not None and cv2.contourArea(points.astype("float32")) >= 0.8 * _area(box):
            cells.add(box)
    for stack in _supplement(sorted(cells)):
        if not _recrop_size(stack.bounds) or not _isolated(stack.bounds, instances, occupied):
            continue
        if group := _column(stack, cells, boxes):
            yield group


def _enclosed_heading(gray, baseline, top):
    """A band of large light interiors bounded by dark outlines can be invisible to line detection."""
    import cv2

    from .quantities import _bands

    rules = _bands((gray < 170).mean(axis=1) >= 0.90)
    if len(rules) < 2:
        return None
    (a, y), (b, end) = rules[-2:]
    x, t, r, d = baseline
    height = b - y
    if (
        len(gray) - end > 0.4 * (d - t)
        or not 1.45 * (d - t) <= height <= 4 * (d - t)
        or max(y - a, end - b) > 0.12 * height
    ):
        return None
    ink = gray[y:b] < 145
    if not 0.12 <= ink.mean() <= 0.48:
        return None
    stats = cv2.connectedComponentsWithStats((~ink).astype("uint8"))[2][1:]
    interiors = sorted(
        (left, left + width)
        for left, _, width, h, area in stats.tolist()
        if 0 < left
        and left + width < r - x
        and 0.5 * height <= h
        and 0.25 * height <= width <= 1.2 * height
        and 0.08 * height**2 <= area < 0.90 * width * h
    )
    if len(interiors) < 3:
        return None
    left, right = interiors[0]
    for start, stop in interiors[1:]:
        if start - right > 0.35 * height:
            return None
        right = max(right, stop)
    if right - left < max(2.5 * height, 0.5 * (r - x)):
        return None
    # Interior components omit the outer ink. Leave a narrow rim within the inspected strip.
    rim = max(1, round(height * 0.06))
    return max(x, x + left - rim), top + y, min(r, x + right + rim), top + b


def _headings(image, rows, instances, occupied):
    import numpy as np

    # Search only above wide text lines on dense pages, not across the entire artwork.
    wide = [
        box
        for box, _, _ in rows
        if 8 <= box[3] - box[1] <= 96 and 6 * (box[3] - box[1]) <= box[2] - box[0] <= 1600
    ]
    if len(wide) < 3:
        return
    pitch = median(b - y for x, y, r, b in wide)
    for line in sorted(wide, key=lambda box: box[1])[:16]:
        x, y, r, b = line
        top = max(0, y - 5 * (b - y))
        if y - top < 1.5 * pitch or not 0 <= x < r <= image.width or y > image.height:
            continue
        with image.crop((x, top, r, y)) as strip, strip.convert("L") as gray:
            if "A" in strip.getbands() and strip.getextrema()[-1][0] < 255:
                continue
            box = _enclosed_heading(np.asarray(gray), line, top)
        if not box or not _recrop_size(box) or not _isolated(box, instances, occupied):
            continue
        if any(_overlap(box, other) > 0.25 * min(_area(box), _area(other)) for other, _, _ in rows):
            continue
        yield box


def _fragments(plan, group, by_box):
    """Only single, stable local readings can contribute to a confirmed geometric grouping."""
    parts = []
    for box in group:
        item = by_box.get(box)
        if not item or len(item.source_text) != 1 or box in plan.cross.pending:
            return ()
        target = plan.targets.get(digest([item.source_text, box]))
        if (
            not target
            or target["kind"] != "supplement"
            or target["fallback"]
            or target.get("rectified")
            or len(target["reads"]) != 1
        ):
            return ()
        parts.append(dict(box=box, read=target["reads"][0]))
    return parts


def _read(plan, bounds):
    from .local_ocr import _margin_label, _supplement_text, _usable_crop_text

    if plan.checkpoint:
        plan.checkpoint()
    plan.counts["supplement_reads"] += 1
    text = _supplement_text(plan.image, bounds, None, plan.cross)
    if (
        not _usable_crop_text(text)
        or len(text) < 2
        or peripheral(bounds, plan.image.size, text)
        or _margin_label(plan.image, bounds, text)
    ):
        return ""
    return text


def _recover(plan, items, additions):
    by_box = {item.approx_bbox: item for item in additions}
    limit = min(MAX_SUPPLEMENTS, plan.counts["supplement_reads"] + 4)
    for group in vertical_groups(plan.image, plan.rows, plan.instances, plan.occupied):
        if plan.counts["supplement_reads"] >= limit:
            return
        parts = _fragments(plan, group, by_box)
        if not parts or all(by_box[box].source_text.isascii() for box in group):
            continue
        bounds = reduce(protected_bounds, group)
        if any(_intersection(bounds, item.approx_bbox) for item in items):
            continue
        text = _read(plan, bounds)
        if bounds in plan.cross.pending or text != "".join(by_box[box].source_text for box in group):
            continue
        members = [by_box[box] for box in group]
        first = min(additions.index(item) for item in members)
        joined = members[0].model_copy(update={"approx_bbox": bounds, "source_text": text})
        plan.cross.bind(
            joined, bounds, "supplement", plan.instances, probe=dict(local_only=True, fragments=parts)
        )
        for member in members:
            del plan.targets[digest([member.source_text, member.approx_bbox])]
            del by_box[member.approx_bbox]
        additions[:] = [it for it in additions if it.approx_bbox not in group]
        additions.insert(first, joined)
        plan.record("vertical", bounds, bounds, scale=2, lines=group, layout=bounds, local_only=True)
        plan.counts["vertical_columns"] += 1
        plan.counts["supplement_kept"] -= len(group) - 1
        for index, item in enumerate(additions, len(items) + 1):
            item.reading_order = index

    for box in _headings(plan.image, plan.rows, plan.instances, plan.occupied):
        if plan.counts["supplement_reads"] >= limit or len(items) + len(additions) >= 1000:
            break
        if any(
            _overlap(box, it.approx_bbox) >= 0.25 * min(_area(box), _area(it.approx_bbox))
            for it in items + additions
        ):
            continue
        text = _read(plan, box)
        if not text:
            continue
        item = Observation(
            reading_order=len(items) + len(additions) + 1,
            approx_bbox=box,
            source_text=text,
            is_mark=True,
            block_type="other",
            tone=V6_REVIEW_TONE,
        )
        plan.cross.bind(item, box, "supplement", plan.instances, probe=dict(local_only=True, outlined=True))
        plan.record("outlined", box, box, scale=2, layout=box, local_only=True)
        plan.counts["outlined_headings"] += 1
        plan.counts["supplement_kept"] += 1
        additions.append(item)


def recover(plan, items, additions):
    """Run after ordinary supplements so failed or conflicting probes cannot evict them."""
    try:
        import cv2
    except ImportError:
        return
    try:
        _recover(plan, items, additions)
    except DomainError as exc:
        plan.failed(exc)
    except (cv2.error, ImportError, OSError, ValueError, RuntimeError):
        plan.warn("ocr_supplement_failed")
