"""Cross-check dense, unballooned lettering with local line detection."""

from dataclasses import replace
from statistics import median

from . import highres
from .quality import _area


def edge_page(project, page_id):
    order = project.page_order
    return bool(order) and page_id in (order[0], order[-1])


def _contains_center(region, box):
    x, y, r, b = region.bounds
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    return x <= cx < r and y <= cy < b and (region.mask is None or region.mask.getpixel((cx - x, cy - y)) > 0)


def _rows(lines, bounds, *, minimum=3):
    """Accept a stack only if it covers the block and no two rows compete for a baseline."""
    if not minimum <= len(lines) <= 32:
        return ()
    lines = sorted(lines, key=lambda box: box[1])
    x, y, r, b = bounds
    height = median(d - t for _, t, _, d in lines)
    if any(not 0.6 * height <= d - t <= 1.65 * height for _, t, _, d in lines):
        return ()
    if any(not 0.58 * height <= q[1] - p[1] <= 1.8 * height for p, q in zip(lines, lines[1:])):
        return ()
    if lines[0][1] > y + 0.65 * height or lines[-1][3] < b - 0.65 * height:
        return ()
    if max(u - a for a, _, u, _ in lines) < 0.65 * (r - x):
        return ()
    # Adjacent detector boxes can overlap by a few pixels. Split at their shared baseline gap.
    cuts = [y] + [(p[3] + q[1]) // 2 for p, q in zip(lines, lines[1:])] + [b]
    result = []
    for i, (a, t, u, d) in enumerate(lines):
        row = max(a, x), max(t, cuts[i]), min(u, r), min(d, cuts[i + 1])
        if min(row[2] - row[0], row[3] - row[1]) < 9:
            return ()
        result.append(row)
    return tuple(result)


def _supplement(lines):
    """Admit only aligned stacks of horizontal lines outside all known lettering."""
    groups = []
    for box in sorted(lines, key=lambda row: row[1]):
        x, y, r, b = box
        for group in reversed(groups):
            a, t, u, d = group[-1]
            if (
                0.65 * (b - y) <= d - t <= 1.5 * (b - y)
                and 0.6 * (b - y) <= y - t <= 1.6 * (b - y)
                and (min(r, u) - max(x, a) >= 0.6 * min(r - x, u - a))
            ):
                group.append(box)
                break
        else:
            groups.append([box])
    for group in groups:
        if len(group) < 3:
            continue
        x, y, r, b = zip(*group, strict=True)
        bounds = min(x), min(y), max(r), max(b)
        rows = _rows(group, bounds)
        if rows and _area(bounds) <= 8_000_000:
            yield highres.Instance("text", bounds, None, None, rows)


def inspect(image, language, checkpoint, *, edge=False):
    from .local_ocr import _regions

    regions = highres.detect(image, checkpoint)
    if regions is None:
        return None
    bubbles = [it for it in regions if it.role == "bubble"]
    outside = [
        it
        for it in regions
        if it.role == "text" and not any(_contains_center(bubble, it.bounds) for bubble in bubbles)
    ]
    candidates = {
        it.bounds: []
        for it in outside
        if it.bounds[2] - it.bounds[0] >= max(50, image.width * 0.08) and it.bounds[3] - it.bounds[1] >= 36
    }
    if not edge and not candidates:
        return regions
    rows = _regions(image, language, checkpoint, regions_only=True)
    known = [it.bounds for it in regions if it.role in {"text", "sfx"}]
    uncovered = []
    for row, _ in rows:
        x, y, r, b = row
        if b - y < 9 or r - x < 2.4 * (b - y):
            continue
        owner = max(candidates, key=lambda box: highres._overlap(box, row), default=None)
        if owner and highres._overlap(owner, row) >= 0.60 * _area(row):
            candidates[owner].append(row)
        elif not any(highres._overlap(box, row) for box in known) and not any(
            _contains_center(bubble, row) for bubble in bubbles
        ):
            uncovered.append(row)
    result = []
    for it in regions:
        lines = (
            _rows(candidates[it.bounds], it.bounds) if it.role == "text" and it.bounds in candidates else ()
        )
        if lines and len(lines) == it.bullets:
            lines = tuple((it.bounds[0], y, r, b) for _, y, r, b in lines)
        result.append(replace(it, lines=lines) if lines else it)
    for it in _supplement(uncovered):
        if not any(highres._overlap(box, it.bounds) for box in known):
            result.append(it)
            known.append(it.bounds)
    return tuple(result)
