"""Repair and project scene lettering without changing the saved script."""

from PIL import Image

from . import screen
from .errors import DomainError
from .layout import fit
from .scene_detection import Row, detect

__all__ = ["Row", "detect", "cleanup", "project"]


def _scope(row, box):
    import cv2
    import numpy as np

    x, y, r, b = box
    scope = np.zeros((b - y, r - x), np.uint8)
    cv2.fillConvexPoly(scope, np.rint(np.array(row.corners) - (x, y)).astype(np.int32), 1)
    return scope.astype(bool)


def _patches(gray, rgb, ink, level, spread, checkpoint):
    """Find phase-compatible nearby patches. Never use text or panel edges as texture."""
    import cv2
    import numpy as np

    forbidden = np.abs(gray.astype(np.float32) - level) > min(60, max(28, 3.75 * spread))
    forbidden |= ink
    result = rgb.copy()
    side = 9
    height, width = gray.shape
    for y in range(0, height, side):
        if y % (8 * side) == 0:
            checkpoint()
        for x in range(0, width, side):
            window = np.s_[y : y + side, x : x + side]
            hole = ink[window]
            if not hole.any():
                continue
            h, w = hole.shape
            a, t = max(x - 48, 0), max(y - 52, 0)
            area = np.s_[t : y + h + 52, a : x + w + 48]
            valid = cv2.boxFilter(
                forbidden[area].astype(np.uint8), cv2.CV_16U, (w, h), anchor=(0, 0), normalize=False
            )[: gray[area].shape[0] - h + 1, : gray[area].shape[1] - w + 1]
            means = cv2.boxFilter(gray[area], cv2.CV_32F, (w, h), anchor=(0, 0))[
                : valid.shape[0], : valid.shape[1]
            ]
            forbidden_patch = (valid != 0) | (np.abs(means - level) > max(8, 0.8 * spread))
            if forbidden_patch.all():
                return None
            mask = (~hole).astype(np.uint8)
            if mask.sum() >= 5:
                cost = cv2.matchTemplate(gray[area], gray[window], cv2.TM_SQDIFF, mask=mask)
            else:
                cost = np.zeros(valid.shape, np.float32)
            cost[forbidden_patch] = np.inf
            dy, dx = np.unravel_index(cost.argmin(), cost.shape)
            result[window][hole] = rgb[t + dy : t + dy + h, a + dx : a + dx + w][hole]
    return result


def _rulings(ink, height):
    """Keep long rules, excluding short glyph strokes attached at a corner."""
    import cv2
    import numpy as np

    kernel = np.ones((int(height * 1.5) | 1, 1), np.uint8)
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel.T)
    crossing = vertical & horizontal
    if crossing.any():
        # A pen stroke can touch a frame and appear to extend beyond the corner.
        span = np.ones((max(5, height // 2) | 1, 1), np.uint8)
        vertical = cv2.morphologyEx(vertical & ~crossing, cv2.MORPH_OPEN, span)
        horizontal = cv2.morphologyEx(horizontal & ~crossing, cv2.MORPH_OPEN, span.T)
    core = vertical | horizontal | crossing
    return cv2.dilate(core, np.ones((3, 3), np.uint8))


def cleanup(original, box, row, checkpoint):
    """Restrict cleaning to the actual parallelogram, never the overlap of two bounding boxes."""
    import cv2
    import numpy as np

    x, y, r, b = box
    pad = min(58, row.height * 2)
    outer = max(0, x - pad), max(0, y - pad), min(original.width, r + pad), min(original.height, b + pad)
    off_x, off_y = x - outer[0], y - outer[1]
    roi = np.s_[off_y : off_y + b - y, off_x : off_x + r - x]
    with original.crop(outer) as tile:
        if tile.getextrema()[3][0] < 255:
            return None
        rgb = np.array(tile.convert("RGB"))
        gray = np.array(tile.convert("L"))
    scope = _scope(row, box)
    center = gray[roi]
    if not scope.any():
        return None
    border = scope & ~cv2.erode(
        scope.astype(np.uint8), np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    if border.sum() < 32:
        return None
    level = float(np.median(center[border]))
    spread = float(np.median(np.abs(center[border] - level)) * 1.48)
    if spread > 29 or min(level, 255 - level) > 100:
        return None
    if abs(row.angle) < 2.5 and spread < 4:
        return None
    threshold = max(48, spread * 3.4)
    marks = (center < level - threshold if level >= 128 else center > level + threshold) & scope
    if not 0.035 <= marks.sum() / scope.sum() <= 0.42:
        return None
    if spread < 4:
        # Include the one-pixel fringe of a clipped glyph on uniform paper.
        scope = cv2.dilate(scope.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    mask = cv2.dilate(marks.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & scope
    ink = ((gray < level - threshold) if level >= 128 else (gray > level + threshold)).astype(np.uint8)
    rules = _rulings(ink, row.height)[roi].astype(bool)
    mask &= ~rules
    if not mask.any() or mask.sum() / scope.sum() > 0.86:
        return None
    color = 0 if level >= 128 else 255
    alpha = Image.fromarray(mask.astype(np.uint8) * 255)
    patch = None
    if spread >= 8:
        with Image.fromarray(rgb[roi]) as sample:
            patch = screen.periodic_fill(sample, alpha)
    if patch is None:
        if spread < 4:
            patch = np.full_like(rgb[roi], np.median(rgb[roi][border], axis=0))
        else:
            holes = np.zeros(gray.shape, bool)
            holes[roi] = mask
            source = _patches(gray, rgb, holes, level, spread, checkpoint)
            if source is None:
                alpha.close()
                return None
            patch = source[roi]
    return color, alpha, Image.fromarray(patch), rules


def project(paper, item, row, language):
    """Let the existing typesetter break and style the target, then map the resulting alpha to the page."""
    import cv2
    import numpy as np

    x, y, r, b = item.approx_bbox
    w, h = row.width, row.height
    scale = min(3, max(1, 160 // h))
    aw, ah = round(1.76 * w * scale), (row.size or h) * scale
    proxy = item.model_copy(update={"approx_bbox": (0, 0, aw, ah)})
    try:
        _, alpha, record = fit(
            proxy,
            None,
            "horizontal",
            round(0.885 * ah),
            (aw, ah),
            language=language,
            lettering_options=paper.lettering,
        )
    except DomainError as exc:
        if exc.code == "TEXT_OVERFLOW":
            return None
        raise
    with alpha:
        visible = alpha.getbbox()
        if not visible:
            return None
        left, top, right, bottom = visible
        lines = alpha.info["lines"]
        if len(lines) != 1:
            return None
        ink = np.asarray(alpha)[top:bottom, left:right]
        size = max(7, round(record["size"] / scale))
        width = min(w - 4, round((right - left) / scale * 0.77))
        height = min(h - 3, round((bottom - top) / scale))
        if width < 4 or height < 5:
            return None
        px = 2 if row.aligned else (w - width) * 0.5
        py = (h - height) * 0.5
        q = np.float32(row.corners) - np.float32([x, y])
        rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        transform = cv2.getPerspectiveTransform(rect, q)
        shear = row.skew * height * 0.5
        width = min(width, w - 2 * abs(shear) - 2)
        px = max(abs(shear) + 1, min(w - width - abs(shear) - 1, px))
        corners = np.float32(
            [
                [px - shear, py],
                [px + width - shear, py],
                [px + width + shear, py + height],
                [px + shear, py + height],
            ]
        )
        dest = cv2.perspectiveTransform(corners[None], transform)[0]
        src = np.float32([[0, 0], [ink.shape[1], 0], [ink.shape[1], ink.shape[0]], [0, ink.shape[0]]])
        matrix = cv2.getPerspectiveTransform(src, dest)
        smoothed = cv2.GaussianBlur(ink, (0, 0), max(0.4, 0.35 * scale))
        data = cv2.warpPerspective(smoothed, matrix, (r - x, b - y), flags=cv2.INTER_CUBIC)
        data[~_scope(row, item.approx_bbox)] = 0
        with paper.clean.crop(item.approx_bbox) as tile:
            tone = np.asarray(tile.convert("L")).astype(np.float32)
        texture = tone - cv2.GaussianBlur(tone, (0, 0), 1.5)
        color = paper.styles[item.item_id][0]
        strength = np.clip(0.94 + texture * (0.012 if color else -0.012), 0.6, 1.24)
        result = Image.fromarray(np.clip(data * strength, 0, 255).astype(np.uint8))
        visible = result.getbbox()
        if not visible:
            result.close()
            return None
        result.info.update(alpha.info)
        result.info.update(lines=[{**lines[0], "origin": visible[:2], "ink": visible}], font_size=size)
    record.update(
        detected=item.approx_bbox,
        bounds=item.approx_bbox,
        safe=item.approx_bbox,
        size=size,
        flow="scene",
        fallback=None,
    )
    return item.approx_bbox, result, record
