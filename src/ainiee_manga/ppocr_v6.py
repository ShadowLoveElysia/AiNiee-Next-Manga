"""Detect OCR line quadrilaterals on 2× overlapping tiles in page coordinates."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from threading import local

from PIL import Image

from . import vision_models
from .errors import DomainError
from .quality import Box, _intersection
from .strips import MAX_STRIPS

_SCALE = 2
_TILE_SIZE = 640
_OVERLAP = 96
_MAX_LINES = 1000
_RECENT = local()


class _Lines(list):
    """Preserve the list interface and let callers distinguish a partial optional pass."""

    def __init__(self, rows, truncated=False, local_only=()):
        super().__init__(rows)
        self.truncated = truncated
        self.local_only = frozenset(local_only)


@dataclass(frozen=True, slots=True)
class _Detection:
    box: Box
    quad: tuple[tuple[float, float], ...]
    tile: Box
    owned: bool
    merged: bool = False


def _tiles(length):
    if length <= _TILE_SIZE:
        return [(0, length, 0, length)]
    extent = length - _TILE_SIZE
    steps = ceil(extent / (_TILE_SIZE - _OVERLAP))
    if steps >= MAX_STRIPS:
        raise DomainError("OCR_LIMIT", "Too many PP-OCRv6 tiles", 422)
    starts = [round(i * extent / steps) for i in range(steps + 1)]
    ends = [start + _TILE_SIZE for start in starts]
    boundaries = [0, *((end + start) // 2 for end, start in zip(ends, starts[1:])), length]
    return list(zip(starts, ends, boundaries[:-1], boundaries[1:], strict=True))


def _detect_tile(path, frame, preprocess, postprocess):
    import cv2
    import numpy as np

    if min(frame.size) < 8:
        return []
    with Image.new("RGB", frame.size, "white") as rgb:
        with frame.getchannel("A") as alpha:
            rgb.paste(frame, mask=alpha)
        with rgb.resize((frame.width * _SCALE, frame.height * _SCALE), Image.Resampling.LANCZOS) as enlarged:
            bgr = cv2.cvtColor(np.asarray(enlarged), cv2.COLOR_RGB2BGR)
    tensor = preprocess(bgr)
    if tensor is None:
        return []

    def feed(inputs):
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise DomainError("MODEL_INVALID", "Unexpected PP-OCRv6 input")
        return {inputs[0].name: np.ascontiguousarray(tensor)}

    outputs = vision_models._infer(path, feed)
    if (
        not isinstance(outputs, (list, tuple))
        or len(outputs) != 1
        or not isinstance(outputs[0], np.ndarray)
        or not np.issubdtype(outputs[0].dtype, np.floating)
        or outputs[0].ndim != 4
        or outputs[0].shape[:2] != (1, 1)
        or not outputs[0].size
        or not np.isfinite(outputs[0]).all()
    ):
        raise DomainError("MODEL_INVALID", "Unexpected PP-OCRv6 detection map")
    try:
        boxes, _ = postprocess(outputs[0], bgr.shape[:2])
    except (ValueError, IndexError, TypeError, cv2.error) as exc:
        raise DomainError("MODEL_INVALID", "Invalid PP-OCRv6 detection map") from exc
    return boxes


def _project(polygon, origin, size):
    x, y = origin
    width, height = size
    try:
        points = [(float(a) / _SCALE, float(b) / _SCALE) for a, b in polygon]
        if len(points) != 4 or not all(isfinite(a) and isfinite(b) for a, b in points):
            raise ValueError
    except (ValueError, TypeError, OverflowError) as exc:
        raise DomainError("MODEL_INVALID", "Invalid PP-OCRv6 quadrilateral") from exc
    quad = tuple(
        (min(width, x + _TILE_SIZE, x + max(a, 0)), min(height, y + _TILE_SIZE, y + max(b, 0)))
        for a, b in points
    )
    xs, ys = zip(*quad)
    return (floor(min(xs)), floor(min(ys)), ceil(max(xs)), ceil(max(ys))), quad


def _seam(first, second, common):
    """Join only facing, clipped ends of one aligned row spanning the shared strip."""
    import cv2
    import numpy as np

    a, b = first.box, second.box
    for axis in (0, 1):
        cross = 1 - axis
        edge, start = first.tile[axis + 2], second.tile[axis]
        if first.tile[cross] != second.tile[cross] or first.tile[axis] >= start:
            continue
        if a[axis + 2] < edge - 2 or b[axis] > start + 2:
            continue
        # Require real continuation beyond the overlap on each side. An inset duplicate is not a join.
        thickness = max(a[cross + 2] - a[cross], b[cross + 2] - b[cross])
        if min(start - a[axis], b[axis + 2] - edge) < thickness / 2:
            continue
        if edge - start < thickness or common < 0.75 * (edge - start) * thickness:
            continue
        left, right = first.quad, second.quad
        quad = (left[0], right[1], right[2], left[3]) if axis == 0 else (left[0], left[1], right[2], right[3])
        if not cv2.isContourConvex(np.float32(quad)):
            continue
        xs, ys = zip(*quad)
        box = floor(min(xs)), floor(min(ys)), ceil(max(xs)), ceil(max(ys))
        tile = (*first.tile[:2], *second.tile[2:])
        return _Detection(box, quad, tile, True, merged=True)
    return None


def _insert(kept, candidate):
    import cv2
    import numpy as np

    incoming = np.float32(candidate.quad)
    if not cv2.isContourConvex(incoming):
        return
    for index, prior in enumerate(kept):
        if not _intersection(prior.box, candidate.box):
            continue
        previous = np.float32(prior.quad)
        common, _ = cv2.intersectConvexConvex(previous, incoming)
        if common <= 0:
            continue
        if joined := _seam(prior, candidate, common):
            kept[index] = joined
            return
        a, b = cv2.contourArea(previous), cv2.contourArea(incoming)
        if prior.tile != candidate.tile and common >= 0.90 * min(a, b):
            small, large = (prior, candidate) if a < b else (candidate, prior)
            if any(
                abs(small.box[i] - small.tile[i]) <= 2
                and (large.box[i] - small.tile[i]) * (-1 if i < 2 else 1) > 0
                for i in range(4)
            ):
                kept[index] = large
                return
        if common >= 0.65 * (a + b - common):
            # Ownership only breaks ties. A detection found solely in the neighbouring tile survives.
            if (candidate.owned, b) > (prior.owned, a):
                kept[index] = candidate
            return
    kept.append(candidate)


def _scan(image, path, checkpoint, preprocess, postprocess):
    vertical, horizontal = _tiles(image.height), _tiles(image.width)
    if len(vertical) * len(horizontal) > MAX_STRIPS:
        raise DomainError("OCR_LIMIT", "Too many PP-OCRv6 tiles", 422)
    kept = []
    for y, bottom, keep_y, keep_bottom in vertical:
        for x, right, keep_x, keep_right in horizontal:
            if checkpoint:
                checkpoint()
            bounds = x, y, right, bottom
            with image.crop(bounds) as tile:
                if tile.mode == "RGBA":
                    polygons = _detect_tile(path, tile, preprocess, postprocess)
                else:
                    with tile.convert("RGBA") as rgba:
                        polygons = _detect_tile(path, rgba, preprocess, postprocess)
            for index, polygon in enumerate(polygons):
                if checkpoint and index and index % 64 == 0:
                    checkpoint()
                box, quad = _project(polygon, (x, y), image.size)
                left, top, r, b = box
                if r - left < 4 or b - top < 4:
                    continue
                owned = keep_x <= (left + r) / 2 < keep_right and keep_y <= (top + b) / 2 < keep_bottom
                _insert(kept, _Detection(box, quad, bounds, owned))
                if len(kept) >= _MAX_LINES:
                    return kept, True
    return kept, False


def lines(image, checkpoint=None):
    path = vision_models._model(vision_models.PPOCR_V6)
    if path is None:
        return None

    from hashlib import sha256
    from rapidocr_onnxruntime.ch_ppocr_det.utils import DBPostProcess, DetPreProcess

    key = None
    if image.width * image.height <= 16_000_000:
        key = (path, path.stat().st_mtime_ns, image.mode, image.size, sha256(image.tobytes()).digest())
        if key == getattr(_RECENT, "key", None):
            if checkpoint:
                checkpoint()
            return _Lines(_RECENT.lines, _RECENT.truncated, _RECENT.local_only)
    preprocess = DetPreProcess(
        limit_side_len=_TILE_SIZE * _SCALE, limit_type="max", mean=[0.5] * 3, std=[0.5] * 3
    )
    postprocess = DBPostProcess(
        thresh=0.30,
        box_thresh=0.50,
        unclip_ratio=1.60,
        use_dilation=True,
        max_candidates=_MAX_LINES,
        score_mode="fast",
    )
    import cv2

    try:
        kept, truncated = _scan(image, path, checkpoint, preprocess, postprocess)
    except cv2.error as exc:
        raise DomainError("MODEL_INVALID", "PP-OCRv6 geometry failed", 422) from exc
    if checkpoint:
        checkpoint()
    rows = tuple((line.box, "", line.quad) for line in kept)
    # Merged seams and non-owner detections were outside the original crop fallback.
    local_only = frozenset(line.box for line in kept if not line.owned or line.merged)
    if key is not None:
        _RECENT.key, _RECENT.lines, _RECENT.truncated = key, rows, truncated
        _RECENT.local_only = local_only
    return _Lines(rows, truncated, local_only)
