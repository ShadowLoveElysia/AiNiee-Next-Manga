"""Detect OCR line quadrilaterals on 2× overlapping tiles in page coordinates."""

from math import ceil, floor
from threading import local

from PIL import Image

from . import vision_models
from .errors import DomainError

_SCALE = 2
_TILE_SIZE = 640
_OVERLAP = 96
_MAX_LINES = 1000
_RECENT = local()


def _tiles(length):
    if length <= _TILE_SIZE:
        return [(0, length, 0, length)]
    extent = length - _TILE_SIZE
    steps = ceil(extent / (_TILE_SIZE - _OVERLAP))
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
    if len(outputs) != 1 or outputs[0].ndim != 4 or outputs[0].shape[:2] != (1, 1):
        raise DomainError("MODEL_INVALID", "Unexpected PP-OCRv6 detection map")
    boxes, _ = postprocess(outputs[0], bgr.shape[:2])
    return boxes


def _project(polygon, origin, size):
    x, y = origin
    width, height = size
    quad = tuple((x + float(a) / _SCALE, y + float(b) / _SCALE) for a, b in polygon)
    xs, ys = zip(*quad)
    return (max(0, floor(min(xs))), max(0, floor(min(ys))),
            min(width, ceil(max(xs))), min(height, ceil(max(ys)))), quad


def lines(image, checkpoint=None):
    path = vision_models._model(vision_models.PPOCR_V6)
    if path is None:
        return None

    from hashlib import sha256
    from rapidocr_onnxruntime.ch_ppocr_det.utils import DBPostProcess, DetPreProcess

    key = None
    if image.width * image.height <= 16_000_000:
        key = (path, path.stat().st_mtime_ns, image.size, sha256(image.tobytes()).digest())
        if key == getattr(_RECENT, "key", None):
            if checkpoint:
                checkpoint()
            return list(_RECENT.lines)
    preprocess = DetPreProcess(limit_side_len=_TILE_SIZE * _SCALE, limit_type="max",
                               mean=[0.5] * 3, std=[0.5] * 3)
    postprocess = DBPostProcess(thresh=0.30, box_thresh=0.50, unclip_ratio=1.60,
                                use_dilation=True, max_candidates=1000, score_mode="fast")
    result = []
    for y, bottom, keep_y, keep_bottom in _tiles(image.height):
        for x, right, keep_x, keep_right in _tiles(image.width):
            if checkpoint:
                checkpoint()
            with image.crop((x, y, right, bottom)) as tile:
                if tile.mode == "RGBA":
                    polygons = _detect_tile(path, tile, preprocess, postprocess)
                else:
                    with tile.convert("RGBA") as rgba:
                        polygons = _detect_tile(path, rgba, preprocess, postprocess)
            for polygon in polygons:
                box, quad = _project(polygon, (x, y), image.size)
                left, top, r, b = box
                if (r - left >= 4 and b - top >= 4 and keep_x <= (left + r) / 2 < keep_right
                        and keep_y <= (top + b) / 2 < keep_bottom):
                    result.append((box, "", quad))
            if len(result) >= _MAX_LINES:
                # The optional pass must not discard the original OCR result on very long pages.
                return result[:_MAX_LINES]
    if key is not None:
        _RECENT.key, _RECENT.lines = key, tuple(result)
    return result
