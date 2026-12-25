"""Optional Koharu Layout HighRes ONNX detection in working page coordinates."""

from dataclasses import dataclass, replace
from hashlib import sha256
from threading import Lock

from PIL import Image

from . import vision_models
from .assets import MAX_PAGE_PIXELS
from .errors import DomainError
from .quality import _area, _intersection
from .strips import iter_strips, plan_strips

_CLASSES = ("text", "sfx", "bubble", "panel")
_THRESHOLDS = (0.30, 0.30, 0.50, 0.40)
_SIDE = 1920
_lock = Lock()
_recent = None


@dataclass(frozen=True)
class Instance:
    role: str
    bounds: tuple[int, int, int, int]
    score: float | None
    mask: Image.Image | None
    lines: tuple[tuple[int, int, int, int], ...] = ()
    bullets: int = 0


def _overlap(a, b):
    common = _intersection(a, b)
    return _area(common) if common else 0


def _duplicate(role, box, kept):
    for prior in kept:
        if role != prior.role:
            continue
        common = _overlap(box, prior.bounds)
        a, b = _area(box), _area(prior.bounds)
        if common > 0.65 * (a + b - common) or (role == "text" and common >= 0.90 * min(a, b)):
            return True
    return False


def _prepare(tile, inputs):
    import cv2
    import numpy as np

    if len(inputs) != 1 or inputs[0].shape != [1, 3, _SIDE, _SIDE]:
        raise DomainError("MODEL_INVALID", "Unexpected HighRes input")
    scale = _SIDE / max(tile.size)
    size = tuple(max(1, round(scale * n)) for n in tile.size)
    with Image.new("RGB", tile.size, "white") as rgb:
        rgb.paste(tile, mask=tile.getchannel("A"))
        resized = cv2.resize(
            np.asarray(rgb), size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
    square = np.full((_SIDE, _SIDE, 3), 255, np.float32)
    square[: size[1], : size[0]] = resized
    square /= 255
    square -= (0.485, 0.456, 0.406)
    square /= (0.229, 0.224, 0.225)
    return {inputs[0].name: np.ascontiguousarray(square.transpose(2, 0, 1)[None])}


def _mask(plane, side, box):
    import cv2
    import numpy as np

    # Project only the box, preserving the pixel centres of a full square resize.
    x, y, r, b = box
    scale = plane.shape[0] / side
    matrix = np.array([[scale, 0, (x + 0.5) * scale - 0.5], [0, scale, (y + 0.5) * scale - 0.5]])
    values = cv2.warpAffine(
        plane,
        matrix,
        (r - x, b - y),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray((values > 0).astype(np.uint8) * 255)


def _decode(outputs, tile, part, kept):
    import numpy as np

    tensors = {value.shape: value for value in outputs}
    try:
        boxes = tensors[(1, 300, 4)][0]
        logits = tensors[(1, 300, 5)][0]
        masks = tensors[(1, 300, 480, 480)][0]
    except KeyError as exc:
        raise DomainError("MODEL_INVALID", "Unexpected HighRes output") from exc
    if not all(np.isfinite(tensor).all() for tensor in (boxes, logits, masks)):
        raise DomainError("MODEL_INVALID", "Non-finite HighRes output")
    side = max(tile.size)
    seen = set()
    for index in np.argsort(-logits.ravel(), kind="stable")[:160]:
        query, label = divmod(int(index), 5)
        if query in seen or label == 4:
            continue
        score = float(1 / (1 + np.exp(-np.clip(logits[query, label], -80, 80))))
        if score < _THRESHOLDS[label]:
            continue
        seen.add(query)
        role = _CLASSES[label]
        cx, cy, width, height = (float(v) * side for v in boxes[query])
        x, y = max(0, round(cx - width / 2)), max(0, round(cy - height / 2))
        r, b = min(tile.width, round(cx + width / 2)), min(tile.height, round(cy + height / 2))
        box = x, part.top + y, r, part.top + b
        if min(r - x, b - y) < 9 or not part.keep_top <= (box[1] + box[3]) / 2 < part.keep_bottom:
            continue
        if _duplicate(role, box, kept):
            continue
        mask = None
        if role != "panel":
            if _area(box) > 8_000_000:
                raise DomainError("OCR_LIMIT", "Layout region too large", 422)
            mask = _mask(masks[query], side, (x, y, r, b))
            if mask.getbbox() is None:
                continue
        kept.append(Instance(role, box, score, mask))
        if len(kept) > 2000 or sum(_area(i.bounds) for i in kept if i.mask) > MAX_PAGE_PIXELS:
            raise DomainError("OCR_LIMIT", "Too many layout regions", 422)


def _list_margin(image, item, regions):
    """Recover a clipped column of list dots only when every dot faces a text row."""
    import cv2
    import numpy as np

    x, y, r, b = item.bounds
    height = b - y
    pad = min(16, x, height // 8)
    if item.role != "text" or pad < 5 or r - x < 1.5 * height or item.mask is None:
        return item
    with image.crop((x - pad, y, x + pad, b)) as strip:
        ink = (np.asarray(strip.convert("L")) < 170).astype("uint8")
    count, _, stats, centers = cv2.connectedComponentsWithStats(ink)
    if not 3 <= count - 1 <= 12:
        return item
    pitch = height / (count - 1)
    centers = centers[1:]
    if not 12 <= pitch <= 96 or np.ptp(centers[:, 0]) > 0.15 * pitch or centers[:, 0].mean() >= pad:
        return item
    text = np.asarray(item.mask)
    for i, index in enumerate(centers[:, 1].argsort()):
        a, _, w, h, area = stats[index + 1]
        mid = centers[index, 1]
        if (
            min(a, 2 * pad - a - w) < 2
            or area < 4
            or not 0.5 <= w / h <= 2
            or max(w, h) > 0.3 * pitch
            or abs(mid - (i + 0.5) * pitch) > 0.2 * pitch
            or not text[int(mid - pitch / 4) : int(mid + pitch / 4), : int(pitch)].any()
        ):
            return item
    left = max(x - pad, x - pad + int(stats[1:, 0].min()) - 3)
    margin = (left, y, x, b)
    if any(it.role in ("text", "sfx") and _overlap(margin, it.bounds) for it in regions):
        return item
    panel = panel_for(regions, item.bounds)
    if panel and left < panel[0]:
        return item
    if (r - left) * height > 8_000_000:
        return item
    mask = Image.new("L", (r - left, height))
    mask.paste(item.mask, (x - left, 0))
    marks = Image.fromarray(ink * 255)
    mask.paste(255, (x - pad - left, 0, x + pad - left, height), marks)
    return replace(item, bounds=(left, y, r, b), mask=mask, bullets=count - 1)


def detect(image, checkpoint=None):
    """Share one page of compact masks between recognition, cleanup and lettering."""
    global _recent
    path = vision_models._model(vision_models.HIGHRES)
    if not path:
        return None
    key = None
    if image.width * image.height <= 16_000_000:
        key = (path, path.stat().st_mtime_ns, image.size, sha256(image.tobytes()).digest())
    with _lock:
        if checkpoint:
            checkpoint()
        if key and _recent and _recent[0] == key:
            return _recent[1]
        kept = []
        strips = plan_strips(image, max_height=3072, overlap=192)
        for part, tile in zip(strips, iter_strips(image, strips), strict=True):
            with tile:
                if checkpoint:
                    checkpoint()
                outputs = vision_models._infer(path, lambda inputs: _prepare(tile, inputs))
                _decode(outputs, tile, part, kept)
                del outputs
        from .region_review import complete_punctuation

        result = tuple(complete_punctuation(image, _list_margin(image, it, kept), kept) for it in kept)
        if sum(_area(it.bounds) for it in result if it.mask) > MAX_PAGE_PIXELS:
            raise DomainError("OCR_LIMIT", "Too many layout regions", 422)
        _recent = (key, result) if key else None
        return result


def support(regions, box):
    """Limit a manual or OCR crop to its own text instances, excluding sound effects."""
    if not regions:
        return None
    x, y, r, b = box
    result = None
    for it in regions:
        if (
            it.role != "text"
            or it.mask is None
            or _overlap(box, it.bounds) < 0.6 * min(_area(it.bounds), _area(box))
        ):
            continue
        if result is None:
            result = Image.new("L", (r - x, b - y))
        result.paste(255, (it.bounds[0] - x, it.bounds[1] - y, it.bounds[2] - x, it.bounds[3] - y), it.mask)
    return result if result and result.getbbox() else None


def panel_for(regions, box):
    return min(
        (it.bounds for it in regions or () if it.role == "panel" and _overlap(box, it.bounds) == _area(box)),
        key=_area,
        default=None,
    )


def ordered_blocks(regions, language):
    from .local_ocr import _reading_order

    panels = [it.bounds for it in regions if it.role == "panel"]
    groups = {}
    for it in regions:
        if it.role != "text":
            continue
        box = it.bounds
        panel = max(panels, key=lambda p: _overlap(p, box), default=None)
        owner = panel if panel and _overlap(panel, box) >= 0.25 * _area(box) else box
        groups.setdefault(owner, []).append((box, ""))
    return [
        row
        for _, group in _reading_order(groups.items(), language)
        for row in _reading_order(group, language)
    ]
