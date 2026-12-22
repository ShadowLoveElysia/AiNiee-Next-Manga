"""Prepare an inspectable erasure mask and composite only its connected components."""

from dataclasses import dataclass
from PIL import Image, ImageFilter

from . import vision_models
from .errors import DomainError

DEFAULT_OFFSET = 10


def legacy_mask(original, instances):
    if instances is None and original.height <= 2048 and vision_models._model("ctd"):
        return vision_models.text_regions(original)[1]
    return None


@dataclass
class Removal:
    ink: int
    em: int | None
    mask: Image.Image
    fill: tuple | Image.Image | None
    mode: str


def _expanded(mask, offset):
    import cv2
    import numpy as np

    # The offset contributes to an odd kernel diameter, not a pixel radius.
    pixels = np.asarray(mask)
    if offset:
        diameter = max(3, 2 * (int(offset * 0.3) // 2) + 1)
        pixels = cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter,) * 2))
    return Image.fromarray(cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))))


def plan(tile, original, box, detected=None, *, support=None, offset=DEFAULT_OFFSET):
    from .traditional import _ink_style, _screen_tone

    ink, em, solid, paper, raw = _ink_style(tile)
    if support is not None:
        from PIL import ImageChops

        strokes = ImageChops.darker(raw, support.filter(ImageFilter.MaxFilter(5)))
        mask = _expanded(ImageChops.lighter(support, strokes), offset)
    elif solid:
        mask = raw.filter(ImageFilter.MaxFilter(5)) if offset == DEFAULT_OFFSET else _expanded(raw, offset)
    if solid:
        return Removal(ink, em, mask, paper, "solid")
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise DomainError("BACKGROUND_COMPLEX", "OpenCV is required for textured backgrounds") from exc

    if support is None:
        # Separate ink before dilation so that halftone dots cannot join the strokes.
        gray = np.array(tile.convert("L"))
        limit = int(np.median(gray))
        dark = gray < min(145, limit - 65) if ink == 0 else gray > max(110, limit + 65)
        if not dark.any() or dark.mean() > 0.48:
            raise DomainError("BACKGROUND_COMPLEX", "Review the text area before inpainting")
        pixels = dark.astype(np.uint8) * 255
        if detected is not None:
            nearby = cv2.dilate(np.array(detected.crop(box)), np.ones((5, 5), np.uint8))
            refined = cv2.bitwise_and(pixels, nearby)
            if refined.sum() >= 0.85 * pixels.sum():
                pixels = refined
        mask = _expanded(Image.fromarray(pixels), offset)
    tone = _screen_tone(original, box) if ink == 0 else None
    if tone is not None:
        if support is None and offset == DEFAULT_OFFSET:
            halo = cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            mask = Image.fromarray(halo)
        return Removal(ink, em, mask, Image.fromarray(tone), "tone")
    if np.mean(np.asarray(mask) > 0) > 0.86:
        raise DomainError("BACKGROUND_COMPLEX", "Not enough surrounding paper")
    return Removal(ink, em, mask, None, "blocks")


def _blocks(mask):
    import cv2
    import numpy as np

    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask), connectivity=8)
    if count > 129:
        raise DomainError("BACKGROUND_COMPLEX", "Too many disconnected regions to repair", 422)
    for i in range(1, count):
        x, y, w, h, _ = map(int, stats[i])
        yield (x, y, x + w, y + h), (labels[y : y + h, x : x + w] == i).astype(np.uint8) * 255


def _repair_block(original, box, pixels, panel):
    import cv2
    import numpy as np

    x, y, r, b = box
    left, top, right, bottom = panel or (0, 0, *original.size)
    area = max(left, x - 6), max(top, y - 6), min(right, r + 6), min(bottom, b + 6)
    pos = x - area[0], y - area[1]
    with original.crop(area) as frame:
        rgb = np.array(frame.convert("RGB"))
    local = np.zeros(rgb.shape[:2], np.uint8)
    a, c = pos
    local[c : c + b - y, a : a + r - x] = pixels
    ring = (cv2.dilate(local, np.ones((7, 7), np.uint8)) > 0) & (local == 0)
    if ring.sum() >= 16:
        background = rgb[ring].astype(np.float32)
        color = np.median(background, axis=0)
        if np.max(np.abs(background - color)) <= 16:
            return Image.new("RGB", (r - x, b - y), tuple(map(int, color))), "solid"
        # A smooth gradient is cheaper to interpolate locally than to synthesize.
        rows, cols = np.where(ring)
        coords = np.column_stack((rows, cols, np.ones(len(rows))))
        plane, _, rank, _ = np.linalg.lstsq(coords, background, rcond=None)
        if rank == 3 and np.max(np.abs(coords @ plane - background)) <= 16:
            return _telea(rgb, local, pos, pixels.shape), "telea"
    result = vision_models.inpaint(original, box, pixels, panel=panel)
    if result is not None:
        return result, "lama"
    return _telea(rgb, local, pos, pixels.shape), "telea"


def _telea(rgb, local, pos, shape):
    import cv2

    x, y = pos
    h, w = shape
    result = cv2.inpaint(rgb, local, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(result[y : y + h, x : x + w])


def apply(tile, original, box, removal, checkpoint, *, panel=None):
    if removal.fill is not None:
        tile.paste(removal.fill, (0, 0, *tile.size), removal.mask)
        return [removal.mode]
    methods = []
    for local, pixels in _blocks(removal.mask):
        checkpoint()
        absolute = tuple(v + box[i % 2] for i, v in enumerate(local))
        result, method = _repair_block(original, absolute, pixels, panel)
        with result:
            tile.paste(result, local, Image.fromarray(pixels))
        methods.append(method)
    return methods
