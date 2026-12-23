"""Local text detection and recognition on normalized page coordinates."""

import os
import re
from collections.abc import Callable
from functools import lru_cache
from importlib.util import find_spec
from math import ceil, floor
from pathlib import Path
from threading import Lock

from PIL import Image

from .errors import DomainError
from .models import Observation
from .margins import peripheral
from .planning import VisionPage
from .strips import iter_strips, plan_strips

_LOCK = Lock()


def available() -> bool:
    model = os.environ.get("AINIEE_MANGA_REC_MODEL")
    return (not model or Path(model).is_file()) and all(
        find_spec(name) for name in ("rapidocr_onnxruntime", "numpy", "cv2", "onnxruntime")
    )


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    model = os.environ.get("AINIEE_MANGA_REC_MODEL")
    if model and not Path(model).is_file():
        raise DomainError("OCR_MISSING", "Recognition model not found", 422)
    return RapidOCR(
        intra_op_num_threads=2, inter_op_num_threads=1, **({"rec_model_path": model} if model else {})
    )


def _detect(tile, regions_only=False):
    try:
        with _LOCK:
            engine = _engine()
            from .vision_models import note_device

            note_device("RapidOCR", ["CPUExecutionProvider"])
            try:
                rows, _ = engine(tile, use_cls=False, use_rec=False) if regions_only else engine(tile)
            except Exception as exc:
                raise DomainError("OCR_FAILED", "Local text recognition failed", 422) from exc
        return rows or []
    except DomainError:
        raise
    except (OSError, ImportError, ValueError, RuntimeError, AssertionError) as exc:
        raise DomainError("OCR_MISSING", "Cannot initialize local OCR", 422) from exc


def _margin_label(image, box, text):
    """Protect isolated folios and marginal labels until local OCR can identify a heading."""
    x, y, r, b = box
    w, h = image.size
    if y > h * 0.94 and (r < w * 0.22 or x > w * 0.78) and r - x < w * 0.075 and b - y < h * 0.04:
        left, right = (0, w // 2) if x < w // 2 else (w // 2, w)
        return (not text or text.isdecimal()) and _panel_rule(image, max(0, y - h // 18), y, left, right)
    return b < h * 0.07 and r - x > 4 * (b - y) and _panel_rule(image, b, min(h, b + h // 35))


def read_token(image):
    """Run only the RapidOCR recognition head on an already isolated crop."""
    import numpy as np

    try:
        with _LOCK:
            rows, _ = _engine()(
                np.asarray(image.convert("RGB"))[:, :, ::-1].copy(), use_det=False, use_cls=False
            )
        if rows and len(rows) == 1:
            return rows[0][0].strip(), float(rows[0][1])
    except Exception as exc:
        raise DomainError("OCR_FAILED", "Local token verification failed", 422) from exc
    return "", 0.0


def _heading(image, box, text):
    x, _, r, b = box
    w, h = image.size
    return (
        b < h * 0.07
        and abs(x + r - w) < w * 0.35
        and 2 <= len(text) <= 64
        and re.search(r"[㐀-鿿ぁ-ヺ]{2}", text)
        and not re.search(
            r"[@＠©]|https?://|www\.|転載|翻印|版权|版權|禁止|出版|発売|连载|配信|[0-9]{5}", text, re.I
        )
        and not peripheral(box, image.size, text)
    )


def _credits(image, box, text):
    x, y, r, b = box
    w, h = image.size
    if not (r <= w * 0.18 or x >= w * 0.82 or y >= h * 0.88 or b <= h * 0.10):
        return False
    if (
        y >= h * 0.92
        and x >= w * 0.72
        and b - y <= 0.06 * h
        and re.fullmatch(r"[A-Za-z][a-zA-Z .-]{3,35}\s*[㐀-鿿]{2,6}", text.strip())
    ):
        return True
    roles = re.findall(r"原作|漫画|漫畫|作画|作畫|キャラ|イラスト|著者|角色设计|角色設計", text)
    return len(set(roles)) >= 2 or bool(re.search(r"(?:原作|作画|著者|漫画)\s*[／/:：]", text))


def _panel_rule(image, top, bottom, left=0, right=None):
    if bottom <= top:
        return False
    with image.crop((left, top, right or image.width, bottom)) as band:
        rows = band.convert("L").resize((1, band.height), Image.Resampling.BOX)
        return rows.getextrema()[0] < 105


def _vertical_groups(lines):
    """Join aligned, similarly sized vertical columns from right to left before recognition."""
    groups = []
    for box, text in sorted(lines, key=lambda row: -row[0][0]):
        x, y, r, b = box
        w, h = r - x, b - y
        if h >= w * 1.4:
            for group in reversed(groups):
                last = group[-1][0]
                width = last[2] - last[0]
                height = last[3] - last[1]
                if height < 1.4 * width or not 0.56 * width <= w <= 1.8 * width:
                    continue
                if not -min(w, width) * 0.35 <= last[0] - r <= min(w, width) * 0.52:
                    continue
                if abs(y - last[1]) > max(w, width) * 0.75 or min(b, last[3]) - max(y, last[1]) < 0.66 * min(
                    h, height
                ):
                    continue
                group.append((box, text))
                break
            else:
                groups.append([(box, text)])
        else:
            groups.append([(box, text)])
    for group in groups:
        x, y, r, b = zip(*(row[0] for row in group), strict=True)
        yield (min(x), min(y), max(r), max(b)), "".join(row[1] for row in group)


def _reading_order(items, language):
    # Cluster by line height before sorting across the page. Japanese panels read right to left.
    rtl = language.casefold() in {"ja", "japanese", "日本語", "日语"}
    ordered = []
    band = []
    boundary = -1
    for box, text in sorted(items, key=lambda row: row[0][1]):
        if box[1] >= boundary:
            ordered.extend(sorted(band, key=lambda row: row[0][0], reverse=rtl))
            band = []
            boundary = box[1] + max(1, min(box[3] - box[1], box[2] - box[0]) // 2)
        band.append((box, text))
    ordered.extend(sorted(band, key=lambda row: row[0][0], reverse=rtl))
    return ordered


def _lettering_area(image, box):
    """Allow new vertical detections to use adjacent empty paper, never an outline or another glyph."""
    x, y, r, b = box
    w, h = r - x, b - y
    extra = min(80, w, max(0, (int(h * 0.72) - w) // 2), x, image.width - r)
    if extra < 4:
        return box
    with image.crop((x - extra, y, r + extra, b)) as band:
        gray = band.convert("L")
        # Require continuous blank columns on both sides, leaving clearance for the balloon border.
        dark = gray.point([255 if p < 217 else 0 for p in range(256)])
        left = dark.crop((0, 0, extra, h)).getbbox()
        right = dark.crop((extra + w, 0, extra * 2 + w, h)).getbbox()
        pad = max(0, min(extra - left[2] if left else extra, right[0] if right else extra) - 3)
    return x - pad, y, r + pad, b


def _adjacent_punctuation(image, box):
    # Detectors often stop before a pair of narrow dashes, or after a leading vertical ellipsis.
    x, y, r, b = box
    width = r - x
    if b - y >= width * 1.15 and width >= 42 and width <= 420 and b < image.height:
        # A final Japanese/Chinese full stop can sit just below the leftmost column.
        import numpy as np
        import cv2

        distance = min(26, image.height - b, max(10, width // 4))
        with image.crop((x, b, r, b + distance)) as tail:
            ink = (np.asarray(tail.convert("L")) < 150).astype("uint8")
        for left, top, cw, ch, area in cv2.connectedComponentsWithStats(ink)[2][1:]:
            if (
                top <= min(6, distance // 3)
                and 2 <= cw <= min(13, width // 4)
                and 2 <= ch <= 13
                and area >= 6
                and left > 1
                and left + cw < width - 1
                and top + ch < distance
                and 0.45 <= cw / ch <= 2
            ):
                with image.crop((x + int(left), max(y, b - 24), x + int(left + cw), b)) as prev:
                    if prev.convert("L").getextrema()[0] < 140:
                        b += min(distance, int(top + ch) + 2)
                        break
    if b - y < width * 1.6 or width > 100:
        return x, y, r, b

    def continuation(top):
        height = min(round(width * 1.6), y if top else image.height - b)
        if not height:
            return 0
        with image.crop((x, y - height if top else b, r, y if top else b + height)) as part:
            ink = part.convert("L").point([255 if v < 128 else 0 for v in range(256)])
            last = -1
            for j in range(height):
                if j - last > max(4, width // 3):
                    break
                row = height - 1 - j if top else j
                hit = ink.crop((0, row, width, row + 1)).getbbox()
                if hit:
                    if hit[0] < width * 0.22 or hit[2] > width * 0.78 or hit[2] - hit[0] > width * 0.26:
                        break
                    last = j
            return min(height, last + 3) if last > 1 else 0

    return x, y - continuation(True), r, b + continuation(False)


def _regions(
    image: Image.Image,
    language: str,
    checkpoint: Callable[[], None] | None = None,
    *,
    regions_only: bool,
    detect_blocks: bool = False,
):
    if not available():
        raise DomainError("OCR_MISSING", "Install RapidOCR for automatic recognition", 422)
    import numpy as np

    lines = []
    strips = plan_strips(image, max_height=2048, overlap=128)
    for part, tile in zip(strips, iter_strips(image, strips), strict=True):
        if checkpoint:
            checkpoint()
        with tile, Image.new("RGB", tile.size, "white") as rgb:
            rgb.paste(tile, mask=tile.getchannel("A"))
            if rgb.width > 2400:
                rgb.thumbnail((2400, 2048))
            sx, sy = tile.width / rgb.width, tile.height / rgb.height
            rows = _detect(np.asarray(rgb)[:, :, ::-1].copy(), regions_only)
            if detect_blocks and regions_only:
                from .vision_models import text_regions

                blocks, _ = text_regions(rgb)
                if blocks:
                    # Keep separated lines when a single detector block spans neighbouring balloons.
                    centers = [np.mean(poly, axis=0) for poly in rows]
                    extra = [
                        [(x, y), (r, y), (r, b), (x, b)]
                        for x, y, r, b in blocks
                        if not any(x - 4 <= cx < r + 4 and y - 4 <= cy < b + 4 for cx, cy in centers)
                    ]
                    rows = [*rows, *extra]
        for row in rows:
            if not regions_only:
                polygon, raw, confidence = row
                text = raw.strip()
                if not text or confidence < 0.5:
                    continue
            else:
                polygon, text = row, ""
            xs, ys = zip(*polygon, strict=True)
            left = max(0, floor(min(xs) * sx))
            top = max(0, part.top + floor(min(ys) * sy))
            right = min(image.width, ceil(max(xs) * sx))
            bottom = min(image.height, part.top + ceil(max(ys) * sy))
            if not (left < right and top < bottom and part.keep_top <= (top + bottom) / 2 < part.keep_bottom):
                continue
            if len(lines) >= 1000:
                raise DomainError("OCR_LIMIT", "Too many text regions", 422)
            box = (left, top, right, bottom)
            lines.append((box, text))
            if len(text) > 16384:
                raise DomainError("OCR_LIMIT", "Too many regions or characters on this page", 422)
    return _reading_order(_vertical_groups(lines), language)


def _read_rows(image, rows, read_crop, checkpoint):
    from PIL import ImageOps, ImageStat

    lines = []
    for box in rows:
        if checkpoint:
            checkpoint()
        with image.crop(box) as crop:
            # Give tightly cut strokes a quiet border without borrowing ink from adjacent lines.
            margin = min(6, max(2, round(crop.height * 0.10)))
            color = tuple(ImageStat.Stat(crop).median)
            with ImageOps.expand(crop, margin, fill=color) as padded:
                text = read_crop(padded).strip()
        if not text:
            return ""
        lines.append(text)
    return "\n".join(lines)


def recognize(
    image: Image.Image,
    language: str,
    checkpoint: Callable[[], None] | None = None,
    *,
    read_crop: Callable[[Image.Image], str] | None = None,
    for_layout: bool = True,
    detect_blocks: bool = False,
    edge: bool = False,
    review: bool = False,
) -> VisionPage:
    from . import source_review

    items = []
    instances = None
    if detect_blocks and read_crop is not None:
        from . import highres, information

        instances = information.inspect(image, language, checkpoint, edge=edge)
    if instances is None:
        blocks = _regions(
            image, language, checkpoint, regions_only=read_crop is not None, detect_blocks=detect_blocks
        )
        region_map = {}
    else:
        blocks = highres.ordered_blocks(instances, language)
        region_map = {it.bounds: it for it in instances if it.role == "text"}
        if len(blocks) > 1000:
            raise DomainError("OCR_LIMIT", "Too many text regions", 422)
    for box, text in blocks:
        mark = peripheral(box, image.size, text) or _margin_label(image, box, text)
        region = region_map.get(box)
        lines = region.lines if region else ()
        if for_layout and not mark and not lines:
            box = _adjacent_punctuation(image, box)
        if lines and not mark:
            text = _read_rows(image, lines, read_crop, checkpoint)
            if review and for_layout:
                text = source_review.review_list(image, lines, text, read_crop, checkpoint)
        if read_crop is not None and not text:
            if checkpoint:
                checkpoint()
            if box == (0, 0, image.width, image.height):
                raise DomainError("OCR_LIMIT", "Full-page detection cannot be sent as a crop", 422)
            crop_box = box
            if detect_blocks:
                # Only local recognition gets context pixels. Cloud crops retain the exact authorized box.
                x, y, r, b = box
                crop_box = max(0, x - 6), max(0, y - 6), min(image.width, r + 6), min(image.height, b + 6)
                if review and for_layout:
                    body = source_review.ruby_body(image, box, language)
                    if body != box:
                        crop_box = body
            with image.crop(crop_box) as cropped:
                if mark and not detect_blocks:
                    # Marginal text never goes to a cloud crop reader.
                    import numpy as np

                    rows = _detect(np.asarray(cropped.convert("RGB"))[:, :, ::-1].copy())
                    text = " ".join(row[1] for row in rows).strip()
                else:
                    text = read_crop(cropped).strip()
        if not text:
            continue
        if len(text) > 16384:
            raise DomainError("OCR_LIMIT", "Text block too long", 422)
        heading = detect_blocks and for_layout and mark and _heading(image, box, text)
        if heading:
            mark = False
        credit = for_layout and _credits(image, box, text)
        artwork = review and for_layout and not mark and source_review.protected_art(image, region, text)
        mark = mark or credit or artwork or peripheral(box, image.size, text)
        if for_layout and not mark and not lines:
            box = _lettering_area(image, box)
        items.append(
            Observation(
                reading_order=len(items) + 1,
                approx_bbox=box,
                source_text=text,
                is_mark=mark,
                block_type="narration" if lines or heading else "dialogue",
                tone="标题" if heading else "署名" if credit else "图案字" if artwork else "",
            )
        )
    return VisionPage(has_text=bool(items), items=items)
