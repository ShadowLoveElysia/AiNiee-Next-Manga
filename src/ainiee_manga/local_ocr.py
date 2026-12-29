"""Local text detection and recognition on normalized page coordinates."""

import os
import re
from collections.abc import Callable
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from math import ceil, floor
from pathlib import Path
from threading import Lock, local

from PIL import Image

from .errors import DomainError
from .models import Observation
from .ocr_text import japanese
from .margins import V6_REVIEW_TONE, V6_VISION_REVIEW_TONE, peripheral
from .planning import VisionPage
from .strips import iter_strips, plan_strips

_LOCK = Lock()
_recent = local()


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
    rtl = japanese(language)
    ordered = []
    band = []
    boundary = -1
    for box, text in sorted(items, key=lambda row: row[0][1]):
        # Tilted rows can overlap vertically. A second wide line directly
        # under the first still reads top-to-bottom in either language.
        x, y, r, b = box
        stacked = r - x >= 1.65 * (b - y) and any(
            c - a >= 1.65 * (d - t)
            and y - t >= 0.25 * min(d - t, b - y)
            and min(c, r) - max(x, a) >= 0.65 * min(c - a, r - x)
            for (a, t, c, d), _ in band
        )
        if y >= boundary or stacked:
            ordered.extend(sorted(band, key=lambda row: row[0][0], reverse=rtl))
            band = []
            boundary = box[1] + max(1, min(box[3] - box[1], box[2] - box[0]) // 2)
        band.append((box, text))
    ordered.extend(sorted(band, key=lambda row: row[0][0], reverse=rtl))
    return ordered


def _lettering_area(image, box, neighbors=()):
    """Allow new vertical detections to use adjacent empty paper, never an outline or another glyph."""
    x, y, r, b = box
    w, h = r - x, b - y
    extra = min(80, w, max(0, (int(h * 0.72) - w) // 2), x, image.width - r)
    # Leave half of the gap for the neighboring column, which can expand too.
    for a, t, c, d in neighbors:
        if y < d and b > t:
            if c <= x:
                extra = min(extra, (x - c) // 2)
            elif r <= a:
                extra = min(extra, (a - r) // 2)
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


def _detected_lines(
    image: Image.Image,
    checkpoint: Callable[[], None] | None = None,
    *,
    regions_only: bool,
    detect_blocks: bool = False,
):
    if not available():
        raise DomainError("OCR_MISSING", "Install RapidOCR for automatic recognition", 422)
    import numpy as np

    # Reuse geometry within a worker across layout inspection, OCR and rendering.
    # Cache neither pixels nor recognized text. Skip small crops and oversized pages.
    key = None
    if regions_only and not detect_blocks and 250_000 <= image.width * image.height <= 16_000_000:
        key = image.mode, image.size, sha256(image.tobytes()).digest()
        if key == getattr(_recent, "key", None):
            if checkpoint:
                checkpoint()
            return _recent.lines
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
            quad = tuple((float(px * sx), float(part.top + py * sy)) for px, py in polygon)
            lines.append((box, text, quad))
            if len(text) > 16384:
                raise DomainError("OCR_LIMIT", "Too many regions or characters on this page", 422)
    if key:
        _recent.lines = tuple(lines)
        _recent.key = key
    return lines


def line_quads(image: Image.Image, checkpoint: Callable[[], None] | None = None):
    """Keep the four detector corners in page coordinates before grouping columns."""
    rows = _detected_lines(image, checkpoint, regions_only=True)
    return [quad for _, _, quad in rows if len(quad) == 4]


def _regions(
    image: Image.Image,
    language: str,
    checkpoint: Callable[[], None] | None = None,
    *,
    regions_only: bool,
    detect_blocks: bool = False,
):
    rows = _detected_lines(image, checkpoint, regions_only=regions_only, detect_blocks=detect_blocks)
    return _reading_order(_vertical_groups((box, text) for box, text, _ in rows), language)


def _read_rows(image, rows, read_crop, checkpoint, *, cross=None, owner=None):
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
                text = (
                    cross.read(padded, box, owner=owner, role="row", margin=margin)
                    if cross else read_crop(padded).strip()
                )
        if not text:
            return ""
        lines.append(text)
    return "\n".join(lines)


def _usable_crop_text(text):
    return len(text) <= 160 and any(char.isalnum() for char in text)


def review_crop_allowed(box, width, height):
    x, y, right, bottom = box
    return (0 <= x < right <= width and 0 <= y < bottom <= height
            and (right - x) * (bottom - y) <= min(350_000, width * height // 3))


def _review_text(image, box, read):
    if read is None or not review_crop_allowed(box, image.width, image.height):
        return ""
    with image.crop(box) as crop:
        text = read(crop).strip()
    return text if _usable_crop_text(text) else ""


def _split_block(plan, region, items, read_crop, remaining, *, primary=""):
    from .quality import _area

    split = plan.split_rows(region)
    if not split or len(items) + len(split) + remaining > 1000 or _area(region.bounds) > 350_000:
        return False
    # Only a verified dividing rule can override a readable block. Whitespace alone cannot.
    if primary and region.bounds not in plan.ruled:
        plan.counts["primary_preserved"] += 1
        return False
    plan.counts["split_attempts"] += 1
    try:
        values = _read_rows(plan.image, split, read_crop, plan.checkpoint, cross=plan.cross).splitlines()
    except DomainError as exc:
        plan.failed(exc)
        return False
    if len(values) != len(split) or not all(_usable_crop_text(value) for value in values):
        return False
    for row, value in zip(split, values, strict=True):
        items.append(
            Observation(
                reading_order=len(items) + 1,
                approx_bbox=row,
                source_text=value,
                block_type="other",
                tone=V6_REVIEW_TONE,
                is_mark=True,
            )
        )
        if plan.cross:
            plan.cross.bind(
                items[-1],
                row,
                "split",
                plan.instances,
                parent=region.bounds,
                local_only=row in plan.local_only,
            )
    plan.occupied.append(region.bounds)
    plan.counts["split_blocks"] += 1
    plan.record("split", region.bounds, region.bounds, region=region, lines=split)
    return True


def _supplement_token(crop):
    if crop.height > 1.8 * crop.width:
        with crop.transpose(Image.Transpose.ROTATE_90) as token:
            text, confidence = read_token(token)
    else:
        text, confidence = read_token(crop)
    return text if confidence >= 0.65 else ""


def _supplement_text(image, box, read_crop, cross=None):
    with (
        image.crop(box) as crop,
        crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS) as enlarged,
    ):
        if cross:
            return cross.read(enlarged, box, role="supplement")
        if read_crop:
            return read_crop(enlarged).strip()
        return _supplement_token(enlarged)


def _rectified_supplement(plan, box, text, read_crop):
    """Only local backends may inspect a second view. Keep the rectangular reading on disagreement."""
    from . import scene_detection
    from .ocr_text import same_display

    quad = plan.quads.get(box)
    if quad is None or (read_crop is not None and not plan.cross):
        return text, None
    try:
        import cv2
    except ImportError:
        plan.warn("ocr_supplement_failed")
        return text, None

    try:
        row = scene_detection.supplement_row(plan.image.size, box, quad)
        if row is None:
            return text, None
        if plan.checkpoint:
            plan.checkpoint()
        padded, margin = scene_detection.supplement_crop(plan.image, box, row)
        with padded:
            plan.counts["rectified_reads"] += 1
            retry = (
                plan.cross.read(padded, box, role="rectified", margin=margin, quad=row.corners)
                if plan.cross
                else _supplement_token(padded)
            )
            if not plan.cross and plan.checkpoint:
                plan.checkpoint()
            info = dict(quad=row.corners, angle=round(row.angle, 3), input_size=padded.size, margin=margin)
    except DomainError as exc:
        plan.failed(exc)
        return text, None
    except (cv2.error, ImportError, OSError, ValueError):
        plan.warn("ocr_supplement_failed")
        return text, None
    if (
        not _usable_crop_text(retry)
        or peripheral(box, plan.image.size, retry)
        or _margin_label(plan.image, box, retry)
    ):
        status = "unread"
    elif not _usable_crop_text(text):
        status = "recovered"
        text = retry
    elif same_display(text, retry):
        status = "agreed"
    else:
        status = "conflict"
        if not plan.cross:
            info["alternative"] = retry
    info["status"] = status
    plan.counts["rectified_" + status] += 1
    return text, info


def _fallback_supplement(plan, box, layout, art, review_crop):
    from . import highres
    from .repair import note_mask

    # Existing consent covers only the original, unscaled rectangle of an eligible line.
    if (
        art
        or not review_crop
        or box in plan.local_only
        or any(highres._overlap(box, prior) for prior in layout + plan.occupied)
    ):
        return None
    text = _review_text(plan.image, box, review_crop)
    if not text or peripheral(box, plan.image.size, text) or _margin_label(plan.image, box, text):
        return None
    tone = V6_VISION_REVIEW_TONE
    mask = note_mask(plan.image, box)
    if mask is not None:
        with mask:
            if min(box[2] - box[0], box[3] - box[1]) >= 9 and mask.getbbox() is not None:
                tone = "手写"
    return text, tone


def _v6_review_items(image, items, regions, read_crop, checkpoint, review_crop=None, *, page_review=None):
    """Keep local probes independent of cloud fallback and of automatic lettering."""
    from . import highres
    from .ocr_review import PageReview, MAX_SUPPLEMENTS, intersects_text, protected_bounds

    plan = page_review or PageReview(image, regions, checkpoint)
    if review_crop is not None and read_crop is None:
        try:
            known = set(plan.quads)
            plan.rows.extend(
                row for row in _detected_lines(image, checkpoint, regions_only=True) if row[0] not in known
            )
        except DomainError as exc:
            plan.failed(exc)
    if not plan.rows:
        return []
    if regions is None:
        try:
            plan.instances = highres.detect(image, checkpoint) or ()
        except DomainError as exc:
            plan.failed(exc)
            return []
    if page_review is None:
        plan.occupied = [item.approx_bbox for item in items]
    additions = []
    read_lines = []
    layout = [item.approx_bbox for item in items]
    primary = [it.approx_bbox for it in items if not it.is_mark]
    for box, art in plan.candidates():
        if plan.counts["supplement_reads"] >= MAX_SUPPLEMENTS or len(items) + len(additions) >= 1000:
            plan.warn("ocr_review_limit")
            break
        owner = plan.primary_owner(box, primary) if not art and plan.local_reader else None
        if owner:
            plan.local_only.add(box)
            if detached := plan.independent_crop(box, layout):
                plan.counts["independent_crop"] += 1
                plan.ownership[detached] = "independent"
                plan.local_only.add(detached)
                box, owner = detached, None
        if intersects_text(box, read_lines):
            plan.counts["duplicate"] += 1
            continue
        # Local OCR can inspect a gap inside a protected SFX union. Its upload scope stays unchanged.
        if intersects_text(box, (item.approx_bbox for item in additions)):
            plan.local_only.add(box)
        if checkpoint:
            checkpoint()
        plan.counts["supplement_reads"] += 1
        try:
            text = _supplement_text(image, box, read_crop, plan.cross)
        except DomainError as exc:
            plan.failed(exc)
            if exc.code != "OCR_FAILED":
                break
            text = ""
        if peripheral(box, image.size, text) or _margin_label(image, box, text):
            plan.counts["margin"] += 1
            continue
        text, rectified = _rectified_supplement(plan, box, text, read_crop)
        probe = {}
        if rectified:
            probe["rectified"] = rectified
        if art or rectified or box in plan.local_only:
            probe["local_only"] = True
        tone = V6_REVIEW_TONE
        fallback = not _usable_crop_text(text)
        if fallback:
            result = _fallback_supplement(plan, box, layout, art, review_crop)
            if result is None:
                plan.counts["unread"] += 1
                if rectified:
                    plan.record("sfx" if art else "line", art or box, box, line=box, scale=2, **probe)
                continue
            text, tone = result
        if art:
            tone = "拟声待复核"
        protected = protected_bounds(box, art) if art else box
        if owner:
            plan.counts["primary_overlap"] += 1
            plan.record("overlap", owner, box, line=box, scale=2, alternative=text, **probe)
            continue
        item = Observation(
            reading_order=len(items) + len(additions) + 1,
            approx_bbox=protected,
            source_text=text,
            is_mark=True,
            block_type="sfx" if art else "other",
            tone=tone,
        )
        plan.counts["sfx_kept" if art else "supplement_kept"] += 1
        plan.record("sfx" if art else "line", art or box, box, line=box, scale=2, layout=protected, **probe)
        if plan.cross:
            plan.cross.bind(
                item,
                box,
                "sfx" if art else "supplement",
                plan.instances,
                parent=art,
                fallback=fallback,
                probe=probe,
            )
        else:
            from .planning import digest

            plan.targets[digest([item.source_text, item.approx_bbox])] = dict(
                owner=box,
                panel=highres.panel_for(plan.instances, box),
                kind="sfx" if art else "supplement",
                parent=art,
                reads=[],
                fallback=fallback,
                source="rapidocr" if not read_crop else "draft",
                **probe,
            )
        read_lines.append(box)
        additions.append(item)
    if (
        plan.local_reader
        and plan.cross
        and japanese(plan.cross.language)
        and plan.counts["supplement_reads"] < MAX_SUPPLEMENTS
    ):
        from .ocr_fragments import recover

        recover(plan, items, additions)
    return additions


def _primary_readings(
    image,
    blocks,
    region_map,
    instances,
    scene_text,
    language,
    checkpoint,
    *,
    read_crop,
    for_layout,
    detect_blocks,
    review,
    review_crop,
    cross,
):
    """Finish primary recognition before a supplementary detector can change the reading units."""
    from . import region_review, source_review

    for box, text in blocks:
        detected = box
        retry_crop = None
        text = scene_text.get(box, text)
        mark = peripheral(box, image.size, text) or _margin_label(image, box, text)
        region = region_map.get(box)
        effect = region_review.effect_overlap(region, instances) if for_layout else None
        lines = region.lines if region and not effect else ()
        if for_layout and not mark and not lines and not effect and box not in scene_text:
            box = _adjacent_punctuation(image, box)
        if lines and not mark:
            try:
                text = _read_rows(image, lines, read_crop, checkpoint, cross=cross, owner=detected)
                if review and for_layout:
                    text = source_review.review_list(image, lines, text, read_crop, checkpoint)
            except DomainError as exc:
                if review_crop is None or exc.code != "OCR_FAILED":
                    raise
                text = ""
        if read_crop is not None and not text:
            if checkpoint:
                checkpoint()
            if box == (0, 0, image.width, image.height):
                raise DomainError("OCR_LIMIT", "Full-page detection cannot be sent as a crop", 422)
            crop_box = box
            body = box
            if detect_blocks:
                # Only local recognition gets context pixels. Cloud crops retain the exact authorized box.
                if for_layout:
                    crop_box = effect[1] if effect else region_review.context_box(image, box, instances)
                else:
                    x, y, r, b = box
                    crop_box = max(0, x - 6), max(0, y - 6), min(image.width, r + 6), min(image.height, b + 6)
                if review and for_layout and not effect:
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
                    try:
                        text = (
                            cross.read(cropped, crop_box, owner=detected)
                            if cross
                            else read_crop(cropped).strip()
                        )
                    except DomainError as exc:
                        if review_crop is None or exc.code != "OCR_FAILED":
                            raise
                        text = ""
            if detect_blocks and not (mark or effect or lines) and body == box:
                retry_crop = crop_box
        yield detected, box, text, mark, region, effect, lines, retry_crop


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
    supplement: bool = False,
    review_crop: Callable[[Image.Image], str] | None = None,
    evidence: dict | None = None,
    cross=None,
) -> VisionPage:
    from . import hayai, region_review, source_review

    items = []
    instances = None
    scene_text = {}
    if for_layout and supplement and detect_blocks and read_crop is hayai.read_crop:
        from .ocr_crosscheck import CrossCheck

        cross = cross or CrossCheck(language, checkpoint)
    else:
        cross = None
    if detect_blocks and read_crop is not None:
        from . import highres, information

        instances = information.inspect(image, language, checkpoint, edge=edge)
        if instances is not None and for_layout:
            from .scene_detection import recover

            instances = region_review.separate_stacks(image, instances, checkpoint)
            instances, scene_text = recover(image, language, instances, checkpoint, read_crop, cross=cross)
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
    readings = _primary_readings(
        image,
        blocks,
        region_map,
        instances,
        scene_text,
        language,
        checkpoint,
        read_crop=read_crop,
        for_layout=for_layout,
        detect_blocks=detect_blocks,
        review=review,
        review_crop=review_crop,
        cross=cross,
    )
    plan = None
    if for_layout and supplement and (detect_blocks or read_crop is None):
        readings = list(readings)
        from .ocr_review import PageReview

        plan = PageReview(image, instances, checkpoint, evidence, cross=cross)
        plan.associate(blocks)
        plan.local_reader = detect_blocks and read_crop is not None
    observed_regions = {}
    protected_effects = set()
    for index, reading in enumerate(readings):
        detected, box, text, mark, region, effect, lines, retry_crop = reading
        recropped = False
        if plan and retry_crop:
            if region and _split_block(plan, region, items, read_crop, len(blocks) - index - 1, primary=text):
                continue
            text, recropped = plan.reread(detected, retry_crop, region, read_crop, text)
            if recropped:
                box = plan.protected[detected]
        recovered = False
        if cross and not text and not mark and not effect:
            # Present a local-only proposal as a protected mark. Never submit it for translation.
            text = cross.proposals.get(detected, "")
        if not text and not mark and not effect and for_layout:
            text = _review_text(image, box, review_crop)
            recovered = bool(text)
        if not text:
            if not effect:
                if cross and not mark:
                    cross.bind(None, detected, "narration" if lines else "dialogue", instances, rows=lines)
                continue
            text = "画面字重叠" if effect[0] == "other" else "拟声词"
        if len(text) > 16384:
            raise DomainError("OCR_LIMIT", "Text block too long", 422)
        heading = detect_blocks and for_layout and mark and _heading(image, box, text)
        if heading:
            mark = False
        credit = for_layout and _credits(image, box, text)
        artwork = review and for_layout and not mark and source_review.protected_art(image, region, text)
        mark = mark or credit or artwork or peripheral(box, image.size, text)
        kind = "narration" if lines or heading else "dialogue"
        origin = "scene" if detected in scene_text else kind
        tone = "标题" if heading else "署名" if credit else "图案字" if artwork else ""
        if effect and effect[0] == "other":
            origin = "scene"
            protected_effects.add(region_review.effect_remainder(box, effect[1], instances))
            box = effect[1]
            kind, tone, mark = "other", "画面字重叠", True
        elif effect:
            origin = "sfx"
            kind, tone, mark = "sfx", "拟声词", True
        elif recovered or recropped:
            kind, tone, mark = "other", V6_VISION_REVIEW_TONE if recovered else "重裁待复核", True
        elif cross and detected in cross.pending and not mark:
            kind, mark = "other", True
            plan.counts["ocr_pending"] += 1
        elif for_layout and japanese(language) and not mark:
            if region_review.impact(text, box, instances):
                kind, tone, mark = "sfx", "拟声词", True
                origin = "sfx"
        if plan:
            plan.occupied.append(detected)
        if region and not mark:
            observed_regions[box] = region
        items.append(
            Observation(
                reading_order=len(items) + 1,
                approx_bbox=box,
                source_text=text,
                is_mark=mark,
                block_type=kind,
                tone=tone,
            )
        )
        if cross and mark:
            cross.bind(items[-1], detected, origin, instances, rows=lines, fallback=recovered)
    if len(items) + len(protected_effects) > 1000:
        raise DomainError("OCR_LIMIT", "Too many protected regions", 422)
    for box in sorted(protected_effects):
        if not any(item.is_mark and item.approx_bbox == box for item in items):
            items.append(
                Observation(
                    reading_order=len(items) + 1,
                    approx_bbox=box,
                    source_text="拟声词",
                    is_mark=True,
                    block_type="sfx",
                    tone="拟声词",
                )
            )
    if for_layout:
        items = region_review.deduplicate(items, observed_regions)
        for i, item in enumerate(items):
            box = item.approx_bbox
            region = observed_regions.get(box)
            if item.is_mark or box in scene_text or region and region.lines:
                continue
            expanded = _lettering_area(image, box, region_map)
            if expanded != box:
                items[i] = item.model_copy(update={"approx_bbox": expanded})
        if region_map:
            items = region_review.extend_notes(image, items, instances, checkpoint)
    if plan:
        plan.occupied.extend(protected_effects)
        additions = _v6_review_items(
            image, items, instances, read_crop, checkpoint, review_crop, page_review=plan
        )
        items.extend(additions)
    return VisionPage(has_text=bool(items), items=items)
