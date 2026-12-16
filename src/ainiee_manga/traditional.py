"""Generate a clean plate and local lettering without sending a page to an image service."""

from io import BytesIO

from PIL import Image, ImageChops, ImageFilter, ImageStat

from . import local_ocr
from .assets import ingest_asset
from .errors import DomainError
from .quality import assess
from .rendering import _png, _register, working
from .layout import fit, plan_areas
from . import vision_models


def _screen_tone(original, box):
    """Continue a repeated screen only when both flanks agree on texture and brightness."""
    import numpy as np

    x, y, r, b = box
    margin = min(x, original.width - r, 32)
    if margin < 22 or b - y > 4096 or r - x > 1024:
        return None
    sides = []
    scores = []
    for start, end in ((x - margin, x - 3), (r + 3, r + margin)):
        with original.crop((start, y, end, b)) as sample:
            values = np.array(sample.convert("RGB"))
        level = values.mean(axis=2)
        if np.percentile(level, 1) < 100 or np.mean(level.std(axis=1)) < 7:
            return None
        deltas = [np.abs(level[:, k:] - level[:, :-k]).mean() for k in range(1, 14)]
        scores.append(deltas)
        sides.append((level.mean(axis=1), values))
    if np.abs(sides[0][0] - sides[1][0]).mean() > 10:
        return None
    period = 3 + int(np.argmin(np.mean(scores, axis=0)[2:]))
    if any(d[period - 1] > 0.68 * d[0] for d in scores):
        return None
    mid = (r - x) // 2
    left = sides[0][1][:, -period:, :][:, (np.arange(mid) + 3) % period]
    right = sides[1][1][:, :period, :][:, (np.arange(mid, r - x) - (r - x) - 3) % period]
    return np.concatenate((left, right), axis=1)


def _repair(tile, original, box, detected=None):
    # Estimate paper from the perimeter. Only the high-contrast ink mask may be replaced.
    w, h = tile.size
    rim = Image.new("L", tile.size, 255)
    rim.paste(0, (1, 1, w - 1, h - 1))
    stats = ImageStat.Stat(tile, mask=rim)
    paper = tuple(stats.median)
    if paper[3] != 255:
        raise DomainError("BACKGROUND_COMPLEX", "Transparent lettering area")
    light = sum(paper[:3]) >= 3 * 128
    ink = 0 if light else 255
    threshold = sum(paper[:3]) // 3 + (-48 if light else 48)
    mask = tile.convert("L").point(
        [255 if (v < threshold if light else v > threshold) else 0 for v in range(256)]
    )
    histogram = tile.convert("L").histogram(rim)
    # Bold glyphs may cover nearly half a tight detection, including a few edge pixels.
    solid = max(stats.stddev[:3]) < 15 or (
        min(paper[:3]) > 242 and sum(histogram[235:]) >= 0.91 * sum(histogram)
    )
    if ImageStat.Stat(mask).mean[0] > (165 if solid else 145):
        raise DomainError("BACKGROUND_COMPLEX", "No clear foreground separation")
    ink_bounds = mask.getbbox()
    em = (
        None
        if not ink_bounds
        else max(9, round(min(ink_bounds[2] - ink_bounds[0], ink_bounds[3] - ink_bounds[1]) * 1.35))
    )
    mask = mask.filter(ImageFilter.MaxFilter(5 if solid else 3))
    if solid:
        tile.paste(paper, (0, 0, w, h), mask)
        return ink, em, False
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise DomainError("BACKGROUND_COMPLEX", "OpenCV is required for textured backgrounds") from exc
    # Threshold before dilation. Halftone dots otherwise join the glyphs into a single component.
    gray = np.array(tile.convert("L"))
    if max(stats.stddev[:3]) > 75:
        raise DomainError("BACKGROUND_COMPLEX", "Uncertain background")
    limit = int(np.median(gray))
    ink_mask = (gray < min(145, limit - 65)) if light else (gray > max(110, limit + 65))
    pixels = ink_mask.astype(np.uint8) * 255
    if detected is not None:
        support = cv2.dilate(np.array(detected.crop(box)), np.ones((5, 5), np.uint8))
        refined = cv2.bitwise_and(pixels, support)
        if refined.sum() >= 0.85 * pixels.sum():
            pixels = refined
    if not pixels.any() or ink_mask.mean() > 0.48:
        raise DomainError("BACKGROUND_COMPLEX", "Review the text area before inpainting")
    tone = _screen_tone(original, box) if light else None
    if tone is not None:
        halo = cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        tile.paste(Image.fromarray(tone), (0, 0), Image.fromarray(halo))
        return ink, em, True
    pixels = cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if (pixels > 0).mean() > 0.86:
        raise DomainError("BACKGROUND_COMPLEX", "Not enough surrounding paper")
    result = vision_models.inpaint(original, box, pixels)
    if result is None:
        result = Image.fromarray(cv2.inpaint(np.array(tile.convert("RGB")), pixels, 3, cv2.INPAINT_TELEA))
    tile.paste(result, (0, 0), Image.fromarray(pixels))
    return ink, em, True


def compose_page(original, items, direction, checkpoint, *, plan=None):
    if plan is None:
        plan = {}
    detected = None
    if vision_models._model("ctd") and original.height <= 2048:
        _, detected = vision_models.text_regions(original)
    clean = original.copy()
    styles = []
    complex_background = False
    area = 0
    for item in items:
        checkpoint()
        x, y, r, b = item.approx_bbox
        area += (r - x) * (b - y)
        if (
            min(r - x, b - y) < 9
            or (r - x) * (b - y) > 8_000_000
            or area > original.width * original.height * 2
        ):
            raise DomainError("TEXT_OVERFLOW", "Adjust text regions")
        with clean.crop(item.approx_bbox) as tile:
            ink, em, textured = _repair(tile, original, item.approx_bbox, detected)
            complex_background |= textured
            clean.paste(tile, (x, y))
            styles.append((ink, em, textured))
    areas = plan_areas(clean, original, items, checkpoint)
    result = clean.copy()
    occupied = Image.new("L", original.size)
    printed = {}
    for item, (color, em, textured) in zip(items, styles, strict=True):
        checkpoint()
        bounds, alpha, record = fit(item, areas.get(item.item_id), direction, em, original.size)
        x, y, r, b = bounds
        plan[item.item_id] = record
        with alpha:
            if ImageChops.multiply(occupied.crop(bounds), alpha).getbbox():
                raise DomainError("TEXT_OVERFLOW", "Overlapping translated text")
            if textured:
                outline = 255 - color
                result.paste((outline, outline, outline, 255), bounds, alpha.filter(ImageFilter.MaxFilter(3)))
            result.paste((color, color, color, 255), bounds, alpha)
            occupied.paste(255, bounds, alpha)
            left, top, right, bottom = alpha.getbbox()
            printed[item.item_id] = (x + left, y + top, x + right, y + bottom)
        record["printed"] = printed[item.item_id]
    return clean, result, complex_background, printed


def _proofread(image, language, printed, check, *, enhanced=False):
    """Pair wrapped lines geometrically, without consulting the target strings."""
    from .models import Observation
    from .planning import VisionPage

    from .hayai import read_crop

    observed = local_ocr.recognize(
        image,
        language,
        check,
        for_layout=False,
        read_crop=read_crop if enhanced else None,
        detect_blocks=enhanced,
    )
    groups = {}
    items = []
    for line in observed.items:
        x, y, r, b = line.approx_bbox
        owners = [
            key
            for key, (left, top, right, bottom) in printed.items()
            if left <= (x + r) / 2 <= right and top <= (y + b) / 2 <= bottom
        ]
        if len(owners) == 1:
            groups.setdefault(owners[0], []).append(line)
        else:
            items.append(line)
    for lines in groups.values():
        if len(lines) == 1:
            items.extend(lines)
            continue
        x, y, r, b = zip(*(line.approx_bbox for line in lines), strict=True)
        vertical = (
            sum((b0 - y0) > (r0 - x0) for x0, y0, r0, b0 in zip(x, y, r, b, strict=True)) > len(lines) / 2
        )
        lines.sort(key=lambda q: -q.approx_bbox[0] if vertical else q.approx_bbox[1])
        text = ("" if vertical else " ").join(q.source_text for q in lines)
        if len(text) > 16384:
            raise DomainError("OCR_LIMIT", "Too much text in one region")
        items.append(
            Observation(
                reading_order=len(items) + 1, approx_bbox=(min(x), min(y), max(r), max(b)), source_text=text
            )
        )
    return VisionPage(has_text=bool(items), items=items)


def render_traditional(run, page):
    journal, job = run.journal, run.job

    def check():
        journal.checkpoint(job)

    job.stage = "typeset"
    journal.save(job)
    with working(run.project, page.source) as original:
        plan = {}
        clean, result, textured, printed = compose_page(
            original, page.script.items, job.options.traditional.direction, check, plan=plan
        )
        with clean, result:
            check()
            plate = ingest_asset(run.project, BytesIO(_png(clean)))
            asset = ingest_asset(run.project, BytesIO(_png(result)))
            check()
            _, candidate = _register(run, page, asset, clean_plate=plate.id)
            job.stage = "proofread"
            journal.save(job)
            observed = None
            if local_ocr.available():
                try:
                    observed = _proofread(
                        result,
                        run.metadata.target_language,
                        printed,
                        check,
                        enhanced=job.options.traditional.ocr == "hayai",
                    )
                except DomainError as exc:
                    if exc.code not in {"OCR_MISSING", "OCR_LIMIT", "OCR_FAILED"}:
                        raise
            report = assess(original, result, page.script, observed, printed=printed)
            if any(record["size"] < 10 for record in plan.values()):
                report.issues.append("small_type")
                report.passed = False
            if textured:
                report.issues.append("textured_background")
                report.passed = False
            journal.report(
                job,
                1,
                {
                    "candidate_id": candidate.id,
                    "script_hash": page.script_hash,
                    "layout": plan,
                    **report.model_dump(),
                },
            )
            return {
                "state": "needs_review",
                "candidate_id": candidate.id,
                "issues": report.issues,
                "qa_passed": report.passed,
            }
