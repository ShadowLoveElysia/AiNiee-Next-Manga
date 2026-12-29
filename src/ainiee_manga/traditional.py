"""Generate a clean plate and local lettering without sending a page to an image service."""

from contextlib import nullcontext
from io import BytesIO

from PIL import Image, ImageStat

from . import local_ocr
from .assets import ingest_asset
from .errors import DomainError
from .quality import assess
from .rendering import InkArchive, _png, _register, working
from . import repair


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


def _ink_style(tile):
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
    if not solid and max(stats.stddev[:3]) > 75:
        raise DomainError("BACKGROUND_COMPLEX", "Uncertain background")
    return ink, em, solid, paper, mask


def _repair(
    tile,
    original,
    box,
    detected=None,
    *,
    clean,
    instances,
    support=None,
    checkpoint=lambda: None,
    panel=None,
    protected=(),
    checks=None,
    item=None,
):
    try:
        removal = repair.plan(
            tile,
            original,
            box,
            detected,
            support=support,
            note=bool(item and item.tone == "手写"),
            safe_note=bool(checks and checks.enabled and item and not item.locked and not item.layout),
        )
        if checks:
            checks.clean_edges(item, tile, removal, support)
        # Keep the lettering style independent of the chosen background repair.
        textured = removal.mode != "solid"
        automatic = support is not None and not (item and (item.locked or item.layout or item.is_mark))
        if automatic:
            repair.refine_texture(tile, removal, original=original, box=box, panel=panel)
    except DomainError as exc:
        if item:
            exc.details.setdefault("item_id", item.item_id)
        raise
    if automatic and checks and checks.enabled and item:
        from .region_review import _effect_conflict

        patch = repair.edge_patch(original, box, removal, support, panel)
        if patch is not None:
            bounds, mask = patch
            if _effect_conflict(instances or (), box, bounds, mask):
                mask.close()
            else:
                box, removal.mask = bounds, mask
    if protected:
        from .quality import _intersection

        # Exclude retained artwork from the repair itself, including the mask sent to LaMa.
        x, y = box[:2]
        for bounds in protected:
            if overlap := _intersection(box, bounds):
                a, t, r, b = overlap
                removal.mask.paste(0, (a - x, t - y, r - x, b - y))
    try:
        with (
            removal.mask,
            nullcontext(tile) if tile.size == removal.mask.size else original.crop(box) as area,
        ):
            repair.apply(area, original, box, removal, checkpoint, panel=panel)
            clean.paste(area, box, removal.mask)
            if checks:
                checks.allowed.paste(255, box, removal.mask)
    except DomainError as exc:
        if item and exc.code == "BACKGROUND_COMPLEX":
            exc.details.setdefault("item_id", item.item_id)
        raise
    return removal.ink, removal.em, textured


def compose_page(
    original,
    items,
    direction,
    checkpoint,
    *,
    plan=None,
    language="",
    checks=None,
    lettering=None,
    capture=None,
    unread=(),
):
    if plan is None:
        plan = {}
    from .layers import prepare, flatten

    paper = prepare(original, items, checkpoint, checks=checks, unread=unread)
    if lettering:
        paper.lettering = lettering
    result, printed = flatten(paper, items, direction, checkpoint, plan, language=language, capture=capture)
    return paper.clean, result, any(style[2] for style in paper.styles.values()), printed


def _proofread(image, language, printed, check, *, enhanced=False):
    """Pair wrapped lines geometrically, without consulting the target strings."""
    from .hayai import read_crop

    observed = local_ocr.recognize(
        image,
        language,
        check,
        for_layout=False,
        read_crop=read_crop if enhanced else None,
        detect_blocks=enhanced,
    )
    return _group_observations(observed, printed)


def _group_observations(observed, printed):
    from .models import Observation
    from .planning import VisionPage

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
                reading_order=min(line.reading_order for line in lines),
                approx_bbox=(min(x), min(y), max(r), max(b)),
                source_text=text,
            )
        )
    # Keep the original order across wrapped lines and unrelated readback detections.
    items.sort(key=lambda item: item.reading_order)
    return VisionPage(has_text=bool(items), items=items)


def _inspect_render(original, result, page, plan, printed, checks, language, enhanced, conflicts, run):
    import re
    from .autocheck import OCR_ERRORS, matches_layout

    def recheck(item, seen):
        if checks.visible_marks(result, item, plan[item.item_id], seen):
            checks.repairs[item.item_id].append("visible_marks")
            return True
        if item.locked or (seen == item.source_text and seen != item.target_text):
            return False
        if matches_layout(item, plan[item.item_id], seen):
            return True
        if not checks.enabled:
            return False
        if seen is not None and re.findall(r"\d+", seen) != re.findall(r"\d+", item.target_text):
            return False
        try:
            verified = checks.recheck(result, item, plan[item.item_id], enhanced)
        except DomainError as exc:
            if exc.code not in OCR_ERRORS:
                raise
            return False
        if verified:
            checks.repairs[item.item_id].append("readback")
        return verified

    observed = None
    if local_ocr.available():
        try:
            observed = _proofread(result, language, printed, checks.checkpoint, enhanced=enhanced)
        except DomainError as exc:
            if exc.code not in OCR_ERRORS:
                raise
    if checks.allowed.getextrema() != (0, 255):
        raise DomainError("BACKGROUND_COMPLEX", "Insufficient isolated lettering area")
    report = assess(original, result, page.script, observed, checks.allowed, printed=printed, recheck=recheck)
    if run.job.options.traditional.visual_check:
        report = _visual_review(run, page, original, result, printed, checks, report, language)
    if checks.enabled:
        from .quantities import corroborate, mismatch
        from .ocr_text import japanese as is_japanese

        japanese = is_japanese(run.metadata.source_language)
        for it in page.script.items:
            if it.item_id not in plan or it.is_mark or it.block_type == "sfx":
                continue
            if mismatch(it.source_text, it.target_text):
                checks.issues[it.item_id].append("quantity_mismatch")
            if enhanced and japanese and local_ocr.available() and not it.locked:
                alternate = corroborate(original, it.approx_bbox, it.source_text, checks.checkpoint)
                if alternate != it.source_text:
                    checks.issues[it.item_id].append("quantity_uncertain")
        if checks.notes:
            report.issues.append("possible_handwriting")
    for key, record in plan.items():
        if record["size"] < 10:
            checks.issues[key].append("small_type")
        if key in conflicts:
            checks.issues[key].append("inconsistent_translation")
    for key, reasons in checks.issues.items():
        report.item_issues.setdefault(key, []).extend(reasons)
        report.issues.extend(code for code in reasons if code not in report.issues)
    report.passed = not report.issues
    return report


def _visual_review(run, page, original, result, printed, checks, local, language):
    from hashlib import sha256
    from .autocheck import BLOCKING
    from .planning import digest, VisionPage

    if local.passed or BLOCKING.intersection(local.issues) or not run.visual:
        return local
    data = _png(result)
    fingerprint = digest(
        [
            "visual-check",
            run.job.options.visual_target or run.job.options.recognition_target,
            sha256(data).hexdigest(),
            language,
        ]
    )
    try:
        observed = VisionPage.model_validate(
            run.call(
                "proofread",
                fingerprint,
                lambda: run.visual.recognize(data, page.size, language).model_dump(),
            )
        )
    except DomainError as exc:
        if exc.code != "MODEL_INVALID":
            raise
        return local
    remote = assess(
        original, result, page.script, _group_observations(observed, printed), checks.allowed, printed=printed
    )
    if remote.passed and not set(local.issues).intersection(
        {"unexpected_text", "ambiguous_text", "text_mismatch", "missing_glyphs"}
    ):
        return remote
    return local


def _compose_with_fallback(run, page, original, check, *, alternate=None, preserve=()):
    """Retry only local, item-scoped failures. A skipped box remains part of the saved script."""
    from .autocheck import PageChecks
    from .chinese import lettering_items
    from .margins import keep
    from .models import LayoutStyle
    from .ocr_decisions import unread_regions

    mode = run.job.options.traditional
    unread = tuple(unread_regions(run.project, page).values())
    items = list(lettering_items(page.script.items, run.metadata, mode.lettering))
    skipped = dict.fromkeys(preserve, "text_mismatch")
    for index, item in enumerate(items):
        if item.item_id in skipped:
            items[index] = item.model_copy(update={"keep_original": True})
        elif alternate and item.item_id in alternate:
            style = LayoutStyle(direction=alternate[item.item_id])
            items[index] = item.model_copy(update={"layout": style})
    while True:
        plan = {}
        checks = PageChecks(original.size, mode.auto_repair, check)
        archive = InkArchive(run.project)
        try:
            output = compose_page(
                original,
                items,
                mode.direction,
                check,
                plan=plan,
                language=run.metadata.target_language,
                checks=checks,
                lettering=mode.lettering,
                capture=archive,
                unread=unread,
            )
        except DomainError as exc:
            if (
                not mode.auto_repair
                or mode.workflow == "manual"
                or len(skipped) >= 8
                or exc.code not in {"BACKGROUND_COMPLEX", "TEXT_OVERFLOW"}
            ):
                raise
            key = exc.details.get("item_id")
            index = next((i for i, it in enumerate(items) if it.item_id == key), None)
            if index is None:
                raise
            it = items[index]
            if (
                it.locked
                or (it.layout and not (alternate and key in alternate))
                or keep(it, original.size)
                or it.mark_translated
            ):
                raise
            items[index] = it.model_copy(update={"keep_original": True})
            if all(keep(i, original.size) for i in items):
                raise
            skipped[key] = exc.code
            check()
            continue
        if mode.ocr == "hayai" and mode.auto_repair:
            from . import highres, source_review, hayai
            from .autocheck import OCR_ERRORS

            if source_review.japanese(run.metadata.source_language) and hayai.available():
                try:
                    checks.notes = source_review.handwritten_groups(
                        original, highres.detect(original, check) or (), check
                    )
                except DomainError as exc:
                    if exc.code not in OCR_ERRORS:
                        raise
                    checks.notes = []
        for key, reason in skipped.items():
            checks.issues[key].extend(["partial_lettering", reason])
        for key in preserve:
            checks.attempts[key].append("source_retained")
        for key in alternate or ():
            if key not in skipped:
                checks.repairs[key].append("direction")
        for it in items:
            if keep(it, original.size):
                checks.allowed.paste(0, it.approx_bbox)
        for key in run.job.source_checks.get(page.id, {}).get("shortened", []):
            checks.repairs[key].append("shorten")
        effective = page.model_copy(update={"script": page.script.model_copy(update={"items": items})})
        return output, plan, checks, archive, effective


def _readback_failures(mode, page, report, plan):
    """Only unlocked automatic items can be retried. Never relax a page-level safety check."""
    from .autocheck import BLOCKING

    if (
        not mode.auto_repair
        or mode.workflow == "manual"
        or mode.visual_check
        or BLOCKING.intersection(report.issues) != {"source_retained"}
    ):
        return set()
    failed = {key for key, flags in report.item_issues.items() if "source_retained" in flags}
    if not failed.issubset(plan) or len(failed) > 8:
        return set()
    for item in page.script.items:
        if item.item_id in failed and (item.locked or item.layout or item.is_mark or item.mark_translated):
            return set()
    return failed


def render_traditional(run, page, conflicts=()):
    from .autocheck import BLOCKING
    from .margins import keep

    journal, job = run.journal, run.job
    mode = job.options.traditional
    language = run.metadata.target_language

    def check():
        journal.checkpoint(job)

    with working(run.project, page.source) as original:
        if all(keep(it, original.size) for it in page.script.items):
            return {"state": "preserved", "script_hash": page.script_hash}
        alternate = {}
        preserve = set()
        while True:
            job.stage = "typeset"
            journal.save(job)
            output, plan, checks, archive, effective = _compose_with_fallback(
                run, page, original, check, alternate=alternate, preserve=preserve
            )
            clean, result, textured, printed = output
            with clean, result:
                check()
                job.stage = "proofread"
                journal.save(job)
                report = _inspect_render(
                    original,
                    result,
                    effective,
                    plan,
                    printed,
                    checks,
                    language,
                    mode.ocr == "hayai",
                    conflicts,
                    run,
                )
                failed = _readback_failures(mode, page, report, plan)
                if failed and not preserve:
                    if not alternate and mode.direction == "auto":
                        alternate = {
                            key: "horizontal" if plan[key]["direction"] == "vertical" else "vertical"
                            for key in failed
                            if plan[key].get("balloon")
                        }
                        if alternate:
                            continue
                    if len(failed) < len(plan):
                        preserve = failed
                        continue
                check()
                plate = ingest_asset(run.project, BytesIO(_png(clean)))
                asset = ingest_asset(run.project, BytesIO(_png(result)))
                check()
                _, candidate = _register(run, page, asset, clean_plate=plate.id, ink=archive.items)
                blocked = bool(BLOCKING.intersection(report.issues))
                journal.report(
                    job,
                    1,
                    {
                        "candidate_id": candidate.id,
                        "script_hash": page.script_hash,
                        "layout": plan,
                        "textured": textured,
                        "repair_attempts": dict(checks.attempts),
                        **({"note_bounds": checks.notes} if checks.notes else {}),
                        "repairs": dict(checks.repairs),
                        **report.model_dump(),
                    },
                )
                return {
                    "state": "automatic" if report.passed and mode.workflow != "manual" else "needs_review",
                    "candidate_id": candidate.id,
                    "issues": report.issues,
                    "qa_passed": report.passed,
                    "blocked": blocked,
                }
