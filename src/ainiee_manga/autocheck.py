"""Bounded, local recovery for traditional jobs. Never edits the user's script."""

from collections import defaultdict
from unicodedata import normalize

from PIL import Image, ImageOps

from . import highres, local_ocr, repair
from .chinese import dialogue_marks
from .errors import DomainError
from .margins import keep, peripheral
from .models import LayoutStyle
from .planning import digest
from .typesetting import _VERTICAL, _WAVES

# Normalize display forms only. NFKC would also fold numbers and names.
_PUNCTUATION = str.maketrans("，！？：；（）", ",!?:;()")
_UPRIGHT = {vertical: regular for regular, vertical in _VERTICAL.items()}
_WAVE_ALIASES = str.maketrans({c: "~" for c in _WAVES})


def _printed_text(text, *, vertical=False):
    text = normalize("NFC", text).translate(_UPRIGHT).translate(_PUNCTUATION)
    if vertical:
        text = dialogue_marks(text)
    return text.replace("・・・", "…").replace("···", "…").replace("...", "…")


def visible_text(text, line):
    skip = set(line.get("skip", ()))
    return "".join(
        text[i]
        for i in range(line["start"], line.get("display_end", line["end"]))
        if not (i in skip and text[i] == "，")
    )


def _marks_only(text):
    return 0 < len(text) <= 12 and all(c in "？！!?…︙⋯.．。・·︕︖" or c in _WAVES for c in text)


def matches_layout(item, plan, seen):
    """Only allow separators at actual, measured breaks, never within a word."""
    if item.locked or not seen:
        return False
    expected = item.target_text
    vertical = plan.get("direction") == "vertical"
    readback = _printed_text(seen, vertical=vertical)
    if readback == _printed_text(expected, vertical=vertical):
        return True
    parts = []
    end = 0
    for line in plan["lines"]:
        if expected[end : line["start"]].strip():
            return False
        parts.append(visible_text(expected, line))
        end = line["end"]
    return (
        bool(parts)
        and not expected[end:].strip()
        and any(
            readback == _printed_text(joiner.join(parts), vertical=vertical) for joiner in ("", " ", "\n")
        )
    )


MAX_PASSES = 2
BLOCKING = frozenset(
    {
        "mask_violation",
        "drift_high",
        "local_drift",
        "locked_mismatch",
        "invalid_text_location",
        "unchanged",
        "unchanged_item",
        "source_retained",
    }
)
OCR_ERRORS = {"OCR_MISSING", "OCR_FAILED", "OCR_LIMIT", "HAYAI_MISSING", "HAYAI_FAILED"}


class PageChecks:
    def __init__(self, size, enabled, checkpoint):
        self.allowed = Image.new("L", size)
        self.enabled = enabled
        self.checkpoint = checkpoint
        self.attempts = defaultdict(list)
        self.repairs = defaultdict(list)
        self.issues = defaultdict(list)
        self.mark_masks = {}
        self.notes = []

    def record_marks(self, item, record, alpha):
        if not self.enabled or item.locked or not _marks_only(item.target_text):
            return
        x, y = record["bounds"][:2]
        a, b, r, d = alpha.getbbox()
        if len(self.mark_masks) < 128 and (r - a) * (d - b) <= 250_000:
            self.mark_masks[item.item_id] = ((x + a, y + b, x + r, y + d), alpha.crop((a, b, r, d)))

    def visible_marks(self, result, item, plan, seen):
        """Only trust a punctuation fallback when its actual high-contrast ink matches the rendered shape."""
        record = self.mark_masks.get(item.item_id)
        if not record or item.locked or (seen is not None and not _marks_only(seen)):
            return False
        if seen and _printed_text(seen).translate(_WAVE_ALIASES) != _printed_text(item.target_text).translate(
            _WAVE_ALIASES
        ):
            return False
        import numpy as np

        box, mask = record
        with result.crop(box) as tile:
            if tile.getextrema()[3][0] != 255:
                return False
            gray = np.asarray(tile.convert("L"))
        ink = np.asarray(mask)
        actual = gray < 128 if plan["color"] == 0 else gray >= 128
        expected = ink >= 128
        return (
            expected.sum() >= 6
            and (ink >= 192).any()
            and not np.any((ink >= 192) & ~actual)
            and np.count_nonzero(expected ^ actual) <= 0.08 * np.count_nonzero(expected)
        )

    def attempt(self, item, reason):
        if not self.enabled or item.locked or len(self.attempts[item.item_id]) >= MAX_PASSES:
            return False
        self.checkpoint()
        self.attempts[item.item_id].append(reason)
        return True

    def clean_edges(self, item, tile, removal, support):
        """Complete clipped strokes on solid paper only if they belong to detected ink."""
        if support is None or removal.mode != "solid" or item.layout or item.locked:
            return
        import cv2
        import numpy as np

        gray = np.asarray(tile.convert("L"))
        ink = gray < 145 if removal.ink == 0 else gray > 180
        scope = np.asarray(support) > 0
        if not (ink & scope).any():
            return
        mask = np.asarray(removal.mask)
        if not (ink & (mask == 0)).any():
            return
        labels, owned, _ = repair.ink_components(ink.astype("uint8"), scope)
        # A component running off the crop may be a balloon border.
        owned[labels[[0, -1], :]] = False
        owned[labels[:, [0, -1]]] = False
        missing = owned[labels] & (mask == 0)
        if not missing.any():
            return
        nearby = cv2.dilate(mask, np.ones((9, 9), "uint8")) > 0
        if not (missing & ~nearby).any() and self.attempt(item, "ink"):
            extra = cv2.dilate(missing.astype("uint8"), np.ones((3, 3), "uint8")) > 0
            extra &= ~(ink & ~owned[labels])
            removal.mask = Image.fromarray(np.where(extra, np.uint8(255), mask))
            self.repairs[item.item_id].append("ink")
        else:
            self.issues[item.item_id].append("residual_ink")

    def refit(self, item, direction, fit, *, hint="auto", language=""):
        """Try alternate local typesetting on a copy. Keep explicit choices untouched."""
        key = item.item_id
        try:
            best = fit(item, direction)
        except DomainError as exc:
            if exc.code != "TEXT_OVERFLOW":
                raise
            failure = exc
            best = None
        if best and best[2]["size"] >= 10:
            return best
        if not item.layout and item.block_type == "dialogue" and not item.locked:
            from .layout import _auto_direction

            first = best[2]["direction"] if best else _auto_direction(item, hint, language)
            alternate = "horizontal" if first == "vertical" else "vertical"
            variants = [("spacing", direction, -2)]
            if direction == "auto" and (
                first == "vertical" or any("\u3040" <= c <= "\u9fff" for c in item.target_text)
            ):
                variants.append(("direction", alternate, 0))
            else:
                variants.append(("spacing", direction, -3))
            for reason, writing, spacing in variants:
                if not self.attempt(item, reason):
                    break
                probe = item.model_copy(update={"layout": LayoutStyle(spacing=spacing)})
                try:
                    option = fit(probe, writing)
                except DomainError as exc:
                    if exc.code != "TEXT_OVERFLOW":
                        raise
                    continue
                if best and option[2]["size"] <= best[2]["size"]:
                    option[1].close()
                    continue
                if best:
                    best[1].close()
                best = option
                self.repairs[key].append(reason)
                if best[2]["size"] >= 10:
                    break
        if not best:
            raise failure
        return best

    def recheck(self, image, item, plan, enhanced):
        """Read the actual printed lines, with no reference text supplied to OCR."""
        from . import hayai

        lines = plan["lines"]
        if not lines or len(lines) > 32 or not self.attempt(item, "readback"):
            return False
        vertical = plan.get("direction") == "vertical"
        resized = False
        for line in lines:
            self.checkpoint()
            with image.crop(line["ink"]) as crop:
                with ImageOps.expand(crop, border=4, fill="white") as padded:
                    if enhanced:
                        seen = hayai.read_crop(padded)
                    else:
                        parts = local_ocr.recognize(padded, "", self.checkpoint, for_layout=False).items
                        seen = "".join(part.source_text for part in parts)
                expected = _printed_text(visible_text(item.target_text, line), vertical=vertical)
                if seen and _printed_text(seen.strip(), vertical=vertical) == expected:
                    continue
                # Give tight, small glyphs a proportional border on the last local pass.
                # Only an exact reread of the final pixels can clear a discrepancy.
                if not enhanced or max(crop.size) > 1024 or crop.width * crop.height > 160_000:
                    return False
                if not resized and not self.attempt(item, "readback"):
                    return False
                resized = True
                margin = max(5, min(15, round(plan["size"] * 0.32)))
                with ImageOps.expand(crop, margin, fill="white") as padded:
                    size = (padded.width * 2, padded.height * 2)
                    with padded.resize(size, Image.Resampling.LANCZOS) as enlarged:
                        seen = hayai.read_crop(enlarged)
                if not seen or _printed_text(seen.strip(), vertical=vertical) != expected:
                    return False
        return True


def discard_duplicate_marks(observed):
    """A tiny punctuation detection wholly inside its own line cannot be typeset twice."""
    kept = []
    for line in observed.items:
        x, y, r, b = line.approx_bbox
        mark = line.source_text.strip()
        if (
            not line.is_mark
            and min(r - x, b - y) < 9
            and len(mark) <= 3
            and mark
            and all(c in "，。、？！…!?.,:：～" for c in mark)
            and any(
                parent is not line
                and not parent.is_mark
                and mark in parent.source_text
                and len(parent.source_text) > len(mark)
                and highres._overlap(line.approx_bbox, parent.approx_bbox) == (r - x) * (b - y)
                for parent in observed.items
            )
        ):
            continue
        kept.append(line)
    return (
        observed.model_copy(update={"items": kept}) if kept and len(kept) < len(observed.items) else observed
    )


def verify_source(image, language, observed, checkpoint, ocr, *, cross=None):
    """A second local detector may recover a missed balloon or corroborate an empty page."""
    from .information import _contains_center

    instances = highres.detect(image, checkpoint)
    if instances is None and observed.items:
        return observed, False
    text = [it for it in instances or () if it.role == "text"]
    bubbles = [it for it in instances or () if it.role == "bubble"]
    if instances and ocr == "hayai" and observed.items:
        from .source_review import recover_notes

        observed = recover_notes(image, language, observed, instances, checkpoint, cross=cross)
    if observed.items and not any(
        not any(_contains_center(b, it.approx_bbox) for it in observed.items) for b in bubbles
    ):
        return observed, False
    rows = local_ocr._regions(image, language, checkpoint, regions_only=True)
    if (
        not observed.items
        and not rows
        and instances is not None
        and not any(it.role in ("text", "sfx", "bubble") for it in instances)
    ):
        return observed, True
    if not observed.items and (rows or text):
        if ocr == "hayai":
            fallback = local_ocr.recognize(image, language, checkpoint)
            if instances is None:
                return fallback, False
            # Do not promote known sound effects or isolated decorative marks to dialogue.
            entries = [
                line
                for line in fallback.items
                if any(_contains_center(it, line.approx_bbox) for it in [*text, *bubbles])
                and not any(
                    highres._overlap(line.approx_bbox, it.bounds) for it in instances if it.role == "sfx"
                )
            ]
            return fallback.model_copy(update={"items": entries, "has_text": bool(entries)}), False
        from . import hayai

        if text and hayai.available():
            return local_ocr.recognize(
                image, language, checkpoint, detect_blocks=True, read_crop=hayai.read_crop
            ), False
    if not observed.items or not rows:
        return observed, False
    known = [it.approx_bbox for it in observed.items] + [it.bounds for it in instances if it.role == "sfx"]
    extra = []
    for bubble in bubbles:
        if any(_contains_center(bubble, box) for box in known):
            continue
        lines = [box for box, _ in rows if _contains_center(bubble, box)]
        if len(lines) != 1:
            continue
        box = lines[0]
        x, y, r, b = box
        if (
            min(r - x, b - y) < 9
            or (r - x) * (b - y) > 1_000_000
            or any(highres._overlap(box, prev) for prev in known)
        ):
            continue
        checkpoint()
        with image.crop(box) as crop:
            parts = local_ocr.recognize(crop, language, checkpoint, for_layout=False).items
        if (
            len(parts) != 1
            or len(parts[0].source_text.strip()) < 2
            or parts[0].is_mark
            or peripheral(box, image.size, parts[0].source_text)
        ):
            continue
        extra.append(parts[0].model_copy(update={"approx_bbox": box}))
        known.append(box)
        if len(extra) >= 12 or len(extra) + len(observed.items) >= 1000:
            break
    if not extra or len(observed.items) + len(extra) > 1000:
        return observed, False
    ordered = local_ocr._reading_order([(it.approx_bbox, it) for it in [*observed.items, *extra]], language)
    return observed.model_copy(
        update={"items": [it.model_copy(update={"reading_order": i}) for i, (_, it) in enumerate(ordered, 1)]}
    ), False


class VolumeMemory:
    """Compare repeated dialogue and names locally without putting text in reports."""

    def __init__(self):
        self.seen = {}

    def observe(self, page):
        conflicts = []
        if page.script and not page.language_stale:
            for item in page.script.items:
                if keep(item, (page.size.width, page.size.height)) or item.is_mark:
                    continue
                source = normalize("NFC", item.source_text.strip())
                if sum(c.isalnum() for c in source) < 4 and not item.speaker:
                    continue
                key = digest([item.speaker, source])
                translated = digest(normalize("NFC", item.target_text.strip()))
                if self.seen.setdefault(key, translated) != translated:
                    conflicts.append(item.item_id)
        return conflicts


def shorten_dialogue(run, page, script, transcript, history):
    """Opt-in text-only retry for new dialogue that still cannot fit at a readable size."""
    import re
    from .layers import prepare, _fit_item
    from .models import PageScript
    from .planning import checked_translation
    from .rendering import working

    mode = run.job.options.traditional
    eligible = {
        it.item_id: it
        for it in script.items
        if it.block_type == "dialogue"
        and not it.locked
        and not it.keep_original
        and not it.is_mark
        and not it.layout
        and "\n" not in it.target_text
    }
    if not eligible:
        return script

    def check():
        run.journal.checkpoint(run.job)

    with working(run.project, page.source) as original:
        try:
            paper = prepare(original, script.items, check)
            if mode.lettering:
                paper.lettering = mode.lettering
        except DomainError as exc:
            if exc.code not in {"BACKGROUND_COMPLEX", "TEXT_OVERFLOW"}:
                raise
            return script

    def size(item):
        try:
            _, alpha, record = _fit_item(paper, item, mode.direction, run.metadata.target_language)
        except DomainError as exc:
            if exc.code != "TEXT_OVERFLOW":
                raise
            return 0
        alpha.close()
        return record["size"]

    changed = {}
    with paper.clean:
        for line in transcript.items:
            item = eligible.get(line.item_id)
            if not item or size(item) >= 10:
                continue
            check()
            hint = "请压缩为更短的漫画对白，保留原意、人名、数值和语气。"
            request = transcript.model_copy(
                update={"items": [line.model_copy(update={"tone": hint + line.tone[:150]})]}
            )
            fingerprint = digest(
                ["compact-v1", run.job.id, page.id, request.model_dump(), run.rules, item.target_text]
            )
            if run.job.calls >= run.job.options.max_calls and not run.journal.cached(
                page.id, "shorten", fingerprint
            ):
                continue
            try:
                data = run.call(
                    "shorten",
                    fingerprint,
                    lambda: run.host.translate(run.metadata, request, history, run.rules).model_dump(),
                )
                reply = checked_translation(
                    page, request, PageScript.model_validate(data), run.rules, history
                )
            except DomainError as exc:
                if exc.code not in {
                    "HOST_CHECK_FAILED",
                    "HOST_ITEMS_INVALID",
                    "HOST_SOURCE_CHANGED",
                    "MODEL_INVALID",
                }:
                    raise
                continue
            text = reply.items[0].target_text
            if len(text) >= len(item.target_text) or re.findall(r"\d+", text) != re.findall(
                r"\d+", item.target_text
            ):
                continue
            option = item.model_copy(update={"target_text": text})
            if size(option) >= 10:
                changed[item.item_id] = option
    if not changed:
        return script
    run.job.source_checks.setdefault(page.id, {})["shortened"] = list(changed)
    return script.model_copy(update={"items": [changed.get(it.item_id, it) for it in script.items]})
