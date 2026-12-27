"""Retain marginal annotations for review without treating them as dialogue."""

import re
from .errors import DomainError
from .models import Line, ScriptItem

V6_REVIEW_TONE = "补检待复核"
V6_VISION_REVIEW_TONE = "视觉补录待复核"


def peripheral(box, size, text=""):
    # A standalone handle may be fully opaque and located inside the illustration.
    if re.fullmatch(r"[@＠][\w][\w.-]{1,62}[\w]", text.strip()):
        return True
    x, y, r, b = box
    w, h = size
    # Only small, edge-aligned labels are candidates. Ordinary corner balloons stay editable.
    corner = (x >= w * 0.77 or r <= w * 0.23) and (b <= h * 0.055 or y >= h * 0.945)
    if corner and b - y <= min(h * 0.034, w * 0.055) and 1.6 * (b - y) <= r - x <= w * 0.22:
        return True
    if b <= h * 0.13 and re.fullmatch(
        r"\d{1,4}(?:/\d{1,4}){1,2}\s*MOBILE\s*\d{1,2}[:：]\d{2}", text.strip(), re.I
    ):
        return True
    edge = y >= h * 0.91 or b <= h * 0.09 or x >= w * 0.92 or r <= w * 0.08
    return edge and bool(re.search(r"拷[贝貝]漫[画畫]|copy\s*manga|www[.．]|https?://", text, re.I))


def _unconfirmed(item):
    # Older supplements could lose the review label when a handwriting mask was found.
    # Other handwriting (including ordinary dialogue) is not a reason to infer a fallback.
    return item.tone == V6_VISION_REVIEW_TONE or (item.block_type == "other" and item.tone == "手写")


def marked(item, size):
    return item.is_mark or _unconfirmed(item) or peripheral(item.approx_bbox, size, item.source_text)


def pending_review(item: Line):
    saved = isinstance(item, ScriptItem)
    if saved and item.mark_translated and not item.keep_original:
        return False
    return (
        _unconfirmed(item)
        or (item.tone == V6_REVIEW_TONE and (item.is_mark or (saved and item.keep_original)))
        or (item.is_mark and item.block_type == "sfx" and item.source_text != "拟声词")
        or (item.is_mark and item.block_type == "other")
    )


def keep(item, size):
    return item.keep_original or (marked(item, size) and not item.mark_translated)


def separate(page, transcript):
    """Retain manually handled marks on subsequent recognition, without resubmitting their text."""
    kept = {}
    active = []
    size = (page.size.width, page.size.height)
    prior = {it.item_id: it for it in page.script.items} if page.script else {}
    for line in transcript.items:
        old = prior.get(line.item_id)
        if old and (
            old.locked
            or old.keep_original
            or pending_review(old)
            or (old.mark_translated and not page.language_stale)
        ):
            if old.source_text != line.source_text or old.approx_bbox != line.approx_bbox:
                raise DomainError("SCRIPT_LOCK_CONFLICT", "Protected text moved or changed")
            kept[line.item_id] = old.model_copy(update={"reading_order": line.reading_order})
        elif marked(line, size) or (old and marked(old, size)):
            line = line.model_copy(update={"is_mark": True})
            kept[line.item_id] = ScriptItem(**line.model_dump(), target_text=line.source_text)
        else:
            active.append(line)
    if any(
        (it.locked or it.keep_original or pending_review(it)) and it.item_id not in kept
        for it in prior.values()
    ):
        raise DomainError("SCRIPT_LOCK_CONFLICT", "Recognition no longer aligns with protected text")
    return transcript.model_copy(
        update={"items": active, "page_summary": "" if kept else transcript.page_summary}
    ), kept


def protect(original, result, items):
    for item in items:
        if keep(item, original.size):
            with original.crop(item.approx_bbox) as patch:
                result.paste(patch, item.approx_bbox)
