"""Retain marginal annotations for review without treating them as dialogue."""

import re
from .models import ScriptItem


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


def marked(item, size):
    return item.is_mark or peripheral(item.approx_bbox, size, item.source_text)


def keep(item, size):
    return item.keep_original or (marked(item, size) and not item.mark_translated)


def separate(page, transcript):
    """Retain manually handled marks on subsequent recognition, without resubmitting their text."""
    kept = {}
    active = []
    prior = {it.item_id: it for it in page.script.items} if page.script else {}
    for line in transcript.items:
        old = prior.get(line.item_id)
        if marked(line, (page.size.width, page.size.height)) or (old and (old.is_mark or old.keep_original)):
            if old and (old.locked or old.keep_original or (old.mark_translated and not page.language_stale)):
                kept[line.item_id] = old
            else:
                kept[line.item_id] = ScriptItem(**line.model_dump(), target_text=line.source_text)
        else:
            active.append(line)
    return transcript.model_copy(
        update={"items": active, "page_summary": "" if kept else transcript.page_summary}
    ), kept


def protect(original, result, items):
    for item in items:
        if keep(item, original.size):
            result.paste(original.crop(item.approx_bbox), item.approx_bbox)
