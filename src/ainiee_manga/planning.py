"""Keep visual observations separate from host translations and locked human edits."""

from collections.abc import Sequence
from hashlib import sha256

from pydantic import Field, model_validator

from .errors import DomainError
from .models import Digest, Id, Line, Model, Observation, Page, PageScript, SetScript, Size
from .storage import encode

CONTEXT_PAGES = 3


class HostScript(SetScript):
    """Only worker-created scripts bind the previous three pages to the exported rendition."""


class VisionPage(Model):
    has_text: bool = Field(strict=True)
    items: list[Observation] = Field(max_length=1000)
    page_summary: str = Field(default="", max_length=16384)

    @model_validator(mode="after")
    def check_presence(self):
        if self.items and not self.has_text:
            raise ValueError("Text presence disagrees with observed items")
        return self


class Transcript(Model):
    page_id: Id
    source_sha256: Digest
    page_summary: str = Field(default="", max_length=16384)
    items: list[Line] = Field(max_length=1000)


def digest(value: object) -> str:
    return sha256(encode(value).encode()).hexdigest()


def validate_positions(items: Sequence[Observation], size: Size):
    if len({item.reading_order for item in items}) != len(items):
        raise DomainError("SCRIPT_DUPLICATE_ITEM", "Reading orders must be unique", 422)
    for item in items:
        x1, y1, x2, y2 = item.approx_bbox
        if not (0 <= x1 < x2 <= size.width and 0 <= y1 < y2 <= size.height):
            raise DomainError("SCRIPT_INVALID_BBOX", "Text box outside the oriented page", 422)


def bind_observations(page: Page, observed: VisionPage) -> Transcript:
    """Identity follows source and geometry, never the model's ordinal or list index."""
    from .margins import marked

    validate_positions(observed.items, page.size)
    if page._kept_unread:
        from .quality import _intersection

        if any(_intersection(line.approx_bbox, box) for line in observed.items for box in page._kept_unread.values()):
            raise DomainError("SCRIPT_LOCK_CONFLICT", "Recognition overlaps a preserved unread region")
    prior = page.script.items if page.script else []
    known = {(item.source_text, item.approx_bbox): item.item_id for item in prior}
    lines = []
    ids = set()
    for item in sorted(observed.items, key=lambda line: line.reading_order):
        if marked(item, (page.size.width, page.size.height)):
            item = item.model_copy(update={"is_mark": True})
        key = (item.source_text, item.approx_bbox)
        item_id = known.get(key) or "line_" + digest([page.id, *key])[:32]
        if item_id in ids:
            raise DomainError("OBSERVATION_DUPLICATE", "Duplicate text at the same location", 422)
        ids.add(item_id)
        lines.append(Line(item_id=item_id, **item.model_dump()))
    if any((item.locked or item.keep_original or item._ocr_decision) and item.item_id not in ids for item in prior):
        raise DomainError("SCRIPT_LOCK_CONFLICT", "Recognition no longer aligns with locked items")
    return Transcript(
        page_id=page.id,
        source_sha256=page.source.content_hash,
        page_summary=observed.page_summary,
        items=lines,
    )


def context_digest(previous: Sequence[PageScript]) -> str:
    return digest(
        [
            {
                "page_summary": script.page_summary[:1024],
                "items": [[item.source_text, item.target_text] for item in script.items],
            }
            for script in previous
        ]
    )


def context_stale(page: Page, previous: Sequence[PageScript]) -> bool:
    return bool(
        not page.language_stale
        and page.tracks_context
        and page.script
        and page.script.context_digest != context_digest(previous)
    )


def stale_pages(pages: Sequence[Page]) -> set[str]:
    return {
        page.id
        for i, page in enumerate(pages)
        if context_stale(
            page,
            [p.script for p in pages[max(0, i - CONTEXT_PAGES) : i] if p.script and not p.language_stale],
        )
    }


def checked_translation(
    page: Page,
    transcript: Transcript,
    script: PageScript,
    rules_digest: str,
    previous: Sequence[PageScript],
) -> PageScript:
    if (
        transcript.page_id != page.id
        or script.page_id != page.id
        or transcript.source_sha256 != page.source.content_hash
        or script.source_sha256 != page.source.content_hash
        or script.rules_digest != rules_digest
    ):
        raise DomainError("HOST_BINDING_INVALID", "Translation is bound to another page or ruleset", 422)
    validate_positions(transcript.items, page.size)
    translations = {item.item_id: item for item in script.items}
    if (
        len(translations) != len(script.items)
        or len(translations) != len(transcript.items)
        or set(translations) != {item.item_id for item in transcript.items}
    ):
        raise DomainError("HOST_ITEMS_INVALID", "Missing, duplicate or unrequested translation", 422)
    locked = {item.item_id: item for item in page.script.items if item.locked} if page.script else {}
    items = []
    for line in transcript.items:
        translated = translations[line.item_id]
        if (
            translated.model_dump(
                exclude={"target_text", "locked", "layout", "mark_translated", "keep_original"}
            )
            != line.model_dump()
        ):
            raise DomainError("HOST_SOURCE_CHANGED", "Translation modified the source or geometry", 422)
        protected = locked.get(line.item_id)
        if protected and protected.source_text != line.source_text:
            raise DomainError("SCRIPT_LOCK_CONFLICT", "Recognition changed a locked source")
        items.append(
            translated.model_copy(
                update={
                    "target_text": protected.target_text if protected else translated.target_text,
                    "locked": bool(protected),
                    "layout": protected.layout if protected else translated.layout,
                }
            )
        )
    return script.model_copy(update={"items": items, "context_digest": context_digest(previous)})
