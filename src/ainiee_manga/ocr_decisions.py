"""Local-only page review. A decision is part of the same undo step as the edited source."""

import json
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from .assets import verified_blob
from .errors import DomainError
from .language import recognition_receipt
from .margins import pending_review
from .models import Digest, Id, Line, Model, Revision, RevisionRequest, ScriptItem, SetScript, Text
from .quality import _intersection
from .ocr_candidates import Conflict, line_key, review_digest
from .ocr_text import prepare
from .planning import digest
from .review import apply_review
from .storage import encode


class ResolveOCR(RevisionRequest):
    item_id: Id
    binding: Digest
    action: Literal["use", "edit", "keep"]
    choice_id: Digest | None = None
    text: Text | None = None

    @model_validator(mode="after")
    def validate_operation(self):
        if (self.action == "edit") != (self.text is not None) or (self.action == "use") != (
            self.choice_id is not None
        ):
            raise ValueError("Choose a reading, enter text, or keep the original")
        return self


class OCRReview(Model):
    page_id: Id
    revision: Revision
    project_revision: Revision
    items: list[Conflict] = Field(default_factory=list, max_length=1000)
    decisions: dict[Id, Literal["keep", "confirmed"]] = Field(default_factory=dict)
    can_undo: bool = False
    can_redo: bool = False


def _invalid():
    return DomainError("TRANSCRIPT_INVALID", "The recognition receipt no longer matches this page", 422)


def _history(conn, page_id=None):
    where = " AND pages=?" if page_id else ""
    for row in conn.execute(
        "SELECT json_extract(after_body,'$.ocr_decision') FROM history "
        "WHERE label='edit.ocr_review' AND idx <= (SELECT position FROM document)" + where + " ORDER BY idx",
        (encode([page_id]),) if page_id else (),
    ):
        try:
            decision = json.loads(row[0])
        except (ValueError, TypeError):
            raise _invalid() from None
        if (
            not isinstance(decision, dict)
            or decision.get("state") not in ("confirmed", "keep")
            or not all(
                isinstance(decision.get(k), str)
                for k in ("page_id", "item_id", "fingerprint", "working_hash")
            )
            or type(decision.get("scripted")) is not bool
            or (page_id and decision["page_id"] != page_id)
            or not all(k in decision for k in ("source", "before", "after"))
        ):
            raise _invalid()
        yield decision


def resolved_items(conn, pages):
    """Project just the live decision IDs for issue badges without exposing any readings."""
    by_page = {page.id: page for page in pages}
    resolved = {}
    for page in pages:
        if page.script:
            done = {it.item_id for it in page.script.items if it._ocr_decision or it.mark_translated}
            if done:
                resolved[page.id] = done
    for decision in _history(conn):
        page = by_page.get(decision["page_id"])
        if (
            page
            and (not page.script or decision.get("missing"))
            and (page.source.working_hash == decision["working_hash"])
        ):
            resolved.setdefault(page.id, set()).add(decision["item_id"])
    return {page_id: sorted(values) for page_id, values in resolved.items()}


def restore_scripts(conn, pages, page_id=None):
    """Do not add fields to v1 PageScript or trust a client-supplied confirmation flag."""
    marked = {
        (page.id, it.item_id): it
        for page in pages.values()
        if page.script
        for it in page.script.items
        if it.is_mark
    }
    for decision in _history(conn, page_id):
        key = decision["page_id"]
        page = pages.get(key)
        if not page or page.source.working_hash != decision["working_hash"]:
            continue
        if decision.get("missing") and decision["state"] == "keep":
            if not _valid_box(decision.get("bounds"), page):
                raise _invalid()
            page._kept_unread[decision["item_id"]] = tuple(decision["bounds"])
        item = marked.get((key, decision["item_id"]))
        if item and line_key(item) == decision["after"]:
            item._ocr_decision = decision["state"]


def restore_transcript(conn, page, fingerprint, transcript):
    indexed = {it.item_id: it for it in transcript.items}
    for decision in _history(conn, page.id):
        if decision["fingerprint"] != fingerprint or decision["scripted"]:
            continue
        if decision["working_hash"] != page.source.working_hash:
            raise _invalid()
        if decision.get("missing"):
            if decision["state"] == "confirmed":
                try:
                    extra = Line.model_validate(decision.get("added"))
                except ValidationError:
                    raise _invalid() from None
                if (
                    not extra.is_mark
                    or not _valid_box(extra.approx_bbox, page)
                    or extra.item_id != decision["item_id"]
                    or extra.item_id in indexed
                    or any(it.reading_order == extra.reading_order for it in transcript.items)
                    or len(transcript.items) >= 1000
                    or line_key(extra) != decision["after"]
                ):
                    raise _invalid()
                extra._ocr_decision = "confirmed"
                transcript.items.append(extra)
                indexed[extra.item_id] = extra
                transcript.page_summary = ""
            continue
        item = indexed.get(decision["item_id"])
        if not item or line_key(item) != decision["before"]:
            raise _invalid()
        source = decision["source"]
        if not isinstance(source, str) or not source.strip() or len(source) > 16384:
            raise _invalid()
        item.source_text = source
        item._ocr_decision = decision["state"]
        if line_key(item) != decision["after"]:
            raise _invalid()
        transcript.page_summary = ""
    transcript.items.sort(key=lambda it: it.reading_order)
    return transcript


def guard_refresh(store, page):
    """A refreshed OCR attempt must not shadow an unscripted human decision."""
    with store.connect() as conn:
        if any(not decision["scripted"] for decision in _history(conn, page.id)):
            raise DomainError(
                "SCRIPT_LOCK_CONFLICT", "Translate or undo the reviewed source before refreshing"
            )


def unread_regions(store, page, *, pending_only=False):
    """Protect unread detections even on a page with a mixture of valid and empty text."""
    protected = {} if pending_only else page._kept_unread
    with store.connect() as conn:
        receipt = recognition_receipt(conn, page)
        if not receipt:
            return protected
        job_id, fingerprint, _ = receipt
        path = f"$.source_checks.{page.id}.ocr_review"
        row = conn.execute(
            "SELECT json_extract(body,?),json_extract(body,?),json_extract(body,?) FROM jobs WHERE id=?",
            (path + ".gaps", path + ".working_hash", path + ".fingerprint", job_id),
        ).fetchone()
        if not row or not row[0]:
            return protected
        if row[1] != page.source.working_hash or row[2] != fingerprint:
            raise _invalid()
        regions = json.loads(row[0])
        for decision in _history(conn, page.id):
            if decision["fingerprint"] == fingerprint and (pending_only or decision["state"] == "confirmed"):
                regions.pop(decision["item_id"], None)
        for box in regions.values():
            if not _valid_box(box, page):
                raise _invalid()
        return {**protected, **{key: tuple(box) for key, box in regions.items()}}


def _valid_box(box, page):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(n) is int for n in box)
        and 0 <= box[0] < box[2] <= page.size.width
        and 0 <= box[1] < box[3] <= page.size.height
    )


def _validated(conn, project, page, receipt):
    job_id, fingerprint, transcript = receipt
    # Extract one page only. The job also holds private reports from every other page in the volume.
    row = conn.execute(
        "SELECT json_extract(body,?),json_extract(body,?),json_extract(summary,'$.status') FROM jobs WHERE id=?",
        (f"$.source_checks.{page.id}.ocr_review", f"$.results.{page.id}.transcript", job_id),
    ).fetchone()
    if not row or not row[0] or row[1] != fingerprint or row[2] not in {"completed", "needs_review"}:
        return []
    evidence = json.loads(row[0])
    if not isinstance(evidence, dict):
        raise _invalid()
    if "review_digest" not in evidence:
        return []
    origin = dict(
        project_id=project.id,
        page_id=page.id,
        job_id=job_id,
        fingerprint=fingerprint,
        revision=evidence.get("revision"),
        source_hash=page.source.content_hash,
        working_hash=page.source.working_hash,
        language=project.source_language,
    )
    if evidence.get("language") != project.source_language:
        return []
    raw = evidence.get("conflicts")
    if (
        not all(evidence.get(k) == v for k, v in origin.items())
        or type(origin["revision"]) is not int
        or not 0 <= origin["revision"] <= page.revision
        or not isinstance(raw, list)
        or len(raw) > 1000
        or evidence["review_digest"] != review_digest(origin, transcript, evidence)
    ):
        raise _invalid()
    try:
        conflicts = [Conflict.model_validate(x) for x in raw]
    except ValidationError:
        raise _invalid() from None
    originals = {it.item_id: it for it in transcript.items}
    if len({it.item_id for it in conflicts}) != len(conflicts):
        raise _invalid()
    for entry in conflicts:
        original = originals.get(entry.item_id)
        if entry.missing:
            if original or entry.choices or not _valid_box(entry.bounds, page):
                raise _invalid()
            continue
        if not original or original.approx_bbox != entry.bounds or not pending_review(original):
            raise _invalid()
        if not _valid_box(entry.detection, page) or (entry.panel and not _valid_box(entry.panel, page)):
            raise _invalid()
        if any(
            not (0 <= x < r <= page.size.width and 0 <= y < b <= page.size.height)
            for x, y, r, b in entry.highlights
        ):
            raise _invalid()
        if any(not 0 <= a <= b <= len(c.text) for c in entry.choices for a, b in c.spans):
            raise _invalid()
        if len({choice.id for choice in entry.choices}) != len(entry.choices):
            raise _invalid()
    return conflicts


def _can_history(conn, position, page):
    return bool(
        conn.execute(
            "SELECT 1 FROM history WHERE idx=? AND label='edit.ocr_review' AND pages=?",
            (position, encode([page.id])),
        ).fetchone()
    )


def _current(conn, project, page):
    position = conn.execute("SELECT position FROM document").fetchone()[0]
    review = OCRReview(
        page_id=page.id,
        revision=page.revision,
        project_revision=project.revision,
        can_undo=_can_history(conn, position, page),
        can_redo=_can_history(conn, position + 1, page),
    )
    if page.project_id != project.id or page.source.project_id != project.id:
        raise _invalid()
    if page.language_stale or page.text_presence == "none_confirmed":
        return review, None, {}
    receipt = recognition_receipt(conn, page)
    if not receipt:
        return review, None, {}
    job_id, fingerprint, transcript = receipt
    conflicts = _validated(conn, project, page, receipt)
    originals = {it.item_id: line_key(it) for it in transcript.items}
    active = page.script or restore_transcript(conn, page, fingerprint, transcript)
    current = {it.item_id: it for it in active.items}
    review.decisions = {it.item_id: it._ocr_decision for it in current.values() if it._ocr_decision}
    for decision in _history(conn, page.id):
        if decision.get("missing") and decision["fingerprint"] == fingerprint:
            review.decisions[decision["item_id"]] = decision["state"]
    for entry in conflicts:
        item = current.get(entry.item_id)
        if entry.missing:
            if entry.item_id in review.decisions or item or len(current) >= 1000:
                continue
            if any(_intersection(entry.bounds, it.approx_bbox) for it in current.values()):
                continue
        elif not item or item._ocr_decision or line_key(item) != originals[item.item_id]:
            continue
        if isinstance(item, ScriptItem) and (item.locked or item.keep_original or item.mark_translated):
            continue
        entry.binding = digest(
            [
                entry.binding,
                project.id,
                page.id,
                page.revision,
                page.script_hash,
                project.source_language,
                project.target_language,
            ]
        )
        if item:
            entry.reading_order = item.reading_order
        review.items.append(entry)
    return review, (job_id, fingerprint), current


def review_page(store, page_id):
    with store.connect() as conn:
        project, _ = store._document(conn)
        page = store._page(conn, page_id)
        return _current(conn, project, page)[0]


def _source(entry, item, request, language):
    if request.action == "keep":
        return item.source_text if item else None
    if request.action == "edit":
        text = prepare(request.text, language).strip()
        if not text or len(text) > 16384:
            raise DomainError("VALIDATION_ERROR", "Invalid source text", 422)
        return text
    for choice in entry.choices:
        if choice.id == request.choice_id and choice.selectable:
            return choice.text
    raise DomainError("OCR_CHOICE_INVALID", "Select a valid reading of this region", 422)


def decide(conn, root, project, page, request):
    if not isinstance(request, ResolveOCR):
        raise DomainError("EDIT_UNSUPPORTED", "Expected an OCR decision", 422)
    review, receipt, items = _current(conn, project, page)
    item = items.get(request.item_id)
    if isinstance(item, ScriptItem) and (item.locked or item.keep_original or item.mark_translated):
        raise DomainError("SCRIPT_LOCK_CONFLICT", "This source is already protected")
    entry = next((x for x in review.items if x.item_id == request.item_id), None)
    if not entry or entry.binding != request.binding or not receipt:
        raise DomainError("EDIT_CONFLICT", "The source or recognition request changed")
    for value in {page.source.content_hash, page.source.working_hash}:
        verified_blob(root, value)
    text = _source(entry, item, request, project.source_language)
    keep = request.action == "keep"
    edited = item.model_copy(update={"source_text": text}) if item else None
    if entry.missing and not keep:
        order = entry.reading_order
        if any(it.reading_order == order for it in items.values()):
            order = max(it.reading_order for it in items.values()) + 1
        edited = Line(
            item_id=entry.item_id,
            reading_order=order,
            source_text=text,
            is_mark=True,
            approx_bbox=entry.bounds,
            block_type=entry.role,
        )
    updated = page
    if page.script and edited:
        # A mark still requires a successful authorized translation before any erasure.
        if entry.missing:
            replacements = [*page.script.items, ScriptItem(**edited.model_dump(), target_text=text)]
        else:
            if keep:
                edited.keep_original = True
            elif text != item.source_text:
                edited.target_text = text
                edited.layout = None
            replacements = [edited if it.item_id == item.item_id else it for it in page.script.items]
        script = page.script.model_copy(
            update={
                "items": replacements,
                "page_summary": page.script.page_summary if keep else "",
            }
        )
        command = SetScript(
            expected_revision=page.revision,
            client_edit_id=request.client_edit_id,
            script=script,
        )
        updated = apply_review(page, command, "script")
    job_id, fingerprint = receipt
    decision = dict(
        job_id=job_id,
        fingerprint=fingerprint,
        page_id=page.id,
        working_hash=page.source.working_hash,
        item_id=entry.item_id,
        binding=entry.binding,
        action=request.action,
        choice_id=request.choice_id,
        state="keep" if keep else "confirmed",
        scripted=bool(page.script),
        source=text,
        before=line_key(item) if item else None,
        after=line_key(edited) if edited else None,
        missing=entry.missing,
        bounds=entry.bounds,
        added=edited.model_dump() if entry.missing and edited else None,
        allow_erase=False,
        invalidated="source_changed" if not keep and (not item or text != item.source_text) else None,
    )
    return {"page": page.model_dump()}, {"page": updated.model_dump(), "ocr_decision": decision}
