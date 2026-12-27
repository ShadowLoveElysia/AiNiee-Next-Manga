"""Page-local script validation, candidate review and export eligibility."""

from hashlib import sha256

from .errors import DomainError
from .models import (
    AcceptCandidate,
    AddCandidate,
    Asset,
    Candidate,
    ConfirmTextPresence,
    LocalCandidate,
    Page,
    PageScript,
    SetScript,
)
from .planning import HostScript, validate_positions
from .storage import encode, identifier


def _digest(script: PageScript) -> str:
    return sha256(encode(script.model_dump(mode="json")).encode("utf-8")).hexdigest()


def _validated_script(page: Page, request: SetScript) -> PageScript:
    script = request.script
    if script.page_id != page.id or script.source_sha256 != page.source.content_hash:
        raise DomainError("SCRIPT_SOURCE_MISMATCH", "Script does not belong to this page")
    items = {item.item_id: item for item in script.items}
    if len(items) != len(script.items):
        raise DomainError("SCRIPT_DUPLICATE_ITEM", "Item IDs must be unique", 422)
    validate_positions(script.items, page.size)

    for item in script.items:
        if item.layout and item.layout.bounds:
            x, y, r, b = item.layout.bounds
            if not (0 <= x <= r - 9 and r <= page.size.width and 0 <= y <= b - 9 and b <= page.size.height):
                raise DomainError("SCRIPT_INVALID_BBOX", "Layout is outside the page", 422)
    locked = {item.item_id: item for item in page.script.items if item.locked} if page.script else {}
    unlock = set(request.unlock_item_ids)
    if not unlock.issubset(locked):
        raise DomainError("SCRIPT_INVALID_UNLOCK", "Unlock only existing locked items", 422)
    for key in locked.keys() - unlock:
        original, replacement = locked[key], items.get(key)
        if (
            replacement is None
            or not replacement.locked
            or original.source_text != replacement.source_text
            or original.target_text != replacement.target_text
            or original.layout != replacement.layout
            or original.approx_bbox != replacement.approx_bbox
            or original.is_mark != replacement.is_mark
            or original.keep_original != replacement.keep_original
            or original.mark_translated != replacement.mark_translated
        ):
            raise DomainError(
                "SCRIPT_LOCK_CONFLICT", "Locked text changed or disappeared", details={"item_id": key}
            )
    return script.model_copy(update={"items": sorted(script.items, key=lambda item: item.reading_order)})


def invalidate_render(page: Page) -> dict:
    return {
        "candidates": [item.model_copy(update={"status": "stale"}) for item in page.candidates],
        "active_page_final": None,
        "presentation": "source",
        "display_mode": "source",
        "render_stale": bool(page.candidates),
        "active_clean_plate": None,
        "traditional_render": None,
    }


def _set_script(page: Page, request: SetScript) -> Page:
    script = _validated_script(page, request)
    translated = isinstance(request, HostScript)
    # Runtime-only OCR decisions do not participate in script or layer identity.
    if page.script and page.script.model_dump() == script.model_dump() and not (translated and page.language_stale):
        return page
    return page.model_copy(
        update={
            "script": script,
            "tracks_context": translated
            or bool(
                page.tracks_context and page.script and page.script.context_digest == script.context_digest
            ),
            "script_hash": _digest(script),
            "script_revision": page.script_revision + 1,
            "text_presence": "detected",
            "language_stale": page.language_stale and not translated,
            **invalidate_render(page),
        }
    )


def _matches_script(page: Page, item: Candidate | AddCandidate) -> bool:
    # Undo and re-edit can reuse a script revision number on another history branch.
    return (
        page.script is not None
        and item.script_revision == page.script_revision
        and item.script_hash == page.script_hash
    )


def _add_candidate(page: Page, request: AddCandidate, asset: Asset | None) -> Page:
    if asset is None or asset.project_id != page.project_id or asset.id != request.asset_id:
        raise DomainError("ASSET_NOT_FOUND", "Candidate asset does not belong to this project", 404)
    if asset.display_size != page.size:
        raise DomainError("CANDIDATE_SIZE_MISMATCH", "Candidate size differs from the oriented page", 422)
    if page.script is None:
        raise DomainError("SCRIPT_NOT_FOUND", "Unknown script revision")
    plate = request.clean_plate if isinstance(request, LocalCandidate) else None
    ink = request.ink if isinstance(request, LocalCandidate) else []
    for item in page.candidates:
        if (item.asset_id, item.script_revision, item.script_hash, item.clean_plate) == (
            asset.id,
            request.script_revision,
            request.script_hash,
            plate,
        ):
            if ink and not item.ink:
                return page.model_copy(
                    update={
                        "candidates": [
                            c.model_copy(update={"ink": ink}) if c.id == item.id else c
                            for c in page.candidates
                        ]
                    }
                )
            return page
    candidate = Candidate(
        ink=ink,
        id=identifier("candidate"),
        clean_plate=plate,
        asset_id=asset.id,
        script_revision=request.script_revision,
        script_hash=request.script_hash,
        status="needs_review" if _matches_script(page, request) else "stale",
    )
    return page.model_copy(update={"candidates": [*page.candidates, candidate]})


def _accept(page: Page, request: AcceptCandidate) -> Page:
    candidate = next((item for item in page.candidates if item.id == request.candidate_id), None)
    if candidate is None:
        raise DomainError("CANDIDATE_NOT_FOUND", "Candidate does not belong to this page", 404)
    if candidate.status == "stale" or not _matches_script(page, candidate):
        raise DomainError("CANDIDATE_STALE", "Candidate does not match the current script")
    updated = []
    for item in page.candidates:
        if item.id == candidate.id:
            item = item.model_copy(update={"status": "accepted"})
        elif item.status == "accepted":
            item = item.model_copy(update={"status": "needs_review"})
        updated.append(item)
    return page.model_copy(
        update={
            "candidates": updated,
            "active_page_final": candidate.id,
            "presentation": "page_final",
            "display_mode": "traditional" if candidate.clean_plate else "agent_translate",
            "active_clean_plate": candidate.clean_plate,
            "traditional_render": candidate.asset_id if candidate.clean_plate else None,
            "render_stale": False,
        }
    )


def apply_review(
    page: Page,
    request: SetScript | AddCandidate | AcceptCandidate | ConfirmTextPresence,
    action: str,
    asset: Asset | None = None,
) -> Page:
    if action == "script" and isinstance(request, SetScript):
        return _set_script(page, request)
    if page.language_stale and action in {"candidate", "accept"}:
        raise DomainError("CANDIDATE_STALE", "Translate the page in the current project languages first")
    if action == "candidate" and isinstance(request, AddCandidate):
        return _add_candidate(page, request, asset)
    if action == "accept" and isinstance(request, AcceptCandidate):
        return _accept(page, request)
    if action == "text_presence" and isinstance(request, ConfirmTextPresence):
        if page.script is not None:
            raise DomainError("PAGE_HAS_SCRIPT", "A scripted page must use candidate review")
        return page.model_copy(update={"text_presence": request.text_presence})
    raise DomainError("EDIT_UNSUPPORTED", "Unsupported page edit", 422)


def export_asset_id(page: Page) -> str:
    if page.script is None and page.text_presence == "none_confirmed":
        return page.source.id
    if (
        page.script is not None
        and page.script.page_id == page.id
        and page.script.source_sha256 == page.source.content_hash
        and _digest(page.script) == page.script_hash
        and not page.language_stale
        and not page.render_stale
        and page.presentation == "page_final"
    ):
        for item in page.candidates:
            if (
                item.id == page.active_page_final
                and item.status == "accepted"
                and _matches_script(page, item)
            ):
                return item.asset_id
    raise DomainError("PAGE_NEEDS_REVIEW", "Page has no approved result", details={"page_id": page.id})
