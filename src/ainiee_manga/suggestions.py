"""Revision-bound lettering proposals. No raw dialogue, paths or provider access."""

from pydantic import Field
from .errors import DomainError
from .models import Id, LayoutStyle, Model, Revision, SetScript
from .planning import digest


class Proposal(Model):
    page_id: Id
    revision: Revision
    changes: dict[Id, LayoutStyle] = Field(min_length=1, max_length=1000)


def _page(project, page_id):
    page = project.page(page_id)
    if not page.script or page.language_stale or page.active_page_final:
        raise DomainError("PAGE_NEEDS_REVIEW", "Choose an unapproved current script")
    return page


def context(project, page_id, item_ids):
    page = _page(project, page_id)
    selected = {item.item_id: item for item in page.script.items if item.item_id in item_ids}
    if not selected or selected.keys() != set(item_ids):
        raise DomainError("SCRIPT_ITEMS_INVALID", "Select known items")
    return {
        "page_id": page.id,
        "revision": page.revision,
        "items": [
            {
                "item_id": it.item_id,
                "characters": len(it.target_text),
                "locked": it.locked,
                "bounds": it.approx_bbox,
                "style": it.layout.model_dump() if it.layout else None,
            }
            for it in selected.values()
        ],
    }


def apply(project, page_id, raw, *, allowed, commit=False):
    proposal = Proposal.model_validate_json(raw)
    page = _page(project, page_id)
    if proposal.page_id != page_id or proposal.revision != page.revision:
        raise DomainError("EDIT_CONFLICT", "Reload the current page before suggesting changes")
    unlocked = {it.item_id for it in page.script.items if not it.locked}
    if not set(proposal.changes) <= unlocked.intersection(allowed):
        raise DomainError("SCRIPT_LOCK_CONFLICT", "Change only selected unlocked items")
    items = []
    for item in page.script.items:
        style = proposal.changes.get(item.item_id)
        if style is None:
            items.append(item)
            continue
        if style.bounds is not None:
            raise DomainError("SCRIPT_INVALID_BBOX", "Suggestions cannot expand the editable area")
        current = item.layout or LayoutStyle()
        changes = style.model_dump(exclude_unset=True, exclude={"bounds"})
        if "font_size_mode" in style.model_fields_set:
            changes["font_size_mode"] = style.font_size_mode
        elif changes.get("font_size", ...) is None:
            changes["font_size_mode"] = "limit"
        merged = LayoutStyle.model_validate({**current.model_dump(), **changes})
        items.append(item.model_copy(update={"layout": merged}))
    if not commit:
        return {
            "dry_run": True,
            "revision": page.revision,
            "changes": {it.item_id: it.layout.model_dump() for it in items if it.item_id in proposal.changes},
        }
    request = SetScript(
        client_edit_id="layout_" + digest(proposal.model_dump()),
        expected_revision=page.revision,
        script=page.script.model_copy(update={"items": items}),
    )
    return project.edit(project.project_id, request, "script", page_id).model_dump()
