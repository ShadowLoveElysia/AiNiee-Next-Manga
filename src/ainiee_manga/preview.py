"""Stateless draft previews. Only a revision-checked save publishes a candidate."""

from base64 import b64encode
from collections import OrderedDict
from dataclasses import replace
from threading import Lock
from io import BytesIO
from pydantic import Field
from .assets import ingest_asset, verify_page_source
from .autocheck import PageChecks
from .chinese import lettering_items
from .errors import DomainError
from .jobs import exclusive
from .layers import prepare, lettering_layers, flatten
from .margins import keep
from .repair import patch_bounds
from .models import SetScript, Model, PageScript, Revision, Id, LetteringOptions, LayerManifest
from .planning import stale_pages, validate_positions
from .rendering import working, _png, InkArchive
from .review import _validated_script
from .vision_models import HIGHRES, _model

_lock = Lock()


class Draft(Model):
    lettering: LetteringOptions = Field(default_factory=LetteringOptions)
    auto_repair: bool = Field(default=False, strict=True)
    expected_revision: Revision
    script: PageScript
    paper_key: str | None = Field(default=None, max_length=64)


class ComposeRequest(SetScript):
    lettering: LetteringOptions = Field(default_factory=LetteringOptions, exclude=True)
    auto_repair: bool = Field(default=False, strict=True, exclude=True)


class SaveDrawing(SetScript, LayerManifest):
    asset_id: Id
    clean_plate: Id


def _encode(image):
    return b64encode(_png(image)).decode("ascii")


_backgrounds = OrderedDict()


def _geometry(items, dims):
    from .scene_detection import candidate

    return tuple((i.item_id, i.approx_bbox, keep(i, dims), i.tone == "手写", candidate(i)) for i in items)


def _paper(project, page, items, auto_repair=False):
    from .planning import digest
    from .ocr_decisions import unread_regions

    dims = (page.size.width, page.size.height)
    unread = tuple(unread_regions(project, page).values())
    geometry = _geometry(items, dims)
    plate_id = None
    if page.script and _geometry(page.script.items, dims) == geometry:
        active = {i.item_id for i in items if not keep(i, dims)}
        plate_id = next(
            (
                c.clean_plate
                for c in reversed(page.candidates)
                if c.clean_plate
                and c.script_hash == page.script_hash
                and c.script_revision == page.script_revision
                and c.status != "stale"
                and (not c.ink or {i.item_id for i in c.ink} == active)
            ),
            None,
        )
    versions = {k: str(_model(k) or "") for k in (HIGHRES, "ctd", "bubble-seg", "lama")}
    check_edits = auto_repair or versions[HIGHRES] or versions["bubble-seg"]
    editable = [
        (it.locked, bool(it.layout), it.block_type, it.source_text) if check_edits else None for it in items
    ]
    key = digest([page.source.id, geometry, versions, plate_id, auto_repair, editable, unread])
    checks = PageChecks(dims, True, lambda: None) if auto_repair else None
    with _lock:
        cache_key = (project.root, key)
        if cache_key not in _backgrounds:
            with working(project, page.source) as image:
                if plate_id:
                    with working(project, project.asset(plate_id)) as plate:
                        paper = prepare(image, items, lambda: None, plate=plate, unread=unread)
                else:
                    paper = prepare(image, items, lambda: None, checks=checks, unread=unread)
            if page.size.width * page.size.height > 16_000_000:
                return key, replace(paper, checks=checks)
            _backgrounds[cache_key] = replace(paper, checks=None)
            if len(_backgrounds) > 2:
                _backgrounds.popitem(last=False)
        _backgrounds.move_to_end(cache_key)
        return key, replace(_backgrounds[cache_key], checks=checks)


def _page(project, page_id, body):
    page = project.page(page_id)
    if page.revision != body.expected_revision or page.language_stale:
        raise DomainError("EDIT_CONFLICT", "Reload this page")
    if body.script.page_id != page.id or body.script.source_sha256 != page.source.content_hash:
        raise DomainError("SCRIPT_SOURCE_MISMATCH", "Wrong page")
    validate_positions(body.script.items, page.size)
    if len({it.item_id for it in body.script.items}) != len(body.script.items):
        raise DomainError("SCRIPT_DUPLICATE_ITEM", "Duplicate region")
    return page


def preview(project, page_id, body):
    page = _page(project, page_id, body)
    metadata = project.metadata()
    items = lettering_items(body.script.items, metadata, body.lettering)
    key, paper = _paper(project, page, items, body.auto_repair)
    paper.lettering = body.lettering
    patches = []
    letters = []
    if key != body.paper_key:
        for item in items:
            if item.item_id in paper.styles:
                bounds = patch_bounds(item.approx_bbox, paper.clean.size)
                with paper.clean.crop(bounds) as patch:
                    patches.append({"bounds": bounds, "image": _encode(patch)})
    for name, record, tile in lettering_layers(
        paper, items, "auto", lambda: None, language=metadata.target_language
    ):
        with tile:
            letters.append({"id": name, **record, "image": _encode(tile)})
    if project.page(page_id).revision != page.revision:
        raise DomainError("EDIT_CONFLICT", "Page changed while preparing preview")
    return {"paper_key": key, "patches": patches, "letters": letters}


def save(project, page_id, body):
    with exclusive(project):
        page = _page(project, page_id, body)
        snapshot = project.bootstrap(project.project_id)
        if snapshot.project.read_only or page_id in stale_pages(snapshot.pages):
            raise DomainError("EDIT_CONFLICT", "Page is no longer editable")
        script = _validated_script(page, body)
        _, paper = _paper(project, page, script.items, getattr(body, "auto_repair", False))
        paper.lettering = getattr(body, "lettering", paper.lettering)
        plan = {}
        archive = InkArchive(project)
        result, _ = flatten(
            paper,
            lettering_items(script.items, snapshot.project, paper.lettering),
            "auto",
            lambda: None,
            plan,
            language=snapshot.project.target_language,
            capture=archive,
        )
        with result:
            plate = ingest_asset(project, BytesIO(_png(paper.clean)))
            asset = ingest_asset(project, BytesIO(_png(result)))
        request = SaveDrawing(**body.model_dump(), asset_id=asset.id, clean_plate=plate.id, ink=archive.items)
        verify_page_source(project, page)
        receipt = project.edit(page.project_id, request, "compose", page_id)
        updated = project.page(page_id)
        if updated.revision != receipt.page_revision:
            raise DomainError("EDIT_CONFLICT", "Page changed during save")
        candidate = next(
            c
            for c in updated.candidates
            if c.asset_id == asset.id
            and c.clean_plate == plate.id
            and c.script_hash == updated.script_hash
            and c.script_revision == updated.script_revision
        )
        return {"candidate_id": candidate.id, "page_revision": updated.revision, "layout": plan}
