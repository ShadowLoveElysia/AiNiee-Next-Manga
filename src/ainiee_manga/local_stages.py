"""Read-only page inspection and local repair previews under the worker's existing authorization."""

from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter
from pydantic import Field

from . import highres, information, local_ocr, repair, vision_models
from .errors import DomainError
from .jobs import exclusive
from .layout import writing_direction
from .margins import keep
from .models import Model, Revision, check_region
from .preview import _encode
from .quality import _intersection
from .rendering import working

Bounds = tuple[Revision, Revision, Revision, Revision]


class ProjectSnapshot(Model):
    expected_cursor: str = Field(min_length=1, max_length=320)


class InspectPage(ProjectSnapshot):
    expected_revision: Revision


class InspectRegion(InspectPage):
    bounds: Bounds
    mask_dilation_offset: int = Field(default=repair.DEFAULT_OFFSET, strict=True, ge=0, le=100)


class LayoutRegion(Model):
    role: Literal["text", "sfx", "panel", "bubble"]
    bounds: Bounds
    score: float | None = None
    direction: Literal["horizontal", "vertical", "auto"] | None = None
    reading_order: int | None = None
    lines: list[Bounds] = Field(default_factory=list)


class Detection(Model):
    page_revision: Revision
    detector: str
    regions: list[LayoutRegion]


class Patch(Model):
    page_revision: Revision
    bounds: Bounds
    mask_dilation_offset: int
    mask_png: str
    mode: Literal["solid", "tone", "blocks"]
    image_png: str | None = None
    methods: list[str] = Field(default_factory=list)


@contextmanager
def _source(project, page_id, body):
    with exclusive(project):
        snapshot = project.bootstrap(project.project_id)
        page = project.page(page_id)
        if snapshot.snapshot_cursor != body.expected_cursor or page.revision != body.expected_revision:
            raise DomainError("EDIT_CONFLICT", "Refresh the project and page")
        if isinstance(body, InspectRegion):
            check_region(body.bounds, page)
            image_size = page.size.width, page.size.height
            for it in page.script.items if page.script else ():
                if keep(it, image_size) and _intersection(it.approx_bbox, body.bounds):
                    raise DomainError("SCRIPT_LOCK_CONFLICT", "The region overlaps preserved text", 409)
        with working(project, page.source) as image:
            yield image, snapshot.project
        if project.bootstrap(project.project_id).snapshot_cursor != body.expected_cursor or (
            project.page(page_id).revision != page.revision
        ):
            raise DomainError("EDIT_CONFLICT", "Project changed during local processing")


def _detect(image, language, revision, edge):
    instances = information.inspect(image, language, None, edge=edge)
    if instances is None:
        detector = "rapidocr"
        blocks = local_ocr._regions(image, language, regions_only=True)
        instances = [highres.Instance("text", box, None, None) for box, _ in blocks]
    else:
        detector = vision_models.HIGHRES
        blocks = highres.ordered_blocks(instances, language)
    order = {box: i for i, (box, _) in enumerate(blocks, 1)}
    regions = []
    for it in instances:
        entry = LayoutRegion(role=it.role, bounds=it.bounds, score=it.score, lines=list(it.lines))
        if it.role in ("text", "sfx"):
            with image.crop(it.bounds) as crop:
                entry.direction = "horizontal" if it.lines else writing_direction(crop, it.mask)
            if it.role == "text":
                entry.reading_order = order[it.bounds]
        regions.append(entry)
    return Detection(page_revision=revision, detector=detector, regions=regions)


def _patch(image, body, *, inpaint):
    instances = highres.detect(image)
    box = body.bounds
    with image.crop(box) as tile:
        support = highres.support(instances, box)
        panel = highres.panel_for(instances, box)
        removal = repair.plan(
            tile,
            image,
            box,
            repair.legacy_mask(image, instances),
            support=support,
            offset=body.mask_dilation_offset,
        )
        if support is not None and body.mask_dilation_offset >= repair.DEFAULT_OFFSET:
            repair.refine_texture(tile, removal, original=image, box=box, panel=panel)
        repair.protect_alpha(tile, removal.mask)
        patch = Patch(
            page_revision=body.expected_revision,
            bounds=box,
            mask_dilation_offset=body.mask_dilation_offset,
            mask_png=_encode(removal.mask),
            mode=removal.mode,
        )
        if inpaint:
            patch.methods = repair.apply(
                tile,
                image,
                box,
                removal,
                lambda: None,
                panel=panel,
            )
            patch.image_png = _encode(tile)
        return patch


def local_router(store):
    router = APIRouter(prefix="/pages/{page_id}")

    @router.post("/detect", response_model=Detection)
    def detect_layout(project_id: str, page_id: str, body: InspectPage):
        with _source(store.project(project_id), page_id, body) as (image, project):
            return _detect(
                image,
                project.source_language,
                body.expected_revision,
                information.edge_page(project, page_id),
            )

    @router.post("/mask", response_model=Patch)
    def preview_mask(project_id: str, page_id: str, body: InspectRegion):
        with _source(store.project(project_id), page_id, body) as (image, _):
            return _patch(image, body, inpaint=False)

    @router.post("/inpaint", response_model=Patch)
    def preview_inpaint(project_id: str, page_id: str, body: InspectRegion):
        with _source(store.project(project_id), page_id, body) as (image, _):
            return _patch(image, body, inpaint=True)

    return router
