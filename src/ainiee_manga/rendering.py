"""Render clean working images and register candidates without overriding concurrent edits."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from .assets import ingest_asset, verified_blob, verify_page_source
from .errors import DomainError
from .margins import keep, pending_review, protect
from .models import AcceptCandidate, AddCandidate, Asset, LocalCandidate, Page, PageScript, SavedInk
from .planning import VisionPage, digest
from .providers import EDIT_VERSION, VISION_VERSION
from .quality import QA_VERSION, assess, compose, validate_mask
from .strips import Strip, iter_strips, plan_strips, stitch_strips

if TYPE_CHECKING:
    from .pipeline import Pipeline
    from .store import ProjectStore


def working(project: ProjectStore, asset: Asset):
    return Image.open(verified_blob(project.root, asset.working_hash), formats=["PNG"])


def read_mask(project: ProjectStore, mask_id: str | None, size: tuple[int, int]):
    if not mask_id:
        return None
    asset = project.asset(mask_id)
    if asset.mime != "image/png" or asset.orientation != 1:
        raise DomainError("MASK_INVALID", "Use a grayscale PNG in working coordinates", 422)
    mask = Image.open(verified_blob(project.root, asset.content_hash), formats=["PNG"])
    try:
        validate_mask(mask, size)
        return mask
    except Exception:
        mask.close()
        raise


def _png(image: Image.Image) -> bytes:
    with BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def _local_script(script: PageScript, strip: Strip) -> PageScript:
    owned = set(strip.item_ids)
    items = []
    for item in script.items:
        if item.item_id in owned:
            x1, y1, x2, y2 = item.approx_bbox
            items.append(item.model_copy(update={"approx_bbox": (x1, y1 - strip.top, x2, y2 - strip.top)}))
    return script.model_copy(update={"items": items})


def _render_part(
    run: Pipeline,
    page: Page,
    script: PageScript,
    image: bytes,
    part: Strip | None,
    index: int,
    feedback: list[str],
) -> Asset:
    opts = run.job.options
    key = digest(
        [
            EDIT_VERSION,
            page.source.working_hash,
            page.script_revision,
            page.script_hash,
            asdict(part) if part else None,
            opts.mask_id,
            index,
            feedback,
            QA_VERSION,
            run.job.id if opts.redraw else None,
        ]
    )

    def submit():
        payload = run.provider.edit(image, script, feedback)
        return {"asset_id": ingest_asset(run.project, BytesIO(payload)).id}

    result = run.call("render", key, submit)
    return run.project.asset(result["asset_id"])


@contextmanager
def _generated_image(project: ProjectStore, asset: Asset, size: tuple[int, int], info: dict):
    """Fit only provider output to working coordinates. Keep the raw asset in the render receipt."""
    with working(project, asset) as image:
        if image.size == size:
            yield image
            return
        try:
            fitted = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color="white")
        except ValueError as exc:
            # Extreme aspect ratios can round a fitted dimension to zero pixels.
            raise DomainError("IMAGE_INVALID", "Generated image cannot fit the canvas", 422) from exc
        info["size_adjusted"] = True
        with fitted:
            yield fitted


def _tiles(run: Pipeline, page: Page, original, plan, index, feedback, info):
    for strip, tile in zip(plan, iter_strips(original, plan), strict=True):
        with tile:
            if not strip.item_ids:
                yield tile
                continue
            script = _local_script(page.script, strip)
            asset = _render_part(run, page, script, _png(tile), strip, index, feedback)
            with _generated_image(run.project, asset, tile.size, info) as rendered:
                yield rendered


def _render(run: Pipeline, page: Page, original, mask, index, feedback, info) -> Asset:
    from .ocr_decisions import unread_regions

    project = run.project
    unread = tuple(unread_regions(project, page).values())
    items = page.script.items
    active = [it for it in items if not keep(it, original.size)]
    if not active:
        return page.source
    page = page.model_copy(update={"script": page.script.model_copy(update={"items": active})})
    height = run.job.options.strip_height
    with ExitStack() as stack:
        if height and original.height > height:
            boxes = {item.item_id: item.approx_bbox for item in page.script.items}
            plan = plan_strips(original, boxes, max_height=height)
            result = stack.enter_context(
                stitch_strips(original.size, plan, _tiles(run, page, original, plan, index, feedback, info))
            )
        else:
            data = verified_blob(project.root, page.source.working_hash).read_bytes()
            asset = _render_part(run, page, page.script, data, None, index, feedback)
            if mask is None and asset.display_size == page.size and len(active) == len(items) and not unread:
                return asset
            result = stack.enter_context(_generated_image(project, asset, original.size, info))
        if mask is not None:
            result = stack.enter_context(compose(original, result, mask))
        protect(original, result, items, unread=unread)
        return ingest_asset(project, BytesIO(_png(result)))


class InkArchive:
    """Keep the precise rendered tiles so export never needs to rerun OCR or layout."""

    def __init__(self, project):
        self.project = project
        self.items = []

    def __call__(self, key, record, tile):
        asset = ingest_asset(self.project, BytesIO(_png(tile)))
        self.items.append(
            SavedInk(
                item_id=key,
                asset_id=asset.id,
                bounds=record["bounds"],
                size=record["size"],
                direction=record["direction"],
                font=record["font"],
                color=record["color"],
                breaks=sorted({line["start"] for line in record["lines"] if line["start"] > 0}),
            )
        )


def _register(run: Pipeline, page: Page, asset: Asset, *, clean_plate: str | None = None, ink=()):
    edit_id = "candidate_" + digest(
        [run.job.id, page.id, page.script_hash, page.script_revision, asset.id, page.revision]
    )
    updated, candidate = _attach(run.project, page, asset, edit_id, clean_plate, ink=ink)
    run.job.page_revisions[page.id] = updated.revision
    run.journal.save(run.job)
    return updated, candidate


def _attach(project, page, asset, edit_id, clean_plate=None, *, ink=()):
    verify_page_source(project, page)
    candidate_type = LocalCandidate if clean_plate else AddCandidate
    request = candidate_type(
        **({"clean_plate": clean_plate, "ink": ink} if clean_plate else {}),
        client_edit_id=edit_id,
        expected_revision=page.revision,
        asset_id=asset.id,
        script_revision=page.script_revision,
        script_hash=page.script_hash,
    )
    receipt = project.edit(page.project_id, request, "candidate", page.id)
    updated = project.page(page.id)
    if (
        updated.script_hash != page.script_hash
        or updated.script_revision != page.script_revision
        or updated.revision != receipt.page_revision
    ):
        raise DomainError("EDIT_CONFLICT", "Page changed while the image was being prepared")
    candidate = next(
        item
        for item in updated.candidates
        if item.asset_id == asset.id
        and item.clean_plate == clean_plate
        and item.script_hash == page.script_hash
        and item.script_revision == page.script_revision
    )
    return updated, candidate


def blend_candidates(project, page_id, base, overlay, mask_path, revision, edit_id):
    """Merge current renders locally and retain the human decision on the original page."""
    from .review import _matches_script
    from .assets import is_link
    from .ocr_decisions import unread_regions

    page = project.page(page_id)
    if page.revision != revision or page.language_stale or not page.script:
        raise DomainError("EDIT_CONFLICT", "Reload this page before blending")
    candidates = {c.id: c for c in page.candidates if c.status != "stale" and _matches_script(page, c)}
    if base == overlay or base not in candidates or overlay not in candidates:
        raise DomainError("CANDIDATE_STALE", "Choose two current candidates")
    if is_link(mask_path) or not mask_path.is_file():
        raise DomainError("MASK_INVALID", "Expected a local grayscale PNG")
    with mask_path.open("rb") as stream:
        mask_asset = ingest_asset(project, stream)
    with (
        working(project, project.asset(candidates[base].asset_id)) as original,
        working(project, project.asset(candidates[overlay].asset_id)) as repaint,
        read_mask(project, mask_asset.id, original.size) as mask,
        compose(original, repaint, mask) as result,
    ):
        with working(project, page.source) as source:
            protect(source, result, page.script.items, unread=unread_regions(project, page).values())
        asset = ingest_asset(project, BytesIO(_png(result)))
    key = edit_id or "blend_" + digest([page.id, revision, base, overlay, mask_asset.content_hash])
    updated, candidate = _attach(project, page, asset, key)
    return {"id": candidate.id, "page_id": page.id, "revision": updated.revision, "status": candidate.status}


def _review(run: Pipeline, page: Page, original, asset: Asset, mask):
    with working(run.project, asset) as image:
        preliminary = assess(original, image, page.script, None, mask)
        # Avoid another paid request when local pixel checks already reject the page.
        if any(issue != "ocr_unavailable" for issue in preliminary.issues):
            return preliminary
        language = run.metadata.target_language
        key = digest(
            [
                run.job.options.visual_target or run.job.options.recognition_target or VISION_VERSION,
                run.job.options.vision_model,
                asset.working_hash,
                language,
            ]
        )

        def observe():
            data = verified_blob(run.project.root, asset.working_hash).read_bytes()
            return run.visual.recognize(data, page.size, language).model_dump()

        observed = VisionPage.model_validate(run.call("proofread", key, observe))
        return assess(original, image, page.script, observed, mask)


def render_page(run: Pipeline, page: Page) -> dict:
    from .ocr_decisions import unread_regions

    opts = run.job.options
    feedback = []
    with ExitStack() as stack:
        original = stack.enter_context(working(run.project, page.source))
        if all(keep(item, original.size) for item in page.script.items):
            return {"state": "preserved", "script_hash": page.script_hash}
        mask = read_mask(run.project, opts.mask_id, original.size)
        if mask is not None:
            stack.enter_context(mask)
        for index in range(1, opts.retries + 2):
            run.journal.checkpoint(run.job)
            info = {}
            try:
                asset = _render(run, page, original, mask, index, feedback, info)
            except DomainError as exc:
                if exc.code not in {"CANDIDATE_SIZE_MISMATCH", "IMAGE_INVALID", "IMAGE_UNSUPPORTED"}:
                    raise
                feedback = [exc.code.lower()]
                run.journal.report(run.job, index, {"passed": False, "issues": feedback})
                continue
            page, candidate = _register(run, page, asset)
            report = _review(run, page, original, asset, mask)
            run.journal.report(
                run.job,
                index,
                {
                    "candidate_id": candidate.id,
                    "script_hash": page.script_hash,
                    **info,
                    **report.model_dump(),
                },
            )
            if not report.passed:
                feedback = report.issues
                continue
            if (
                opts.accept_passed and not any(pending_review(item) for item in page.script.items)
                and not unread_regions(run.project, page, pending_only=True)
            ):
                run.journal.checkpoint(run.job)
                verify_page_source(run.project, page)
                request = AcceptCandidate(
                    client_edit_id="accept_" + digest([run.job.id, candidate.id, page.revision]),
                    expected_revision=page.revision,
                    candidate_id=candidate.id,
                )
                run.project.edit(page.project_id, request, "accept", page.id)
                return {"state": "accepted", "candidate_id": candidate.id}
            return {"state": "needs_review", "qa_passed": True, "candidate_id": candidate.id}
    return {"state": "needs_review", "qa_passed": False, "issues": feedback}


def audit_candidate(project: ProjectStore, page_id: str, candidate_id: str):
    page = project.page(page_id)
    candidate = next((item for item in page.candidates if item.id == candidate_id), None)
    if candidate is None or not page.script:
        raise DomainError("CANDIDATE_NOT_FOUND", "Select a candidate on a scripted page", 404)
    if (
        candidate.status == "stale"
        or candidate.script_hash != page.script_hash
        or candidate.script_revision != page.script_revision
    ):
        raise DomainError("CANDIDATE_STALE", "Candidate does not match the current script")
    with (
        working(project, page.source) as original,
        working(project, project.asset(candidate.asset_id)) as image,
    ):
        return assess(original, image, page.script, None).model_dump()
