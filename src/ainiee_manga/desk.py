"""Local workbench operations. Execution paths and model configuration stay on the worker."""

import logging
import tempfile
from argparse import Namespace
from concurrent.futures import Future
from contextlib import ExitStack
from pathlib import Path
from threading import Thread
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import Field

from . import information, local_ocr
from .errors import DomainError
from .export import export_volume, _pages, _write_cbz
from .delivery import deliver, report_for
from .host import HostTranslator
from .jobs import FINISHED, Journal, Traditional, exclusive
from .language import LanguagePlan, language_status, saved_transcript
from .language_session import translator, accept_proposal
from .local_stages import ProjectSnapshot, local_router
from .mode_cli import start_run
from .preview import ComposeRequest, Draft, preview, save
from .models import (
    check_region,
    Revision,
    EditResult,
    Id,
    ImportPages,
    JobSummary,
    Model,
    Nonempty,
    Observation,
)
from .pipeline import Pipeline
from .ocr_decisions import OCRReview, ResolveOCR, review_page
from .ocr_candidates import Conflict, region_reading
from .ocr_recheck import RecheckInput, authorize
from .planning import Transcript, bind_observations
from .providers import VisionService, require_credentials
from .rendering import working
from .store import ProjectStore, Store


class PreviewRequest(ProjectSnapshot):
    ocr: Literal["rapidocr", "hayai"] = "rapidocr"


class RegionOCR(ProjectSnapshot):
    bounds: tuple[Revision, Revision, Revision, Revision]
    ocr: Literal["rapidocr", "hayai"]
    review: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)


class RegionReading(Model):
    text: str = Field(max_length=16384)
    review: Conflict | None = Field(default=None, exclude_if=lambda value: value is None)


class ApplyVariant(ProjectSnapshot):
    items: list[Id] | None = Field(default=None, min_length=1, max_length=1000)


class QueuedVolume(ProjectSnapshot):
    project_id: Id


class SubmitJob(ProjectSnapshot, RecheckInput):
    language: LanguagePlan | None = None
    visual_service: VisionService | None = Field(default=None, exclude=True)
    queue: list[QueuedVolume] = Field(default_factory=list, max_length=19)
    vision_service: VisionService | None = Field(default=None, exclude=True)
    allow_images: bool = Field(default=False, strict=True)
    reviewed: list[Observation] | None = Field(default=None, min_length=1, max_length=1000)
    page_id: Id | None = None
    action: Literal["run", "redraw", "replan", "mark", "region"] = "run"
    region_id: Id | None = None
    mark_id: Id | None = None
    volume_index: int = Field(strict=True, ge=1, le=1000000)
    max_calls: int = Field(strict=True, ge=1, le=100000)
    allow_cloud: bool = Field(strict=True)
    traditional: Traditional | None = None


class Recovery(ProjectSnapshot, RecheckInput):
    language: LanguagePlan | None = None
    visual_service: VisionService | None = Field(default=None, exclude=True)
    job_id: Id
    decision: Literal["retry", "skip", "resume"]
    traditional: Traditional | None = None
    allow_cloud: bool = Field(strict=True)
    allow_images: bool = Field(default=False, strict=True)
    vision_service: VisionService | None = Field(default=None, exclude=True)
    max_calls: int | None = Field(default=None, strict=True, ge=1, le=100000)


class WebExecution(Model):
    host_root: Path
    vision_model: Nonempty | None = None

    def check(self):
        HostTranslator(self.host_root)
        if self.vision_model:
            require_credentials(vision=True, edit=True)


class Download(FileResponse):
    def __init__(self, project: ProjectStore, job_id: str | None = None):
        self.folder = tempfile.TemporaryDirectory(prefix="ainiee-export-")
        try:
            path = Path(self.folder.name) / "volume.cbz"
            if job_id:
                snapshot, assets, _ = report_for(project, job_id)
                _write_cbz(path, _pages(project, snapshot, selected=assets))
            else:
                export_volume(project, path)
            super().__init__(path, media_type="application/vnd.comicbook+zip", filename=path.name)
        except BaseException:
            self.folder.cleanup()
            raise

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.folder.cleanup()


def _recover(project, journal, config, request):
    from .planning import digest
    from .providers import vision_service

    snapshot = project.bootstrap(project.project_id)
    job = journal.interrupted(journal.get(request.job_id))
    opts = job.options
    if (
        snapshot.project.read_only
        or snapshot.snapshot_cursor != request.expected_cursor
        or job.status not in {"paused", "outcome_unknown", "cancelled", "failed"}
    ):
        raise DomainError("EDIT_CONFLICT", "Refresh the job before resuming")
    # A terminated request can be reconciled offline, with no authority to start another stage.
    if (
        job.status == "outcome_unknown"
        and request.decision == "skip"
        and not request.allow_cloud
        and not request.allow_images
        and not request.vision_service
        and not (request.ocr_recheck or request.allow_recheck or request.recheck_service)
        and journal.details(job.id)["terminate_requested"]
    ):
        return journal.skip_unknown(job.id)
    if request.language != opts.language:
        raise DomainError("HOST_RULES_CHANGED", "Restore the original language settings")
    if request.traditional != opts.traditional or opts.local_only == request.allow_cloud or opts.local_model:
        raise DomainError("CLOUD_DISABLED", "Resume with the original scope")
    _, recheck_target = authorize(
        request, mode=opts.traditional, language=opts.language, total=opts.max_calls, previous=opts,
    )
    if not opts.local_only and not config:
        raise DomainError("HOST_REQUIRED", "Host unavailable")
    if (
        bool(not opts.traditional or opts.traditional.sends_images or opts.visual_target
             or (opts.language and opts.language.ocr_fallback)
             or (opts.ocr_recheck and opts.ocr_recheck.provider == "cloud"))
        != request.allow_images
    ):
        raise DomainError("CLOUD_DISABLED", "Confirm the original image scope")
    if opts.recognition_target:
        service = request.vision_service or vision_service(opts.vision_model)
        service.check()
        if digest([service.url, service.model]) != opts.recognition_target:
            raise DomainError("PROVIDER_ENDPOINT_INVALID", "Use the same recognition service")
    elif request.vision_service:
        raise DomainError("CLOUD_DISABLED", "Unexpected image service")
    elif not opts.traditional and (not config or config.vision_model != opts.vision_model):
        raise DomainError("PROVIDER_ENDPOINT_INVALID", "Use the same vision model")
    if opts.visual_target:
        service = request.visual_service
        if not service or digest([service.url, service.model]) != opts.visual_target:
            raise DomainError("PROVIDER_ENDPOINT_INVALID", "Use the original visual review preset")
    for role, signature in (("rules", job.advice_rules), ("review", job.review_rules)):
        if signature and (
            not config or translator(config.host_root, opts, role).describe(snapshot.project) != signature
        ):
            raise DomainError("HOST_RULES_CHANGED", "Restore original job settings")
    if job.text_rules and not opts.local_only:
        host = translator(config.host_root, opts)
        if host.describe(snapshot.project) != job.text_rules:
            raise DomainError("HOST_RULES_CHANGED", "Restore the original translation profile")
    if (request.decision in {"retry", "skip"}) != (job.status == "outcome_unknown"):
        raise DomainError("JOB_INACTIVE", "Choose a valid recovery action")
    if request.max_calls is not None and request.max_calls <= job.options.max_calls:
        raise DomainError("BUDGET_INVALID", "Increase the limit explicitly")
    if request.decision == "skip":
        job = journal.skip_unknown(job.id)
        if job.status in FINISHED or job.status == "terminated":
            return job
    # A paused job may finish entirely from receipts. Only a retry needs a new call up front.
    if request.decision == "retry" and job.calls >= job.options.max_calls and not request.max_calls:
        raise DomainError("BUDGET_EXHAUSTED", "Raise the budget before retrying")
    return journal.resume(
        job.id, retry_unknown=request.decision == "retry", max_calls=request.max_calls,
        recheck_target=recheck_target,
    )


def _start(project, journal, config, request):
    if isinstance(request, Recovery):
        return _recover(project, journal, config, request)
    mode = request.traditional
    args = Namespace(
        host_root=config.host_root if config else None,
        vision_model=request.vision_service.model
        if request.vision_service
        else config.vision_model
        if config
        else None,
        vision_service=request.vision_service,
        visual_service=request.visual_service,
        allow_recheck=request.allow_recheck,
        recheck_service=request.recheck_service,
        local_only=not request.allow_cloud,
        **request.model_dump(exclude={"action", "traditional", "reviewed", "queue"}),
        reviewed=request.reviewed,
        traditional=mode,
        redraw=request.action == "redraw",
        replan=request.action == "replan",
        mask=None,
        strip_height=None,
        accept_passed=False,
        until="translate"
        if mode
        and mode.workflow == "manual"
        and not (request.language and request.language.stage == "render")
        else "review",
        retries=0 if request.mark_id or request.region_id else 1,
        timeout=180,
    )
    return start_run(project, journal, args)


def _publish(project, job, journal):
    mode = job.options.traditional
    if (
        job.status not in FINISHED
        or not mode
        or mode.workflow == "manual"
        or job.options.until != "review"
        or job.pages != project.metadata().page_order
    ):
        return
    try:
        # The project only receives a new directory. Downloads are rebuilt from
        # verified assets, never served from a user-editable archive path.
        deliver(project, job.id, project.root / "exports" / job.id)
    except (OSError, ValueError, DomainError) as exc:
        job.delivery_error = exc.code if isinstance(exc, DomainError) else "DELIVERY_FAILED"
        journal.save(job)


def _execute(
    project: ProjectStore,
    config: WebExecution | None,
    request: SubmitJob | Recovery,
    receipt: Future,
    others=(),
):
    pending = []
    with ExitStack() as stack:
        try:
            for current, body in [(project, request), *others]:
                stack.enter_context(exclusive(current))
                if others:
                    snapshot = current.bootstrap(current.project_id)
                    if (
                        snapshot.project.read_only
                        or not snapshot.pages
                        or snapshot.snapshot_cursor != body.expected_cursor
                    ):
                        raise DomainError("EDIT_CONFLICT", "Refresh the queued volumes")
                    if any(j.status in {"running", "outcome_unknown"} for j in snapshot.tasks):
                        raise DomainError("PROJECT_BUSY", "Resolve pending jobs before queueing")
            for current, body in [(project, request), *others]:
                journal = Journal(current)
                job = _start(current, journal, config, body)
                pending.append((current, journal, job))
                if others:
                    job.stage = "queued"
                    journal.save(job)
            receipt.set_result(pending[0][2].summary())
            if others and request.allow_cloud:
                # Bind every queued volume to its translation settings before sending any text.
                for current, journal, job in pending:
                    journal.checkpoint(job)
                    if job.options.language and job.options.language.stage in {
                        "ocr",
                        "bilingual",
                        "review",
                        "audit",
                        "render",
                    }:
                        continue
                    host = translator(config.host_root, job.options)
                    job.text_rules = host.describe(current.metadata())
                    journal.save(job)
            for current, journal, job in pending:
                if job.status == "running":
                    Pipeline(
                        current,
                        job,
                        config.host_root if config else None,
                        180,
                        service=request.vision_service,
                        visual_service=request.visual_service,
                    ).execute()
                _publish(current, job, journal)
                if job.status not in FINISHED:
                    break
        except Exception as exc:
            if not receipt.done():
                receipt.set_exception(exc)
            elif not isinstance(exc, DomainError):
                logging.getLogger("ainiee_manga").error("Could not finalize manga job")
            for current, journal, job in pending:
                if job.status == "running":
                    job.status = "paused" if others else "failed"
                    job.error = (
                        (exc.code if isinstance(exc, DomainError) else "PIPELINE_ERROR")
                        if not others
                        else "QUEUE_PAUSED"
                    )
                    journal.save(job)


def desk_router(store: Store, execution: WebExecution | None):
    router = APIRouter(prefix="/v1/projects/{project_id}")
    router.include_router(local_router(store))

    @router.get("/language")
    def language_info(project_id: str):
        return language_status(store.project(project_id))

    @router.get("/jobs/{job_id}/original/{page_id}")
    def source_for_job(project_id: str, job_id: Id, page_id: Id):
        project = store.project(project_id)
        page = project.page(page_id)
        data = Journal(project).transcript(job_id, page_id)
        if data.get("page_id") != page.id or data.get("source_sha256") != page.source.content_hash:
            raise DomainError("TRANSCRIPT_INVALID", "Source image changed", 422)
        return data

    @router.get("/pages/{page_id}/transcript")
    def original_text(project_id: str, page_id: Id):
        project = store.project(project_id)
        return saved_transcript(project, project.page(page_id))

    @router.get("/pages/{page_id}/ocr-review", response_model=OCRReview)
    def pending_ocr(project_id: Id, page_id: Id):
        return review_page(store.project(project_id), page_id)

    @router.post("/pages/{page_id}/ocr-review", response_model=EditResult)
    def resolve_ocr(project_id: Id, page_id: Id, body: ResolveOCR):
        return store.edit(project_id, body, "ocr_review", page_id)

    @router.post("/jobs/{job_id}/apply/{page_id}")
    def apply_variant(project_id: str, job_id: Id, page_id: Id, body: ApplyVariant):
        project = store.project(project_id)
        with exclusive(project):
            if project.bootstrap(project_id).snapshot_cursor != body.expected_cursor:
                raise DomainError("EDIT_CONFLICT", "Refresh the project")
            job = Journal(project).get(job_id)
            if job.status not in FINISHED:
                raise DomainError("JOB_INCOMPLETE", "Wait for completion")
            return {"revision": accept_proposal(project, job, page_id, body.items)}

    @router.get("/jobs/{job_id}/report")
    def volume_report(project_id: str, job_id: Id):
        return report_for(store.project(project_id), job_id)[2]

    @router.get(
        "/jobs/{job_id}/reading.cbz",
        response_class=FileResponse,
        responses={
            200: {
                "content": {
                    "application/vnd.comicbook+zip": {"schema": {"type": "string", "format": "binary"}}
                }
            }
        },
    )
    def reading_copy(project_id: str, job_id: Id):
        return Download(store.project(project_id), job_id)

    @router.post("/pages/{page_id}/preview")
    def preview_layers(project_id: str, page_id: str, body: Draft):
        return preview(store.project(project_id), page_id, body)

    @router.post("/pages/{page_id}/compose")
    def commit_layers(project_id: str, page_id: str, body: ComposeRequest):
        return save(store.project(project_id), page_id, body)

    @router.post("/pages:batch", response_model=EditResult, status_code=201)
    def import_pages(project_id: str, body: ImportPages):
        return store.edit(project_id, body, "import_many")

    @router.get(
        "/export.cbz",
        response_class=FileResponse,
        responses={
            200: {
                "content": {
                    "application/vnd.comicbook+zip": {"schema": {"type": "string", "format": "binary"}}
                }
            }
        },
    )
    def download(project_id: str):
        return Download(store.project(project_id))

    @router.post("/pages/{page_id}/region-ocr", response_model=RegionReading)
    def region_ocr(project_id: str, page_id: str, body: RegionOCR):
        from .hayai import read_crop

        project = store.project(project_id)
        with exclusive(project):
            snap = project.bootstrap(project_id)
            page = project.page(page_id)
            if snap.snapshot_cursor != body.expected_cursor:
                raise DomainError("EDIT_CONFLICT", "Refresh this page")
            check_region(body.bounds, page)
            review = None
            with working(project, page.source) as source, source.crop(body.bounds) as crop:
                if body.ocr == "hayai" and body.review:
                    text, review = region_reading(page, crop, body.bounds, snap.project.source_language)
                elif body.ocr == "hayai":
                    text = read_crop(crop).strip()
                else:
                    detected = local_ocr.recognize(crop, snap.project.source_language, for_layout=False)
                    text = "\n".join(i.source_text for i in detected.items)
            if (
                project.page(page_id).revision != page.revision
                or project.metadata().revision != snap.project.revision
            ):
                raise DomainError("EDIT_CONFLICT", "Page changed during region recognition")
            if len(text) > 16384:
                raise DomainError("OCR_LIMIT", "Region text too long", 422)
            return RegionReading(text=text, review=review)

    @router.post("/pages/{page_id}/ocr", response_model=Transcript)
    def preview_ocr(project_id: str, page_id: str, body: PreviewRequest):
        project = store.project(project_id)
        with exclusive(project):
            snapshot = project.bootstrap(project_id)
            page = project.page(page_id)
            if (
                snapshot.snapshot_cursor != body.expected_cursor
                or page.script
                or page.text_presence == "none_confirmed"
            ):
                raise DomainError("EDIT_CONFLICT", "Refresh the unscripted page and try again")
            with working(project, page.source) as image:
                from .hayai import read_crop

                observed = local_ocr.recognize(
                    image,
                    snapshot.project.source_language,
                    detect_blocks=body.ocr == "hayai",
                    read_crop=read_crop if body.ocr == "hayai" else None,
                    edge=information.edge_page(snapshot.project, page_id),
                    supplement=True,
                )
            if (
                project.page(page_id).revision != page.revision
                or project.metadata().revision != snapshot.project.revision
            ):
                raise DomainError("EDIT_CONFLICT", "The page changed during recognition")
            return bind_observations(page, observed)

    @router.post("/jobs:resume", response_model=JobSummary, status_code=202)
    def recover(project_id: str, body: Recovery):
        receipt = Future()
        Thread(
            target=_execute, args=(store.project(project_id), execution, body, receipt), daemon=False
        ).start()
        return receipt.result()

    @router.post("/jobs", response_model=JobSummary, status_code=202)
    def start(project_id: str, body: SubmitJob):
        if body.action == "region" or body.region_id:
            if not (
                body.action == "region"
                and body.region_id
                and body.page_id
                and body.traditional
                and not body.traditional.sends_images
                and body.allow_cloud
                and execution
                and body.reviewed
                and len(body.reviewed) == 1
                and body.max_calls == 1
                and not body.mark_id
            ):
                raise DomainError("OPTIONS_REQUIRED", "Region translation requires one confirmed text", 422)
        if body.action == "mark" or body.mark_id:
            if not (
                body.action == "mark"
                and body.mark_id
                and body.page_id
                and body.traditional
                and not body.traditional.sends_images
                and body.allow_cloud
                and execution
                and not body.reviewed
                and body.max_calls == 1
            ):
                raise DomainError("OPTIONS_REQUIRED", "Choose exactly one mark for text translation")
        if body.ocr_recheck and (not execution or body.queue):
            raise DomainError("OPTIONS_REQUIRED", "A managed single volume is required for preflight", 422)
        remote_preflight = body.ocr_recheck and body.ocr_recheck.provider == "cloud"
        fallback = bool(body.language and body.language.ocr_fallback)
        if fallback and (
            not execution or body.region_id or body.mark_id or body.action not in {"run", "replan"}
        ):
            raise DomainError("OPTIONS_REQUIRED", "Vision fallback requires a page recognition task", 422)
        if fallback or (body.traditional and body.traditional.sends_images) or (
            not body.traditional and body.vision_service
        ):
            if not body.allow_cloud or not body.allow_images or body.reviewed or not body.vision_service:
                raise DomainError("CLOUD_DISABLED", "Image recognition requires a confirmed provider", 403)
            body.vision_service.check()
        elif body.vision_service or (
            body.traditional and body.allow_images and not body.visual_service and not remote_preflight
        ):
            raise DomainError("VALIDATION_ERROR", "Unexpected image service", 422)
        if body.visual_service and not (
            body.allow_images and body.allow_cloud and (not body.traditional or body.traditional.visual_check)
        ):
            raise DomainError("CLOUD_DISABLED", "Visual review not authorized", 403)
        if not body.traditional and (not execution or not execution.vision_model or not body.allow_cloud):
            raise DomainError("CLOUD_DISABLED", "Cloud execution requires explicit authorization", 403)
        if body.reviewed and not (
            body.traditional and body.action in {"run", "region"} and body.page_id and body.allow_cloud
        ):
            raise DomainError(
                "VALIDATION_ERROR", "Reviewed text requires one authorized traditional page", 422
            )
        if body.action != "run" and not body.page_id:
            raise DomainError("PAGE_REQUIRED", "Choose one page for this action", 422)
        project = store.project(project_id)
        automated = body.traditional and body.traditional.workflow != "manual"
        if (
            body.traditional
            and body.traditional.shorten
            and not (automated and body.allow_cloud and body.traditional.auto_repair and execution)
        ):
            raise DomainError(
                "OPTIONS_REQUIRED",
                "Shortening requires explicit text authorization and automatic repair",
                422,
            )
        if (
            body.traditional
            and body.traditional.visual_check
            and (not automated or (body.traditional.ocr != "vision" and not body.visual_service))
        ):
            raise DomainError("OPTIONS_REQUIRED", "Visual review requires whole-page vision consent", 422)
        if automated and (
            (body.page_id and not body.language)
            or body.action != "run"
            or body.reviewed
            or body.region_id
            or body.mark_id
        ):
            raise DomainError("OPTIONS_REQUIRED", "Automatic delivery requires a whole volume", 422)
        if body.queue and (not automated or body.volume_index + len(body.queue) > 1_000_000):
            raise DomainError("OPTIONS_REQUIRED", "Invalid volume queue", 422)
        seen = {project_id}
        others = []
        primary = project.metadata()
        for index, entry in enumerate(body.queue, 1):
            other = store.project(entry.project_id)
            meta = other.metadata()
            if entry.project_id in seen or (meta.source_language, meta.target_language) != (
                primary.source_language,
                primary.target_language,
            ):
                raise DomainError("OPTIONS_REQUIRED", "Choose distinct volumes with the same languages", 422)
            seen.add(entry.project_id)
            others.append(
                (
                    other,
                    body.model_copy(
                        update={
                            "queue": [],
                            "volume_index": body.volume_index + index,
                            "expected_cursor": entry.expected_cursor,
                        }
                    ),
                )
            )
        receipt = Future()
        Thread(target=_execute, args=(project, execution, body, receipt, others), daemon=False).start()
        return receipt.result()

    return router
