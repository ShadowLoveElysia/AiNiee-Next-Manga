"""Local workbench operations. Execution paths and model configuration stay on the worker."""

import logging
import tempfile
from argparse import Namespace
from concurrent.futures import Future
from pathlib import Path
from threading import Thread
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import Field

from . import local_ocr
from .errors import DomainError
from .export import export_volume
from .host import HostTranslator
from .jobs import Journal, Traditional, exclusive
from .mode_cli import start_run
from .models import EditResult, Id, ImportPages, JobSummary, Model, Nonempty, Observation
from .pipeline import Pipeline
from .planning import Transcript, bind_observations
from .providers import VisionService, require_credentials
from .rendering import working
from .store import ProjectStore, Store


class ProjectSnapshot(Model):
    expected_cursor: str = Field(min_length=1, max_length=320)


class PreviewRequest(ProjectSnapshot):
    ocr: Literal["rapidocr", "hayai"] = "rapidocr"


class SubmitJob(ProjectSnapshot):
    vision_service: VisionService | None = Field(default=None, exclude=True)
    allow_images: bool = Field(default=False, strict=True)
    reviewed: list[Observation] | None = Field(default=None, min_length=1, max_length=1000)
    page_id: Id | None = None
    action: Literal["run", "redraw", "replan"] = "run"
    volume_index: int = Field(strict=True, ge=1, le=1000000)
    max_calls: int = Field(strict=True, ge=1, le=100000)
    allow_cloud: bool = Field(strict=True)
    traditional: Traditional | None = None


class WebExecution(Model):
    host_root: Path
    vision_model: Nonempty | None = None

    def check(self):
        HostTranslator(self.host_root)
        if self.vision_model:
            require_credentials(vision=True, edit=True)


class Download(FileResponse):
    def __init__(self, project: ProjectStore):
        self.folder = tempfile.TemporaryDirectory(prefix="ainiee-export-")
        try:
            path = Path(self.folder.name) / "volume.cbz"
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


def _execute(project: ProjectStore, config: WebExecution | None, request: SubmitJob, receipt: Future):
    try:
        with exclusive(project):
            args = Namespace(
                host_root=config.host_root if config else None,
                vision_model=request.vision_service.model
                if request.vision_service
                else config.vision_model
                if config
                else None,
                vision_service=request.vision_service,
                local_only=not request.allow_cloud,
                **request.model_dump(exclude={"action", "traditional", "reviewed"}),
                reviewed=request.reviewed,
                traditional=request.traditional,
                redraw=request.action == "redraw",
                replan=request.action == "replan",
                mask=None,
                strip_height=None,
                accept_passed=False,
                until="review",
                retries=1,
                timeout=180,
            )
            journal = Journal(project)
            job = start_run(project, journal, args)
            receipt.set_result(job.summary())
            try:
                Pipeline(project, job, args.host_root, args.timeout, service=request.vision_service).execute()
            except Exception as exc:
                # Pipeline records stage failures. Constructors can fail before the first checkpoint.
                if job.status == "running":
                    job.status = "failed"
                    job.error = exc.code if isinstance(exc, DomainError) else "PIPELINE_ERROR"
                    journal.save(job)
                if not isinstance(exc, DomainError):
                    logging.getLogger("ainiee_manga").error("Job failed: %s", job.id)
    except Exception as exc:
        if receipt.done():
            logging.getLogger("ainiee_manga").error("Could not finalize the job")
        else:
            receipt.set_exception(exc)


def desk_router(store: Store, execution: WebExecution | None):
    router = APIRouter(prefix="/v1/projects/{project_id}")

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
                )
            if (
                project.page(page_id).revision != page.revision
                or project.metadata().revision != snapshot.project.revision
            ):
                raise DomainError("EDIT_CONFLICT", "The page changed during recognition")
            return bind_observations(page, observed)

    @router.post("/jobs", response_model=JobSummary, status_code=202)
    def start(project_id: str, body: SubmitJob):
        if body.traditional and body.traditional.sends_images:
            if not body.allow_cloud or not body.allow_images or body.reviewed or not body.vision_service:
                raise DomainError("CLOUD_DISABLED", "Image recognition requires a confirmed provider", 403)
            body.vision_service.check()
        elif body.allow_images or body.vision_service:
            raise DomainError("VALIDATION_ERROR", "Unexpected image service", 422)
        if not body.traditional and (not execution or not execution.vision_model or not body.allow_cloud):
            raise DomainError("CLOUD_DISABLED", "Cloud execution requires explicit authorization", 403)
        if body.reviewed and not (
            body.traditional and body.action == "run" and body.page_id and body.allow_cloud
        ):
            raise DomainError(
                "VALIDATION_ERROR", "Reviewed text requires one authorized traditional page", 422
            )
        if body.action != "run" and not body.page_id:
            raise DomainError("PAGE_REQUIRED", "Choose one page for this action", 422)
        project = store.project(project_id)
        receipt = Future()
        Thread(target=_execute, args=(project, execution, body, receipt), daemon=False).start()
        return receipt.result()

    return router
