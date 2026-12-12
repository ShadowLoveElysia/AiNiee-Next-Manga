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

from .errors import DomainError
from .export import export_volume
from .host import HostTranslator
from .jobs import Journal, exclusive
from .mode_cli import start_run
from .models import EditResult, Id, ImportPages, JobSummary, Model, Nonempty
from .pipeline import Pipeline
from .providers import require_credentials
from .store import ProjectStore, Store


class SubmitJob(Model):
    expected_cursor: str = Field(min_length=1, max_length=320)
    page_id: Id | None = None
    action: Literal["run", "redraw", "replan"] = "run"
    volume_index: int = Field(strict=True, ge=1, le=1000000)
    max_calls: int = Field(strict=True, ge=1, le=100000)
    allow_cloud: bool = Field(strict=True)


class WebExecution(Model):
    host_root: Path
    vision_model: Nonempty

    def check(self):
        HostTranslator(self.host_root)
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


def _execute(project: ProjectStore, config: WebExecution, request: SubmitJob, receipt: Future):
    try:
        with exclusive(project):
            args = Namespace(
                **config.model_dump(),
                **request.model_dump(exclude={"action"}),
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
                Pipeline(project, job, config.host_root, args.timeout).execute()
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

    @router.post("/jobs", response_model=JobSummary, status_code=202)
    def start(project_id: str, body: SubmitJob):
        if not execution or not body.allow_cloud:
            raise DomainError("CLOUD_DISABLED", "Cloud execution requires explicit authorization", 403)
        if body.action != "run" and not body.page_id:
            raise DomainError("PAGE_REQUIRED", "Choose one page for this action", 422)
        project = store.project(project_id)
        receipt = Future()
        Thread(target=_execute, args=(project, execution, body, receipt), daemon=False).start()
        return receipt.result()

    return router
