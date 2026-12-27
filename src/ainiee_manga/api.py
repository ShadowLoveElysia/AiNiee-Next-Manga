"""Implemented project API. Unavailable model features are reported, never simulated."""

import asyncio
import logging
import secrets
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from . import __version__, charspot, hayai, local_ocr, vision_models
from .assets import FORMATS, MAX_PAGE_PIXELS, MAX_UPLOAD_BYTES, upload_asset, verified_blob
from .desk import WebExecution, desk_router
from . import ocr_recheck
from .errors import DomainError, validation_issues
from .jobs import Cancellation, JobDetails, Journal
from .models import (
    AcceptCandidate,
    AddCandidate,
    Asset,
    Bootstrap,
    Capabilities,
    ChangeLanguages,
    ConfirmTextPresence,
    CreateProject,
    EditResult,
    Error,
    Health,
    Heartbeat,
    History,
    ImportPage,
    InstanceBootstrap,
    Page,
    Project,
    RenameProject,
    RevisionRequest,
    SetScript,
    StreamReset,
)
from .planning import stale_pages
from .rendering import working
from .storage import now
from .store import Store

bearer = HTTPBearer(auto_error=False)
ERROR_RESPONSES = {code: {"model": Error} for code in (401, 403, 404, 409, 413, 415, 422, 500, 503)}


def create_app(data_dir: Path, token: str, *, execution: WebExecution | None = None) -> FastAPI:
    if len(token) < 32 or not token.isascii() or not token.isprintable() or " " in token:
        raise DomainError("TOKEN_REQUIRED", "Set AINIEE_MANGA_TOKEN to at least 32 random ASCII characters")
    if execution:
        execution.check()
    store = Store(data_dir)

    def authorize(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode(), token.encode()
        ):
            raise DomainError("UNAUTHORIZED", "Authentication required", 401)

    app = FastAPI(
        title="AiNiee Manga",
        version=__version__,
        dependencies=[Depends(authorize)],
        responses=ERROR_RESPONSES,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.store = store
    app.include_router(desk_router(store, execution))

    def error_response(request, code, message, status, details=None):
        request_id = getattr(request.state, "request_id", str(uuid4()))
        error = Error(
            code=code,
            message_key=f"errors.{code.lower()}",
            message=message,
            details=details or {},
            request_id=request_id,
        )
        return JSONResponse(
            error.model_dump(),
            status_code=status,
            headers={"X-Request-ID": request_id, "Cache-Control": "no-store"},
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = str(uuid4())
        # Browser sessions/CORS are intentionally not enabled until the GUI host exists.
        if request.headers.get("origin"):
            return error_response(request, "ORIGIN_NOT_ALLOWED", "Browser sessions are not enabled", 403)
        try:
            response = await call_next(request)
        except Exception:
            logging.getLogger("ainiee_manga").error("Request failed: %s", request.state.request_id)
            return error_response(request, "INTERNAL_ERROR", "Internal server error", 500)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(DomainError)
    async def domain_error(request, exc):
        return error_response(request, exc.code, str(exc), exc.status, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo request inputs; future endpoints may accept credentials or private text.
        issues = validation_issues(exc.errors())
        return error_response(request, "VALIDATION_ERROR", "Invalid request", 422, {"issues": issues})

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error_response(request, "HTTP_ERROR", "Request could not be processed", exc.status_code)

    @app.get("/v1/health", response_model=Health)
    def health():
        return Health(version=__version__, instance_id=store.instance_id)

    @app.get("/v1/capabilities", response_model=Capabilities)
    def capabilities():
        unavailable = {"status": "unsupported", "reason_key": "capabilities.not_implemented"}
        has_local = local_ocr.available()
        local = {"status": "ready"} if has_local else unavailable
        try:
            highres = local if vision_models._model(vision_models.HIGHRES) else unavailable
        except DomainError:
            highres = {"status": "unsupported", "reason_key": "errors.model_invalid"}
        enabled = has_local and hayai.available()
        precision = hayai.selection().precision if enabled else None
        return Capabilities(
            ocr_recheck=ocr_recheck.capability() if execution and has_local else None,
            ocr_fallback=bool(execution and has_local and vision_models.vision_ocr_fallback_enabled()),
            stages={
                **{name: local for name in ("detect", "mask", "inpaint")},
                vision_models.HIGHRES: highres,
                "traditional": {"status": "ready"},
                "hayai": {"status": "ready" if enabled else "unsupported"},
                "charspot": {"status": "ready" if enabled and charspot.available() else "unsupported"},
                **{
                    f"hayai-{key}": {"status": "ready" if key == precision else "unsupported"}
                    for key in hayai.PRECISIONS
                },
                "vision_ocr": {"status": "ready" if execution else "disconnected"},
                "local_ocr": {"status": "ready"} if has_local else {"status": "unsupported"},
                "host_text": {"status": "ready" if execution else "disconnected"},
                **{
                    name: {"status": "ready"}
                    if execution and execution.vision_model
                    else {"status": "disconnected", "reason_key": "capabilities.local_cli_only"}
                    for name in ("ocr", "translate", "render")
                },
                **{name: {"status": "ready"} for name in ("import", "script", "review", "ocr_review")},
            },
            export_formats=["png", "cbz"],
            export_transports=["local_cli", "download"],
            agent={
                "runtime": unavailable,
                "image_generation": unavailable,
                "layout_cli": {"status": "ready"},
            },
            max_upload_bytes=MAX_UPLOAD_BYTES,
            max_page_pixels=MAX_PAGE_PIXELS,
        )

    @app.get("/v1/bootstrap", response_model=InstanceBootstrap)
    def instance_bootstrap():
        return store.instance_bootstrap()

    @app.post("/v1/projects", response_model=Project, status_code=201)
    def create_project(body: CreateProject):
        return store.create_project(body)

    @app.get("/v1/projects", response_model=list[Project])
    def projects():
        return store.instance_bootstrap().projects

    @app.get("/v1/projects/{project_id}/bootstrap", response_model=Bootstrap)
    def bootstrap(project_id: str):
        from .language import language_status

        snapshot = store.bootstrap(project_id)
        snapshot.language = language_status(store.project(project_id), snapshot)
        from .margins import marked

        snapshot.stale_pages = sorted(stale_pages(snapshot.pages))
        for page in snapshot.pages:
            if page.script:
                marks = [
                    it.item_id for it in page.script.items if marked(it, (page.size.width, page.size.height))
                ]
                if marks:
                    snapshot.margin_ids[page.id] = marks
        return snapshot

    @app.get("/v1/projects/{project_id}/jobs/{job_id}", response_model=JobDetails)
    def job_details(project_id: str, job_id: str):
        return Journal(store.project(project_id)).details(job_id)

    @app.post("/v1/projects/{project_id}/jobs/{job_id}:cancel", response_model=Cancellation)
    def cancel_job(project_id: str, job_id: str):
        Journal(store.project(project_id)).cancel(job_id)
        return {"id": job_id, "cancel_requested": True}

    @app.post("/v1/projects/{project_id}/jobs/{job_id}:pause")
    def pause_job(project_id: str, job_id: str):
        Journal(store.project(project_id)).control(job_id, "pause")
        return {"id": job_id, "pause_requested": True}

    @app.post("/v1/projects/{project_id}/jobs/{job_id}:terminate")
    def terminate_job(project_id: str, job_id: str):
        Journal(store.project(project_id)).control(job_id, "terminate")
        return {"id": job_id, "terminate_requested": True}

    @app.patch("/v1/projects/{project_id}", response_model=EditResult)
    def rename(project_id: str, body: RenameProject):
        return store.edit(project_id, body, "rename")

    @app.patch("/v1/projects/{project_id}/languages", response_model=EditResult)
    def change_languages(project_id: str, body: ChangeLanguages):
        return store.edit(project_id, body, "languages")

    @app.get("/v1/projects/{project_id}/pages/{page_id}", response_model=Page)
    def page(project_id: str, page_id: str):
        return store.project(project_id).page(page_id)

    @app.post(
        "/v1/projects/{project_id}/assets",
        response_model=Asset,
        status_code=201,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
            }
        },
    )
    async def upload(project_id: str, request: Request):
        return await upload_asset(store, project_id, request.stream())

    @app.get(
        "/v1/assets/{asset_id}",
        response_class=FileResponse,
        responses={
            200: {
                "content": {
                    mime: {"schema": {"type": "string", "format": "binary"}} for mime in FORMATS.values()
                }
            }
        },
    )
    def get_asset(asset_id: str):
        asset = store.asset(asset_id)
        path = verified_blob(store.project(asset.project_id).root, asset.content_hash)
        return FileResponse(path, media_type=asset.mime)

    @app.get(
        "/v1/assets/{asset_id}/working",
        response_class=FileResponse,
        responses={200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}},
    )
    def working_image(asset_id: str):
        asset = store.asset(asset_id)
        path = verified_blob(store.project(asset.project_id).root, asset.working_hash)
        return FileResponse(path, media_type="image/png")

    # Decoding several long pages at once can exhaust the process memory.
    thumbnail_slot = BoundedSemaphore(1)

    @app.get(
        "/v1/assets/{asset_id}/thumbnail",
        response_class=Response,
        responses={200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}},
    )
    def thumbnail(asset_id: str):
        asset = store.asset(asset_id)
        with thumbnail_slot, working(store.project(asset.project_id), asset) as image:
            with image.crop((0, 0, image.width, min(image.height, image.width * 2))) as sample:
                sample.thumbnail((96, 160))
                data = BytesIO()
                sample.save(data, format="PNG")
        return Response(data.getvalue(), media_type="image/png")

    @app.post("/v1/projects/{project_id}/pages", response_model=EditResult, status_code=201)
    def import_page(project_id: str, body: ImportPage):
        return store.edit(project_id, body, "import")

    @app.patch("/v1/projects/{project_id}/pages/{page_id}/text-presence", response_model=EditResult)
    def text_presence(project_id: str, page_id: str, body: ConfirmTextPresence):
        return store.edit(project_id, body, "text_presence", page_id)

    @app.put("/v1/projects/{project_id}/pages/{page_id}/script", response_model=EditResult)
    def set_script(project_id: str, page_id: str, body: SetScript):
        return store.edit(project_id, body, "script", page_id)

    @app.post("/v1/projects/{project_id}/pages/{page_id}/candidates", response_model=EditResult)
    def add_candidate(project_id: str, page_id: str, body: AddCandidate):
        return store.edit(project_id, body, "candidate", page_id)

    @app.post("/v1/projects/{project_id}/pages/{page_id}/candidates:accept", response_model=EditResult)
    def accept_candidate(project_id: str, page_id: str, body: AcceptCandidate):
        return store.edit(project_id, body, "accept", page_id)

    @app.get("/v1/projects/{project_id}/history", response_model=History)
    def history(project_id: str):
        return store.history(project_id)

    @app.post("/v1/projects/{project_id}/history:undo", response_model=EditResult)
    def undo(project_id: str, body: RevisionRequest):
        return store.edit(project_id, body, "undo")

    @app.post("/v1/projects/{project_id}/history:redo", response_model=EditResult)
    def redo(project_id: str, body: RevisionRequest):
        return store.edit(project_id, body, "redo")

    async def stream(request, stream_id, after):
        cursor = after
        try:
            current, initial = await run_in_threadpool(store.events, stream_id, after)
        except DomainError as exc:
            if not exc.code.startswith("CURSOR_"):
                raise
            payload = StreamReset(reason=exc.code).model_dump_json()

            async def reset():
                yield f"event: stream.reset\ndata: {payload}\n\n"

            return StreamingResponse(reset(), media_type="text/event-stream")

        async def events():
            nonlocal cursor
            pending = initial
            last_heartbeat = asyncio.get_running_loop().time()
            if not cursor:
                cursor = f"{current.rsplit(':', 1)[0]}:0"
            while not await request.is_disconnected():
                for event in pending:
                    yield f"id: {event.cursor}\nevent: {event.type}\ndata: {event.model_dump_json()}\n\n"
                    cursor = event.cursor
                elapsed = asyncio.get_running_loop().time() - last_heartbeat
                if elapsed >= 15:
                    yield f"event: heartbeat\ndata: {Heartbeat(server_time=now()).model_dump_json()}\n\n"
                    last_heartbeat = asyncio.get_running_loop().time()
                await asyncio.sleep(0.25)
                _, pending = await run_in_threadpool(store.events, stream_id, cursor)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get(
        "/v1/events",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
    )
    async def instance_events(
        request: Request, after: str | None = None, last_event_id: str | None = Header(default=None)
    ):
        return await stream(request, "instance", last_event_id or after)

    @app.get(
        "/v1/projects/{project_id}/events",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
    )
    async def project_events(
        request: Request,
        project_id: str,
        after: str | None = None,
        last_event_id: str | None = Header(default=None),
    ):
        store.project(project_id)
        return await stream(request, project_id, last_event_id or after)

    return app
