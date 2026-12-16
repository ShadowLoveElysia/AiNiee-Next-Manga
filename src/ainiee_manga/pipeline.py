"""Ordered page planning with durable per-call receipts and explicit review decisions."""

from collections.abc import Callable
from pathlib import Path
from time import sleep

from .assets import verified_blob
from .errors import DomainError
from .host import HostTranslator
from .jobs import Job, Journal
from .models import Page, PageScript
from .planning import (
    HostScript,
    Transcript,
    bind_observations,
    checked_translation,
    context_digest,
    context_stale,
    digest,
)
from .providers import VISION_VERSION, CloudProvider, VisionService, require_credentials, vision_service
from .rendering import render_page
from .store import ProjectStore

_REVIEW_ERRORS = {
    "SCRIPT_LOCK_CONFLICT",
    "SCRIPT_DUPLICATE_ITEM",
    "SCRIPT_INVALID_BBOX",
    "OBSERVATION_DUPLICATE",
    "STRIP_TEXT_TOO_TALL",
    "MODEL_INVALID",
    "HOST_CHECK_FAILED",
    "CONTEXT_STALE",
    "EDIT_CONFLICT",
    "PAGE_NOT_FOUND",
    "SCRIPT_NOT_FOUND",
    "HOST_ITEMS_INVALID",
    "HOST_SOURCE_CHANGED",
    "PROVIDER_INPUT_INVALID",
    "CANDIDATE_SIZE_MISMATCH",
    "TEXT_OVERFLOW",
    "FONT_MISSING",
    "BACKGROUND_COMPLEX",
    "OCR_LIMIT",
    "OCR_FAILED",
}


class Pipeline:
    def __init__(
        self,
        project: ProjectStore,
        job: Job,
        host_root: Path | None,
        timeout: float,
        *,
        service: VisionService | None = None,
    ):
        self.project = project
        self.journal = Journal(project)
        self.job = job
        self.metadata = project.metadata()
        self.provider = None
        mode = job.options.traditional
        if not mode:
            self.provider = CloudProvider(job.options.vision_model, timeout=timeout)
        elif mode.sends_images:
            if job.options.local_only:
                raise DomainError("CLOUD_DISABLED", "Cannot upload local-only pages", 403)
            service = service or vision_service(job.options.vision_model)
            if digest([service.url, service.model]) != job.options.recognition_target:
                raise DomainError("PROVIDER_ENDPOINT_INVALID", "Recognition target mismatch", 422)
            self.provider = CloudProvider(service.model, timeout=timeout, service=service)
        self.host_root = host_root
        self.timeout = timeout
        self.host = None
        self.rules = None

    def _prepare_host(self):
        if self.job.options.local_model and self.host is not None:
            return
        if self.job.options.local_only:
            raise DomainError("CLOUD_DISABLED", "This job cannot send text to the host", 403)
        if self.host is None:
            if not self.host_root:
                raise DomainError(
                    "HOST_REQUIRED", "Specify a trusted AiNiee-Next root to translate unscripted pages", 422
                )
            self.host = HostTranslator(
                self.host_root, volume_index=self.job.options.volume_index, timeout=self.timeout
            )
            self.rules = self.host.describe(self.metadata)

    def call(self, stage: str, fingerprint: str, send: Callable[[], dict]) -> dict:
        """Only definite rejections get an automatic retry. An interrupted submission remains unresolved."""
        self.journal.checkpoint(self.job)
        cached = self.journal.cached(self.job.page_id, stage, fingerprint)
        if cached is not None:
            return cached
        if self.job.options.local_only:
            raise DomainError("CLOUD_DISABLED", "Local-only job", 403)
        if not self.job.options.traditional:
            require_credentials(vision=stage in {"recognize", "proofread"}, edit=stage == "render")
        for retry in range(self.job.options.retries + 1):
            seq = self.journal.begin(self.job, stage, fingerprint)
            try:
                result = send()
            except DomainError as exc:
                self.journal.finish(seq, error=exc.code)
                if retry >= self.job.options.retries or exc.code not in {"RATE_LIMITED", "MODEL_INVALID"}:
                    raise
                if exc.code == "RATE_LIMITED":
                    sleep(2**retry)
                continue
            except (Exception, KeyboardInterrupt):
                self.journal.finish(seq, error="OUTCOME_UNKNOWN")
                raise DomainError(
                    "OUTCOME_UNKNOWN", "Request interrupted, confirm billing before retry"
                ) from None
            self.journal.finish(seq, result=result)
            self.journal.checkpoint(self.job)
            return result
        raise DomainError("RETRIES_EXHAUSTED", "No attempts left")

    def _recognize(self, page: Page) -> tuple[str, Transcript]:
        if self.job.options.traditional and self.job.options.traditional.ocr != "vision":
            return self._local_transcript(page)
        model = self.job.options.vision_model
        key = digest(
            [
                self.job.options.recognition_target or VISION_VERSION,
                model,
                page.id,
                page.source.content_hash,
                page.source.working_hash,
                self.metadata.source_language,
                self.job.id if self.job.options.replan else None,
            ]
        )

        def recognize():
            data = verified_blob(self.project.root, page.source.working_hash).read_bytes()
            observed = self.provider.recognize(data, page.size, self.metadata.source_language)
            return bind_observations(page, observed).model_dump()

        result = self.call("recognize", key, recognize)
        return key, Transcript.model_validate(result)

    def _read_crop(self, image):
        from hashlib import sha256

        from .rendering import _png

        raw = _png(image)
        fingerprint = digest(
            [
                "crop-v1",
                self.job.options.recognition_target,
                sha256(raw).hexdigest(),
                self.job.id if self.job.options.replan else None,
            ]
        )
        data = self.call("ocr_crop", fingerprint, lambda: {"text": self.provider.transcribe_crop(raw)})
        return data["text"]

    def _local_transcript(self, page: Page) -> tuple[str, Transcript]:
        from . import hayai, local_ocr
        from .rendering import working

        if self.job.reviewed:
            transcript = self.job.reviewed
            if transcript.page_id != page.id or transcript.source_sha256 != page.source.content_hash:
                raise DomainError("EDIT_CONFLICT", "Reviewed text no longer belongs to this page")
        else:
            self.job.stage = "recognize"
            self.journal.save(self.job)
            with working(self.project, page.source) as image:
                observed = local_ocr.recognize(
                    image,
                    self.metadata.source_language,
                    lambda: self.journal.checkpoint(self.job),
                    detect_blocks=self.job.options.traditional.ocr == "hayai",
                    read_crop={"hayai": hayai.read_crop, "cloud_ocr": self._read_crop}.get(
                        self.job.options.traditional.ocr
                    ),
                )
            transcript = bind_observations(page, observed)
        key = digest(["local-ocr-v1", transcript.model_dump()])
        self.journal.save_local_ocr(self.job, key, transcript.model_dump())
        return key, transcript

    def _translate(self, page: Page, transcript: Transcript, previous: list[PageScript]) -> Page:
        key = digest(
            [
                "host-v1",
                transcript.model_dump(),
                self.rules,
                context_digest(previous),
                self.metadata.target_language,
                self.job.options.volume_index,
            ]
        )

        def translate():
            return self.host.translate(self.metadata, transcript, previous, self.rules).model_dump()

        result = translate() if self.job.options.local_model else self.call("translate", key, translate)
        script = checked_translation(
            page, transcript, PageScript.model_validate(result), self.rules, previous
        )
        request = HostScript(
            client_edit_id="script_" + digest([self.job.id, key, page.revision]),
            expected_revision=page.revision,
            script=script,
        )
        receipt = self.project.edit(page.project_id, request, "script", page.id)
        updated = self.project.page(page.id)
        if receipt.page_revision != updated.revision:
            raise DomainError("EDIT_CONFLICT", "Page changed during translation")
        return updated

    def _page(self, page: Page, result: dict):
        opts = self.job.options
        if page.text_presence == "none_confirmed":
            return {"state": "no_text"}
        if opts.until == "recognize":
            key, transcript = self._recognize(page)
            return {
                "state": "recognized" if transcript.items else "needs_review",
                "transcript": key,
                "items": len(transcript.items),
            }
        previous = self.project.previous(page.id)
        if context_stale(page, previous) and not opts.replan:
            raise DomainError("CONTEXT_STALE", "Use --replan to review changed context")
        if page.active_page_final and not opts.redraw and not opts.replan:
            return {"state": "accepted", "candidate_id": page.active_page_final}
        if not page.script or page.language_stale or opts.replan:
            if not opts.traditional:
                self._prepare_host()
            key, transcript = self._recognize(page)
            result.update(transcript=key, items=len(transcript.items))
            if not transcript.items:
                return {"state": "needs_review", "issues": ["confirm_no_text"]}
            self._prepare_host()
            page = self._translate(page, transcript, previous)
        if opts.until == "translate":
            return {"state": "scripted", "script_hash": page.script_hash}
        if opts.traditional:
            from .traditional import render_traditional

            return render_traditional(self, page)
        return render_page(self, page)

    def execute(self) -> dict:
        job = self.job
        try:
            for key in job.pages:
                self.journal.checkpoint(job)
                if key in job.results:
                    continue
                job.page_id = key
                job.stage = "page"
                self.journal.save(job)
                result = {}
                try:
                    result.update(self._page(self.project.page(key), result))
                except DomainError as exc:
                    if exc.code not in _REVIEW_ERRORS:
                        raise
                    result.update(state="needs_review", issues=[exc.code])
                job.results[key] = result
                self.journal.save(job)
            self.journal.checkpoint(job)
            job.status = (
                "needs_review"
                if any(r["state"] == "needs_review" for r in job.results.values())
                else "completed"
            )
            job.stage = "finish"
        except (DomainError, KeyboardInterrupt) as exc:
            job.error = exc.code if isinstance(exc, DomainError) else "CANCELLED"
            job.status = {
                "OUTCOME_UNKNOWN": "outcome_unknown",
                "BUDGET_EXHAUSTED": "paused",
                "RATE_LIMITED": "paused",
                "CANCELLED": "cancelled",
            }.get(job.error, "failed")
        except Exception:
            job.status, job.error = "failed", "PIPELINE_ERROR"
            self.journal.save(job)
            raise
        self.journal.save(job)
        if job.error:
            raise DomainError(job.error, "Review the job before resuming", details=job.summary())
        return {**job.summary(), "results": job.results}
