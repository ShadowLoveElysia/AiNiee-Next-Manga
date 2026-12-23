"""Ordered page planning with durable per-call receipts and explicit review decisions."""

from collections.abc import Callable
from pathlib import Path
from time import sleep

from .assets import verified_blob
from .autocheck import OCR_ERRORS, VolumeMemory, discard_duplicate_marks, verify_source
from .errors import DomainError
from .host import HostTranslator
from .jobs import Job, Journal
from .models import FailureInfo, Page, PageScript, Line, SetScript
from .planning import (
    HostScript,
    Transcript,
    bind_observations,
    checked_translation,
    context_digest,
    context_stale,
    digest,
)
from .margins import separate, marked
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
    "FIXED_SIZE_OVERFLOW",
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
        self.memory = VolumeMemory()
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
            if self.job.text_rules and self.job.text_rules != self.rules:
                raise DomainError("HOST_RULES_CHANGED", "Translation settings changed")
            self.job.text_rules = self.rules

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
                if exc.code != "OUTCOME_UNKNOWN":
                    self.journal.checkpoint(self.job)
                if exc.code.startswith(("HOST_", "OUTCOME_")) and exc.details.get("reason"):
                    self.job.diagnostic = FailureInfo.model_validate(exc.details)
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
        from . import hayai, information, local_ocr
        from .rendering import working

        from .vision_models import recognition_revision, device_snapshot

        mode = self.job.options.traditional
        edge = information.edge_page(self.metadata, page.id)
        crosscheck = mode.auto_repair and not mode.sends_images and self.job.options.until == "review"
        key = digest(
            [
                "local-ocr-v2",
                self.job.id,
                page.id,
                page.source.working_hash,
                page.revision,
                self.metadata.source_language,
                mode.ocr,
                recognition_revision(mode.ocr, edge=edge),
                crosscheck,
                self.job.options.recognition_target,
                self.job.reviewed.model_dump() if self.job.reviewed else None,
            ]
        )
        cached = self.journal.recognized(self.job.id, page.id, key)
        if cached and cached.page_id == page.id and cached.source_sha256 == page.source.content_hash:
            return key, cached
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
                    edge=edge,
                    review=crosscheck and mode.ocr == "hayai",
                    read_crop={"hayai": hayai.read_crop, "cloud_ocr": self._read_crop}.get(
                        self.job.options.traditional.ocr
                    ),
                )
                if crosscheck:
                    if not page.script:
                        observed = discard_duplicate_marks(observed)
                    count = len(observed.items)
                    try:
                        observed, blank = verify_source(
                            image,
                            self.metadata.source_language,
                            observed,
                            lambda: self.journal.checkpoint(self.job),
                            mode.ocr,
                        )
                    except DomainError as exc:
                        if exc.code not in OCR_ERRORS:
                            raise
                        blank = False
                    self.job.source_checks[page.id] = {
                        "blank": blank,
                        "recovered": max(0, len(observed.items) - count),
                    }
            transcript = bind_observations(page, observed)
        self.job.devices.update(device_snapshot())
        self.journal.save_local_ocr(self.job, key, transcript.model_dump())
        return key, transcript

    def _single_text(self, page, transcript):
        key = digest(
            ["single-text", self.job.id, page.id, page.revision, transcript.model_dump(), self.rules]
        )
        result = self.call(
            "translate",
            key,
            lambda: self.host.translate(self.metadata, transcript, [], self.rules).model_dump(),
        )
        returned = checked_translation(page, transcript, PageScript.model_validate(result), self.rules, [])
        self.journal.checkpoint(self.job)
        return key, returned.items[0].target_text

    def _region(self, page):
        opts = self.job.options
        transcript = self.job.reviewed
        if (
            not transcript
            or page.id != transcript.page_id
            or len(transcript.items) != 1
            or transcript.items[0].item_id != opts.region_id
            or page.revision != opts.region_revision
            or page.source.content_hash != transcript.source_sha256
            or page.language_stale
        ):
            raise DomainError("EDIT_CONFLICT", "Region no longer matches this page")
        self._prepare_host()
        self._single_text(page, transcript)
        if self.project.page(page.id).revision != page.revision:
            raise DomainError("EDIT_CONFLICT", "Region changed during translation")
        return {"state": "region", "item_id": opts.region_id}

    def _mark(self, page):
        opts = self.job.options
        if not page.script or page.language_stale or page.revision != opts.mark_revision:
            raise DomainError("EDIT_CONFLICT", "Refresh this page")
        item = next((i for i in page.script.items if i.item_id == opts.mark_id), None)
        if not item or item.locked or not marked(item, (page.size.width, page.size.height)):
            raise DomainError("SCRIPT_LOCK_CONFLICT", "Select an unlocked margin label")
        self._prepare_host()
        line = Line.model_validate(item.model_dump(include=set(Line.model_fields)))
        transcript = Transcript(page_id=page.id, source_sha256=page.source.content_hash, items=[line])
        key, translated = self._single_text(page, transcript)
        edited = item.model_copy(
            update={
                "target_text": translated,
                "is_mark": True,
                "mark_translated": True,
                "keep_original": False,
            }
        )
        script = page.script.model_copy(
            update={"items": [edited if i.item_id == item.item_id else i for i in page.script.items]}
        )
        self.project.edit(
            page.project_id,
            SetScript(script=script, expected_revision=page.revision, client_edit_id="mark_" + key),
            "script",
            page.id,
        )
        return {"state": "scripted", "item_id": item.item_id}

    def _translate(self, page: Page, transcript: Transcript, previous: list[PageScript]) -> Page:
        for line in transcript.items:
            if marked(line, (page.size.width, page.size.height)):
                line.is_mark = True
        complete = transcript
        transcript, kept = separate(page, transcript)
        history = [
            p.model_copy(
                update={
                    "items": [i for i in p.items if not i.is_mark and not i.keep_original],
                    "page_summary": "" if any(i.is_mark for i in p.items) else p.page_summary,
                }
            )
            for p in previous
        ]
        if transcript.items:
            self._prepare_host()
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
            return self.host.translate(self.metadata, transcript, history, self.rules).model_dump()

        if transcript.items:
            result = translate() if self.job.options.local_model else self.call("translate", key, translate)
            script = PageScript.model_validate(result)
            if kept:
                by_id = {i.item_id: i for i in script.items}
                if set(by_id) != {it.item_id for it in transcript.items} or len(by_id) != len(script.items):
                    raise DomainError("HOST_ITEMS_INVALID", "Unexpected translation items")
                by_id.update(kept)
                script = script.model_copy(update={"items": [by_id[i.item_id] for i in complete.items]})
        else:
            script = PageScript(
                page_id=page.id,
                source_sha256=page.source.content_hash,
                rules_digest="0" * 64,
                items=list(kept.values()),
            )
        script = checked_translation(
            page, complete, script, self.rules if transcript.items else "0" * 64, previous
        )
        if self.job.options.traditional and self.job.options.traditional.direction != "auto":
            from .models import LayoutStyle

            for line in script.items:
                if not line.locked and not line.layout and not line.is_mark:
                    line.layout = LayoutStyle(direction=self.job.options.traditional.direction)
        if (
            self.job.options.traditional
            and self.job.options.traditional.shorten
            and not page.script
            and transcript.items
            and not self.job.reviewed
        ):
            from .autocheck import shorten_dialogue

            script = shorten_dialogue(self, page, script, transcript, history)
        request = HostScript(
            client_edit_id="script_" + digest([self.job.id, key, page.revision, script.model_dump()]),
            expected_revision=page.revision,
            script=script,
        )
        self.journal.checkpoint(self.job)
        receipt = self.project.edit(page.project_id, request, "script", page.id)
        updated = self.project.page(page.id)
        if receipt.page_revision != updated.revision:
            raise DomainError("EDIT_CONFLICT", "Page changed during translation")
        return updated

    def _page(self, page: Page, result: dict):
        opts = self.job.options
        if opts.region_id:
            return self._region(page)
        if opts.mark_id:
            return self._mark(page)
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
            if opts.traditional:
                self.memory.observe(page)
            return {"state": "accepted", "candidate_id": page.active_page_final}
        if not page.script or page.language_stale or opts.replan:
            if not opts.traditional:
                self._prepare_host()
            key, transcript = self._recognize(page)
            self.journal.checkpoint(self.job)
            result.update(transcript=key, items=len(transcript.items))
            evidence = self.job.source_checks.get(page.id, {})
            if evidence.get("recovered"):
                result["recovered"] = evidence["recovered"]
            if not transcript.items:
                if evidence.get("blank") and not page.script:
                    return {"state": "auto_blank", "page_revision": page.revision}
                return {"state": "needs_review", "issues": ["confirm_no_text"]}
            page = self._translate(page, transcript, previous)
            self.job.page_revisions[page.id] = page.revision
            self.journal.save(self.job)
        if opts.until == "translate":
            return {"state": "scripted", "script_hash": page.script_hash}
        if opts.traditional:
            from .traditional import render_traditional

            conflicts = self.memory.observe(page) if opts.traditional.workflow != "manual" else ()
            return render_traditional(self, page, conflicts)
        return render_page(self, page)

    def execute(self) -> dict:
        from .vision_models import reset_devices, device_snapshot

        reset_devices()
        job = self.job
        try:
            for key in job.pages:
                self.journal.checkpoint(job)
                if key in job.results:
                    if job.options.traditional and job.options.traditional.workflow != "manual":
                        self.memory.observe(self.project.page(key))
                    continue
                page = self.project.page(key)
                job.page_revisions.setdefault(key, page.revision)
                job.page_id = key
                job.stage = "page"
                self.journal.save(job)
                result = {}
                try:
                    if job.page_revisions[key] != page.revision:
                        raise DomainError("EDIT_CONFLICT", "Page edited during the interruption")
                    result.update(self._page(page, result))
                except DomainError as exc:
                    if exc.code not in _REVIEW_ERRORS:
                        raise
                    result.update(state="needs_review", issues=[exc.code])
                    if item_id := exc.details.get("item_id"):
                        result["item_id"] = item_id
                    if job.diagnostic:
                        result["diagnostic"] = job.diagnostic.model_dump(exclude_none=True)
                        job.diagnostic = None
                job.devices.update(device_snapshot())
                job.page_revisions.pop(key, None)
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
                "HOST_CONNECT": "paused",
                "HOST_REJECTED": "paused",
                "BUDGET_EXHAUSTED": "paused",
                "RATE_LIMITED": "paused",
                "CANCELLED": "cancelled",
                "PAUSED": "paused",
                "TERMINATED": "terminated",
            }.get(job.error, "failed")
        except Exception:
            job.status, job.error = "failed", "PIPELINE_ERROR"
            self.journal.save(job)
            raise
        self.journal.save(job)
        if job.error:
            raise DomainError(job.error, "Review the job before resuming", details=job.summary())
        return {**job.summary(), "results": job.results}
