"""Ordered page planning with durable per-call receipts and explicit review decisions."""

from collections.abc import Callable
from pathlib import Path
from time import sleep

from .assets import verified_blob, verify_page_source
from .autocheck import OCR_ERRORS, VolumeMemory, discard_duplicate_marks, verify_source
from .errors import DomainError
from .host import HostTranslator
from .language_session import LanguageSession, commit
from .language import saved_transcript, REUSE_ONLY
from .jobs import Job, Journal
from .models import FailureInfo, Page, PageScript, Line, SetScript
from .planning import (
    Transcript,
    bind_observations,
    checked_translation,
    context_digest,
    context_stale,
    digest,
)
from .margins import separate, marked, pending_review
from .ocr_decisions import guard_refresh, review_page, unread_regions
from . import ocr_recheck
from .providers import VISION_VERSION, CloudProvider, VisionService, require_credentials, vision_service
from .rendering import render_page
from .store import ProjectStore

_REVIEW_ERRORS = {
    "SCRIPT_LOCK_CONFLICT",
    "TRANSCRIPT_NOT_FOUND",
    "TRANSCRIPT_INVALID",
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


def _translation_history(previous):
    """Filter provider context without altering the history used to verify the script."""
    history = []
    for page in previous:
        items = [item for item in page.items if not item.is_mark and not item.keep_original]
        history.append(page.model_copy(update={
            "items": items,
            "page_summary": page.page_summary if len(items) == len(page.items) else "",
        }))
    return history


class Pipeline:
    def __init__(
        self,
        project: ProjectStore,
        job: Job,
        host_root: Path | None,
        timeout: float,
        *,
        service: VisionService | None = None,
        visual_service: VisionService | None = None,
    ):
        self.project = project
        self.journal = Journal(project)
        self.job = job
        self.metadata = project.metadata()
        self.memory = VolumeMemory()
        self.recheck_probe = None
        self.provider = None
        mode = job.options.traditional
        if not mode:
            if job.options.recognition_target and (
                not service or digest([service.url, service.model]) != job.options.recognition_target
            ):
                raise DomainError("PROVIDER_ENDPOINT_INVALID", "Recognition target mismatch", 422)
            self.provider = CloudProvider(job.options.vision_model, timeout=timeout, service=service)
        elif mode.sends_images or (job.options.language and job.options.language.ocr_fallback):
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
        self.lang = LanguageSession(self)
        self.visual = self.provider
        if job.options.visual_target:
            if (
                not visual_service
                or digest([visual_service.url, visual_service.model]) != job.options.visual_target
            ):
                raise DomainError("PROVIDER_ENDPOINT_INVALID", "Visual review preset changed", 422)
            self.visual = CloudProvider(visual_service.model, timeout=timeout, service=visual_service)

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
                self.host_root,
                volume_index=self.job.options.volume_index,
                timeout=self.timeout,
                **({"language": self.job.options.language} if self.job.options.language else {}),
            )
            mode = self.job.options.traditional
            if mode and mode.lettering and mode.lettering.punctuation == "compact":
                self.host.compact_dialogue = True
            self.rules = self.host.describe(self.metadata)
            if self.job.text_rules and self.job.text_rules != self.rules:
                raise DomainError("HOST_RULES_CHANGED", "Translation settings changed")
            self.job.text_rules = self.rules

    def call(self, stage: str, fingerprint: str, send: Callable[[], dict]) -> dict:
        """Only definite rejections get an automatic retry. An interrupted submission remains unresolved."""
        self.journal.checkpoint(self.job)
        if stage == ocr_recheck.STAGE:
            fingerprint = ocr_recheck.request_key(self.job, fingerprint)
        cached = self.journal.cached(self.job.page_id, stage, fingerprint)
        if cached is not None:
            return cached
        if self.job.options.local_only:
            raise DomainError("CLOUD_DISABLED", "Local-only job", 403)
        if not self.job.options.traditional:
            opts = self.job.options
            require_credentials(
                vision=(stage == "recognize" and not opts.recognition_target)
                or (stage == "proofread" and not (opts.visual_target or opts.recognition_target)),
                edit=stage == "render",
            )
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
        key, transcript = self._read_source(page)
        if self.job.options.ocr_recheck:
            report = ocr_recheck.preflight(self, page, transcript, key)
            self.job.source_checks.setdefault(page.id, {})["ocr_preflight"] = report
        return key, transcript

    def _read_source(self, page: Page) -> tuple[str, Transcript]:
        plan = self.job.options.language
        review = self.job.source_checks.get(page.id, {}).get("ocr_review", {}) if self.job.page_id else {}
        if review.get("project_id"):
            from .language import recognition_receipt

            # A checkpoint is already a completed decode. Reusing it as a new OCR attempt would
            # sever the binding to its original per-crop request IDs after a restart.
            with self.project.connect() as conn:
                receipt = recognition_receipt(conn, page)
            if (
                not receipt or receipt[:2] != (self.job.id, review.get("fingerprint"))
                or page.revision != review.get("revision")
                or self.metadata.id != review.get("project_id") or page.id != review.get("page_id")
                or page.source.working_hash != review.get("working_hash")
                or self.metadata.source_language != review.get("language")
            ):
                raise DomainError("EDIT_CONFLICT", "This OCR checkpoint is no longer current")
            verify_page_source(self.project, page)
            return receipt[1], receipt[2]
        if self.job.page_id and not page.script and (
            self.job.reviewed or self.job.options.replan or (plan and plan.refresh_ocr)
        ):
            guard_refresh(self.project, page)
        if not self.job.reviewed and not self.job.options.replan and not (plan and plan.refresh_ocr):
            saved = saved_transcript(self.project, page)
            if saved is not None:
                key = digest(["reuse", saved.model_dump()])
                if self.job.page_id:
                    verify_page_source(self.project, page)
                    self.journal.save_local_ocr(self.job, key, saved.model_dump())
                return key, saved
            if self.lang.stage in REUSE_ONLY:
                raise DomainError("TRANSCRIPT_NOT_FOUND", "OCR required", 422)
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
                self.job.id
                if self.job.options.replan or (self.lang.plan and self.lang.plan.refresh_ocr)
                else None,
            ]
        )

        def recognize():
            data = verified_blob(self.project.root, page.source.working_hash).read_bytes()
            observed = self.provider.recognize(data, page.size, self.metadata.source_language)
            verify_page_source(self.project, page)
            return bind_observations(page, observed).model_dump()

        result = self.call("recognize", key, recognize)
        return key, Transcript.model_validate(result)

    def _read_crop(self, image):
        from hashlib import sha256

        from .rendering import _png

        raw = _png(image)
        fallback = bool(self.lang.plan and self.lang.plan.ocr_fallback)
        fingerprint = digest(
            [
                "crop-fallback-v1" if fallback else "crop-v1",
                self.job.options.recognition_target,
                sha256(raw).hexdigest(),
                self.job.id
                if self.job.options.replan or (self.lang.plan and self.lang.plan.refresh_ocr)
                else None,
            ]
        )
        def transcribe():
            if fallback:
                return {"text": self.provider.transcribe_crop(raw, allow_unreadable=True)}
            return {"text": self.provider.transcribe_crop(raw)}
        data = self.call("ocr_crop", fingerprint, transcribe)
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
                "local-ocr-v4",
                page.source.content_hash,
                self.job.id,
                page.id,
                page.source.working_hash,
                page.revision,
                self.metadata.source_language,
                mode.ocr,
                recognition_revision(mode.ocr, edge=edge),
                mode.auto_repair,
                bool(self.lang.plan and self.lang.plan.ocr_fallback),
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

            def checkpoint():
                self.journal.checkpoint(self.job)

            with working(self.project, page.source) as image:
                evidence = {}
                from .ocr_crosscheck import CrossCheck

                cross = CrossCheck(self.metadata.source_language, checkpoint) if mode.ocr == "hayai" else None
                observed = local_ocr.recognize(
                    image,
                    self.metadata.source_language,
                    checkpoint,
                    detect_blocks=self.job.options.traditional.ocr == "hayai",
                    edge=edge,
                    review=crosscheck and mode.ocr == "hayai",
                    supplement=not mode.sends_images,
                    evidence=evidence,
                    cross=cross,
                    review_crop=self._read_crop if self.lang.plan and self.lang.plan.ocr_fallback else None,
                    read_crop={"hayai": hayai.read_crop, "cloud_ocr": self._read_crop}.get(
                        self.job.options.traditional.ocr
                    ),
                )
                if mode.ocr == "hayai" and mode.auto_repair and observed.items:
                    from . import highres, source_review
                    from .quantities import review_observations

                    if source_review.japanese(self.metadata.source_language):
                        observed = source_review.recover_corners(
                            image, observed, highres.detect(image, checkpoint), checkpoint
                        )
                        observed = review_observations(image, observed, checkpoint)
                if crosscheck:
                    if not page.script:
                        observed = discard_duplicate_marks(observed)
                    count = len(observed.items)
                    try:
                        observed, blank = verify_source(
                            image,
                            self.metadata.source_language,
                            observed,
                            checkpoint,
                            mode.ocr,
                            cross=cross,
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
            if evidence:
                from .ocr_candidates import bind_reviews

                bind_reviews(page, transcript, evidence, self.metadata.source_language, self.job.id, key)
                self.job.source_checks.setdefault(page.id, {})["ocr_review"] = evidence
        self.job.devices.update(device_snapshot())
        verify_page_source(self.project, page)
        self.journal.save_local_ocr(self.job, key, transcript.model_dump())
        return key, transcript

    def _single_text(self, page, transcript):
        previous = self.project.previous(page.id)
        history = _translation_history(previous)
        self.lang.context(page, transcript)
        key = digest(
            [
                "single-text",
                self.job.id,
                page.id,
                page.revision,
                transcript.model_dump(),
                self.rules,
                context_digest(previous),
                self.lang.refs,
            ]
        )
        result = self.call(
            "translate",
            key,
            lambda: self.host.translate(self.metadata, transcript, history, self.rules).model_dump(),
        )
        returned = checked_translation(
            page, transcript, PageScript.model_validate(result), self.rules, previous
        )
        self.journal.checkpoint(self.job)
        if self.lang.plan:
            self.lang.audit(returned)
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
        verify_page_source(self.project, page)
        return {"state": "region", "item_id": opts.region_id, **self.lang.audit_result}

    def _mark(self, page):
        opts = self.job.options
        if not page.script or page.language_stale or page.revision != opts.mark_revision:
            raise DomainError("EDIT_CONFLICT", "Refresh this page")
        item = next((i for i in page.script.items if i.item_id == opts.mark_id), None)
        if not item or item.locked or item.keep_original or not marked(item, (page.size.width, page.size.height)):
            raise DomainError("SCRIPT_LOCK_CONFLICT", "Select an unlocked margin label")
        if any(entry.item_id == item.item_id for entry in review_page(self.project, page.id).items):
            raise DomainError("SCRIPT_LOCK_CONFLICT", "Review this reading before translating")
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
        verify_page_source(self.project, page)
        self.project.edit(
            page.project_id,
            SetScript(script=script, expected_revision=page.revision, client_edit_id="mark_" + key),
            "script",
            page.id,
        )
        return {"state": "scripted", "item_id": item.item_id, **self.lang.audit_result}

    def _translate(self, page, transcript, previous, *, paired=None, propose=False):
        complete = transcript
        transcript, kept = separate(
            page, transcript,
            confirmed=not propose and not paired and (self.lang.stage == "translate" or not page.script),
        )
        plan = self.job.options.language
        prior = {it.item_id: it for it in page.script.items} if page.script else {}
        selected = set(plan.affected) if plan else set()
        if self.lang.stage == "fix":
            self.lang.context(page, complete)
            conflicts = self.lang.audit(page.script)["conflicts"]
            errors = {it["item_id"] for it in conflicts if not it["locked"]}
            selected = errors & selected if selected else errors
            if not selected:
                return page
        if selected and not selected.issubset(prior):
            raise DomainError("EDIT_CONFLICT", "Unknown selected item")
        for line in transcript.items:
            old = prior.get(line.item_id)
            if old and selected and line.item_id not in selected:
                kept[line.item_id] = old
        transcript = transcript.model_copy(
            update={"items": [i for i in transcript.items if i.item_id not in kept]}
        )
        history = _translation_history(previous)
        if transcript.items and not paired:
            self._prepare_host()
        self.lang.context(page, transcript)
        if self.job.options.local_model and transcript.items and plan:
            self.host.glossary = self.lang.advise("guide", [i.model_dump() for i in transcript.items])[
                "terms"
            ]
            self.host.references = self.lang.refs
        pending_memory = None
        if paired:
            script = paired
            rules = paired.rules_digest
        elif transcript.items:
            rules = self.rules
            key = digest(
                [
                    "host-v2",
                    transcript.model_dump(),
                    rules,
                    context_digest(previous),
                    self.metadata.target_language,
                    self.job.options.volume_index,
                    self.lang.refs,
                    self.job.story,
                ]
            )

            def send():
                response = self.host.translate(self.metadata, transcript, history, rules)
                return {
                    "script": response.model_dump(),
                    "memory": getattr(self.host, "memory", {}),
                    "metrics": getattr(self.host, "metrics", {}),
                }

            data = send() if self.job.options.local_model else self.call("translate", key, send)
            script = PageScript.model_validate(data["script"])
            if plan and plan.consistency and data.get("memory") and data["memory"] != self.job.story:
                pending_memory = data["memory"]
        else:
            rules = page.script.rules_digest if page.script else "0" * 64
            script = PageScript(
                page_id=page.id,
                source_sha256=page.source.content_hash,
                rules_digest=rules,
                items=list(kept.values()),
            )
        by_id = {it.item_id: it for it in script.items}
        if (
            not paired
            and transcript.items
            and (set(by_id) != {i.item_id for i in transcript.items} or len(by_id) != len(script.items))
        ):
            raise DomainError("HOST_ITEMS_INVALID", "Unexpected translation items")
        by_id.update(kept)
        if kept:
            # Verify host output against the exact metadata retained from the protected draft.
            complete = complete.model_copy(update={"items": [
                Line.model_validate(kept[i.item_id].model_dump(include=set(Line.model_fields)))
                if i.item_id in kept else i
                for i in complete.items
            ]})
        script = script.model_copy(update={"items": [by_id[i.item_id] for i in complete.items]})
        script = checked_translation(page, complete, script, rules, previous)
        mode = self.job.options.traditional
        for line in script.items:
            old = prior.get(line.item_id)
            if line.is_mark and line.item_id not in kept and not paired:
                # Only a confirmed mark with a verified translation can be lettered.
                line.mark_translated = True
            if old and old.layout:
                line.layout = old.layout
            if mode and mode.direction != "auto" and not line.layout and line.item_id not in kept:
                from .models import LayoutStyle

                line.layout = LayoutStyle(direction=mode.direction)
        if plan and plan.auto_review and not propose:
            script = self.lang.review(page, script)
        if (
            mode
            and mode.shorten
            and self.host
            and not page.script
            and transcript.items
            and not self.job.reviewed
            and not propose
        ):
            from .autocheck import shorten_dialogue

            compact = shorten_dialogue(self, page, script, transcript, history)
            if compact != script:
                changed = {i["item_id"] for i in self.lang.audit(compact)["conflicts"]}
                script = compact.model_copy(
                    update={
                        "items": [
                            a if a.item_id in changed else b
                            for a, b in zip(script.items, compact.items, strict=True)
                        ]
                    }
                )
        if propose:
            return script
        if plan:
            self.lang.audit(script)
        self.journal.checkpoint(self.job)
        saved = commit(self.project, page, script, self.job.id)
        if pending_memory:
            self.job.story = pending_memory
            self.job.generated_memory = True
        return saved

    @staticmethod
    def _script_binding(page):
        return digest([page.source.content_hash, page.source.working_hash, page.script_revision, page.script_hash])

    def _page(self, page: Page, result: dict):
        opts = self.job.options
        stage = self.lang.stage
        refresh = opts.replan or bool(opts.language and opts.language.refresh_ocr)
        if opts.region_id:
            return self._region(page)
        if opts.mark_id:
            return self._mark(page)
        if page.text_presence == "none_confirmed":
            return {"state": "no_text"}
        if stage == "extract":
            return self.lang.extract(page)
        if opts.until == "recognize":
            key, transcript = self._recognize(page)
            verify_page_source(self.project, page)
            prior = {it.item_id: it for it in page.script.items} if page.script else {}
            pending = [it.item_id for it in transcript.items if pending_review(prior.get(it.item_id, it))]
            pending.extend(unread_regions(self.project, page, pending_only=True))
            return {
                "state": "recognized" if transcript.items else "needs_review",
                **({"uncertain": pending, "issues": ["uncertain_ocr"]} if pending else {}),
                "transcript": key,
                "items": len(transcript.items),
            }
        previous = self.project.previous(page.id)
        if stage in {"review", "audit", "compare"}:
            return self.lang.inspect(page, previous)
        if stage == "render" and (not page.script or page.language_stale):
            raise DomainError("SCRIPT_NOT_FOUND", "Missing current script", 422)
        if (
            context_stale(page, previous)
            and not refresh
            and stage not in {"translate", "fix", "bilingual"}
        ):
            raise DomainError("CONTEXT_STALE", "Use --replan to review changed context")
        if page.active_page_final and not opts.redraw and not refresh and stage == "run":
            if opts.traditional:
                self.memory.observe(page)
            self.lang.observe(page)
            if page.script and any(pending_review(item) for item in page.script.items):
                return {
                    "state": "needs_review", "candidate_id": page.active_page_final, "issues": ["uncertain_ocr"]
                }
            return {"state": "accepted", "candidate_id": page.active_page_final}
        paired = None
        prepared = self.job.source_checks.get(page.id, {}).get("prepared")
        if prepared:
            if not page.script or prepared["binding"] != self._script_binding(page):
                raise DomainError("EDIT_CONFLICT", "The prepared script no longer matches this page")
            result.update(prepared["progress"])
            transcript = None
        elif stage == "bilingual":
            from .bilingual import recognize

            self.lang.context(page)
            key, transcript, paired, uncertain = recognize(self, page)
            result["uncertain"] = uncertain
        elif stage == "fix" and (not page.script or page.language_stale):
            raise DomainError("SCRIPT_NOT_FOUND", "No script to repair", 422)
        elif stage in {"translate", "fix"} or not page.script or page.language_stale or refresh:
            if not opts.traditional:
                self._prepare_host()
            key, transcript = self._recognize(page)
        else:
            transcript = None
        if transcript is not None:
            self.journal.checkpoint(self.job)
            result.update(transcript=key, items=len(transcript.items))
            evidence = self.job.source_checks.get(page.id, {})
            if evidence.get("recovered"):
                result["recovered"] = evidence["recovered"]
            gaps = unread_regions(self.project, page, pending_only=True)
            if gaps:
                result["uncertain"] = list(gaps)
            if not transcript.items:
                if gaps:
                    return {"state": "needs_review", "issues": ["uncertain_ocr"]}
                if evidence.get("blank") and not page.script and not evidence.get("ocr_review", {}).get("warnings"):
                    return {"state": "auto_blank", "page_revision": page.revision}
                return {"state": "needs_review", "issues": ["confirm_no_text"]}
            page = self._translate(page, transcript, previous, paired=paired)
            # Resume rendering from the committed script, even for an explicit OCR refresh.
            self.job.source_checks.setdefault(page.id, {})["prepared"] = {
                "binding": self._script_binding(page),
                "progress": dict(result),
            }
            self.job.page_revisions[page.id] = page.revision
            self.journal.save(self.job)
        elif opts.language and opts.traditional:
            self.lang.audit(page.script)
        if opts.until == "translate":
            outcome = {"state": "scripted", "script_hash": page.script_hash}
        elif opts.traditional:
            from .traditional import render_traditional

            outcome = render_traditional(self, page, self.memory.observe(page))
        else:
            outcome = render_page(self, page)
        pending = [it.item_id for it in page.script.items if pending_review(it)]
        if not transcript:
            pending.extend(unread_regions(self.project, page, pending_only=True))
        if pending:
            result["uncertain"] = list(dict.fromkeys([*result.get("uncertain", []), *pending]))
        if result.get("uncertain"):
            outcome.update(state="needs_review", qa_passed=False)
            issues = outcome.setdefault("issues", [])
            if "uncertain_ocr" not in issues:
                issues.append("uncertain_ocr")
        return self.lang.report(page, outcome)

    def execute(self) -> dict:
        from .vision_models import reset_devices, device_snapshot

        reset_devices()
        job = self.job
        try:
            for key in job.pages:
                self.journal.checkpoint(job)
                if key in job.results:
                    self.lang.observe(self.project.page(key))
                    if job.options.traditional and job.options.traditional.workflow != "manual":
                        self.memory.observe(self.project.page(key))
                    continue
                page = self.project.page(key)
                job.page_revisions.setdefault(key, page.revision)
                job.page_id = key
                job.stage = "page"
                self.journal.save(job)
                result = {}
                self.lang.audit_result = {}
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
                if report := job.source_checks.get(key, {}).get("ocr_preflight"):
                    result["ocr_preflight"] = report
                review = job.source_checks.get(key, {}).get("ocr_review")
                if review:
                    result["ocr_counts"] = review["counts"]
                    warnings = review.get("warnings")
                    if warnings:
                        result["issues"] = list(dict.fromkeys([*result.get("issues", []), *warnings]))
                        if result["state"] not in {"recognized", "accepted"}:
                            result.update(state="needs_review", qa_passed=False)
                job.devices.update(device_snapshot())
                job.page_revisions.pop(key, None)
                job.source_checks.get(key, {}).pop("prepared", None)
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
