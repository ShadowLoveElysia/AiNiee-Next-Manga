"""Task-scoped, non-transmitting preflight for unresolved local readings."""

import os
from collections.abc import Callable
from typing import Literal, NamedTuple

from pydantic import ConfigDict, Field, ValidationError, model_validator

from .errors import DomainError
from .models import Digest, Model, Nonempty
from .ocr_candidates import FIRST_PASS, Conflict, review_digest
from .planning import digest
from .vision_models import HIGHRES, model_enabled

STAGE = "ocr_recheck"


class _Reader(NamedTuple):
    model: str
    identity: str
    probe: Callable


_reader: _Reader | None = None


def configure(model, identity, probe):
    """The managed host supplies a pinned model identity and a probe with no image argument."""
    global _reader
    _reader = _Reader(model, digest(identity), probe)


def available():
    return bool(_reader and os.environ.get("AINIEE_MANGA_PRESET") == "highres" and model_enabled(HIGHRES))


def capability():
    if not available():
        return None
    return {"model": _reader.model, "max_per_page": FIRST_PASS, "preflight_only": True}


class RecheckPlan(Model):
    model_config = ConfigDict(frozen=True, strict=True)
    provider: Literal["local", "cloud"]
    scope: Literal["crop", "panel", "page"]
    model: Nonempty
    api: Nonempty | None = Field(default=None, exclude_if=lambda v: v is None)
    per_page: int = Field(strict=True, ge=0, le=FIRST_PASS)
    max_calls: int = Field(strict=True, ge=0, le=100000)

    @model_validator(mode="after")
    def preset_terms(self):
        if (self.provider == "cloud") != bool(self.api):
            raise ValueError("Only a cloud preflight needs an independent OCR preset")
        return self


class RecheckInput(Model):
    ocr_recheck: RecheckPlan | None = Field(default=None, exclude_if=lambda v: v is None)
    allow_recheck: bool = Field(default=False, strict=True, exclude=True)
    recheck_service: Digest | None = Field(default=None, exclude=True)


def authorize(request, *, mode, language, total, previous=None):
    """Never reconstruct a grant from job history or general image permissions."""
    try:
        inputs = RecheckInput.model_validate(
            {key: getattr(request, key) for key in RecheckInput.model_fields if hasattr(request, key)}
        )
    except ValidationError:
        raise DomainError("VALIDATION_ERROR", "Invalid OCR preflight parameters", 422) from None
    plan = inputs.ocr_recheck
    expected = previous.ocr_recheck if previous else None
    if previous and plan != expected:
        raise DomainError("RECHECK_CHANGED", "Confirm the original OCR preflight settings")
    if not plan:
        if inputs.allow_recheck or inputs.recheck_service:
            raise DomainError("VALIDATION_ERROR", "Unexpected OCR preflight authority", 422)
        return None, None
    if not inputs.allow_recheck or not available():
        raise DomainError("RECHECK_DISABLED", "HighRes and separate confirmation are required", 403)
    if (
        not mode
        or mode.sends_images
        or (language and language.stage not in {"run", "ocr"})
        or any(getattr(request, k, None) for k in ("reviewed", "region_id", "mark_id", "redraw", "queue"))
        or getattr(request, "action", "run") not in {"run", "replan"}
    ):
        raise DomainError("OPTIONS_REQUIRED", "Select one local OCR run for preflight", 422)
    if language and language.ocr_api and not language.ocr_fallback:
        raise DomainError("OPTIONS_REQUIRED", "Choose an independent OCR preflight preset", 422)
    if type(total) is not int or not 1 <= total <= 100000 or plan.max_calls > total:
        raise DomainError("BUDGET_INVALID", "Set the OCR limit within the job budget", 422)
    if plan.provider == "cloud":
        if not (request.allow_cloud and request.allow_images and inputs.recheck_service):
            raise DomainError("CLOUD_DISABLED", "Confirm cloud, images and a dedicated OCR preset", 403)
        service = inputs.recheck_service
    else:
        if inputs.recheck_service or plan.model != _reader.model:
            raise DomainError("RECHECK_CHANGED", "Use the pinned local reader and projector")
        service = _reader.identity
    target = _target(plan, service)
    if previous and previous.recheck_target != target:
        raise DomainError("RECHECK_CHANGED", "Restore the original OCR target")
    return plan, target


def _target(plan, service):
    return digest(["ocr-recheck-preflight-v1", plan.model_dump(), service])


def check_grant(job):
    if not (
        available()
        and job.options.ocr_recheck
        and job._recheck_grant
        and job._recheck_grant == job.options.recheck_target
    ):
        raise DomainError("RECHECK_DISABLED", "No current OCR preflight confirmation", 403)
    plan = job.options.ocr_recheck
    if plan.provider == "local" and _target(plan, _reader.identity) != job._recheck_grant:
        raise DomainError("RECHECK_CHANGED", "The configured local reader changed")


def request_key(job, fingerprint):
    check_grant(job)
    review = job.source_checks.get(job.page_id, {}).get("ocr_review", {})
    return digest([STAGE, job.id, job.page_id, job._recheck_grant, review.get("review_digest"), fingerprint])


class Budget(NamedTuple):
    remaining: int
    reserve: int
    requests: int
    retries: int


def allowance(conn, job, *, preview=False):
    """Retries, failures and unknown submissions all count. Keep one translation per pending page."""
    check_grant(job)
    plan = job.options.ocr_recheck
    total, page, distinct = conn.execute(
        """SELECT COUNT(*),COUNT(CASE WHEN page_id=? THEN 1 END),
                  COUNT(DISTINCT CASE WHEN page_id=? THEN fingerprint END)
           FROM attempts WHERE job_id=? AND stage=?""",
        (job.page_id, job.page_id, job.id, STAGE),
    ).fetchone()
    reserve = (
        0 if job.options.local_only or job.options.until == "recognize" else len(job.pages) - len(job.results)
    )
    planned = (
        sum(row.get("ocr_preflight", {}).get("planned", 0) for row in job.results.values()) if preview else 0
    )
    remaining = min(
        plan.per_page - page,
        plan.max_calls - total - planned,
        job.options.max_calls - job.calls - reserve - planned,
    )
    return Budget(max(0, remaining), reserve, page, page - distinct)


def _eligible(job, page, transcript, evidence, fingerprint, language):
    # A saved script or old recognition checkpoint is never a new grant to process that page.
    if page.script or not evidence.get("conflicts"):
        return []
    origin = dict(
        project_id=page.project_id,
        page_id=page.id,
        job_id=job.id,
        revision=page.revision,
        source_hash=page.source.content_hash,
        working_hash=page.source.working_hash,
        language=language,
        fingerprint=fingerprint,
    )
    if any(evidence.get(k) != v for k, v in origin.items()) or evidence.get("review_digest") != review_digest(
        origin, transcript, evidence
    ):
        raise DomainError("EDIT_CONFLICT", "Stale local recognition evidence")
    from .local_ocr import review_crop_allowed
    from .ocr_decisions import _valid_box

    lines = {line.item_id: line for line in transcript.items}
    scopes = []
    for raw in evidence["conflicts"]:
        entry = Conflict.model_validate(raw)
        line = lines.get(entry.item_id)
        if (
            not entry.selected
            or entry.missing
            or not entry.choices
            or not line
            or line._ocr_decision
            or line.approx_bbox != entry.bounds
            or entry.role == "sfx"
            or evidence.get("bindings", {}).get(entry.item_id, {}).get("local_only")
            or not _valid_box(entry.detection, page)
            or not any(c.source in {"hayai", "charspot", "rapidocr"} for c in entry.choices)
        ):
            continue
        x, y, right, bottom = entry.detection
        if not review_crop_allowed(entry.detection, page.size.width, page.size.height):
            continue
        scope = job.options.ocr_recheck.scope
        if scope == "panel":
            # This scope includes the crop, but never implicitly authorizes the page.
            scope = "crop"
            if entry.panel and _valid_box(entry.panel, page):
                a, b, c, d = entry.panel
                if (a, b, c, d) != (0, 0, page.size.width, page.size.height) and (
                    a <= x and b <= y and c >= right and d >= bottom
                ):
                    scope = "panel"
        scopes.append(scope)
    return scopes


def preflight(pipeline, page, transcript, fingerprint):
    job, journal = pipeline.job, pipeline.journal
    check_grant(job)
    journal.checkpoint(job)
    evidence = job.source_checks.get(page.id, {}).get("ocr_review", {})
    scopes = _eligible(job, page, transcript, evidence, fingerprint, pipeline.metadata.source_language)
    with pipeline.project.connect() as conn:
        budget = allowance(conn, job, preview=True)
    selected = scopes[: budget.remaining]
    report = {"eligible": len(scopes), "planned": len(selected), "translation_reserved": budget.reserve}
    if job.options.ocr_recheck.scope == "panel":
        report["crop_only"] = selected.count("crop")
    if not selected:
        return {**report, "status": "budget" if scopes else "no_candidates"}
    if job.options.ocr_recheck.provider == "cloud":
        return {**report, "status": "preset_checked"}
    if pipeline.recheck_probe is None:
        pipeline.recheck_probe = _reader.probe(lambda: journal.checkpoint(job))
    journal.checkpoint(job)
    if pipeline.project.page(page.id).revision != page.revision:
        raise DomainError("EDIT_CONFLICT", "The page changed during preflight")
    return {**report, **pipeline.recheck_probe}
