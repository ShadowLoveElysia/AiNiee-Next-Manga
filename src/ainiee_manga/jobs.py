"""Durable translation attempts. Never hold a database transaction across a provider call."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

from pydantic import Field, PrivateAttr

from . import ocr_recheck as recheck
from .errors import DomainError
from .models import FailureInfo, Digest, Id, JobState, JobSummary, Model, Nonempty, LetteringOptions
from .planning import Transcript
from .language import LanguagePlan, usage
from .storage import encode, identifier, now

if TYPE_CHECKING:
    from .store import ProjectStore

FINISHED = {"completed", "needs_review"}
UNRESOLVED = ("submitting", "unknown")
_REQUESTS = {1: "CANCELLED", 2: "PAUSED", 3: "TERMINATED"}


def _request(conn, job_id):
    return conn.execute("SELECT cancelled FROM jobs WHERE id=?", (job_id,)).fetchone()[0]


def _check_control(conn, job_id):
    request = _request(conn, job_id)
    if request:
        raise DomainError(_REQUESTS[request], "Job interrupted at a checkpoint")


class Traditional(Model):
    lettering: LetteringOptions | None = Field(default=None, exclude_if=lambda x: x is None)
    ocr: Literal["rapidocr", "hayai", "cloud_ocr", "vision"] = "rapidocr"
    direction: Literal["auto", "horizontal", "vertical"] = "auto"
    workflow: Literal["manual", "smart", "auto"] = Field(default="manual", exclude_if=lambda x: x == "manual")
    auto_repair: bool = Field(default=True, strict=True)
    visual_check: bool = Field(default=False, strict=True, exclude_if=lambda v: not v)
    shorten: bool = Field(default=False, strict=True, exclude_if=lambda v: not v)

    @property
    def sends_images(self):
        return self.ocr in {"cloud_ocr", "vision"}


class Options(Model):
    ocr_recheck: recheck.RecheckPlan | None = Field(default=None, exclude_if=lambda v: v is None)
    recheck_target: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    language: LanguagePlan | None = Field(default=None, exclude_if=lambda v: v is None)
    region_id: Id | None = Field(default=None, exclude_if=lambda v: v is None)
    region_revision: int | None = Field(default=None, exclude_if=lambda v: v is None)
    mark_id: Id | None = Field(default=None, exclude_if=lambda v: v is None)
    mark_revision: int | None = Field(default=None, exclude_if=lambda v: v is None)
    local_model: Literal["hymt-q4", "hymt-q6", "index-q4", "index-q6"] | None = Field(
        default=None, exclude_if=lambda x: x is None
    )
    traditional: Traditional | None = Field(default=None, exclude_if=lambda x: x is None)
    visual_target: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    recognition_target: Digest | None = Field(default=None, exclude_if=lambda x: x is None)
    local_only: bool = Field(default=False, exclude_if=lambda x: not x)
    vision_model: Nonempty
    until: Literal["recognize", "translate", "review"] = "review"
    volume_index: int = Field(ge=1, le=1000000)
    max_calls: int = Field(ge=1, le=100000)
    retries: int = Field(ge=0, le=3, default=1)
    accept_passed: bool = False
    replan: bool = False
    redraw: bool = False
    mask_id: Id | None = None
    strip_height: int | None = Field(default=None, ge=512, le=16384)


class Attempt(Model):
    input_tokens: int | None = None
    output_tokens: int | None = None
    seq: int
    page_id: Id
    stage: str
    status: Literal["submitting", "done", "unknown", "skipped", "retry_authorized", "error"]
    error: str | None
    started: str
    finished: str | None
    fingerprint: Digest


class JobDetails(JobSummary):
    usage: dict[str, dict] = Field(default_factory=dict)
    region_text: str | None = Field(default=None, exclude_if=lambda v: v is None)
    options: Options
    results: dict[Id, dict]
    attempts: list[Attempt]
    reports: list[dict]
    cancel_requested: bool
    pause_requested: bool = False
    terminate_requested: bool = False


class Cancellation(Model):
    id: Id
    cancel_requested: bool


class Job(Model):
    _recheck_grant: str | None = PrivateAttr(default=None)
    delivery_error: str | None = Field(default=None, exclude_if=lambda v: v is None)
    source_checks: dict[Id, dict] = Field(default_factory=dict, exclude_if=lambda v: not v)
    page_revisions: dict[Id, int] = Field(default_factory=dict, exclude_if=lambda v: not v)
    diagnostic: FailureInfo | None = Field(default=None, exclude_if=lambda v: v is None)
    devices: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    generated_memory: bool = Field(default=False, exclude_if=lambda x: not x)
    story: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    advice_rules: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    review_rules: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    text_rules: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    reviewed: Transcript | None = Field(default=None, exclude_if=lambda x: x is None)
    id: Id
    options: Options
    pages: list[Id]
    status: JobState
    stage: str = "start"
    page_id: Id | None = None
    calls: int = 0
    error: str | None = None
    updated_at: str
    results: dict[Id, dict] = Field(default_factory=dict)

    def summary(self):
        return {
            **({"delivery_error": self.delivery_error} if self.delivery_error else {}),
            **(
                {"workflow": self.options.traditional.workflow}
                if self.options.traditional and self.options.traditional.workflow != "manual"
                else {}
            ),
            **({"diagnostic": self.diagnostic.model_dump(exclude_none=True)} if self.diagnostic else {}),
            **({"devices": self.devices} if self.devices else {}),
            "id": self.id,
            "status": self.status,
            "page_id": self.page_id,
            "stage": self.stage,
            "calls": self.calls,
            "max_calls": self.options.max_calls,
            "error": self.error,
            "total": len(self.pages),
            "finished": len(self.results),
            "updated_at": self.updated_at,
        }


def summaries(conn) -> list[dict]:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone():
        return []
    return [
        json.loads(row[0])
        for row in conn.execute("""SELECT summary FROM (SELECT summary, updated, rowid AS seq FROM jobs
            ORDER BY CASE WHEN json_extract(summary, '$.status') IN ('running','outcome_unknown') THEN 0
                          WHEN json_extract(summary, '$.status') = 'paused' THEN 1 ELSE 2 END,
                     updated DESC, rowid DESC LIMIT 50) ORDER BY updated DESC, seq DESC""")
    ]


@contextmanager
def exclusive(project: ProjectStore):
    """A process lock is released on crashes, unlike an in-database 'running' flag."""
    lock = project.root / ".pipeline.lock"
    if lock.is_symlink() or lock.is_junction():
        raise DomainError("UNSAFE_PATH", "Expected a regular lock file", 422)
    with lock.open("a+b") as handle:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise DomainError("PROJECT_BUSY", "Another pipeline is processing this project") from None
        yield


class Journal:
    def __init__(self, project: ProjectStore):
        self.project = project

    def initialize(self):
        with self.project.connect(write=True) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, body TEXT NOT NULL, summary TEXT NOT NULL, updated TEXT NOT NULL,
                cancelled INTEGER NOT NULL DEFAULT 0)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS attempts (
                seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                page_id TEXT NOT NULL, stage TEXT NOT NULL, fingerprint TEXT NOT NULL,
                status TEXT NOT NULL, error TEXT, result TEXT, started TEXT NOT NULL, finished TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS reports (
                job_id TEXT NOT NULL REFERENCES jobs(id),page_id TEXT NOT NULL,round INTEGER NOT NULL,
                body TEXT NOT NULL, PRIMARY KEY(job_id,page_id,round))""")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS stage_cache ON attempts(page_id,stage,fingerprint,status)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS by_job ON attempts(job_id,seq)")

    @staticmethod
    def _read(conn, job_id: str) -> Job:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone():
            row = conn.execute("SELECT body FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row:
                return Job.model_validate_json(row[0])
        raise DomainError("JOB_NOT_FOUND", "No such job in this project", 404)

    def get(self, job_id: str) -> Job:
        with self.project.connect() as conn:
            return self._read(conn, job_id)

    def interrupted(self, job):
        """Inspect an abandoned automatic job only while holding the project lock."""
        mode = job.options.traditional
        if job.status != "running" or (not job.options.language and (not mode or mode.workflow == "manual")):
            return job
        with self.project.connect() as conn:
            pending = conn.execute(
                "SELECT 1 FROM attempts WHERE job_id=? AND status IN (?,?) LIMIT 1",
                (job.id, *UNRESOLVED),
            ).fetchone()
            control = _request(conn, job.id)
        if pending:
            job.status, job.error = "outcome_unknown", "OUTCOME_UNKNOWN"
        elif control:
            job.error = _REQUESTS[control]
            job.status = job.error.lower()
        else:
            job.status, job.error = "paused", "PAUSED"
        return job

    def details(self, job_id: str) -> dict:
        with self.project.connect() as conn:
            job = self._read(conn, job_id)
            attempts = [
                dict(row)
                for row in conn.execute(
                    """SELECT seq,page_id,stage,status,error,started,finished,fingerprint,
                   COALESCE(json_extract(result,'$.metrics.input_tokens'),json_extract(result,'$.input_tokens')) AS input_tokens,
                   COALESCE(json_extract(result,'$.metrics.output_tokens'),json_extract(result,'$.output_tokens')) AS output_tokens
                   FROM attempts WHERE job_id=? ORDER BY seq""",
                    (job_id,),
                )
            ]
            region_text = None
            if (
                job.options.region_id
                and job.status == "completed"
                and job.results.get(job.page_id, {}).get("state") == "region"
            ):
                row = conn.execute(
                    "SELECT result FROM attempts WHERE job_id=? AND page_id=? AND stage='translate' AND status='done' ORDER BY seq DESC LIMIT 1",
                    (job_id, job.page_id),
                ).fetchone()
                if row:
                    region_text = json.loads(row[0])["items"][0]["target_text"]
            cancelled = _request(conn, job_id)
            reports = [
                json.loads(row[0])
                for row in conn.execute("SELECT body FROM reports WHERE job_id=? ORDER BY rowid", (job_id,))
            ]
        if job.status == "running" and (
            job.options.language or (job.options.traditional and job.options.traditional.workflow != "manual")
        ):
            try:
                with exclusive(self.project):
                    job = self.interrupted(self.get(job_id))
            except DomainError as exc:
                if exc.code != "PROJECT_BUSY":
                    raise
        return {
            **job.summary(),
            "options": job.options.model_dump(),
            "results": job.results,
            "reports": reports,
            "attempts": attempts,
            "usage": usage(attempts, job.options.language),
            "region_text": region_text,
            "cancel_requested": cancelled == 1 and job.status == "running",
            "pause_requested": cancelled == 2 and job.status == "running",
            "terminate_requested": cancelled == 3 and job.status in {"running", "outcome_unknown"},
        }

    def report(self, job: Job, round_index: int, data: dict):
        body = {"page_id": job.page_id, "round": round_index, **data}
        with self.project.connect(write=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO reports VALUES (?,?,?,?)",
                (job.id, job.page_id, round_index, encode(body)),
            )

    def transcript(self, job_id: str, page_id: str):
        job = self.get(job_id)
        fingerprint = job.results.get(page_id, {}).get("transcript")
        if fingerprint:
            data = self.cached(page_id, "recognize", fingerprint)
            if data is not None:
                return data
        with self.project.connect() as conn:
            row = conn.execute(
                "SELECT result FROM attempts WHERE job_id=? AND page_id=? AND stage='recognize' AND status='done' ORDER BY seq DESC LIMIT 1",
                (job.id, page_id),
            ).fetchone()
        if row:
            return json.loads(row[0])
        raise DomainError("TRANSCRIPT_NOT_FOUND", "No completed recognition in this job for this page", 404)

    def _save(self, conn, job: Job):
        job.updated_at = now()
        summary = job.summary()
        conn.execute(
            """INSERT INTO jobs(id,body,summary,updated) VALUES (?,?,?,?)
                     ON CONFLICT(id) DO UPDATE SET body=excluded.body,summary=excluded.summary,updated=excluded.updated""",
            (job.id, job.model_dump_json(), encode(summary), job.updated_at),
        )
        pid = self.project.project_id
        self.project.emit(conn, pid, "job.changed", pid, summary)

    def save(self, job: Job):
        with self.project.connect(write=True) as conn:
            # Serialize finalization with control requests that arrived after the last checkpoint.
            if job.status not in {"running", "outcome_unknown"}:
                request = _request(conn, job.id)
                if request:
                    job.error = _REQUESTS[request]
                    job.status = job.error.lower()
            self._save(conn, job)

    def start(
        self, options: Options, pages: list[str], *, reviewed: Transcript | None = None, page_revisions=None
    ) -> Job:
        self.initialize()
        if not pages:
            raise DomainError("PROJECT_EMPTY", "No pages selected", 422)
        job = Job(
            id=identifier("job"),
            options=options,
            pages=pages,
            status="running",
            updated_at=now(),
            reviewed=reviewed,
            page_revisions=page_revisions or {},
        )
        with self.project.connect(write=True) as conn:
            pending = conn.execute(
                "SELECT job_id FROM attempts WHERE status IN (?,?) LIMIT 1", UNRESOLVED
            ).fetchone()
            if pending:
                raise DomainError(
                    "OUTCOME_UNKNOWN",
                    "Resolve the prior job before starting another",
                    details={"job_id": pending[0]},
                )
            self._save(conn, job)
        return job

    def skip_unknown(self, job_id: str) -> Job:
        """Close an uncertain attempt without submitting a replacement, under the caller's project lock."""
        with self.project.connect(write=True) as conn:
            job = self._read(conn, job_id)
            pending = conn.execute(
                "SELECT page_id FROM attempts WHERE job_id=? AND status IN (?,?)",
                (job.id, *UNRESOLVED),
            ).fetchall()
            if not pending:
                raise DomainError("NO_PENDING_ATTEMPT", "This job has no unresolved request")
            for row in pending:
                job.results[row[0]] = {"state": "needs_review", "issues": ["outcome_unknown_skipped"]}
            conn.execute(
                "UPDATE attempts SET status='skipped',finished=? WHERE job_id=? AND status IN (?,?)",
                (now(), job.id, *UNRESOLVED),
            )
            job.error = None
            job.status = "needs_review" if len(job.results) == len(job.pages) else "paused"
            if _request(conn, job_id) == 3:
                job.status, job.error = "terminated", "TERMINATED"
            self._save(conn, job)
        return job

    def resume(self, job_id: str, *, retry_unknown=False, max_calls=None, recheck_target=None) -> Job:
        with self.project.connect(write=True) as conn:
            job = self._read(conn, job_id)
            if recheck_target != job.options.recheck_target or bool(job.options.ocr_recheck) != bool(recheck_target):
                raise DomainError("RECHECK_CHANGED", "Reconfirm the OCR preflight before resuming")
            job._recheck_grant = recheck_target
            if job.status in FINISHED or job.status == "terminated" or _request(conn, job_id) == 3:
                raise DomainError("JOB_FINISHED", "This job cannot be resumed")
            if max_calls is not None:
                if max_calls <= job.options.max_calls:
                    raise DomainError("BUDGET_INVALID", "A new call limit must increase the prior limit", 422)
                job.options = Options.model_validate({**job.options.model_dump(), "max_calls": max_calls})
            pending = conn.execute(
                "SELECT job_id FROM attempts WHERE status IN (?,?) LIMIT 1", UNRESOLVED
            ).fetchone()
            if pending and (pending[0] != job.id or not retry_unknown):
                raise DomainError(
                    "OUTCOME_UNKNOWN",
                    "Check prior billing before explicitly authorizing a retry",
                    details={"job_id": pending[0]},
                )
            conn.execute(
                """UPDATE attempts SET status='retry_authorized',finished=?
                            WHERE job_id=? AND status IN (?,?)""",
                (now(), job.id, *UNRESOLVED),
            )
            conn.execute("UPDATE jobs SET cancelled=0 WHERE id=?", (job.id,))
            job.status, job.error, job.diagnostic = "running", None, None
            self._save(conn, job)
        return job

    def cancel(self, job_id: str):
        self.control(job_id, "cancel")

    def control(self, job_id: str, action: Literal["cancel", "pause", "terminate"]):
        request = {"cancel": 1, "pause": 2, "terminate": 3}[action]
        with self.project.connect(write=True) as conn:
            job = self._read(conn, job_id)
            if action == "terminate" and job.status in {"paused", "cancelled", "failed"}:
                pending = conn.execute(
                    "SELECT 1 FROM attempts WHERE job_id=? AND status IN (?,?) LIMIT 1", (job_id, *UNRESOLVED)
                ).fetchone()
                if pending:
                    raise DomainError("OUTCOME_UNKNOWN", "Resolve the outstanding receipt first")
                job.status, job.error = "terminated", "TERMINATED"
                self._save(conn, job)
                return
            if job.status != "running":
                raise DomainError("JOB_INACTIVE", "This job is not running")
            prior = _request(conn, job_id)
            if prior == request:
                return
            if prior and prior != request and request != 3:
                raise DomainError("JOB_INACTIVE", "A stop request is already pending")
            conn.execute("UPDATE jobs SET cancelled=? WHERE id=?", (request, job_id))
            pid = self.project.project_id
            self.project.emit(conn, pid, "job.changed", pid, {**job.summary(), action + "_requested": True})

    def checkpoint(self, job: Job):
        with self.project.connect() as conn:
            _check_control(conn, job.id)

    def cached(self, page_id: str, stage: str, fingerprint: str) -> dict | None:
        with self.project.connect() as conn:
            row = conn.execute(
                """SELECT result FROM attempts WHERE page_id=? AND stage=?
                               AND fingerprint=? AND status='done' ORDER BY seq DESC LIMIT 1""",
                (page_id, stage, fingerprint),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def recognized(self, job_id, page_id, fingerprint):
        with self.project.connect() as conn:
            row = conn.execute(
                "SELECT result FROM attempts WHERE job_id=? AND page_id=? AND stage='recognize' AND fingerprint=? AND status='done' ORDER BY seq DESC LIMIT 1",
                (job_id, page_id, fingerprint),
            ).fetchone()
        return Transcript.model_validate_json(row[0]) if row else None

    def save_local_ocr(self, job: Job, fingerprint: str, result: dict):
        # Local work has no ambiguous billing window and consumes no provider calls.
        stamp = now()
        with self.project.connect(write=True) as conn:
            review = job.source_checks.get(job.page_id, {}).get("ocr_review")
            if review and review.get("project_id"):
                page = self.project._page(conn, job.page_id)
                if (
                    page.revision != review["revision"] or page.source.content_hash != review["source_hash"]
                    or review["project_id"] != self.project.project_id or review["job_id"] != job.id
                    or review["fingerprint"] != fingerprint or review["page_id"] != job.page_id
                    or page.source.working_hash != review["working_hash"]
                ):
                    raise DomainError("EDIT_CONFLICT", "Page changed before saving recognition")
            conn.execute(
                """INSERT INTO attempts(job_id,page_id,stage,fingerprint,status,result,started,finished)
                   VALUES (?,?,'recognize',?,'done',?,?,?)""",
                (job.id, job.page_id, fingerprint, encode(result), stamp, stamp),
            )
            if review:
                self._save(conn, job)

    def begin(self, job: Job, stage: str, fingerprint: str) -> int:
        with self.project.connect(write=True) as conn:
            _check_control(conn, job.id)
            if stage == recheck.STAGE:
                saved = self._read(conn, job.id)
                if (saved.calls != job.calls or saved.options != job.options or saved.page_id != job.page_id
                        or job.status != "running" or saved.status != "running" or job.page_id not in job.pages):
                    raise DomainError("RECEIPT_CONFLICT", "Refresh the current attempt")
                pending = conn.execute(
                    "SELECT 1 FROM attempts WHERE status IN (?,?) LIMIT 1", UNRESOLVED
                ).fetchone()
                if pending:
                    raise DomainError("OUTCOME_UNKNOWN", "Resolve the previous attempt before rechecking")
                budget = recheck.allowance(conn, job)
                if not budget.remaining:
                    raise DomainError("BUDGET_EXHAUSTED", "No OCR allowance left")
                prior = conn.execute(
                    "SELECT status FROM attempts WHERE job_id=? AND page_id=? AND stage=? AND fingerprint=?",
                    (job.id, job.page_id, stage, fingerprint),
                ).fetchall()
                if any(row[0] in ("done", "skipped") for row in prior):
                    raise DomainError("RECEIPT_CONFLICT", "Review the previous OCR attempt")
                counts = job.source_checks.get(job.page_id, {}).get("ocr_review", {}).get("counts")
                if counts is None or job.page_id in job.results:
                    raise DomainError("RECEIPT_CONFLICT", "No pending local review for this page")
                counts.update(review_requests=budget.requests + 1, review_retries=budget.retries + bool(prior))
            if job.calls >= job.options.max_calls:
                raise DomainError("BUDGET_EXHAUSTED", "Stage call budget reached")
            job.calls += 1
            job.stage = stage
            row = conn.execute(
                """INSERT INTO attempts(job_id,page_id,stage,fingerprint,status,started)
                         VALUES (?,?,?,?,'submitting',?)""",
                (job.id, job.page_id, stage, fingerprint, now()),
            )
            self._save(conn, job)
            return row.lastrowid

    def finish(self, seq: int, *, result: dict | None = None, error: str | None = None):
        state = "done" if error is None else "unknown" if error == "OUTCOME_UNKNOWN" else "error"
        with self.project.connect(write=True) as conn:
            row = conn.execute(
                """UPDATE attempts SET status=?,result=?,error=?,finished=?
                          WHERE seq=? AND status='submitting'""",
                (state, encode(result) if result is not None else None, error, now(), seq),
            )
            if row.rowcount != 1:
                raise DomainError("RECEIPT_CONFLICT", "Attempt already closed")
