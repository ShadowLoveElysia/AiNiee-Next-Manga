"""Wire models are the source of truth for the implemented v1 contract."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_IMPORT_PAGES = 2000

Id = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,128}$")]
Revision = Annotated[int, Field(strict=True, ge=0, le=9007199254740991)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Text = Annotated[str, StringConstraints(min_length=1, max_length=16384, pattern=r"\S")]
Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Presentation = Literal["source", "traditional", "clean_plate_only", "page_final"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Error(Model):
    code: str
    message_key: str
    message_args: list[str | int] = Field(default_factory=list)
    message: str
    details: dict = Field(default_factory=dict)
    request_id: str


class Health(Model):
    version: str
    api_version: Literal["1"] = "1"
    instance_id: Id


class Capability(Model):
    status: Literal["ready", "unsupported", "disconnected"]
    reason_key: str | None = None


class Capabilities(Model):
    stages: dict[str, Capability]
    agent: dict[str, Capability]
    can_edit_languages: bool = True
    can_edit_layout: bool = True
    render_incremental: bool = False
    export_formats: list[str] = Field(default_factory=list)
    export_transports: list[str] = Field(default_factory=list)
    max_upload_bytes: int
    max_page_pixels: int
    heartbeat_interval_ms: int = 15000
    auth_mode: Literal["single_owner_bearer"] = "single_owner_bearer"


class Size(Model):
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Asset(Model):
    id: Id
    project_id: Id
    content_hash: Digest
    working_hash: Digest
    working_url: str
    mime: Literal["image/png", "image/jpeg", "image/webp"]
    byte_length: int = Field(gt=0)
    encoded_size: Size
    display_size: Size
    orientation: int = Field(ge=1, le=8)
    encoded_to_page: list[float] = Field(min_length=6, max_length=6)
    url: str


class ProjectLanguages(Model):
    source_language: Nonempty
    target_language: Nonempty


class CreateProject(ProjectLanguages):
    name: Nonempty
    source_language: Nonempty = "auto"
    target_language: Nonempty = "Chinese"


class Project(CreateProject):
    id: Id
    revision: Revision = 0
    page_order: list[Id] = Field(default_factory=list)
    read_only: bool = False
    created_at: str
    updated_at: str


class Observation(Model):
    reading_order: int = Field(strict=True, ge=1)
    approx_bbox: tuple[Revision, Revision, Revision, Revision]
    source_text: Text
    block_type: Literal["dialogue", "narration", "sfx", "other"] = "dialogue"
    speaker: str = Field(default="", max_length=200)
    tone: str = Field(default="", max_length=200)


class Line(Observation):
    item_id: Id


class LayoutStyle(Model):
    bounds: tuple[Revision, Revision, Revision, Revision] | None = None
    font_size: int | None = Field(default=None, strict=True, ge=7, le=180)
    spacing: int = Field(default=0, strict=True, ge=-3, le=40)
    direction: Literal["auto", "horizontal", "vertical"] = "auto"


class ScriptItem(Line):
    layout: LayoutStyle | None = Field(default=None, exclude_if=lambda value: value is None)
    target_text: Text
    locked: bool = Field(default=False, strict=True)


class PageScript(Model):
    page_id: Id
    source_sha256: Digest
    rules_digest: Digest
    context_digest: Digest | None = None
    page_summary: str = Field(default="", max_length=16384)
    items: list[ScriptItem] = Field(min_length=1, max_length=1000)


class Candidate(Model):
    clean_plate: Id | None = Field(default=None, exclude_if=lambda x: x is None)
    id: Id
    asset_id: Id
    script_revision: Revision = Field(ge=1)
    script_hash: Digest
    status: Literal["needs_review", "stale", "accepted"] = "needs_review"


class Page(Model):
    script: PageScript | None = None
    tracks_context: bool = False
    script_revision: Revision = 0
    script_hash: Digest | None = None
    candidates: list[Candidate] = Field(default_factory=list)
    id: Id
    project_id: Id
    revision: Revision = 0
    size: Size
    source: Asset
    presentation: Presentation = "source"
    display_mode: Literal["source", "traditional", "agent_erase", "agent_translate", "other"] = "source"
    page_shape: Literal["normal", "long_strip"] = "normal"
    text_presence: Literal["unknown", "detected", "none_confirmed"] = "unknown"
    active_clean_plate: Id | None = None
    active_page_final: Id | None = None
    traditional_render: Id | None = None
    render_stale: bool = False
    language_stale: bool = Field(default=False, exclude_if=lambda value: not value)


class Event(Model):
    stream_id: Id
    epoch: Id
    seq: Revision
    type: Literal["project.created", "project.changed", "project.removed", "job.changed"]
    ts: str
    project_id: Id
    data: dict

    @property
    def cursor(self) -> str:
        return f"{self.stream_id}:{self.epoch}:{self.seq}"


class Heartbeat(Model):
    server_time: str
    interval_ms: int = 15000


class StreamReset(Model):
    reason: Literal["CURSOR_MISMATCH", "CURSOR_AHEAD", "CURSOR_INVALID"]


JobState = Literal["running", "completed", "needs_review", "cancelled", "paused", "outcome_unknown", "failed"]


class JobSummary(Model):
    id: Id
    status: JobState
    stage: str
    page_id: Id | None
    calls: Revision
    max_calls: Revision
    error: str | None
    updated_at: str
    total: Revision
    finished: Revision


class Bootstrap(Model):
    project: Project
    pages: list[Page]
    snapshot_cursor: str
    tasks: list[JobSummary] = Field(default_factory=list)
    stale_pages: list[Id] = Field(default_factory=list)
    agent_sessions: list[dict] = Field(default_factory=list)


class InstanceBootstrap(Model):
    projects: list[Project]
    snapshot_cursor: str


class RevisionRequest(Model):
    client_edit_id: Id
    expected_revision: Revision


class RenameProject(RevisionRequest):
    name: Nonempty


class ChangeLanguages(RevisionRequest, ProjectLanguages):
    pass


class ConfirmTextPresence(RevisionRequest):
    text_presence: Literal["unknown", "none_confirmed"]


class ImportPage(RevisionRequest):
    asset_id: Id


class ImportPages(RevisionRequest):
    asset_ids: list[Id] = Field(min_length=1, max_length=MAX_IMPORT_PAGES)


class SetScript(RevisionRequest):
    script: PageScript
    unlock_item_ids: list[Id] = Field(default_factory=list, max_length=1000)


class AddCandidate(RevisionRequest):
    asset_id: Id
    script_revision: Revision = Field(ge=1)
    script_hash: Digest


class LocalCandidate(AddCandidate):
    clean_plate: Id


class AcceptCandidate(RevisionRequest):
    candidate_id: Id


class EditResult(Model):
    project_revision: Revision
    page_revision: Revision | None = None
    page_id: Id | None = None
    history_step_id: Id | None = None
    changed: bool


class HistoryEntry(Model):
    id: Id
    label_key: str
    author: Literal["owner"] = "owner"
    pages: list[Id]
    created_at: str


class History(Model):
    entries: list[HistoryEntry]
    position: int
    can_undo: bool
    can_redo: bool
    project_revision: Revision
