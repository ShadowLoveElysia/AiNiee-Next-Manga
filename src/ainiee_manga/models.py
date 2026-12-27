"""Wire models are the source of truth for the implemented v1 contract."""

from typing import Annotated, Literal, get_args

from pydantic import model_validator, BaseModel, ConfigDict, Field, PrivateAttr, StringConstraints

MAX_IMPORT_PAGES = 2000

Id = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,128}$")]
Revision = Annotated[int, Field(strict=True, ge=0, le=9007199254740991)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Text = Annotated[str, StringConstraints(min_length=1, max_length=16384, pattern=r"\S")]
Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Presentation = Literal["source", "traditional", "clean_plate_only", "page_final"]
FontPreset = Literal["auto", "rounded", "sans", "serif", "handwriting", "xiaolai", "pop"]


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


class RecheckCapability(Model):
    model: Nonempty
    max_per_page: int
    preflight_only: Literal[True] = True


class Capabilities(Model):
    ocr_recheck: RecheckCapability | None = Field(default=None, exclude_if=lambda v: v is None)
    stages: dict[str, Capability]
    agent: dict[str, Capability]
    can_edit_languages: bool = True
    can_edit_layout: bool = True
    layered_preview: bool = True
    saved_layers: bool = True
    language_stages: bool = True
    ocr_fallback: bool = False
    unattended: bool = True
    lettering_options: bool = True
    font_presets: list[FontPreset] = Field(default_factory=lambda: list(get_args(FontPreset)))
    precise_layout: bool = True
    job_recovery: bool = True
    region_editing: bool = True
    job_control: bool = True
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
    addressee: str = Field(default="", max_length=200, exclude_if=lambda v: not v)
    is_mark: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    reading_order: int = Field(strict=True, ge=1)
    approx_bbox: tuple[Revision, Revision, Revision, Revision]
    source_text: Text
    block_type: Literal["dialogue", "narration", "sfx", "other"] = "dialogue"
    speaker: str = Field(default="", max_length=200)
    tone: str = Field(default="", max_length=200)


class Line(Observation):
    item_id: Id
    # Rehydrated from active local history. Clients and providers cannot assert this state.
    _ocr_decision: Literal["keep", "confirmed"] | None = PrivateAttr(default=None)


def check_region(box, page):
    from .errors import DomainError
    from .margins import marked
    from .quality import _intersection

    size = page.size
    x, y, r, b = box
    if (
        not (0 <= x <= r - 9 and r <= size.width and 0 <= y <= b - 9 and b <= size.height)
        or (r - x) * (b - y) > 8_000_000
    ):
        raise DomainError("SCRIPT_INVALID_BBOX", "Invalid page region", 422)
    if any(_intersection(box, kept) for kept in page._kept_unread.values()):
        raise DomainError("SCRIPT_LOCK_CONFLICT", "The region overlaps preserved artwork", 409)
    for item in page.script.items if page.script else ():
        left, t, right, bottom = item.approx_bbox
        if x < right and y < bottom and r > left and b > t:
            if item.locked or marked(item, (size.width, size.height)):
                raise DomainError("SCRIPT_LOCK_CONFLICT", "The region overlaps protected text", 409)


Punctuation = Literal["breaks", "original", "compact"]


class LetteringOptions(Model):
    font: FontPreset = "auto"
    punctuation: Punctuation = "breaks"
    japanese_quotes: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)


class LayoutStyle(Model):
    bounds: tuple[Revision, Revision, Revision, Revision] | None = None
    font_size: int | None = Field(default=None, strict=True, ge=7, le=180)
    font_size_mode: Literal["limit", "fixed"] = Field(
        default="limit", exclude_if=lambda value: value == "limit"
    )
    spacing: int = Field(default=0, strict=True, ge=-3, le=40)
    direction: Literal["auto", "horizontal", "vertical"] = "auto"

    @model_validator(mode="after")
    def validate_size(self):
        if self.font_size_mode == "fixed" and self.font_size is None:
            raise ValueError("Fixed lettering requires a size")
        return self


class ScriptItem(Line):
    mark_translated: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    keep_original: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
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


class SavedInk(Model):
    item_id: Id
    asset_id: Id
    bounds: tuple[Revision, Revision, Revision, Revision]
    size: int = Field(gt=0, le=1024)
    direction: Literal["horizontal", "vertical"]
    font: str = Field(max_length=512)
    color: int = Field(ge=0, le=255)
    breaks: list[Revision] = Field(max_length=16384)


class LayerManifest(Model):
    ink: list[SavedInk] = Field(default_factory=list, max_length=1000, exclude_if=lambda x: not x)


class Candidate(LayerManifest):
    clean_plate: Id | None = Field(default=None, exclude_if=lambda x: x is None)
    id: Id
    asset_id: Id
    script_revision: Revision = Field(ge=1)
    script_hash: Digest
    status: Literal["needs_review", "stale", "accepted"] = "needs_review"


class Page(Model):
    _kept_unread: dict[str, tuple[int, int, int, int]] = PrivateAttr(default_factory=dict)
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


JobState = Literal[
    "running", "completed", "needs_review", "cancelled", "paused", "outcome_unknown", "failed", "terminated"
]


class FailureInfo(Model):
    reason: Literal["connect", "read", "rejected", "decode", "unconfirmed", "timeout", "protocol", "prepare"]
    partial: bool = False
    http_status: int | None = Field(default=None, ge=400, le=599)
    request_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")


class JobSummary(Model):
    delivery_error: str | None = Field(default=None, exclude_if=lambda v: v is None)
    workflow: Literal["smart", "auto"] | None = Field(default=None, exclude_if=lambda v: v is None)
    diagnostic: FailureInfo | None = Field(default=None, exclude_if=lambda v: v is None)
    devices: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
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
    language: dict | None = Field(default=None, exclude_if=lambda v: v is None)
    margin_ids: dict[Id, list[Id]] = Field(default_factory=dict, exclude_if=lambda v: not v)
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


class LocalCandidate(AddCandidate, LayerManifest):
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
