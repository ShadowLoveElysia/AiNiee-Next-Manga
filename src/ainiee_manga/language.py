"""Portable language plan and recognition receipts. No provider secrets live in the project."""

from typing import Literal
import json
from pydantic import Field, model_validator, ValidationError
from .errors import DomainError
from .models import Model, Line, Nonempty, Id
from .planning import Transcript, digest, validate_positions

Stage = Literal[
    "run", "ocr", "translate", "bilingual", "review", "compare", "audit", "fix", "extract", "render"
]
REUSE_ONLY = {"translate", "review", "compare", "audit", "fix", "extract", "render"}
DRAFT_ONLY = {"review", "compare", "audit", "fix", "render"}


class LanguagePlan(Model):
    stage: Stage = "run"
    ocr_api: Nonempty | None = None
    ocr_fallback: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    text_api: Nonempty | None = None
    review_api: Nonempty | None = None
    visual_api: Nonempty | None = None
    rules_profile: Nonempty | None = None
    glossary: bool | None = Field(default=None, strict=True)
    consistency: bool = Field(default=True, strict=True)
    rag: bool | None = Field(default=None, strict=True)
    tools: bool | None = Field(default=None, strict=True)
    series: Nonempty | None = None
    refresh_ocr: bool = Field(default=False, strict=True)
    auto_review: bool = Field(default=False, strict=True)
    affected: list[Id] = Field(default_factory=list, max_length=1000)
    cost_per_call: dict[Literal["ocr", "text", "review", "visual", "edit"], float] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_plan(self):
        if self.ocr_fallback and (self.stage not in {"run", "ocr"} or not self.ocr_api):
            raise ValueError("Choose a vision OCR preset for local fallback")
        if self.stage in REUSE_ONLY and self.ocr_api:
            raise ValueError("This stage cannot use an OCR preset")
        if self.refresh_ocr and self.stage in REUSE_ONLY:
            raise ValueError("This stage cannot refresh OCR")
        if self.auto_review and self.stage not in {"run", "bilingual", "translate"}:
            raise ValueError("Unexpected review stage")
        if (self.stage == "review" or self.auto_review) and not self.review_api:
            raise ValueError("Choose a review preset")
        if self.visual_api and self.stage not in {"run", "render", "bilingual"}:
            raise ValueError("Visual review requires rendering")
        if self.affected and self.stage not in {"translate", "fix", "review", "compare"}:
            raise ValueError("Unexpected region selection")
        if any(not 0 <= v <= 1_000_000 for v in self.cost_per_call.values()):
            raise ValueError("Invalid estimate")
        return self


def from_script(page):
    lines = []
    for it in page.script.items:
        line = Line.model_validate(it.model_dump(include=set(Line.model_fields)))
        line._ocr_decision = "keep" if it.keep_original else it._ocr_decision
        lines.append(line)
    return Transcript(
        page_id=page.id,
        source_sha256=page.source.content_hash,
        page_summary=page.script.page_summary,
        items=lines,
    )


def recognition_receipt(conn, page):
    """Reuse attempts are receipts, never the source of truth for an undoable OCR decision."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'").fetchone():
        return None
    for row in conn.execute(
        "SELECT job_id,fingerprint,result FROM attempts WHERE page_id=? AND stage='recognize' "
        "AND status='done' ORDER BY seq DESC", (page.id,)
    ):
        try:
            data = Transcript.model_validate_json(row["result"])
        except ValidationError:
            raise DomainError("TRANSCRIPT_INVALID", "Saved OCR is invalid. Refresh recognition.", 422) from None
        if data.page_id != page.id or data.source_sha256 != page.source.content_hash:
            raise DomainError("TRANSCRIPT_INVALID", "Source changed. Refresh recognition.", 422)
        validate_positions(data.items, page.size)
        if len({line.item_id for line in data.items}) != len(data.items):
            raise DomainError("TRANSCRIPT_INVALID", "Duplicate recognition IDs", 422)
        if row["fingerprint"] != digest(["reuse", data.model_dump()]):
            return row["job_id"], row["fingerprint"], data
    return None


def saved_transcript(project, page, *, prefer_cache=False):
    if page.script and not prefer_cache:
        return from_script(page)
    with project.connect() as conn:
        if receipt := recognition_receipt(conn, page):
            from .ocr_decisions import restore_transcript

            _, fingerprint, data = receipt
            return restore_transcript(conn, page, fingerprint, data)
    return from_script(page) if page.script else None


def preferences(project):
    with project.connect() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='jobs' AND type='table'").fetchone():
            return {}
        row = conn.execute(
            "SELECT body FROM jobs WHERE json_extract(body,'$.options.language') IS NOT NULL ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if not row:
            return {}
        options = json.loads(row[0])["options"]
        plan = LanguagePlan.model_validate(options["language"])
        values = plan.model_dump(
            exclude={"affected", "refresh_ocr", "auto_review", "ocr_fallback", "stage"}, exclude_none=True
        )
        for name in ("ocr_api", "text_api", "review_api", "visual_api"):
            if name not in values:
                selected = conn.execute(
                    "SELECT json_extract(body,?) FROM jobs WHERE json_extract(body,?) IS NOT NULL ORDER BY rowid DESC LIMIT 1",
                    (f"$.options.language.{name}", f"$.options.language.{name}"),
                ).fetchone()
                if selected:
                    values[name] = selected[0]
        return dict(language=values, volume_index=options["volume_index"])


def language_status(project, snapshot=None):
    from .ocr_decisions import resolved_items

    snapshot = snapshot or project.bootstrap(project.project_id)
    with project.connect() as conn:
        resolved = resolved_items(conn, snapshot.pages)
        available = set()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'").fetchone():
            available = {
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT page_id FROM attempts WHERE stage='recognize' AND status='done'"
                )
            }
    return dict(
        **preferences(project),
        revision=snapshot.project.revision,
        recognized=[p.id for p in snapshot.pages if p.script or p.id in available],
        **({"ocr_resolved": resolved} if resolved else {}),
    )


def evidence(project, metadata, plan, volume):
    """Only accepted, earlier volumes explicitly bound to the same series contribute references."""
    if not plan or not plan.series or not plan.consistency or volume <= 1:
        return []
    from .store import ProjectStore
    from .assets import is_link
    from .planning import stale_pages
    from .review import export_asset_id

    sources = []
    for folder in sorted(project.root.parent.glob("*.amproj")):
        if folder == project.root or is_link(folder) or not (folder / "state.sqlite").is_file():
            continue
        book = ProjectStore(folder)
        profile = preferences(book)
        binding = profile.get("language", {})
        if binding.get("series") != plan.series or binding.get("rules_profile") != plan.rules_profile:
            continue
        if profile["volume_index"] >= volume:
            continue
        info = book.metadata()
        if (info.source_language, info.target_language) != (
            metadata.source_language,
            metadata.target_language,
        ):
            continue
        snap = book.bootstrap(book.project_id)
        stale = stale_pages(snap.pages)
        for page in snap.pages:
            if not page.script or not page.active_page_final or page.id in stale:
                continue
            try:
                export_asset_id(page)
            except DomainError:
                continue
            sources.append((profile["volume_index"], page.script))
    return [s for _, s in sorted(sources, key=lambda entry: entry[0])[-150:]]


def references(history, transcript):
    """Select related lines including short names and recurring speakers, with a bounded prompt."""
    from .margins import confirmed_source
    from unicodedata import normalize

    def key(text):
        return normalize("NFKC", text).strip().casefold()

    lines = [item for item in transcript.items if confirmed_source(item)]
    terms = {key(i.source_text) for i in lines}
    actors = {key(i.speaker) for i in lines if i.speaker}

    def grams(text):
        return {text[i : i + 2] for i in range(len(text) - 1)}

    tokens = grams(" ".join(terms)[:4000])
    ranked = {}
    for page in history:
        for it in page.items:
            if it.keep_original or it.is_mark:
                continue
            text = key(it.source_text)[:250]
            exact = len(text) >= 2 and text in terms
            same = bool(it.speaker and key(it.speaker) in actors)
            overlap = len(tokens & grams(text))
            if not (exact or same or overlap >= 2):
                continue
            rank = (
                100 * exact
                + 12 * same
                + min(10, overlap)
                + 5 * it.locked
                + 8 * bool(it.addressee and any(it.addressee == line.addressee for line in lines))
            )
            pair = [it.speaker, it.source_text[:250], it.target_text[:250], it.tone[:100], it.addressee]
            ranked[digest(pair)] = (rank, pair)
    return [p for _, p in sorted(ranked.values(), key=lambda r: -r[0])[:16]]


def usage(attempts, plan):
    from datetime import datetime

    groups = {}
    for a in attempts:
        stage = a["stage"]
        slot = {
            "recognize": "ocr",
            "ocr_crop": "ocr",
            "ocr_recheck": "recheck",
            "bilingual": "ocr",
            "proofread": "visual",
            "review": "review",
            "extract": "text",
            "render": "edit",
        }.get(stage, "text")
        count = 0 if stage == "recognize" and (a["started"] == a["finished"]) else 1
        row = groups.setdefault(
            slot, dict(calls=0, seconds=0, estimated=None, input_tokens=0, output_tokens=0)
        )
        for k in ("input_tokens", "output_tokens"):
            row[k] += a.get(k, 0) or 0
        row["calls"] += count
        if a["finished"]:
            row["seconds"] += max(
                0,
                (
                    datetime.fromisoformat(a["finished"]) - datetime.fromisoformat(a["started"])
                ).total_seconds(),
            )
        if plan and slot in plan.cost_per_call:
            row["estimated"] = round(row["calls"] * plan.cost_per_call[slot], 6)
    return groups
