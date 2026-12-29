"""Bind local OCR evidence to immutable line identities, then rank only unresolved readings."""

import re
from collections import Counter
from typing import Literal

from pydantic import Field

from . import margins, quantities
from .errors import DomainError
from .models import Digest, Id, Line, Model, Revision, Text
from .ocr_text import display_spans, japanese, prepare, same_display
from .planning import digest
from .quality import Box, _intersection
from .storage import identifier

FIRST_PASS = 3
Role = Literal["dialogue", "narration", "note", "scene", "sfx", "split", "supplement"]
Span = tuple[Revision, Revision]
GlyphBox = tuple[float, float, float, float]
_NEGATION = re.compile(
    r"ない|なく|なかった|ません|まい|ぬ|ず|違う|禁止|不|没|無|안 |않|못 |(?i:\bno[t]?\b|n't)"
)
_NAME = re.compile(r"[\u3400-\u9fffァ-ヴー]{1,12}(?:さん|さま|様|君|くん|ちゃん|先生|先輩|氏)|[ァ-ヴー]{3,}")
_KANA = re.compile(r"[ぁ-ゖァ-ヴー]")
_PARTICLE = re.compile(r"[がかはをもにでとのへや]")
_MEANING = {"quantity", "negation", "name", "word", "kana", "particle"}


class ReadingChoice(Model):
    id: Digest
    source: Literal["hayai", "charspot", "fallback", "rapidocr", "draft"]
    text: Text
    precision: Literal["fp32", "int8"] | None = None
    device: Literal["CPU", "CUDA", "CPU_FALLBACK", "CPU_UNAVAILABLE"] | None = None
    version: str | None = Field(default=None, max_length=32)
    recrop: bool = False
    spans: list[Span] = Field(default_factory=list)
    selectable: bool = True


class Conflict(Model):
    item_id: Id
    reading_order: Revision
    role: Role
    detection: Box
    bounds: Box
    panel: Box | None
    reasons: list[Id]
    choices: list[ReadingChoice] = Field(max_length=3)
    highlights: list[GlyphBox]
    scope: Literal["line", "glyph"]
    priority: Literal["high", "normal", "low"]
    selected: bool = False
    binding: Digest
    missing: bool = False


def review_digest(origin, transcript, evidence):
    return digest(
        [
            origin,
            transcript.model_dump(),
            evidence["conflicts"],
            evidence.get("bindings", {}),
            evidence.get("readings", []),
            evidence.get("gaps", {}),
        ]
    )


def line_key(item):
    return digest(item.model_dump(include=set(Line.model_fields) - {"reading_order"}))


def region_reading(page, crop, bounds, language):
    """Ephemeral selection only. A crop preview never becomes a persisted job or a translation."""
    from .ocr_crosscheck import CrossCheck

    cross = CrossCheck(language)
    text = cross.read(crop, bounds)
    if len(text) > 16384:
        raise DomainError("OCR_LIMIT", "Region text too long", 422)
    if not text:
        text = cross.proposals.get(bounds, "")
    if not text or bounds not in cross.pending:
        return text, None
    item = Line(
        item_id=identifier("region"), source_text=text, reading_order=1, approx_bbox=bounds, is_mark=True
    )
    origin = [page.project_id, page.id, page.revision, page.source.content_hash, page.source.working_hash]
    entry = _conflict(item, dict(owner=bounds, panel=None, kind="dialogue"), cross.records, language, origin)
    return text, entry


def _semantic(first, other, language, fragments):
    if quantities.mismatch(first, other) or quantities.mismatch(other, first):
        yield "quantity"
    if _NEGATION.findall(first) != _NEGATION.findall(other):
        yield "negation"
    if japanese(language):
        if _NAME.findall(first) != _NAME.findall(other):
            yield "name"
        if _KANA.search(fragments):
            yield "particle" if _PARTICLE.search(fragments) else "kana"
    if any(c.isalnum() for c in fragments):
        yield "word"


def _rank(item):
    reasons = set(item.reasons)
    body = item.role in {"dialogue", "narration"}
    if item.role == "sfx":
        return 6
    if body and reasons & {"empty", "truncated", "rejected", "cut"}:
        return 0
    if body and reasons & _MEANING:
        return 1
    if body or item.role == "note" or "name" in reasons:
        return 2
    if reasons & _MEANING:
        return 3
    if item.role in {"scene", "split", "supplement"}:
        return 4
    return 5


def prioritize(items):
    items.sort(key=lambda item: (_rank(item), item.reading_order, item.item_id))
    for i, item in enumerate(items):
        rank = _rank(item)
        item.priority = "high" if rank <= 1 else "low" if rank >= 4 else "normal"
        item.selected = i < FIRST_PASS and rank <= 3
    return items


def _choice(source, text, records, *, recrop=False, selectable=True, spans=()):
    if not text.strip() or len(text) > 16384:
        return None
    model = records[0].get(source, {}) if records else {}
    return ReadingChoice(
        id=digest([source, text, [r["request_id"] for r in records]]),
        source=source,
        text=text,
        version=model.get("version"),
        precision=model.get("precision"),
        device=model.get("device"),
        recrop=recrop,
        selectable=selectable,
        spans=spans,
    )


def _primary(record):
    return record.get("source", record["hayai"]["text"])


def _secondary(record):
    if "rejected" in record["risks"] or "invalid" in record["risks"]:
        return ""
    groups = record.get("alignment", {}).get("groups", ())
    return "".join(g["text"] for g in groups).strip()


def _rectified_readings(item, info, records, language, risks):
    """Prioritize the two same-model views, then distinct valid CharSpot readings within the UI limit."""
    recovered = info["status"] == "recovered"
    conflict = info["status"] == "conflict"
    first = item.source_text
    if conflict:
        risks.append("disagreement")
    if not records:
        choices = [_choice("rapidocr", first, [], recrop=recovered)]
        if conflict:
            other = info["alternative"]
            choices.append(_choice("rapidocr", other, [], recrop=True))
            risks.extend(_semantic(first, other, language, first + other))
        return choices

    roles = [r["role"] for r in records]
    if roles != ["supplement", "rectified"] and not (recovered and roles == ["rectified"]):
        return []
    primary, retry = records[0], records[-1]
    chosen = retry if recovered else primary
    if _primary(chosen) != first:
        return []
    if info["status"] == "agreed" and "truncated" in primary["risks"] and _primary(retry) == first:
        chosen = retry
    choices = [
        _choice(
            "hayai", first, [chosen], recrop=chosen is retry, selectable="truncated" not in chosen["risks"]
        )
    ]
    if conflict:
        other = _primary(retry)
        choices.append(
            _choice("hayai", other, [retry], recrop=True, selectable="truncated" not in retry["risks"])
        )
        risks.extend(_semantic(first, other, language, first + other))
    for record in records:
        other = _secondary(record)
        if not other or any(same_display(other, c.text) for c in choices):
            continue
        choices.append(_choice("charspot", other, [record], recrop=record is retry))
        risks.extend(_semantic(first, other, language, first + other))
        if len(choices) == 3:
            break
    return choices


def _readings(item, target, records, language, risks):
    """Only complete regions are selectable. Never splice a lone row into an unrelated block."""
    if target.get("fallback"):
        risks.append("fallback")
        return [_choice("fallback", item.source_text, records)], []
    if info := target.get("rectified"):
        return _rectified_readings(item, info, records, language, risks), []
    if not records:
        return [_choice(target.get("source", "draft"), item.source_text, [])], []
    rows = target.get("rows")
    if rows and all(r["role"] == "row" for r in records):
        by_crop = {tuple(r["crop"]): r for r in records}
        if len(by_crop) != len(records) or set(by_crop) != set(map(tuple, rows)):
            return [], []
        ordered = [by_crop[tuple(box)] for box in rows]
        first = "\n".join(map(_primary, ordered))
        if item.source_text != first:
            return [], []
        choices = [_choice("hayai", first, ordered, selectable="truncated" not in risks)]
        if all(map(_secondary, ordered)):
            other = "\n".join(map(_secondary, ordered))
            if any(not r.get("equivalent") for r in ordered) and other != first:
                choices.append(_choice("charspot", other, ordered))
                risks.extend(_semantic(first, other, language, first + other))
        return choices, []
    first = [r for r in records if r["role"] != "recrop"]
    retry = [r for r in records if r["role"] == "recrop"]
    if len(first) == 2 and all(r["role"] == "note" for r in first):
        if any(_primary(r) != item.source_text for r in first):
            return [], []
        choices = [_choice("hayai", item.source_text, first, selectable="truncated" not in risks)]
        seen = {item.source_text}
        for read in first:
            text = _secondary(read)
            if text and text not in seen and not read.get("equivalent"):
                seen.add(text)
                choices.append(_choice("charspot", text, [read]))
                risks.extend(_semantic(item.source_text, text, language, item.source_text + text))
        return choices, []
    if len(first) != 1 or len(retry) > 1:
        return [], []
    record = first[0]
    main, second = _primary(record), _secondary(record)
    reread = _primary(retry[0]) if retry else ""
    if item.source_text != (main or reread or second):
        return [], []
    choices, boxes = [], []
    if main:
        choices.append(_choice("hayai", main, first, selectable="truncated" not in record["risks"]))
    if retry:
        risks.append("cut")
    if second and not record.get("equivalent") and second != main:
        diff = record["alignment"]["differences"]
        mapped = None
        if (
            not retry
            and main == prepare(record["hayai"]["text"], language)
            and second == "".join(g["text"] for g in record["alignment"]["groups"])
        ):
            mapped = display_spans(record["hayai"]["text"], record["alignment"])
        if mapped:
            boxes = [box for d in diff for box in d["boxes"]]
            if choices:
                choices[0].spans = mapped[0]
        spans = mapped[1] if mapped else []
        choices.append(_choice("charspot", second, first, spans=spans))
        fragments = "".join(
            text[slice(*d[key])]
            for d in diff
            for text, key in ((record["hayai"]["text"], "primary"), (record["charspot"]["text"], "secondary"))
        )
        risks.extend(_semantic(main, second, language, fragments))
    if retry and reread and reread not in {main, second}:
        choices.append(
            _choice("hayai", reread, retry, recrop=True, selectable="truncated" not in retry[0]["risks"])
        )
        risks.extend(_semantic(main, reread, language, main + reread))
    if retry and len(choices) < 3 and not retry[0].get("equivalent"):
        extra = _secondary(retry[0])
        if extra and extra not in {main, second, reread}:
            choices.append(_choice("charspot", extra, retry, recrop=True))
            risks.extend(_semantic(main, extra, language, main + extra))
    return choices, boxes


def _conflict(item, target, records, language, origin):
    risks = [risk for record in records for risk in record["risks"]]
    kind = target["kind"]
    if kind in {"sfx", "split", "note", "supplement", "scene"}:
        risks.append(kind)
    choices, boxes = _readings(item, target, records, language, risks)
    if not choices or None in choices:
        risks.append("invalid")
        choices, boxes = [], []
    if not risks:
        risks.append("uncertain")
    for choice in choices:
        choice.id = digest([origin, item.item_id, choice.id])
    return Conflict(
        item_id=item.item_id,
        reading_order=item.reading_order,
        role=kind,
        detection=target["owner"],
        bounds=item.approx_bbox,
        panel=target["panel"],
        reasons=list(dict.fromkeys(risks)),
        choices=choices,
        highlights=boxes or [item.approx_bbox],
        scope="glyph" if boxes else "line",
        priority="normal",
        binding=digest([origin, line_key(item), target, records]),
    )


def _unread(transcript, gaps, index, origin):
    # A blank primary with no usable second opinion has no Line. Never invent source text.
    order = max((line.reading_order for line in transcript.items), default=0)
    occupied = [it.approx_bbox for it in transcript.items]
    for target in gaps.values():
        box = target["owner"]
        if any(_intersection(box, existing) for existing in occupied):
            continue
        if len(occupied) >= 1000:
            break
        records = [index[req] for req in target["reads"]]
        if not records or any(record["detection"] != box for record in records):
            continue
        risks = ["empty", *(risk for record in records for risk in record["risks"])]
        if any(r["role"] == "recrop" for r in records):
            risks.append("cut")
        order += 1
        occupied.append(box)
        yield Conflict(
            item_id="gap_" + digest([origin, box])[:32],
            reading_order=order,
            role=target["kind"],
            detection=box,
            bounds=box,
            panel=target["panel"],
            reasons=list(dict.fromkeys(risks)),
            choices=[],
            highlights=[box],
            scope="line",
            priority="high",
            missing=True,
            binding=digest([origin, box, target, records]),
        )


def bind_reviews(page, transcript, evidence, language, job_id, fingerprint):
    """Freeze bounded local candidates with their recognition receipt, outside the wire transcript."""
    targets = evidence.pop("targets", {})
    gaps = evidence.pop("missing", {})
    records = evidence.get("readings", [])
    counts = evidence["counts"]
    if any(not r.get("request_id") for r in records):
        raise DomainError("TRANSCRIPT_INVALID", "Missing OCR request identity", 422)
    index = {r["request_id"]: r for r in records}
    owners = Counter(req for target in (*targets.values(), *gaps.values()) for req in target["reads"])
    for target in targets.values():
        owners.update(part["read"] for part in target.get("fragments", ()))
    if len(index) != len(records) or any(n != 1 or req not in index for req, n in owners.items()):
        raise DomainError("TRANSCRIPT_INVALID", "Invalid OCR request ownership", 422)
    origin = dict(
        project_id=page.project_id,
        page_id=page.id,
        job_id=job_id,
        fingerprint=fingerprint,
        revision=page.revision,
        source_hash=page.source.content_hash,
        working_hash=page.source.working_hash,
        language=language,
    )
    evidence.update(origin)
    entries = [
        entry
        for entry in _unread(transcript, gaps, index, origin)
        if not any(_intersection(entry.bounds, kept) for kept in page._kept_unread.values())
    ]
    if entries:
        evidence["gaps"] = {entry.item_id: entry.bounds for entry in entries}
    for item in transcript.items:
        if not margins.pending_review(item):
            continue
        target = targets.get(digest([item.source_text, item.approx_bbox]))
        if target is None:
            target = dict(
                owner=item.approx_bbox,
                panel=None,
                kind="supplement",
                reads=[],
                fallback=False,
            )
        if any(index[req]["detection"] != target["owner"] for req in target["reads"]):
            raise DomainError("TRANSCRIPT_INVALID", "Invalid OCR request ownership", 422)
        reads = [index[req] for req in target["reads"]]
        for part in target.get("fragments", ()):
            linked = index[part["read"]]
            if linked["detection"] != part["box"] or linked["role"] != "supplement":
                raise DomainError("TRANSCRIPT_INVALID", "Invalid OCR fragment ownership", 422)
            linked["item_id"] = item.item_id
        entry = _conflict(item, target, reads, language, origin)
        entries.append(entry)
        evidence.setdefault("bindings", {})[item.item_id] = target
        for record in reads:
            record["item_id"] = item.item_id
    if records:
        evidence["readings"] = [
            r for r in records if r["request_id"] in owners or r["risks"] or "charspot" in r or "source" in r
        ]
    if entries:
        evidence["conflicts"] = [entry.model_dump() for entry in prioritize(entries)]
        evidence["review_digest"] = review_digest(origin, transcript, evidence)
    counts.update(
        {
            "review_candidates": len(entries),
            "review_selected": sum(e.selected for e in entries),
            "review_requests": 0,
            "review_retries": 0,
        }
    )
