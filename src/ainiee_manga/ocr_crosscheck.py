"""Bounded local OCR cross-checks shared by all automatic Hayai source crops on one page."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict
from math import log
from threading import BoundedSemaphore

from . import charspot, hayai, vision_models
from .errors import DomainError
from .ocr_text import compare, japanese, prepare
from .storage import identifier

_CPU = ThreadPoolExecutor(max_workers=1, thread_name_prefix="charspot")
_SLOT = BoundedSemaphore(1)
_MAX_GLYPHS = 16384


def _risks(result):
    reasons = []
    if not result.text.strip():
        reasons.append("empty")
    if result.truncated:
        reasons.append("truncated")
    # A winning token with less mass than its alternatives is a probe signal, not an error verdict.
    if result.worst_nll is not None and result.worst_nll > log(2):
        reasons.append("low_confidence")
    return reasons


def _parallel(crop, bounds):
    # At most one shared crop is in flight, even with several project jobs. No queued page images.
    if not _SLOT.acquire(blocking=False):
        return None
    try:
        future = _CPU.submit(charspot.read_crop, crop, bounds)
    except (RuntimeError, OSError):
        _SLOT.release()
        return None
    except BaseException:
        _SLOT.release()
        raise
    future.add_done_callback(lambda _: _SLOT.release())
    return future


class CrossCheck:
    def __init__(self, language, checkpoint=None):
        self.checkpoint = checkpoint
        self.language = language
        self.mode = charspot.mode() if japanese(language) else "off"
        self.counts = Counter()
        self.warnings = []
        self.records = []
        self.targets = {}
        self.missing = {}
        self._by_owner = {}
        self.pending = set()
        self.proposals = {}
        self.glyphs = []
        self.remaining = _MAX_GLYPHS
        if self.mode != "off" and not charspot.available():
            self._unavailable()

    def _warn(self, code):
        if code not in self.warnings:
            self.warnings.append(code)

    def _unavailable(self):
        self.mode = "off"
        self._warn("ocr_charspot_failed")

    def _alternate(self, crop, bounds, future):
        try:
            result = future.result() if future is not None else charspot.read_crop(crop, bounds)
        except DomainError as exc:
            if exc.code not in {"MODEL_INVALID", "OCR_FAILED", "OCR_MISSING", "OCR_LIMIT"}:
                raise
            self.counts["charspot_failed"] += 1
            if exc.code in {"MODEL_INVALID", "OCR_MISSING"}:
                self._unavailable()
            else:
                self._warn("ocr_charspot_failed")
            return None
        vision_models.note_device("CharSpot", ["CPUExecutionProvider"])
        self.counts["charspot_reads"] += 1
        return result

    def cut(self, owner):
        """Once clipping has been corroborated, a failed retry cannot authorize erasure."""
        self.pending.add(owner)
        for record in self._by_owner.get(owner, ()):
            if record["role"] == "primary":
                record["risks"].append("cut")

    def bind(
        self,
        item,
        owner,
        kind,
        instances,
        *,
        parent=None,
        rows=(),
        fallback=False,
        probe=None,
        local_only=False,
    ):
        """Capture the owner before sorting, reflow or a later assignment of script IDs."""
        from .highres import panel_for
        from .planning import digest

        records = self._by_owner.get(owner, ())
        if probe is not None:
            # A failed primary or split can have the very same bounds as a detector line.
            records = [r for r in records if r["role"] in {"supplement", "rectified"}]
        target = dict(
            owner=owner,
            parent=parent,
            kind=kind,
            rows=rows,
            fallback=fallback,
            panel=panel_for(instances, owner),
            reads=[r["request_id"] for r in records],
        )
        if probe:
            target.update(probe)
        if local_only:
            target["local_only"] = True
        if item is None:
            self.missing[digest(owner)] = target
        else:
            self.targets[digest([item.source_text, item.approx_bbox])] = target

    def read(self, crop, bounds, *, owner=None, role="primary", margin=0, quad=None):
        """Use the same image for both readers and wait before the caller closes the crop."""
        owner = owner or bounds
        request_id = identifier("read")
        x, y, r, b = bounds
        padded = (0, 0, *crop.size) if quad is not None else (x - margin, y - margin, r + margin, b + margin)
        future = None
        if self.mode == "all" and len(vision_models.providers()) > 1:
            # A lazy Pillow decoder cannot be driven by both readers at once.
            crop.load()
            future = _parallel(crop, padded)
        try:
            result = hayai.read_crop_detail(crop)
        finally:
            if future is not None:
                wait([future])
        if self.checkpoint:
            self.checkpoint()
        risks = _risks(result)
        for reason in risks:
            self.counts["ocr_" + reason] += 1
        source = prepare(result.text, self.language).strip()
        devices = vision_models.device_snapshot()
        device = "Hayai " + result.precision.upper()
        record = dict(
            request_id=request_id,
            detection=owner,
            crop=bounds,
            role=role,
            risks=risks,
            input_size=crop.size,
            hayai=dict(
                **asdict(result),
                version="2.7",
                device=devices.get(device),
                decode_device=devices.get(device + " decode"),
                scores_valid=result.worst_nll is not None,
            ),
        )
        if margin:
            record["margin"] = margin
        if quad is not None:
            record["quad"] = quad
        if source != result.text:
            record["source"] = source
        probe = self.mode == "all" or (self.mode == "auto" and (risks or role != "primary"))
        if probe:
            alternate = self._alternate(crop, padded, future)
            if alternate is not None:
                self._compare(record, alternate)
            else:
                risks.append("unavailable")
        self.records.append(record)
        self._by_owner.setdefault(owner, []).append(record)
        if "low_confidence" in risks and not record.get("equivalent"):
            self.pending.add(owner)
        if {"truncated", "disagreement", "rejected", "invalid", "unavailable"}.intersection(risks):
            self.pending.add(owner)
        return source

    def _compare(self, record, alternate):
        risks = record["risks"]
        record["charspot"] = dict(
            text=alternate.text,
            rejected=alternate.rejected,
            version="v2-base",
            device="CPU",
            scores_valid=False,
        )
        if alternate.rejected:
            self.counts["charspot_rejected"] += 1
            risks.append("rejected")
        if not alternate.text.strip():
            self.counts["charspot_empty"] += 1
            if not alternate.rejected:
                risks.append("rejected")
            return
        if len(alternate.text) > self.remaining:
            self._warn("ocr_review_limit")
            self.mode = "off"
            risks.append("rejected")
            return
        self.remaining -= len(alternate.text)
        glyphs = alternate.glyphs
        if "quad" in record:
            from .scene_detection import project_glyphs

            glyphs = project_glyphs(glyphs, record["quad"], record["input_size"], record["margin"])
        match = compare(record["hayai"]["text"], alternate.text, glyphs, record["crop"])
        record["alignment"] = match
        if not match["groups"]:
            risks.append("invalid")
            return
        record["charspot"]["scores_valid"] = True
        record["equivalent"] = match["same_display"]
        if not record["equivalent"]:
            risks.append("disagreement")
            self.counts["charspot_conflicts"] += 1
            if (
                record["role"] == "primary"
                and "empty" in risks
                and not alternate.rejected
                and match["groups"]
                and len(alternate.text) <= 160
            ):
                self.proposals[record["detection"]] = "".join(group["text"] for group in match["groups"])
        if record["role"] == "primary" and not alternate.rejected:
            self.glyphs.extend(alternate.glyphs)
