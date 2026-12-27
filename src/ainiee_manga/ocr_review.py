"""Page-local detector associations and bounded OCR review in oriented working coordinates."""

from collections import Counter, defaultdict

from . import highres, ppocr_v6, region_review
from .errors import DomainError
from .quality import _area, _intersection

MAX_SUPPLEMENTS = 64
_MAX_RECROPS = 8
_OPTIONAL_ERRORS = {"MODEL_INVALID", "OCR_FAILED", "OCR_LIMIT", "OCR_MISSING", "HAYAI_MISSING"}


def intersects_text(box, known):
    """Touching a layout box alone is not evidence that a line was already read."""
    return any(highres._overlap(box, other) * 2 >= _area(box) for other in known)


def protected_bounds(box, other):
    return (min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3]))


def _coverage(bounds, lines):
    # Merge overlapping line support before counting pixels. Never allocate a page-sized bitmap.
    clipped = [part for line in lines if (part := _intersection(bounds, line))]
    edges = sorted({x for part in clipped for x in part[::2]})
    covered = 0
    for left, right in zip(edges, edges[1:]):
        end = 0
        for top, bottom in sorted((y, b) for x, y, r, b in clipped if x <= left < r):
            covered += (right - left) * max(0, bottom - max(top, end))
            end = max(end, bottom)
    return covered / _area(bounds)


def _support(region):
    if not region or region.mask is None:
        return None
    rect = region.mask.getbbox()
    if rect:
        x, y = region.bounds[:2]
        return rect[0] + x, rect[1] + y, rect[2] + x, rect[3] + y
    return None


class PageReview:
    """Collect geometric evidence separately from recognized text and erasure permissions."""

    def __init__(self, image, instances, checkpoint, evidence=None, *, cross=None):
        self.image = image
        self.instances = instances or ()
        self.checkpoint = checkpoint
        self.cross = cross
        self.counts = cross.counts if cross else Counter()
        self.warnings = cross.warnings if cross else []
        self.records = []
        self.targets = cross.targets if cross else {}
        self.groups = defaultdict(list)
        self.assigned = {}
        self.occupied = []
        if evidence is not None:
            evidence.update(counts=self.counts, warnings=self.warnings, regions=self.records, targets=self.targets)
            if cross:
                evidence.update(
                    readings=cross.records, missing=cross.missing, charspot_mode=cross.mode
                )
        try:
            rows = ppocr_v6.lines(image, checkpoint)
        except DomainError as exc:
            self.failed(exc)
            rows = None
        except (ImportError, OSError, ValueError, RuntimeError):
            self.warn("ocr_supplement_failed")
            rows = None
        if getattr(rows, "truncated", False):
            self.warn("ocr_review_limit")
        self.local_only = getattr(rows, "local_only", ())
        self.rows = list(rows or ())
        self.counts["v6_lines"] = len(self.rows)
        self.quads = {box: quad for box, _, quad in self.rows}
        self.recrops = set()
        self.local_reader = False
        self.protected = {}

    def warn(self, code):
        if code not in self.warnings:
            self.warnings.append(code)

    def failed(self, exc):
        if exc.code not in _OPTIONAL_ERRORS:
            raise exc
        self.warn("ocr_supplement_failed")

    def associate(self, blocks):
        boxes = [box for box, _ in blocks]
        self.counts["primary_blocks"] = len(boxes)
        if not boxes:
            return
        for index, (line, _, _) in enumerate(self.rows):
            if self.checkpoint and index % 64 == 0:
                self.checkpoint()
            owner = max(boxes, key=lambda box: highres._overlap(box, line))
            if highres._overlap(owner, line) >= 0.55 * _area(line):
                self.groups[owner].append(line)
        for owner, lines in self.groups.items():
            if _coverage(owner, lines) >= 0.6:
                self.counts["covered_blocks"] += 1
                self.assigned.update((line, owner) for line in lines)
        self.counts["matched_blocks"] = len(self.groups)

    def split_rows(self, region):
        """Separate aligned horizontal rows only at a corroborated gap outside bubbles and effects."""
        from .information import _contains_center, _rows

        box = region.bounds
        lines = self.groups.get(box, ())
        if (
            self.counts["split_attempts"] >= 4
            or not 2 <= len(lines) <= 8
            or not all(self.assigned.get(line) == box for line in lines)
        ):
            return ()
        if (
            region.bullets
            or any(r - x < 3 * (b - y) for x, y, r, b in lines)
            or any(
                (it.role == "bubble" and _contains_center(it, box))
                or (it.role == "sfx" and highres._overlap(it.bounds, box))
                for it in self.instances
            )
        ):
            return ()
        ordered = _rows(lines, box, minimum=2)
        if not ordered:
            return ()
        x, y, r, b = box
        if any(right - left < 0.50 * (r - x) for left, _, right, _ in ordered):
            return ()
        if r - x > 2048:
            return ()
        for first, second in zip(ordered, ordered[1:]):
            seam = (first[3] + second[1]) // 2
            with self.image.crop((x, seam - 1, r, seam + 2)) as band, band.convert("L") as gray:
                if min(sum(gray.getpixel((j, i)) < 170 for j in range(r - x)) for i in range(3)) > 0.06 * (
                    r - x
                ):
                    return ()
        return ordered

    def record(self, source, box, crop, *, region=None, line=None, scale=1, **data):
        if len(self.records) >= MAX_SUPPLEMENTS + _MAX_RECROPS + 4:
            return
        record = dict(
            source=source,
            detection=box,
            crop=crop,
            panel=highres.panel_for(self.instances, box),
            support=_support(region),
            scale=scale,
            **data,
        )
        if line:
            record.update(line=line, quad=self.quads.get(line))
        self.records.append(record)

    def reread(self, box, crop, region, read_crop, text):
        """Never upload a recrop. Any new or conflicting text stays protected until confirmation."""
        import cv2

        if box in self.recrops:
            return text, False
        if len(self.recrops) >= _MAX_RECROPS:
            self.warn("ocr_review_limit")
            return text, False
        lines = self.groups.get(box, ())
        if self.checkpoint:
            self.checkpoint()
        try:
            bounds = region_review.recrop_box(self.image, crop, self.instances, lines=lines)
            if bounds is None:
                return text, False
            if self.cross:
                self.cross.cut(box)
            if any(
                highres._overlap(bounds, other) > highres._overlap(crop, other)
                for other in self.quads
                if other not in lines
            ):
                return text, False
            self.recrops.add(box)
            with self.image.crop(bounds) as retry:
                second = (
                    self.cross.read(retry, bounds, owner=box, role="recrop")
                    if self.cross else read_crop(retry).strip()
                )
        except DomainError as exc:
            self.failed(exc)
            return text, False
        except (OSError, ValueError, RuntimeError, cv2.error):
            self.warn("ocr_supplement_failed")
            return text, False
        changed = bool(second and len(second) <= 16384 and second != text)
        self.counts["recrops"] += 1
        if changed:
            self.counts["recrop_conflicts" if text else "recrop_recovered"] += 1
        self.record(
            "recrop",
            box,
            crop,
            region=region,
            retry=bounds,
            coverage=round(_coverage(box, lines), 4),
            lines=lines,
            changed=changed,
            layout=protected_bounds(box, bounds) if changed or self.cross else box,
            **({"alternative": second} if changed and text else {}),
        )
        # An independently corroborated cut edge stays a risk even if both decodes agree.
        if changed or (self.cross and text):
            self.protected[box] = protected_bounds(box, bounds)
            return text or second, True
        return text, False

    def candidates(self):
        from .information import _contains_center
        from .source_review import effect_probes

        bubbles = [r for r in self.instances if r.role == "bubble"]
        effects = [r.bounds for r in self.instances if r.role == "sfx"]
        if self.local_reader:
            for art, line in effect_probes(
                self.image.size,
                self.instances,
                self.rows,
                glyphs=self.cross.glyphs if self.cross else (),
                checkpoint=self.checkpoint,
                eligible=lambda line: self._eligible(line) and not intersects_text(line, self.occupied),
            ):
                self.counts["sfx_probes"] += 1
                yield line, art
        for index, (line, _, _) in enumerate(self.rows):
            if self.checkpoint and index % 64 == 0:
                self.checkpoint()
            if not self._eligible(line):
                self.counts["size_filtered"] += 1
            elif any(_contains_center(b, line) for b in bubbles):
                self.counts["in_bubble"] += 1
            elif any(highres._overlap(line, art) for art in effects):
                self.counts["effect_overlap"] += 1
            elif self.assigned.get(line) in self.occupied or intersects_text(line, self.occupied):
                self.counts["covered"] += 1
            else:
                yield line, None

    def _eligible(self, line):
        x, y, r, b = line
        return (
            min(r - x, b - y) >= 7
            and max(r - x, b - y) >= 14
            and _area(line) <= 350_000
            and line != (0, 0, *self.image.size)
        )
