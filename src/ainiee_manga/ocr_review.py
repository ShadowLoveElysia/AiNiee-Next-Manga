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


def _line_mask(size, line, quad):
    from PIL import Image, ImageDraw

    from .scene_detection import validated_quad

    points = validated_quad(size, line, quad)
    if points is None:
        return None
    x, y, r, b = line
    polygon = Image.new("L", (r - x, b - y))
    ImageDraw.Draw(polygon).polygon([tuple(p) for p in (points - (x, y)).tolist()], fill=255)
    return polygon


def _masked_owner(image, line, quad, bubbles, effects, recognized, previous):
    """Require independent ink before reopening an overlap for local review."""
    from PIL import ImageChops

    from .repair import note_mask

    polygon = _line_mask(image.size, line, quad)
    if polygon is None:
        return previous
    with polygon:
        region = highres.Instance("text", line, None, polygon)
        coverage = region_review._shared_ink(region, bubbles) if bubbles else 0.0
        if coverage >= 0.80:
            return "in_bubble"
        if previous is None and coverage <= 0.10:
            return None

        # A rim, adjacent panel art or a solid background is not a second text detection.
        if "A" in image.getbands():
            with image.crop(line) as crop:
                if crop.getextrema()[-1][0] < 255:
                    return previous
        strokes = note_mask(image, line)
        if strokes is None:
            return previous
        with strokes, ImageChops.darker(strokes, polygon) as ink:
            if not ink.getbbox():
                return previous
            region = highres.Instance("text", line, None, ink)
            text = [it for it in recognized if _intersection(line, it.bounds)]
            if text and region_review._shared_ink(region, text) >= 0.50:
                return "covered"
            if bubbles and region_review._shared_ink(region, [*bubbles, *text]) >= 0.65:
                return "in_bubble"
            if effects:
                shared = region_review._shared_ink(region, effects)
                if shared >= 0.50 and any(
                    min(_area(line), _area(it.bounds)) >= 0.70 * max(_area(line), _area(it.bounds))
                    and region_review._shared_ink(region, [it]) >= 0.50
                    for it in effects
                ):
                    return "effect_duplicate"
                if region_review._shared_ink(region, [*effects, *bubbles, *text]) >= 0.65:
                    return "effect_overlap"
                return "effect_mixed" if shared >= 0.15 else "effect_adjacent"
            return "bubble_edge"


def _independent_row(image, line, quad, anchor):
    """Check for enclosed strokes predominantly outside the overlapping row."""
    import numpy as np

    from .repair import ink_components

    x, y, r, b = line
    w, h = r - x, b - y
    if w > 640 or h > 96:
        return False
    region = _line_mask(image.size, line, quad)
    if region is None:
        return False
    with region, image.crop(line) as crop, crop.convert("L") as gray:
        if "A" in crop.getbands() and crop.getextrema()[-1][0] < 255:
            return False
        scope = np.asarray(region) > 0
        if y < anchor[1]:
            scope[anchor[1] - y :] = False
        else:
            scope[: anchor[3] - y] = False
        pixels = np.asarray(gray)
        if not scope.any() or (pixels[scope] >= 232).mean() < 0.60:
            return False
        labels, owned, covered = ink_components((pixels < 135).astype("uint8"), scope)
        if len(owned) > 512:
            return False
        owned[labels[[0, -1], :]] = False
        owned[labels[:, [0, -1]]] = False
        owned &= covered >= 5
        return bool(owned.sum() >= 2 and covered[owned].sum() >= 0.04 * w * h)


def _paired_rows(art, quads, held):
    from .source_review import _effect_line, _SINGLE_LINE_IOU

    pair = [line for line in quads if _intersection(art, line)]
    if len(pair) != 2 or {held.get(line) for line in pair} != {"effect_duplicate", "effect_overlap"}:
        return None
    anchor, neighbor = sorted(pair, key=lambda line: held[line] != "effect_duplicate")
    match = _effect_line(art, [anchor])
    if not match or match[0] < _SINGLE_LINE_IOU:
        return None
    x, y, r, b = anchor
    a, t, c, d = neighbor
    if (
        r - x < 1.5 * (b - y)
        or c - a < 1.5 * (d - t)
        or min(c, r) - max(a, x) < 0.65 * max(c - a, r - x)
        or not 0 < min(b, d) - max(y, t) < 0.5 * min(b - y, d - t)
    ):
        return None
    return anchor, neighbor


def _ruled_pair(image, box, rows, seam):
    """Exclude a thin, near-horizontal screen divider only when both rows retain independent ink."""
    import cv2
    import numpy as np

    x, y, right, bottom = box
    width = right - x
    if not 32 <= bottom - y <= 180 or width < 4 * (bottom - y):
        return ()
    with image.crop(box) as tile, tile.convert("L") as gray:
        if "A" in tile.getbands() and tile.getextrema()[-1][0] < 255:
            return ()
        ink = (np.asarray(gray) < 170).astype("uint8")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    rules = np.flatnonzero(stats[:, cv2.CC_STAT_WIDTH] >= 0.93 * width)
    rules = rules[rules != 0]
    if len(rules) != 1:
        return ()
    key = rules[0]
    left, top, span, height, _ = map(int, stats[key])
    end = top + height
    if height > 0.25 * min(seam - y, bottom - seam) or not top <= seam - y < end:
        return ()
    band = labels[top:end, left : left + span] == key
    thickness = band.sum(axis=0)
    if thickness.min() < 1 or thickness.max() > 3:
        return ()
    centers = np.arange(height) @ band / thickness
    if np.max(np.abs(centers - np.linspace(centers[0], centers[-1], span))) > 1:
        return ()
    if ink[top:end].sum() - band.sum() > 0.01 * width * height:
        return ()
    first, second = rows
    split = ((*first[:3], y + top), (second[0], y + end, *second[2:]))
    for a, t, c, d in split:
        strokes = ink[t - y : d - y, a - x : c - x]
        if d - t < 14 or not 0.035 <= strokes.mean() <= 0.42 or strokes.any(axis=0).mean() < 0.4:
            return ()
    return split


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
            evidence.update(
                counts=self.counts, warnings=self.warnings, regions=self.records, targets=self.targets
            )
            if cross:
                evidence.update(readings=cross.records, missing=cross.missing, charspot_mode=cross.mode)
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
        self.local_only = set(getattr(rows, "local_only", ()))
        self.ownership = {}
        self.rows = list(rows or ())
        self.counts["v6_lines"] = len(self.rows)
        self.quads = {}
        for box, _, quad in self.rows:
            # Two crossing lines can share a bounding box. It cannot identify a unique transform.
            self.quads[box] = quad if box not in self.quads else None
        self.recrops = set()
        self.ruled = set()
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
                dark_counts = (sum(gray.getpixel((j, i)) < 170 for j in range(r - x)) for i in range(3))
                if min(dark_counts) <= 0.06 * (r - x):
                    continue
            if len(ordered) != 2 or any(
                it is not region
                and (common := _intersection(box, it.bounds))
                and (it.role != "panel" or common != box)
                for it in self.instances
            ):
                return ()
            try:
                import cv2
            except ImportError:
                return ()
            try:
                split = _ruled_pair(self.image, box, ordered, seam)
            except (cv2.error, ImportError, OSError, ValueError):
                self.warn("ocr_supplement_failed")
                return ()
            self.local_only.update(split)
            if split:
                self.ruled.add(box)
            return split
        return ordered

    @staticmethod
    def primary_owner(line, primary):
        """A padded detector line can enclose a whole primary without half its own area being covered."""
        shared = (
            (common, box)
            for box in primary
            if (common := highres._overlap(line, box)) and 2 * common >= min(_area(line), _area(box))
        )
        return max(shared, default=(0, None))[1]

    def independent_crop(self, line, layout):
        """Only detached, enclosed strokes outside all existing items can form a new local crop."""
        from .repair import ink_components, note_mask

        quad = self.quads.get(line)
        if quad is None:
            return None
        try:
            import cv2
            import numpy as np
        except ImportError:
            return None
        try:
            polygon = _line_mask(self.image.size, line, quad)
            if polygon is None:
                return None
            with polygon:
                x, y = line[:2]
                active = np.asarray(polygon) > 0
                for box in layout:
                    if common := _intersection(line, box):
                        a, t, c, d = common
                        active[t - y : d - y, a - x : c - x] = False
                if not active.any():
                    return None
                strokes = note_mask(self.image, line)
                if strokes is None:
                    return None
                with strokes:
                    labels, owned, covered = ink_components(np.asarray(strokes), active)
                owned[labels[~active]] = False
                owned &= covered >= 5
                if owned.sum() < 2:
                    return None
                a, t, w, h = cv2.boundingRect(owned[labels].astype("uint8"))
                bounds = (x + a, y + t, x + a + w, y + t + h)
                if not self._eligible(bounds) or any(_intersection(bounds, box) for box in layout):
                    return None
                if bounds in self.quads:
                    return None
                return bounds
        except (cv2.error, OSError, ValueError):
            self.warn("ocr_supplement_failed")
            return None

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
            if line in self.ownership:
                record["ownership"] = self.ownership[line]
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
            # A healthy primary needs physical clipping evidence independent of a padded v6 line.
            corroborate = not text or (self.cross and box in self.cross.pending)
            bounds = region_review.recrop_box(
                self.image, crop, self.instances, lines=lines if corroborate else ()
            )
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
                    if self.cross
                    else read_crop(retry).strip()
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

    def _ownership(self, line, bubbles, effects, recognized):
        from .information import _contains_center

        bubbles = [it for it in bubbles if _intersection(line, it.bounds)]
        effects = [it for it in effects if _intersection(line, it.bounds)]
        if not bubbles and not effects:
            return None
        inside = [it for it in bubbles if _contains_center(it, line)]
        previous = "in_bubble" if inside else "effect_overlap" if effects else None
        quad = self.quads.get(line)
        if quad is None or any(it.mask is None for it in [*inside, *effects]):
            return previous
        try:
            import cv2
        except ImportError:
            return previous
        try:
            return _masked_owner(self.image, line, quad, bubbles, effects, recognized, previous)
        except DomainError as exc:
            self.failed(exc)
        except (ImportError, OSError, ValueError, RuntimeError, cv2.error):
            self.warn("ocr_supplement_failed")
        return previous

    def _paired_probes(self, held, effects):
        """Retry two distinct rows separately when a shared effect vetoed both ordinary probes."""
        from .source_review import MAX_EFFECT_PROBES

        if not self.local_reader or "effect_duplicate" not in held.values():
            return
        for effect in effects:
            if self.counts["sfx_probes"] >= MAX_EFFECT_PROBES:
                return
            if effect.mask is None:
                continue
            if self.checkpoint:
                self.checkpoint()
            art = effect.bounds
            pair = _paired_rows(art, self.quads, held)
            if not pair:
                continue
            anchor, neighbor = pair
            bounds = protected_bounds(art, protected_bounds(anchor, neighbor))
            if any(_intersection(bounds, prior) for prior in self.occupied):
                continue
            if any(
                it is not effect
                and (common := _intersection(it.bounds, bounds))
                and (it.role != "panel" or common != bounds)
                for it in self.instances
            ) or any(line not in pair and _intersection(line, bounds) for line in self.quads):
                continue
            try:
                import cv2
            except ImportError:
                return
            try:
                if not _independent_row(self.image, neighbor, self.quads[neighbor], anchor):
                    continue
            except (cv2.error, OSError, ValueError, ImportError, RuntimeError):
                self.warn("ocr_supplement_failed")
                continue
            self.counts["sfx_probes"] += 1
            self.counts["effect_pairs"] += 1
            self.local_only.update(pair)
            self.ownership.update({anchor: "effect_anchor", neighbor: "effect_neighbor"})
            yield anchor, art
            yield neighbor, None

    def candidates(self):
        from .source_review import effect_probes

        bubbles = [r for r in self.instances if r.role == "bubble"]
        effects = [r for r in self.instances if r.role == "sfx"]
        occupied = set(self.occupied)
        recognized = [r for r in self.instances if r.role == "text" and r.bounds in occupied]
        probed = set()
        held = {}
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
                probed.add(line)
                yield line, art
        for index, (line, _, _) in enumerate(self.rows):
            if self.checkpoint and index % 64 == 0:
                self.checkpoint()
            if not self._eligible(line):
                self.counts["size_filtered"] += 1
            elif line in probed:
                self.counts["duplicate"] += 1
            elif self.assigned.get(line) in occupied or intersects_text(line, occupied):
                self.counts["covered"] += 1
            else:
                reason = self._ownership(line, bubbles, effects, recognized)
                if reason:
                    self.counts[reason] += 1
                    if reason not in {"bubble_edge", "effect_mixed", "effect_adjacent"}:
                        if reason in {"effect_duplicate", "effect_overlap"}:
                            held[line] = reason
                        continue
                    self.ownership[line] = reason
                    self.local_only.add(line)
                probed.add(line)
                yield line, None
        yield from self._paired_probes(held, effects)

    def _eligible(self, line):
        x, y, r, b = line
        return (
            min(r - x, b - y) >= 7
            and max(r - x, b - y) >= 14
            and _area(line) <= 350_000
            and line != (0, 0, *self.image.size)
        )
