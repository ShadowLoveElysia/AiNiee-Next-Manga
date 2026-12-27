"""Working-resolution ink removal and independent lettering layers, shared by preview and save."""

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from PIL import Image, ImageChops
from . import highres, repair, scene_lettering
from .autocheck import PageChecks
from .errors import DomainError
from .layout import _inscribed, fit, measure_source, plan_areas, trim_art
from .lettering_style import dialogue_weights, handwritten_source, outline_mask, outline_width
from .typesetting import SourceTypography
from .margins import keep, protect
from .models import LetteringOptions


@dataclass
class Paper:
    clean: Image.Image
    styles: dict
    areas: dict
    sources: dict[str, SourceTypography] = field(default_factory=dict)
    checks: PageChecks | None = None
    lettering: LetteringOptions = field(default_factory=LetteringOptions)
    outside: set[str] = field(default_factory=set)
    insets: dict = field(default_factory=dict)
    scenes: dict[str, scene_lettering.Row] = field(default_factory=dict)
    scene_rules: dict = field(default_factory=dict)
    unread: tuple = ()


def _note_area(clean, box):
    import numpy as np

    with clean.crop(box) as region:
        mask = np.full((region.height, region.width), 255, np.uint8)
        area = _inscribed(mask, (region.width // 2, region.height // 2), box, region)
        return area[0] if area else None


def _include_corner(original, item, support, checks, instances, checkpoint):
    x, y, r, _ = item.approx_bbox
    if (
        support is not None
        and checks
        and checks.enabled
        and not item.layout
        and not item.locked
        and any("ぁ" <= c <= "ん" for c in item.source_text)
    ):
        from .source_review import corner_for_item

        corner = corner_for_item(original, item, instances, checkpoint)
        if corner:
            letter, (a, t, c, d) = corner
            if item.source_text.startswith(letter) and r == c + 2:
                with original.crop((a, t, c, d)) as glyph:
                    support.paste(glyph.convert("L").point(lambda v: 255 if v < 140 else 0), (a - x, t - y))
                checks.repairs[item.item_id].append("corner")
            else:
                checks.issues[item.item_id].append("residual_ink")


def _recover_note(original, clean, item, support, source, checks, reuse):
    """Only recover isolated strokes when normal paper analysis rejected the crop."""
    if (
        support is None
        or item.locked
        or item.layout
        or item.block_type != "dialogue"
        or not (reuse or (checks and checks.enabled))
        or not handwritten_source(item, source)
    ):
        return None
    box = item.approx_bbox
    isolated = repair.isolated_note(original, box, support)
    if not isolated:
        return None
    bounds, mask = isolated
    with mask:
        if bounds != box:
            return None
        if not reuse:
            clean.paste("white", box, mask)
            checks.allowed.paste(255, box, mask)
    return _note_area(clean, box)


def _saved_style(tile, original, item, support):
    from .traditional import _ink_style

    if item.tone == "手写" and support is None:
        mask = repair.note_mask(original, item.approx_bbox)
        if mask is not None:
            mask.close()
            return 0, min(tile.size), True
    ink, em, solid, _, raw = _ink_style(tile)
    raw.close()
    return ink, em, not solid


def prepare(original, items, checkpoint, *, plate=None, checks=None, unread=()):
    from .traditional import _repair

    active = [item for item in items if not keep(item, original.size)]
    instances = highres.detect(original, checkpoint) if active else None
    detected = repair.legacy_mask(original, instances) if plate is None and active else None
    clean = (original if plate is None else plate).copy()
    styles = {}
    sources = {}
    notes = set()
    supported = set()
    candidates = scene_lettering.detect(original, active, checkpoint, instances)
    scenes = {}
    scene_rules = {}
    handwriting = {}
    area = 0
    for item in active:
        checkpoint()
        x, y, r, b = item.approx_bbox
        area += (r - x) * (b - y)
        if (
            min(r - x, b - y) < 9
            or (r - x) * (b - y) > 8_000_000
            or area > original.width * original.height * 2
        ):
            raise DomainError("TEXT_OVERFLOW", "Adjust text regions", details={"item_id": item.item_id})
        row = candidates.get(item.item_id)
        if row:
            scene = scene_lettering.cleanup(original, item.approx_bbox, row, checkpoint)
            if scene:
                ink, mask, patch, rules = scene
                scene_rules[item.item_id] = rules
                with patch, mask:
                    if plate is None:
                        clean.paste(patch, (x, y), mask)
                        if checks:
                            checks.allowed.paste(255, item.approx_bbox, mask)
                scenes[item.item_id] = row
                styles[item.item_id] = (ink, row.height, True, "horizontal")
                continue
        support = highres.support(instances, item.approx_bbox)
        if support is not None:
            supported.add(item.item_id)
        if item.tone == "手写" and support is None:
            notes.add(item.item_id)
        with original.crop(item.approx_bbox) as tile, support if support is not None else nullcontext():
            _include_corner(original, item, support, checks, instances, checkpoint)
            orientation, source = measure_source(
                tile, support, annotation=item.block_type == "narration" and item.source_text.count("\n") >= 2
            )
            if source:
                sources[item.item_id] = source
            try:
                if plate is None:
                    ink, em, textured, mask = _repair(
                        tile,
                        original,
                        item.approx_bbox,
                        detected,
                        support=support,
                        checkpoint=checkpoint,
                        panel=highres.panel_for(instances, item.approx_bbox),
                        checks=checks,
                        item=item,
                    )
                    with mask:
                        clean.paste(tile, (x, y), mask)
                        if checks:
                            checks.allowed.paste(255, item.approx_bbox, mask)
                else:
                    ink, em, textured = _saved_style(tile, original, item, support)
            except DomainError as exc:
                if exc.code != "BACKGROUND_COMPLEX":
                    raise
                room = _recover_note(original, clean, item, support, source, checks, plate is not None)
                if not room:
                    raise
                handwriting[item.item_id] = room
                ink, em, textured = 0, min(tile.size), False
            if item.item_id in notes:
                orientation = "vertical" if b - y > r - x else "horizontal"
                em = min(em or min(tile.size), round(min(tile.size) * 0.72))
            styles[item.item_id] = (ink, em, textured, orientation)
    protect(original, clean, items, unread=unread)
    # A small note touching the rim must not split the main dialogue's safe area.
    inside = [it for it in active if it.item_id not in notes and it.item_id not in scenes]
    outside = set(notes)
    areas = (
        plan_areas(clean, original, inside, checkpoint, instances=instances, outside=outside)
        if inside
        else {}
    )
    insets = {key: bounds for key, bounds in handwriting.items() if key not in areas}
    if instances:
        for it in active:
            key = it.item_id
            if (
                key not in areas
                and not it.layout
                and not it.locked
                and styles[key][2]
                and styles[key][0] == 0
                and it.block_type == "dialogue"
                and key in supported
            ):
                inset = trim_art(clean, it.approx_bbox)
                if inset:
                    insets[key] = inset
                    if checks:
                        checks.repairs[key].append("art_inset")
    return Paper(
        clean,
        styles,
        areas,
        sources,
        checks,
        outside=outside,
        insets=insets,
        scenes=scenes,
        scene_rules=scene_rules,
        unread=unread,
    )


def _line_boxes(alpha, x, y, stroke):
    for line in alpha.info["lines"]:
        a, b, r, d = line["ink"]
        yield {
            **line,
            "origin": (x + line["origin"][0], y + line["origin"][1]),
            "ink": (x + a, y + b, x + r, y + d),
            "bounds": (x + a - stroke, y + b - stroke, x + r + stroke, y + d + stroke),
        }


def _fit_item(paper, item, direction, language, page_size=None):
    key = item.item_id
    _, em, _, hint = paper.styles[key]
    return fit(
        item,
        paper.areas.get(key),
        direction,
        em,
        paper.clean.size,
        hint,
        language=language,
        page_size=page_size,
        source=paper.sources.get(key),
        lettering_options=paper.lettering,
        outside=key in paper.outside,
        inset=paper.insets.get(key),
    )


def _dialogues(paper, items):
    return [
        it
        for it in items
        if it.item_id in paper.areas
        and it.block_type == "dialogue"
        and not it.locked
        and not (it.layout and (it.layout.bounds or it.layout.font_size))
    ]


def _dialogue_sizes(paper, eligible, direction, checkpoint, language):
    from statistics import median

    if len(eligible) < 3:
        return {}
    sizes = {}
    for item in eligible:
        checkpoint()
        key = item.item_id
        try:
            _, alpha, record = _fit_item(paper, item, direction, language)
        except DomainError as exc:
            if not paper.checks or exc.code != "TEXT_OVERFLOW":
                raise
            continue
        alpha.close()
        sizes[key] = record["size"]
    if len(sizes) < 3:
        return {}
    typical = round(median(sizes.values()))
    return {key: typical for key, size in sizes.items() if typical < size <= 1.3 * typical}


def _check_placement(bounds, alpha, record, textured, region, occupied, *, stroke=0):
    x, y = bounds[:2]
    taken = occupied.crop(bounds)
    minimum = int(textured)
    stroke = max(minimum, stroke)
    while True:
        mask = outline_mask(alpha, stroke)
        if not ImageChops.darker(taken, mask).getbbox():
            break
        if stroke <= minimum:
            raise DomainError("TEXT_OVERFLOW", "Overlapping translated text")
        stroke -= 1
    left, top, right, bottom = mask.getbbox()
    record["printed"] = (x + left, y + top, x + right, y + bottom)
    record["lines"] = list(_line_boxes(alpha, x, y, stroke))
    if region and len(region) > 3:
        import numpy as np

        a, t, right_edge, bottom_edge = region[0]
        l0, t0, r0, b0 = record["printed"]
        if not (a <= l0 and t <= t0 and r0 <= right_edge and b0 <= bottom_edge):
            raise DomainError("TEXT_OVERFLOW", "Lettering extends beyond the balloon", 422)
        safe = region[3][t0 - t : b0 - t, l0 - a : r0 - a]
        printed = np.asarray(mask)[top:bottom, left:right]
        if np.any((printed > 0) & (safe == 0)):
            raise DomainError("TEXT_OVERFLOW", "Lettering touches the edge of the balloon", 422)
    return mask


def _crosses_line_art(clean, bounds, mask):
    import cv2
    import numpy as np

    glyphs = np.asarray(mask) >= 128
    with clean.crop(bounds) as tile:
        ink = np.asarray(tile.convert("L")) < 125
    if not ink.any():
        return False
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.count_nonzero(glyphs & near) > max(12, 0.04 * glyphs.sum())


def lettering_layers(paper, items, direction, checkpoint, *, language=""):
    eligible = _dialogues(paper, items)
    if paper.lettering.font == "auto":
        paper = replace(paper, sources=dialogue_weights(eligible, paper.sources))
    limits = _dialogue_sizes(paper, eligible, direction, checkpoint, language)
    occupied = Image.new("L", paper.clean.size)
    protected = [item.approx_bbox for item in items if item.item_id not in paper.styles]
    for box in (*protected, *paper.unread):
        occupied.paste(255, box)
    total = 0
    for item in items:
        checkpoint()
        key = item.item_id
        if key not in paper.styles:
            continue
        color, _, textured, _ = paper.styles[key]
        region = paper.areas.get(key)

        def place(probe, writing):
            scene = paper.scenes.get(key)
            projected = (
                scene_lettering.project(paper, probe, scene, language)
                if scene and writing in ("auto", "horizontal") and not probe.layout
                else None
            )
            bounds, alpha, record = projected or _fit_item(paper, probe, writing, language, limits.get(key))
            try:
                needs_outline = textured and projected is None
                stroke = int(needs_outline)
                if key in paper.outside and not region and alpha.info.get("auto_dialogue"):
                    stroke = outline_width(paper.clean, bounds, alpha, color, stroke)
                mask = _check_placement(bounds, alpha, record, needs_outline, region, occupied, stroke=stroke)
                if scene is not None and bounds == probe.approx_bbox:
                    import numpy as np

                    if np.any((np.asarray(mask) > 0) & paper.scene_rules[key]):
                        if mask is not alpha:
                            mask.close()
                        raise DomainError("BACKGROUND_COMPLEX", "Lettering crosses a panel rule")
                if (
                    not region
                    and projected is None
                    and color == 0
                    and not (probe.locked or probe.layout)
                    and (probe.tone == "手写" or handwritten_source(probe, paper.sources.get(key)))
                    and _crosses_line_art(paper.clean, bounds, mask)
                ):
                    if mask is not alpha:
                        mask.close()
                    raise DomainError("BACKGROUND_COMPLEX", "Lettering crosses line art")
            except DomainError:
                alpha.close()
                raise
            return bounds, alpha, record, mask

        try:
            if paper.checks:
                bounds, alpha, record, mask = paper.checks.refit(
                    item, direction, place, hint=paper.styles[key][3], language=language
                )
            else:
                bounds, alpha, record, mask = place(item, direction)
        except DomainError as exc:
            exc.details.setdefault("item_id", key)
            raise
        total += alpha.width * alpha.height
        if total > paper.clean.width * paper.clean.height * 3:
            raise DomainError("TEXT_OVERFLOW", "Too much overlapping layout area")
        with alpha:
            visible = mask.point([0] + [255] * 255)
            occupied.paste(255, bounds, visible)
            if paper.checks:
                paper.checks.allowed.paste(255, bounds, visible)
            tile = Image.new("RGBA", alpha.size, (color, color, color, 0))
            if mask is not alpha:
                outline = 255 - color
                tile.paste((outline, outline, outline, 255), (0, 0, *alpha.size))
                tile.putalpha(mask)
                tile.paste((color, color, color, 255), (0, 0, *alpha.size), alpha)
            else:
                tile.putalpha(alpha)
            record["color"] = color
            if paper.checks:
                paper.checks.record_marks(item, record, alpha)
            yield key, record, tile


def flatten(paper, items, direction, checkpoint, plan, *, language="", capture=None):
    result = paper.clean.copy()
    printed = {}
    for key, record, tile in lettering_layers(paper, items, direction, checkpoint, language=language):
        with tile:
            result.alpha_composite(tile, dest=record["bounds"][:2])
            if capture is not None:
                capture(key, record, tile)
        plan[key] = record
        printed[key] = record["printed"]
    return result, printed
