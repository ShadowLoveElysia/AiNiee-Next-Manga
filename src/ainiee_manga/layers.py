"""Working-resolution ink removal and independent lettering layers, shared by preview and save."""

from dataclasses import dataclass, field
from PIL import Image, ImageChops, ImageFilter
from . import highres, repair
from .errors import DomainError
from .layout import fit, measure_source, plan_areas
from .typesetting import SourceTypography
from .margins import keep, protect


@dataclass
class Paper:
    clean: Image.Image
    styles: dict
    areas: dict
    sources: dict[str, SourceTypography] = field(default_factory=dict)


def prepare(original, items, checkpoint, *, plate=None):
    from .traditional import _ink_style, _repair

    active = [item for item in items if not keep(item, original.size)]
    instances = highres.detect(original, checkpoint) if active else None
    detected = repair.legacy_mask(original, instances) if plate is None and active else None
    clean = (original if plate is None else plate).copy()
    styles = {}
    sources = {}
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
            raise DomainError("TEXT_OVERFLOW", "Adjust text regions")
        support = highres.support(instances, item.approx_bbox)
        with original.crop(item.approx_bbox) as tile:
            orientation, source = measure_source(tile, support)
            if source:
                sources[item.item_id] = source
            if plate is None:
                ink, em, textured, mask = _repair(
                    tile,
                    original,
                    item.approx_bbox,
                    detected,
                    support=support,
                    checkpoint=checkpoint,
                    panel=highres.panel_for(instances, item.approx_bbox),
                )
                clean.paste(tile, (x, y), mask)
            else:
                ink, em, solid, _, _ = _ink_style(tile)
                textured = not solid
            styles[item.item_id] = (ink, em, textured, orientation)
    protect(original, clean, items)
    areas = plan_areas(clean, original, active, checkpoint, instances=instances) if active else {}
    return Paper(clean, styles, areas, sources)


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
    )


def _dialogue_sizes(paper, items, direction, checkpoint, language):
    from statistics import median

    eligible = [
        it
        for it in items
        if it.item_id in paper.areas
        and it.block_type == "dialogue"
        and not it.locked
        and not (it.layout and (it.layout.bounds or it.layout.font_size))
    ]
    if len(eligible) < 3:
        return {}
    sizes = {}
    for item in eligible:
        checkpoint()
        key = item.item_id
        _, alpha, record = _fit_item(paper, item, direction, language)
        alpha.close()
        sizes[key] = record["size"]
    typical = round(median(sizes.values()))
    return {key: typical for key, size in sizes.items() if typical < size <= 1.3 * typical}


def lettering_layers(paper, items, direction, checkpoint, *, language=""):
    limits = _dialogue_sizes(paper, items, direction, checkpoint, language)
    occupied = Image.new("L", paper.clean.size)
    protected = [item.approx_bbox for item in items if item.item_id not in paper.styles]
    for box in protected:
        occupied.paste(255, box)
    total = 0
    for item in items:
        checkpoint()
        key = item.item_id
        if key not in paper.styles:
            continue
        color, _, textured, _ = paper.styles[key]
        region = paper.areas.get(key)
        bounds, alpha, record = _fit_item(paper, item, direction, language, limits.get(key))
        total += alpha.width * alpha.height
        if total > paper.clean.width * paper.clean.height * 3:
            raise DomainError("TEXT_OVERFLOW", "Too much overlapping layout area")
        x, y, r, b = bounds
        with alpha:
            mask = alpha.filter(ImageFilter.MaxFilter(3)) if textured else alpha
            left, top, right, bottom = mask.getbbox()
            record["printed"] = (x + left, y + top, x + right, y + bottom)
            record["lines"] = list(_line_boxes(alpha, x, y, int(textured)))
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
            if ImageChops.darker(occupied.crop(bounds), mask).getbbox():
                raise DomainError("TEXT_OVERFLOW", "Overlapping translated text")
            occupied.paste(255, bounds, mask.point([0] + [255] * 255))
            tile = Image.new("RGBA", alpha.size, (color, color, color, 0))
            if textured:
                outline = 255 - color
                tile.paste((outline, outline, outline, 255), (0, 0, *alpha.size))
                tile.putalpha(mask)
                tile.paste((color, color, color, 255), (0, 0, *alpha.size), alpha)
            else:
                tile.putalpha(alpha)
            yield key, record, tile


def flatten(paper, items, direction, checkpoint, plan, *, language=""):
    result = paper.clean.copy()
    printed = {}
    for key, record, tile in lettering_layers(paper, items, direction, checkpoint, language=language):
        with tile:
            result.alpha_composite(tile, dest=record["bounds"][:2])
        plan[key] = record
        printed[key] = record["printed"]
    return result, printed
