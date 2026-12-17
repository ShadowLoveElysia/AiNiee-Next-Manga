"""Working-resolution ink removal and independent lettering layers, shared by preview and save."""

from dataclasses import dataclass
from PIL import Image, ImageChops, ImageFilter
from . import vision_models
from .errors import DomainError
from .layout import fit, plan_areas, writing_direction
from .margins import keep, protect


@dataclass
class Paper:
    clean: Image.Image
    styles: dict
    areas: dict


def prepare(original, items, checkpoint):
    from .traditional import _repair

    active = [item for item in items if not keep(item, original.size)]
    detected = None
    if active and vision_models._model("ctd") and original.height <= 2048:
        _, detected = vision_models.text_regions(original)
    clean = original.copy()
    styles = {}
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
        with clean.crop(item.approx_bbox) as tile:
            orientation = writing_direction(tile)
            ink, em, textured = _repair(tile, original, item.approx_bbox, detected)
            clean.paste(tile, (x, y))
            styles[item.item_id] = (ink, em, textured, orientation)
    protect(original, clean, items)
    areas = plan_areas(clean, original, active, checkpoint) if active else {}
    return Paper(clean, styles, areas)


def lettering_layers(paper, items, direction, checkpoint):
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
        color, em, textured, hint = paper.styles[key]
        bounds, alpha, record = fit(item, paper.areas.get(key), direction, em, paper.clean.size, hint)
        total += alpha.width * alpha.height
        if total > paper.clean.width * paper.clean.height * 3:
            raise DomainError("TEXT_OVERFLOW", "Too much overlapping layout area")
        x, y, r, b = bounds
        with alpha:
            left, top, right, bottom = alpha.getbbox()
            record["printed"] = (x + left, y + top, x + right, y + bottom)
            mask = alpha.filter(ImageFilter.MaxFilter(3)) if textured else alpha
            if ImageChops.multiply(occupied.crop(bounds), mask).getbbox():
                raise DomainError("TEXT_OVERFLOW", "Overlapping translated text")
            occupied.paste(255, bounds, mask)
            tile = Image.new("RGBA", alpha.size, (color, color, color, 0))
            if textured:
                outline = 255 - color
                tile.paste((outline, outline, outline, 255), (0, 0, *alpha.size))
                tile.putalpha(mask)
                tile.paste((color, color, color, 255), (0, 0, *alpha.size), alpha)
            else:
                tile.putalpha(alpha)
            yield key, record, tile


def flatten(paper, items, direction, checkpoint, plan):
    result = paper.clean.copy()
    printed = {}
    for key, record, tile in lettering_layers(paper, items, direction, checkpoint):
        with tile:
            result.alpha_composite(tile, dest=record["bounds"][:2])
        plan[key] = record
        printed[key] = record["printed"]
    return result, printed
