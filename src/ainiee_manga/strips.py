"""Split normalized pages into overlapping windows with disjoint output regions."""

from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from PIL import Image, ImageChops

from .assets import MAX_PAGE_PIXELS
from .errors import DomainError

MAX_STRIPS = 4096


@dataclass(frozen=True, slots=True)
class Strip:
    """All coordinates are half-open page rows; only keep rows are written back."""

    top: int
    bottom: int
    keep_top: int
    keep_bottom: int
    item_ids: tuple[str, ...]


def _protected_bands(boxes, width, height, limit):
    spans = []
    for key, box in boxes.items():
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(box, (tuple, list))
            or len(box) != 4
            or any(type(v) is not int for v in box)
            or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
        ):
            raise DomainError("STRIP_BOX_INVALID", "Invalid page text box", 422)
        spans.append((box[1], box[3], key))

    # Full-width cuts cannot separate boxes whose vertical projections overlap.
    bands = deque()
    for top, bottom, key in sorted(spans):
        if bands and top < bands[-1][1]:
            top, previous, keys = bands.pop()
            bottom = max(previous, bottom)
            keys.append(key)
        else:
            keys = [key]
        if bottom - top > limit:
            raise DomainError(
                "STRIP_TEXT_TOO_TALL",
                "Increase max_height to keep text intact",
                422,
                {"required_height": bottom - top},
            )
        bands.append((top, bottom, keys))
    return bands


def _quiet_cut(image, low, high, blocked):
    """Minimize horizontal detail on both rows and the vertical edge across the seam."""
    width = min(image.width, 256)
    band = image.crop((0, low - 1, image.width, high + 1))
    sample = band.resize((width, band.height), Image.Resampling.BOX)
    gray = sample.convert("L")
    gray.paste(255, (0, 0, width, gray.height), ImageChops.invert(sample.getchannel("A")))

    def gradient(dx, dy):
        diff = ImageChops.difference(gray, ImageChops.offset(gray, dx, dy))
        return diff.resize((1, gray.height), Image.Resampling.BOX).tobytes()

    across, down = gradient(1, 0), gradient(0, 1)
    choices = (i for i, occupied in enumerate(blocked) if not occupied)
    return low + min(choices, key=lambda i: (across[i] + across[i + 1] + down[i + 1], -i))


def _cut(image, start, limit, overlap, bands):
    if image.height - start <= limit:
        return image.height
    # Trim context before sacrificing text. Search a bounded zone near the target.
    context = min(limit // 2, overlap * (2 if start else 1))
    high = start + limit - context
    low = max(start + 1, high - min(256, limit // 6))
    blocked = bytearray(high - low + 1)
    for top, bottom, _ in bands:
        if top >= high:
            break
        if top < low and bottom > high:
            edges = [y for y in (top, bottom) if start < y <= start + limit]
            return min(edges, key=lambda y: abs(y - high))
        for y in range(max(top + 1, low), min(bottom, high + 1)):
            blocked[y - low] = 1
    return high if low == high else _quiet_cut(image, low, high, blocked)


def plan_strips(
    image: Image.Image,
    boxes: Mapping[str, tuple[int, int, int, int]] | None = None,
    *,
    max_height: int = 2048,
    overlap: int = 128,
) -> list[Strip]:
    """Plan an EXIF-corrected RGBA page. Overlap is desired context on each side."""
    if image.mode != "RGBA" or image.width * image.height > MAX_PAGE_PIXELS or min(image.size) <= 0:
        raise DomainError("STRIP_IMAGE_INVALID", "Expected a normalized RGBA working image", 422)
    if (
        type(max_height) is not int
        or type(overlap) is not int
        or not 0 <= 2 * overlap < max_height
        or (boxes is not None and not isinstance(boxes, Mapping))
    ):
        raise DomainError("STRIP_OPTIONS_INVALID", "Invalid text map, max_height or overlap", 422)

    bands = _protected_bands(boxes or {}, image.width, image.height, max_height)
    plan = []
    start = 0
    while start < image.height:
        if len(plan) >= MAX_STRIPS:
            raise DomainError("STRIP_LIMIT", "Too many strips; increase max_height", 413)
        end = _cut(image, start, max_height, overlap, bands)
        keys = []
        while bands and bands[0][1] <= end:
            keys.extend(bands.popleft()[2])
        spare = max_height - (end - start)
        above = min(start, overlap, spare if end == image.height else spare // 2)
        below = min(image.height - end, overlap, spare - above)
        plan.append(Strip(start - above, end + below, start, end, tuple(keys)))
        start = end
    return plan


def _check_plan(size, plan):
    width, height = size
    if (
        type(width) is not int
        or type(height) is not int
        or width <= 0
        or height <= 0
        or width * height > MAX_PAGE_PIXELS
        or not 0 < len(plan) <= MAX_STRIPS
    ):
        raise DomainError("STRIP_PLAN_INVALID", "Invalid page size or number of strips", 422)
    previous = 0
    for part in plan:
        if (
            not isinstance(part, Strip)
            or any(type(y) is not int for y in (part.top, part.keep_top, part.keep_bottom, part.bottom))
            or not 0 <= part.top <= part.keep_top == previous < part.keep_bottom <= part.bottom <= height
        ):
            raise DomainError("STRIP_PLAN_INVALID", "Strip bounds do not form a partition", 422)
        previous = part.keep_bottom
    if previous != height:
        raise DomainError("STRIP_PLAN_INVALID", "Plan does not cover the entire page", 422)


def iter_strips(image: Image.Image, plan: Sequence[Strip]) -> Iterator[Image.Image]:
    _check_plan(image.size, plan)
    if image.mode != "RGBA":
        raise DomainError("STRIP_IMAGE_INVALID", "Expected an RGBA working image", 422)
    for part in plan:
        yield image.crop((0, part.top, image.width, part.bottom))


def stitch_strips(size: tuple[int, int], plan: Sequence[Strip], tiles: Iterable[Image.Image]) -> Image.Image:
    """Copy each owned row exactly once without blending or resampling."""
    _check_plan(size, plan)
    result = Image.new("RGBA", size)
    images = iter(tiles)
    for part in plan:
        tile = next(images, None)
        if (
            not isinstance(tile, Image.Image)
            or tile.mode != "RGBA"
            or tile.size != (size[0], part.bottom - part.top)
        ):
            raise DomainError("STRIP_TILE_INVALID", "Missing strip or unexpected size or color mode", 422)
        box = (0, part.keep_top - part.top, size[0], part.keep_bottom - part.top)
        result.paste(tile.crop(box), (0, part.keep_top))
    sentinel = object()
    if next(images, sentinel) is not sentinel:
        raise DomainError("STRIP_TILE_INVALID", "More strips than planned", 422)
    return result
