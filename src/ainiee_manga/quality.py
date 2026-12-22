"""Local composition and fail-closed page checks. Reports contain no recognized or scripted text."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from unicodedata import normalize

from PIL import Image, ImageChops

from .assets import MAX_PAGE_PIXELS
from .errors import DomainError
from .models import Model, PageScript, ScriptItem, Size
from .planning import VisionPage, digest, validate_positions

type Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class Thresholds:
    block_size: int = 128
    channel_delta: int = 16
    max_outside_ratio: float = 0.01
    max_block_ratio: float = 0.05
    max_mean_delta: float = 2.0
    min_background_ratio: float = 0.25
    min_box_edge: int = 4
    min_changed_pixels: int = 4
    min_text_iou: float = 0.25


_LIMITS = Thresholds()
QA_VERSION = "rgba-ocr-v1-" + digest(asdict(_LIMITS))[:16]


class QAReport(Model):
    version: str = QA_VERSION
    thresholds: Thresholds = _LIMITS
    passed: bool
    issues: list[str]
    item_issues: dict[str, list[str]]
    outside_pixels: int
    outside_changed_ratio: float
    outside_mean_delta: float
    max_block_ratio: float
    mask_violations: int | None
    matched_items: int
    unexpected_items: int


def validate_mask(mask: Image.Image | None, size: tuple[int, int]) -> None:
    if mask is None:
        return
    if min(size) <= 0 or size[0] * size[1] > MAX_PAGE_PIXELS:
        raise DomainError("MASK_INVALID", "Invalid mask dimensions", 422)
    if mask.mode != "L" or mask.size != size or getattr(mask, "n_frames", 1) != 1:
        raise DomainError("MASK_INVALID", "Expected a single grayscale mask at the working resolution", 422)
    low, high = mask.getextrema()
    if low != 0 or high == 0:
        raise DomainError("MASK_INVALID", "Mask must contain protected and editable pixels", 422)


def _validate_images(original: Image.Image, candidate: Image.Image, mask: Image.Image | None) -> None:
    if candidate.size != original.size:
        raise DomainError("CANDIDATE_SIZE_MISMATCH", "Candidate size differs from the working page", 422)
    if min(original.size) <= 0 or original.width * original.height > MAX_PAGE_PIXELS:
        raise DomainError("IMAGE_TOO_LARGE", "Invalid working page dimensions", 413)
    if original.mode != "RGBA" or candidate.mode != "RGBA":
        raise DomainError("QA_IMAGE_INVALID", "Expected normalized RGBA working images", 422)
    validate_mask(mask, original.size)


def compose(original: Image.Image, candidate: Image.Image, mask: Image.Image | None = None) -> Image.Image:
    """A zero mask pixel retains all four original channels. Boxes never authorize an edit."""
    _validate_images(original, candidate, mask)
    return candidate.copy() if mask is None else Image.composite(candidate, original, mask)


def _intersection(a: Box, b: Box) -> Box | None:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    return (left, top, right, bottom) if left < right and top < bottom else None


def _area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _blocks(width: int, height: int):
    # Bound both per-tile memory and the number of tiles on unusually narrow strips.
    edge = _LIMITS.block_size
    dx, dy = max(edge, edge**2 // height), max(edge, edge**2 // width)
    for y in range(0, height, dy):
        for x in range(0, width, dx):
            yield x, y, min(x + dx, width), min(y + dy, height)


def _max_channel_delta(before: Image.Image, after: Image.Image) -> Image.Image:
    red, green, blue, alpha = ImageChops.difference(before, after).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))


@dataclass(slots=True)
class _Pixels:
    outside: int = 0
    changed: int = 0
    total_delta: int = 0
    worst_block: float = 0.0
    mask_violations: int = 0

    def add_background(self, histogram: list[int]):
        count = sum(histogram)
        if count:
            changed = sum(histogram[_LIMITS.channel_delta + 1 :])
            self.outside += count
            self.changed += changed
            self.total_delta += sum(index * pixels for index, pixels in enumerate(histogram))
            self.worst_block = max(self.worst_block, changed / count)


def _scan(original, candidate, script, mask, printed=None) -> tuple[_Pixels, Counter[str]]:
    stats = _Pixels()
    changed_items = Counter()
    for tile in _blocks(*original.size):
        before, after = original.crop(tile), candidate.crop(tile)
        delta = _max_channel_delta(before, after)
        if mask is not None:
            protected = mask.crop(tile).point([255] + [0] * 255)
            stats.mask_violations += sum(delta.histogram(mask=protected)[1:])

        measurable = delta.getextrema()[1] > _LIMITS.channel_delta
        outside = Image.new("L", delta.size, 255)
        visible = None
        for item in script.items:
            if printed and item.item_id in printed:
                letters = _intersection(tile, printed[item.item_id])
                if letters:
                    a, b, c, d = letters
                    outside.paste(0, (a - tile[0], b - tile[1], c - tile[0], d - tile[1]))
            overlap = _intersection(tile, item.approx_bbox)
            if overlap is None:
                continue
            x, y, right, bottom = overlap
            box = (x - tile[0], y - tile[1], right - tile[0], bottom - tile[1])
            outside.paste(0, box)
            if measurable and changed_items[item.item_id] < _LIMITS.min_changed_pixels:
                # Changes in the hidden RGB of fully transparent pixels cannot count as lettering.
                if visible is None:
                    visible = _max_channel_delta(before.convert("RGBa"), after.convert("RGBa"))
                changed_items[item.item_id] += sum(visible.crop(box).histogram()[_LIMITS.channel_delta + 1 :])
        stats.add_background(delta.histogram(mask=outside))
    return stats, changed_items


def _overlaps_text(expected: Box, observed: Box) -> bool:
    overlap = _intersection(expected, observed)
    if overlap is None:
        return False
    area = _area(overlap)
    return area / (_area(expected) + _area(observed) - area) >= _LIMITS.min_text_iou


def _align(expected: list[Box], observed: list[Box]) -> tuple[dict[int, int], dict[int, str]]:
    """Only a unique geometric pairing can pass, even if another bubble has the desired text."""
    choices = {}
    owners = Counter()
    errors = {}
    for index, box in enumerate(expected):
        hits = [i for i, other in enumerate(observed) if _overlaps_text(box, other)]
        owners.update(hits)
        if len(hits) == 1:
            choices[index] = hits[0]
        else:
            errors[index] = "ambiguous_text" if hits else "missing_text"
    matched = {}
    for index, hit in choices.items():
        if owners[hit] != 1:
            errors[index] = "ambiguous_text"
        else:
            matched[index] = hit
    return matched, errors


def _text_issues(item: ScriptItem, seen: str) -> list[str]:
    target, actual = normalize("NFC", item.target_text), normalize("NFC", seen)
    if actual == target:
        return []
    issues = ["locked_mismatch" if item.locked else "text_mismatch"]
    if len(actual) < len(target):
        issues.append("missing_glyphs")
    if actual == normalize("NFC", item.source_text):
        issues.append("source_retained")
    return issues


def _check_text(
    script: PageScript,
    observed: VisionPage | None,
    item_issues: dict,
    issues: list[str],
    printed: dict[str, Box] | None,
    recheck=None,
):
    if observed is None:
        issues.append("ocr_unavailable")
        return 0, 0
    matches, errors = _align(
        [printed[item.item_id] if printed is not None else item.approx_bbox for item in script.items],
        [item.approx_bbox for item in observed.items],
    )
    recovered = 0
    for index, error in errors.items():
        item = script.items[index]
        if error == "missing_text" and recheck and recheck(item, None):
            recovered += 1
        else:
            item_issues[item.item_id].append(error)
    for index, hit in matches.items():
        item = script.items[index]
        seen = observed.items[hit].source_text
        differences = _text_issues(item, seen)
        if differences and recheck and recheck(item, seen):
            continue
        item_issues[item.item_id].extend(differences)
    unexpected = len(observed.items) - len(matches)
    if unexpected:
        issues.append("unexpected_text")
    return len(matches) + recovered, unexpected


def assess(
    original: Image.Image,
    candidate: Image.Image,
    script: PageScript,
    observed: VisionPage | None,
    mask: Image.Image | None = None,
    *,
    printed: dict[str, Box] | None = None,
    recheck=None,
) -> QAReport:
    """Check the final composed image and an independent transcription of that exact image."""
    from .margins import keep

    excluded = [it.approx_bbox for it in script.items if keep(it, original.size)]
    if excluded:
        script = script.model_copy(
            update={"items": [it for it in script.items if not keep(it, original.size)]}
        )
        if observed:
            items = [
                it for it in observed.items if not any(_intersection(it.approx_bbox, bb) for bb in excluded)
            ]
            observed = observed.model_copy(update={"items": items, "has_text": bool(items)})
    _validate_images(original, candidate, mask)
    frame = (0, 0, *original.size)
    size = Size(width=original.width, height=original.height)
    validate_positions(script.items, size)
    if len({item.item_id for item in script.items}) != len(script.items):
        raise DomainError("SCRIPT_DUPLICATE_ITEM", "Item IDs must be unique", 422)

    issues = []
    stats, changes = _scan(original, candidate, script, mask, printed)
    ratio = stats.changed / max(stats.outside, 1)
    mean = stats.total_delta / max(stats.outside, 1)
    if stats.mask_violations:
        issues.append("mask_violation")
    if stats.outside < _area(frame) * _LIMITS.min_background_ratio:
        issues.append("insufficient_background")
    if ratio > _LIMITS.max_outside_ratio or mean > _LIMITS.max_mean_delta:
        issues.append("drift_high")
    if stats.worst_block > _LIMITS.max_block_ratio:
        issues.append("local_drift")
    if not any(changes.values()):
        issues.append("unchanged")

    per_item = {item.item_id: [] for item in script.items}
    for item in script.items:
        x1, y1, x2, y2 = item.approx_bbox
        if min(x2 - x1, y2 - y1) < _LIMITS.min_box_edge:
            per_item[item.item_id].append("tiny_box")
        if item.target_text != item.source_text and changes[item.item_id] < _LIMITS.min_changed_pixels:
            per_item[item.item_id].append("unchanged_item")

    if observed is not None:
        try:
            validate_positions(observed.items, size)
        except DomainError:
            issues.append("invalid_text_location")
            observed = None
    # The shorter translation can occupy a fraction of the original box. Pixel checks still use the source.
    matched, unexpected = _check_text(script, observed, per_item, issues, printed, recheck)
    per_item = {key: values for key, values in per_item.items() if values}
    issues.extend(dict.fromkeys(code for values in per_item.values() for code in values))
    return QAReport(
        passed=not issues,
        issues=issues,
        item_issues=per_item,
        outside_pixels=stats.outside,
        outside_changed_ratio=ratio,
        outside_mean_delta=mean,
        max_block_ratio=stats.worst_block,
        mask_violations=stats.mask_violations if mask is not None else None,
        matched_items=matched,
        unexpected_items=unexpected,
    )
