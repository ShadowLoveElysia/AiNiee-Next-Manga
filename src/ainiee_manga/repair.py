"""Prepare an inspectable erasure mask and composite only its connected components."""

from dataclasses import dataclass
from PIL import Image, ImageFilter

from . import vision_models
from .errors import DomainError

DEFAULT_OFFSET = 10
_MAX_BLOCK_COVERAGE = 0.86
_EDGE_PAD = 9


def legacy_mask(original, instances):
    if instances is None and original.height <= 2048 and vision_models._model("ctd"):
        return vision_models.text_regions(original)[1]
    return None


@dataclass
class Removal:
    ink: int
    em: int | None
    mask: Image.Image
    fill: tuple | Image.Image | None
    mode: str
    prefer_lama: bool = False


def _expanded(mask, offset):
    import cv2
    import numpy as np

    # The offset contributes to an odd kernel diameter, not a pixel radius.
    pixels = np.asarray(mask)
    if offset:
        diameter = max(3, 2 * (int(offset * 0.3) // 2) + 1)
        pixels = cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter,) * 2))
    return Image.fromarray(cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))))


def ink_components(strokes, scope):
    """BallonsTranslator's binary XOR criterion for assigning ink to a mask."""
    import cv2
    import numpy as np

    count, labels = cv2.connectedComponents(strokes)
    covered = np.bincount(labels[scope], minlength=count)
    owned = 2 * covered > np.bincount(labels.ravel(), minlength=count)
    owned[0] = False
    return labels, owned, covered


def _paper_fringe(tile, paper, raw, mask):
    """Follow faint stroke edges on flat paper without expanding into nearby artwork."""
    if max(paper[:3]) - min(paper[:3]) > 8 or 16 < paper[1] < 239 or tile.getextrema()[3][0] < 255:
        return mask
    try:
        import cv2
        import numpy as np
    except ImportError:
        return mask

    gray = np.asarray(tile.convert("L"))
    level = round(0.299 * paper[0] + 0.587 * paper[1] + 0.114 * paper[2])
    outside = np.asarray(mask) == 0
    samples = np.count_nonzero(outside)
    if not samples or np.count_nonzero(outside & (cv2.absdiff(gray, level) > 8)) > 0.1 * samples:
        return mask

    strokes = np.asarray(raw)
    labels, owned, covered = ink_components(strokes, ~outside)
    # A tiny punctuation mark may only graze the mask. Complete it when
    # every remaining pixel lies within two pixels of the detection.
    close = cv2.dilate(np.asarray(mask), np.ones((5, 5), "uint8"))
    enclosed = covered > 0
    enclosed[labels[close == 0]] = False
    owned |= enclosed
    owned[0] = False
    seeds = owned[labels]
    del labels
    if not seeds.any():
        return mask
    other = (strokes > 0) & ~seeds
    result = np.array(mask)
    seeds &= ~outside
    near = cv2.dilate(seeds.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    if other.any():
        # Preserve lines entering the mask from outside, including their soft edges.
        other = other.astype("uint8")
        result[cv2.dilate(other, np.ones((3, 3), "uint8")) > 0] = 0
        near[cv2.dilate(other, np.ones((7, 7), "uint8")) > 0] = 0
    contrast = cv2.subtract(level, gray) if level >= 128 else cv2.subtract(gray, level)
    count, labels = cv2.connectedComponents(((contrast > 1) & (near > 0)).astype("uint8"))
    attached = np.zeros(count, bool)
    attached[labels[seeds]] = True
    attached[0] = False
    result[attached[labels]] = 255
    return Image.fromarray(result)


def _thin_rules(gray, clear):
    """Preserve narrow, independent lines entering the sampling collar."""
    import cv2
    import numpy as np

    contrast = cv2.absdiff(gray, cv2.medianBlur(gray, 5))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(((contrast > 3) & clear).astype(np.uint8))
    if count > 4096:
        return np.zeros_like(clear)
    w, h = stats[:, 2], stats[:, 3]
    lines = (np.maximum(w, h) >= 16) & (np.maximum(w, h) >= 6 * np.minimum(w, h))
    lines[0] = False
    rules = lines[labels]
    # Continue the line through a gradient only along stretches of constant intensity.
    for shape in ((1, 31), (31, 1)):
        kernel = np.ones(shape, np.uint8)
        level = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
        aligned = cv2.dilate(rules.astype(np.uint8), kernel, iterations=2) > 0
        rules |= aligned & (level <= 1)
    return rules & clear


def _texture_mask(tile, mask):
    """Distinguish a white stroke rim from the gradient or texture beyond it."""
    import cv2
    import numpy as np

    if min(tile.size) < 12 or tile.width * tile.height > 1_000_000 or tile.getextrema()[3][0] < 255:
        return None
    gray = np.asarray(tile.convert("L"))
    pixels = np.asarray(mask)
    clear = pixels == 0
    if clear.mean() < 1 - _MAX_BLOCK_COVERAGE or clear.all():
        return None
    if np.mean(gray[clear] < 245) < 0.07 or np.mean(gray[clear] > 10) < 0.07:
        return None
    distance = cv2.distanceTransform(clear.astype(np.uint8), cv2.DIST_L2, 5)
    near = clear & (distance <= 2)
    far = (distance > 5) & (distance <= 12)
    rim, outer = gray[near], gray[far]
    if min(rim.size, outer.size) < 64:
        return None
    # Compare both polarities. A bright glyph on dark paper may be bordered in black.
    if np.mean(rim < 11) > np.mean(outer < 11) + 0.10 and rim.mean() < outer.mean() - 4:
        gray, rim, outer = 255 - gray, 255 - rim, 255 - outer
    # A few page rules on plain white paper should not trigger texture synthesis.
    low, high = np.percentile(outer, (5, 95))
    light = low >= 150 and high - low >= 10 and np.mean(outer < 245) >= 0.10
    outlined = np.mean(rim >= 245) - np.mean(outer >= 245) > 0.12 and rim.mean() > outer.mean() + 4
    # Short runs beside line art do not provide reliable background samples.
    if low > 150 and np.mean(outer < 145) > 0.02 and outer.size < 512:
        return None
    # A thick outline can occupy the entire first ring. Use the background
    # median instead of a bright percentile contaminated by that outline.
    level = np.median(outer)
    bright = gray >= min(225, max(145, level + 35))
    on_dark = level < 200 and np.mean(bright[~clear]) > 0.08
    gradient = high < 235 and high - low >= 10 and low > 12
    if not (light or outlined or on_dark or gradient):
        return None
    if on_dark:
        # Follow the white outline, stopping before other disconnected highlights.
        labels, owned, _ = ink_components(bright.astype(np.uint8), ~clear)
        attached = np.zeros_like(owned)
        attached[labels[~clear]] = True
        attached[0] = False
        extra = (owned[labels] | ((distance <= 12) & attached[labels])) & (distance <= 14)
        extra = cv2.dilate(extra.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        radius = 16
    else:
        extra = gray >= 155 if (light or outlined) else np.zeros_like(clear)
        radius = 7 if outlined else 4
        fringe = gray[(distance > 5) & (distance <= 7)]
        if outlined and fringe.size and np.mean(fringe > 248) > 0.5:
            radius = 11
    if light or outlined:
        extra &= ~_thin_rules(gray, clear)
        # Leave original midtones beside exposed line art. Only the bright
        # part of the outline can safely continue up to a dark stroke.
        if low > 150:
            lines = ((gray < 145) & clear).astype(np.uint8)
            along = cv2.dilate(lines, np.ones((11, 11), np.uint8)) > 0
            extra &= ~along | (gray > 248)
    # Keep the nearest complete rings when the detection itself is tight.
    for step in range(radius, 0, -1):
        result = np.where(extra & (distance <= step), np.uint8(255), pixels)
        if np.count_nonzero(result) <= _MAX_BLOCK_COVERAGE * result.size:
            return Image.fromarray(result)
    return mask


def _aligned_screen(tile, mask, screen):
    """Reject a plausible repeat period if it drifts out of phase inside the crop."""
    import numpy as np

    clear = np.asarray(mask) == 0
    actual = np.asarray(tile.convert("RGB"))[clear].astype(np.float32)
    error = np.abs(actual - screen[clear])
    return len(actual) >= 64 and np.mean(error) <= 6 and np.percentile(error, 95) <= 15


def _framed_mask(original, box, mask, panel):
    """Inspect the outside of a tight crop without authorizing any new exterior pixels."""
    import cv2
    import numpy as np
    from .quality import _intersection

    # Only borrow context if the crop itself shows an outline. Nearby artwork
    # outside a flat label is not evidence that the label needs a larger mask.
    distance = cv2.distanceTransform((np.asarray(mask) == 0).astype(np.uint8), cv2.DIST_L2, 5)
    with original.crop(box) as crop:
        gray = np.asarray(crop.convert("L"))
    rim = gray[(distance > 0) & (distance <= 2)]
    outer = gray[distance > 3]
    if min(rim.size, outer.size) < 16 or abs(float(np.median(rim)) - np.median(outer)) < 20:
        return None
    bounds = patch_bounds(box, original.size)
    if panel:
        bounds = _intersection(bounds, panel)
    if bounds == box:
        return None
    x, y = box[0] - bounds[0], box[1] - bounds[1]
    with original.crop(bounds) as frame, Image.new("L", frame.size) as expanded:
        expanded.paste(mask, (x, y))
        refined = _texture_mask(frame, expanded)
        if refined is not None:
            cropped = refined.crop((x, y, x + mask.width, y + mask.height))
            if cropped.histogram()[255] > _MAX_BLOCK_COVERAGE * mask.width * mask.height:
                raise DomainError(
                    "BACKGROUND_COMPLEX", "Expand the crop to separate the outline from artwork"
                )
            return cropped
    return None


def refine_texture(tile, removal, *, original=None, box=None, panel=None):
    if removal.prefer_lama or removal.mode == "tone":
        return
    refined = _texture_mask(tile, removal.mask)
    if original is not None and box is not None and max(tile.size) <= 1024:
        coverage = removal.mask.histogram()[255] / (tile.width * tile.height)
        if coverage > 0.65 and refined is None and removal.mode == "blocks":
            refined = _framed_mask(original, box, removal.mask, panel)
    if refined is not None:
        removal.mask = refined
        if removal.mode == "solid" and original is not None and box is not None and removal.ink == 0:
            from .traditional import _screen_tone

            screen = _screen_tone(original, box)
            if screen is not None and _aligned_screen(tile, refined, screen):
                removal.fill = Image.fromarray(screen)
                removal.mode = "tone"
                return
        removal.fill = None
        removal.mode = "blocks"
        removal.prefer_lama = True


def patch_bounds(box, size):
    x, y, r, b = box
    return (
        max(0, x - _EDGE_PAD),
        max(0, y - _EDGE_PAD),
        min(size[0], r + _EDGE_PAD),
        min(size[1], b + _EDGE_PAD),
    )


def _clipped_strokes(gray, mask, support):
    """A stroke may cross the OCR box, but not run into the outer context or a ruling."""
    import cv2
    import numpy as np

    ink = gray < 155
    labels, owned, covered = ink_components(ink.astype(np.uint8), mask)
    sizes = np.bincount(labels.ravel())
    evidence = np.bincount(labels[support], minlength=len(sizes))
    owned &= (covered < sizes) & (covered >= sizes * 0.65) & (evidence >= sizes * 0.25)
    owned[labels[:2]] = owned[labels[-2:]] = False
    owned[labels[:, :2]] = owned[labels[:, -2:]] = False
    if not owned.any():
        return None
    guard = ink & ~owned[labels] & ~mask
    affected = cv2.dilate(guard.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    owned[labels[affected]] = False
    if not owned.any():
        return None
    return cv2.dilate(owned[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def edge_patch(original, box, removal, support, panel):
    """Only extend an automatic repair where an owned stroke or its white rim was clipped."""
    import cv2
    import numpy as np
    from .quality import _intersection

    if removal.mode == "tone" or removal.ink or max(support.size) > 1024:
        return None
    bounds = patch_bounds(box, original.size)
    if panel:
        bounds = _intersection(bounds, panel)
    x, y, r, b = box
    a, t, c, d = bounds
    pad = ((y - t, d - b), (x - a, c - r))
    with original.crop(bounds) as frame:
        if frame.getextrema()[3][0] < 255:
            return None
        gray = np.asarray(frame.convert("L"))
    mask = np.pad(np.asarray(removal.mask) > 0, pad)
    if removal.prefer_lama:
        if np.mean(gray < 145) > 0.35:
            return None
        # Continue only a pale fringe at the cut, never a dark core outside the box.
        outside = np.ones_like(mask)
        outside[y - t : b - t, x - a : r - a] = False
        core = mask & (gray < 155)
        edge = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        near = cv2.dilate(core.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        extra = outside & edge & near & (gray >= 200)
    elif np.mean(gray >= 239) >= 0.70:
        extra = _clipped_strokes(gray, mask, np.pad(np.asarray(support) > 0, pad))
    else:
        return None
    if extra is None or not (extra & ~mask).any():
        return None
    return bounds, Image.fromarray((mask | extra).astype(np.uint8) * 255)


def _tone_outline(tile, mask, tone):
    """Stop at the first ring that already matches the adjacent screen."""
    import cv2
    import numpy as np

    gray = np.asarray(tile.convert("L"))
    expected = np.asarray(tone.convert("L"))
    pixels = np.array(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for depth in range(3):
        ring = (cv2.dilate(pixels, kernel) > 0) & (pixels == 0)
        if ring.sum() < 16:
            break
        actual, reference = gray[ring], expected[ring]
        excess = (actual >= 245).mean() - (reference >= 245).mean()
        if actual.mean() - reference.mean() < (5 if depth else 12) or excess < (0.02 if depth else 0.08):
            break
        # A neighbouring line may run into the same rim. Keep its dark core.
        pixels[ring & (gray >= 100)] = 255
    return Image.fromarray(pixels)


def note_mask(original, box):
    """Keep dark lettering isolated from artwork entering a recovered crop."""
    import cv2
    import numpy as np

    x, y, r, b = box
    w, h = r - x, b - y
    if min(w, h) > 96 or max(w, h) > 640 or min(x, y, original.width - r, original.height - b) < 6:
        return None
    with original.crop((x - 6, y - 6, r + 6, b + 6)) as region:
        gray = np.array(region.convert("L"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 135).astype(np.uint8))
    if count > 512:
        return None
    keep = np.zeros(count, bool)
    for i, (a, t, width, height, area) in enumerate(stats[1:], 1):
        if min(a, t, w + 12 - a - width, h + 12 - t - height) < 2 or area < 5:
            continue
        if not (4 <= a and 4 <= t and a + width <= w + 8 and t + height <= h + 8):
            continue
        if width > 0.7 * w and height < 3 or height > 0.7 * h and width < 3:
            continue
        keep[i] = True
    ink = keep[labels]
    core = labels[6:-6, 6:-6]
    if keep[core].sum() < 0.72 * np.count_nonzero(core):
        return None
    if not 0.035 <= ink.sum() / (w * h) <= 0.43:
        return None
    surrounding = (labels > 0) & ~ink
    mask = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    mask[surrounding] = 0
    return Image.fromarray(255 * mask[6:-6, 6:-6])


def isolated_note(original, box, support):
    """Recover ink on plain paper without erasing an adjacent border or illustration."""
    import cv2
    import numpy as np

    x, y, r, b = box
    w, h = r - x, b - y
    pad = 14
    if min(w, h) < 24 or max(w, h) > 640 or min(x, y, original.width - r, original.height - b) < pad:
        return None
    with original.crop((x - pad, y - pad, r + pad, b + pad)) as tile:
        if tile.getextrema()[3][0] < 255:
            return None
        gray = np.asarray(tile.convert("L"))
    if np.mean(gray[pad:-pad, pad:-pad] >= 245) < 0.70:
        return None
    scope = np.pad(np.asarray(support) > 0, pad)
    ink = gray < 155
    labels, owned, covered = ink_components(ink.astype(np.uint8), scope)
    if len(owned) > 1024:
        return None
    # A small dakuten can straddle the detector mask. Never connect it to a ruling.
    sizes = np.bincount(labels.ravel())
    owned |= (sizes < 70) & (covered >= 0.4 * sizes)
    owned[0] = False
    owned[labels[[0, -1], :]] = False
    owned[labels[:, [0, -1]]] = False
    selected = owned[labels]
    if not 0.04 <= selected.sum() / (w * h) <= 0.32 or np.count_nonzero(ink & scope & ~selected) > 6:
        return None
    kernel = np.ones((3, 3), np.uint8)
    stroke = cv2.dilate(selected.astype(np.uint8), kernel, iterations=2)
    guard = cv2.dilate((ink & ~selected).astype(np.uint8), kernel)
    if np.any(selected & guard):
        return None
    # Keep the antialiasing margin off neighboring artwork.
    stroke[guard > 0] = 0
    ring = (cv2.dilate(stroke, kernel) > 0) & (stroke == 0)
    paper = ring & (guard == 0)
    if paper.sum() < max(32, ring.sum() * 0.90) or np.mean(gray[paper] >= 247) < 0.99:
        return None
    a, t, width, height = cv2.boundingRect(stroke)
    if min(a, t, stroke.shape[1] - a - width, stroke.shape[0] - t - height) < 2:
        return None
    left, top = min(pad, a), min(pad, t)
    right, bottom = max(w + pad, a + width), max(h + pad, t + height)
    bounds = x - pad + left, y - pad + top, x - pad + right, y - pad + bottom
    return bounds, Image.fromarray(stroke[top:bottom, left:right] * 255)


def complete_note_strokes(tile, support):
    """Finish detached portions of a supported stroke only on verified white paper."""
    import cv2
    import numpy as np

    if max(tile.size) > 640 or min(tile.size) < 24 or tile.getextrema()[3][0] < 255:
        return
    gray = np.asarray(tile.convert("L"))
    if np.mean(gray >= 239) < 0.70:
        return
    ink = gray < 155
    scope = np.asarray(support) > 0
    labels, owned, covered = ink_components(ink.astype(np.uint8), scope)
    if len(owned) > 1024:
        return
    owned[labels[[0, -1], :]] = False
    owned[labels[:, [0, -1]]] = False
    owned &= covered < np.bincount(labels.ravel())
    if not owned.any():
        return
    # Reject entire components near foreign ink, including thin line art crossing the crop.
    kernel = np.ones((3, 3), np.uint8)
    selected = owned[labels]
    foreign = (ink & ~selected).astype(np.uint8)
    owned[labels[cv2.dilate(foreign, kernel, iterations=4) > 0]] = False
    expanded = cv2.dilate(selected.astype(np.uint8), kernel, iterations=2)
    ring = (cv2.dilate(expanded, kernel) > 0) & (expanded == 0)
    uncertain = cv2.dilate((ring & (gray < 205)).astype(np.uint8), kernel, iterations=3)
    owned[labels[uncertain > 0]] = False
    if owned.any():
        with Image.fromarray(owned[labels].astype(np.uint8) * 255) as extra:
            support.paste(255, (0, 0, *tile.size), extra)


def _column_strokes(raw, support):
    """Complete glyphs inside long margin columns without extending into ruling."""
    import numpy as np
    import cv2

    ink = np.asarray(raw)
    scope = np.asarray(support) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    if count > 4096:
        return support
    owned = np.bincount(labels[scope], minlength=count) > stats[:, 4] * 0.55
    owned[0] = False
    owned[labels[[0, -1], :]] = False
    owned[labels[:, [0, -1]]] = False
    owned &= (stats[:, 3] <= raw.width * 1.25) & (stats[:, 2] <= raw.width * 0.90)
    return Image.fromarray(np.where(owned[labels], np.uint8(255), np.asarray(support)))


def plan(
    tile, original, box, detected=None, *, support=None, offset=DEFAULT_OFFSET, note=False, safe_note=False
):
    from .traditional import _ink_style, _screen_tone

    if note and support is None:
        isolated = note_mask(original, box)
        if isolated is not None:
            return Removal(0, min(tile.size), isolated, None, "blocks")
        if safe_note:
            raise DomainError("BACKGROUND_COMPLEX", "Cannot separate recovered lettering from artwork")
    ink, em, solid, paper, raw = _ink_style(tile)
    if support is not None:
        if solid and tile.height >= 6 * tile.width and offset >= DEFAULT_OFFSET:
            support = _column_strokes(raw, support)
        from PIL import ImageChops

        strokes = ImageChops.darker(raw, support.filter(ImageFilter.MaxFilter(5)))
        mask = _expanded(ImageChops.lighter(support, strokes), offset)
    elif solid:
        mask = raw.filter(ImageFilter.MaxFilter(5)) if offset == DEFAULT_OFFSET else _expanded(raw, offset)
    if solid:
        if offset >= DEFAULT_OFFSET:
            mask = _paper_fringe(tile, paper, raw, mask)
        return Removal(ink, em, mask, paper, "solid")
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise DomainError("BACKGROUND_COMPLEX", "OpenCV is required for textured backgrounds") from exc

    if support is None:
        # Separate ink before dilation so that halftone dots cannot join the strokes.
        gray = np.array(tile.convert("L"))
        limit = int(np.median(gray))
        dark = gray < min(145, limit - 65) if ink == 0 else gray > max(110, limit + 65)
        if not dark.any() or dark.mean() > 0.48:
            raise DomainError("BACKGROUND_COMPLEX", "Review the text area before inpainting")
        pixels = dark.astype(np.uint8) * 255
        if detected is not None:
            nearby = cv2.dilate(np.array(detected.crop(box)), np.ones((5, 5), np.uint8))
            refined = cv2.bitwise_and(pixels, nearby)
            if refined.sum() >= 0.85 * pixels.sum():
                pixels = refined
        mask = _expanded(Image.fromarray(pixels), offset)
    tone = _screen_tone(original, box) if ink == 0 else None
    if tone is None and ink == 0 and support is not None:
        from .screen import periodic_fill

        tone = periodic_fill(tile, mask)
    if tone is not None:
        screen = Image.fromarray(tone)
        if support is None and offset == DEFAULT_OFFSET:
            halo = cv2.dilate(pixels, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            mask = Image.fromarray(halo)
        elif support is not None and offset >= DEFAULT_OFFSET:
            mask = _tone_outline(tile, mask, screen)
        return Removal(ink, em, mask, screen, "tone")
    if np.mean(np.asarray(mask) > 0) > _MAX_BLOCK_COVERAGE:
        raise DomainError("BACKGROUND_COMPLEX", "Not enough surrounding paper")
    if support is not None and offset >= DEFAULT_OFFSET:
        refined = _paper_fringe(tile, paper, raw, mask)
        if np.mean(np.asarray(refined) > 0) <= _MAX_BLOCK_COVERAGE:
            mask = refined
    if support is not None and ink == 0:
        mask = _keep_dot_patterns(tile, mask)
    return Removal(ink, em, mask, None, "blocks")


def _components(mask):
    import cv2
    import numpy as np

    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask), connectivity=8)
    if count > 129:
        raise DomainError("BACKGROUND_COMPLEX", "Too many disconnected regions to repair", 422)
    return labels, stats[1:]


def _repeated_dots(gray, part):
    """Screen dots repeat across both axes. A row of punctuation alone does not."""
    import cv2
    import numpy as np

    _, ink = cv2.threshold(np.where(part, gray, 255), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    areas = cv2.connectedComponentsWithStats(ink)[2][1:, cv2.CC_STAT_AREA]
    if len(areas) < 12 or areas.max() > 3 * np.median(areas):
        return False
    for values, inside in ((gray, part), (gray.T, part.T)):
        errors = []
        for step in range(1, min(12, values.shape[1] // 3) + 1):
            valid = inside[:, step:] & inside[:, :-step]
            if valid.sum() < part.sum() / 3:
                return False
            errors.append(cv2.absdiff(values[:, step:], values[:, :-step])[valid].mean())
        if errors[0] < 8 or min(errors[2:]) >= 0.8 * errors[0]:
            return False
    return True


def _keep_dot_patterns(tile, mask):
    import numpy as np

    labels, stats = _components(mask)
    if len(stats) < 2:
        return mask
    keep = np.zeros(len(stats) + 1, bool)
    for index, (x, y, w, h, _) in enumerate(stats, 1):
        if min(w, h) < 12 or max(w, h) > 96:
            continue
        part = labels[y : y + h, x : x + w] == index
        with tile.crop((x, y, x + w, y + h)) as crop:
            keep[index] = _repeated_dots(np.asarray(crop.convert("L")), part)
    if not keep.any() or keep[1:].all():
        return mask
    return Image.fromarray(np.where(keep[labels], np.uint8(0), np.asarray(mask)))


def _blocks(mask, *, joint=False):
    import cv2
    import numpy as np

    labels, stats = _components(mask)
    if len(stats) > 1:
        # MTU groups compact same-region lettering. Use actual ink area here so
        # sparse, nested components stay independent. Leave context at 1:1 scale.
        x, y, r, b = mask.getbbox()
        area = int(stats[:, cv2.CC_STAT_AREA].sum())
        if max(r - x, b - y) <= 448 and (joint or (r - x) * (b - y) <= 2.5 * area):
            yield (x, y, r, b), np.asarray(mask)[y:b, x:r]
            return
    for i, row in enumerate(stats, 1):
        x, y, w, h, _ = map(int, row)
        yield (x, y, x + w, y + h), (labels[y : y + h, x : x + w] == i).astype(np.uint8) * 255


def _repair_block(original, box, pixels, panel, covered, origin, *, prefer_lama=False):
    import cv2
    import numpy as np

    x, y, r, b = box
    left, top, right, bottom = panel or (0, 0, *original.size)
    area = max(left, x - 6), max(top, y - 6), min(right, r + 6), min(bottom, b + 6)
    pos = x - area[0], y - area[1]
    with original.crop(area) as frame:
        rgb = np.array(frame.convert("RGB"))
    local = np.zeros(rgb.shape[:2], np.uint8)
    a, c = pos
    local[c : c + b - y, a : a + r - x] = pixels
    # Exclude every neighbouring letter from the sampling ring and Telea's
    # input, but only composite the current component.
    nearby = tuple(v - origin[i % 2] for i, v in enumerate(area))
    with covered.crop(nearby) as holes:
        excluded = np.asarray(holes)
    ring = (cv2.dilate(local, np.ones((7, 7), np.uint8)) > 0) & (excluded == 0)
    samples = ring.sum()
    if samples >= 16:
        background = rgb[ring].astype(np.float32)
        color = np.median(background, axis=0)
        error = np.abs(background - color)
        uniform = error.max() <= 16 or (error.mean(axis=0).max() < 10 and error.max() <= 64)
        if (not prefer_lama and uniform) or error.max() == 0:
            return Image.new("RGB", (r - x, b - y), tuple(map(int, color))), "solid"
    if not prefer_lama and samples >= 16:
        # A smooth gradient is cheaper to interpolate locally than to synthesize.
        rows, cols = np.where(ring)
        coords = np.column_stack((rows, cols, np.ones(len(rows))))
        plane, _, rank, _ = np.linalg.lstsq(coords, background, rcond=None)
        if rank == 3 and np.max(np.abs(coords @ plane - background)) <= 16:
            return _telea(rgb, excluded, pos, pixels.shape), "telea"
    result = vision_models.inpaint(original, box, pixels, panel=panel, context=(covered, origin))
    if result is not None:
        if prefer_lama and samples >= 64:
            # A smooth surrounding band cannot support isolated dark or bright
            # marks. Bound only outliers to the local palette, never cross a rule.
            low, high = np.percentile(background, (2, 98), axis=0)
            if np.max(high - low) <= 64 and np.max(np.ptp(background, axis=0)) <= 96:
                values = np.asarray(result)
                if np.any((values < low - 6) | (values > high + 6)):
                    result.close()
                    result = Image.fromarray(np.clip(values, low - 6, high + 6).astype(np.uint8))
        return result, "lama"
    return _telea(rgb, excluded, pos, pixels.shape), "telea"


def _telea(rgb, local, pos, shape):
    import cv2

    x, y = pos
    h, w = shape
    result = cv2.inpaint(rgb, local, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(result[y : y + h, x : x + w])


def protect_alpha(tile, mask):
    if tile.mode == "RGBA" and tile.getextrema()[3][0] < 255:
        with tile.getchannel("A").point([255] * 255 + [0]) as transparent:
            mask.paste(0, (0, 0, *tile.size), transparent)
        if mask.getbbox() is None:
            raise DomainError("BACKGROUND_COMPLEX", "Transparent lettering area")


def apply(tile, original, box, removal, checkpoint, *, panel=None):
    protect_alpha(tile, removal.mask)
    if removal.fill is not None:
        tile.paste(removal.fill, (0, 0, *tile.size), removal.mask)
        return [removal.mode]
    methods = []
    for local, pixels in _blocks(removal.mask, joint=removal.prefer_lama):
        checkpoint()
        absolute = tuple(v + box[i % 2] for i, v in enumerate(local))
        result, method = _repair_block(
            original, absolute, pixels, panel, removal.mask, box[:2], prefer_lama=removal.prefer_lama
        )
        with result:
            tile.paste(result, local, Image.fromarray(pixels))
        methods.append(method)
    return methods
