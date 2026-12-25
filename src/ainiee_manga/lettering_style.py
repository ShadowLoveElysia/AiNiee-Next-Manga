"""Local font preferences and conservative style inference for traditional lettering."""

import os
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from statistics import median

# At small sizes a heavier face tends to close the counters of dense characters.
_BOLD_BODY_MIN = 24
_SHOUT = re.compile(r"大喊|怒吼|喊叫|shout|yell", re.IGNORECASE)


def _regular_grid(ink):
    """Four equally spaced glyph bands with similar heights suggest typeset text."""
    import numpy as np

    for axis in (0, 1):
        profile = ink.sum(axis=axis)
        visible = profile > profile.max() * 0.06
        bands = np.flatnonzero(np.diff(np.r_[False, visible, False])).reshape(-1, 2)
        if len(bands) < 4:
            continue
        lengths = bands[:, 1] - bands[:, 0]
        steps = np.diff(bands[:, 0])
        pitch, height = np.median(steps), np.median(lengths)
        if height < 10:
            continue
        if np.ptp(steps) <= 0.12 * pitch and np.ptp(lengths) <= 0.18 * height:
            return True
        if (
            len(bands) >= 7
            and np.mean(abs(steps - pitch) <= 0.15 * pitch) >= 0.85
            and (np.mean(abs(lengths - height) <= 0.15 * height) >= 0.80)
        ):
            return True
    return False


def handwritten_ink(gray, ink, *, annotation=False):
    """Distinguish a pen stroke from the contrasting stems of small printed type."""
    import cv2
    import numpy as np

    if ink.size > 1_000_000 or np.count_nonzero(ink) < 160:
        return False
    support = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    paper = np.where(support > 0, gray, 255 if np.median(gray) >= 125 else 0)
    dx = np.abs(cv2.Sobel(paper, cv2.CV_32F, 1, 0))
    dy = np.abs(cv2.Sobel(paper, cv2.CV_32F, 0, 1))
    strength = np.hypot(dx, dy)
    total = strength.sum()
    if not total:
        return False
    # Printed strokes have a sharp peak within 3 degrees. Rounded display
    # faces and halftones lack the broader peak within 18 degrees as well.
    minor, major = np.minimum(dx, dy), np.maximum(dx, dy)
    straight = strength[minor < 0.0524 * major].sum() / total
    near = strength[minor < 0.325 * major].sum() / total
    if straight >= 0.20 or near < 0.38 or _regular_grid(ink):
        return False
    if annotation and near > 0.48:
        return True

    # Local maxima of the distance transform approximate the pen radius. A white
    # rim keeps strokes clipped by the crop from inflating the measurement.
    distance = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)
    peaks = distance[(distance > 0) & (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8)))]
    if peaks.size < 72:
        return False
    radius = float(peaks.mean())
    variation = float(peaks.std()) / radius
    if variation <= 0.22 and radius >= 1.3 and (straight < 0.16 or near > 0.55):
        return True
    # Fine notes lose their width signal when downsampled. Only accept
    # broader width variation with strong evidence of freehand directions.
    if straight >= 0.12 or near < 0.40:
        return False
    if variation <= 0.24 or (straight < 0.08 and variation <= 0.30 and (radius >= 1.7 or straight < 0.07)):
        return True
    return bool(straight < 0.10 and near >= 0.50 and radius < 1.8)


def dialogue_weights(items, sources):
    """Compare like-sized print. Never change the measurements cached with the clean plate."""
    samples = {}
    for item in items:
        src = sources.get(item.item_id)
        if not src or src.size is None or src.weight is None or src.handwritten or _SHOUT.search(item.tone):
            continue
        if item.tone == "标题" or re.search("[!！]{2}", item.target_text):
            continue
        samples.setdefault(src.size, []).append(src.weight)

    baselines = {}
    adjusted = sources.copy()
    for item in items:
        key = item.item_id
        src = sources.get(key)
        if not src or src.size is None or not src.bold or src.weight is None:
            continue
        if src.handwritten or re.search("[!！]", item.target_text):
            continue
        if src.size not in baselines:
            nearby = [
                w
                for size, weights in samples.items()
                if 0.75 * src.size <= size <= src.size / 0.75
                for w in weights
            ]
            # No reliable peers on sparse pages. Require a clearly heavy stroke.
            baselines[src.size] = median(nearby) * 1.12 if len(nearby) >= 3 else 0.10
        adjusted[key] = replace(src, emphasis=src.weight >= baselines[src.size])
    return adjusted


def _heavy_dialogue(source, text, options):
    if not source or source.size is None or not source.bold:
        return False
    if not options:
        return True
    if source.size < _BOLD_BODY_MIN and not re.search("[!！]", text):
        return False
    return options.font != "auto" or source.emphasis is not False


def handwritten_source(item, source):
    # Repeated punctuation can mimic a pen of constant width, especially in short dialogue.
    if not source or not source.handwritten or _SHOUT.search(item.tone):
        return False
    letters = sum(c.isalpha() for c in item.source_text)
    minimum = 3 if source.size is None or source.size < _BOLD_BODY_MIN and source.bold else 1
    return letters >= minimum and letters * 2 >= len(item.source_text.strip())


def text_style(item, source, options=None, *, outside=False):
    tone = item.tone.casefold()
    if tone == "标题":
        return "title"
    if item.block_type == "sfx":
        return "effect"
    emphatic = _SHOUT.search(tone) or _heavy_dialogue(source, item.target_text, options)
    if options and options.font != "auto" and item.block_type == "dialogue":
        if options.font == "rounded" and emphatic:
            return "emphasis"
        return options.font
    if re.search(r"手写|手寫|手書|handwrit", tone) or handwritten_source(item, source):
        if (
            outside
            and options
            and options.font == "auto"
            and item.block_type == "dialogue"
            and not os.environ.get("AINIEE_MANGA_FONT_HANDWRITING")
        ):
            return "xiaolai"
        return "handwriting"
    if re.search(r"恳求|懇求|哀求|悲伤|悲傷|抒情|pleading|sorrow", tone):
        return "serif"
    if re.search(r"搞笑|可爱|可愛|撒娇|撒嬌|comic|playful", tone):
        return "pop"
    if re.search(r"内心|內心|心声|心聲|默念|thought|inner monologue", tone):
        return "thought"
    if item.block_type == "narration":
        return "narration"
    if (
        options
        and source
        and source.size is not None
        and source.size >= 40
        and re.search(
            r"求求你|拜托你|懇求|お願いだから|どうか|幸せにして", item.source_text + item.target_text
        )
    ):
        return "serif"
    if emphatic:
        return "emphasis"
    return "dialogue"


def outline_mask(alpha, stroke):
    if not stroke:
        return alpha
    if stroke == 1:
        from PIL import ImageFilter

        return alpha.filter(ImageFilter.MaxFilter(3))
    import cv2
    import numpy as np
    from PIL import Image

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke + 1,) * 2)
    return Image.fromarray(cv2.dilate(np.asarray(alpha), kernel))


def outline_width(clean, bounds, alpha, color, minimum):
    """Measure contrast beneath the lettering, without sampling unrelated panel edges."""
    import numpy as np

    x, y, r, b = alpha.getbbox()
    room = min(x, y, alpha.width - r, alpha.height - b)
    cap = min(3, round(alpha.info["font_size"] / 12), room)
    if cap <= minimum or (r - x) * (b - y) > 1_000_000:
        return minimum
    window = (x - cap, y - cap, r + cap, b + cap)
    a, t = bounds[:2]
    with clean.crop((a + x - cap, t + y - cap, a + r + cap, t + b + cap)) as tile:
        gray = np.asarray(tile.convert("L"))
    nearby = np.asarray(outline_mask(alpha.crop(window), cap)) > 0
    values = gray[nearby]
    contrast = values if color == 0 else 255 - values
    if np.mean(contrast < 145) >= 0.08 or contrast.std() >= 48:
        return cap
    return minimum


_WINDOWS_FACES = {
    "handwriting": ("STKAITI.TTF", "simkai.ttf", "kaiu.ttf"),
    "narration": ("simsun.ttc", "mingliu.ttc"),
    "thought": ("msyhl.ttc", "msjhl.ttc"),
    "effect": ("STXINGKA.TTF", "simhei.ttf"),
}
_OTHER_FACES = {
    "handwriting": (
        "/System/Library/Fonts/Supplemental/Kaiti.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttf",
    ),
    "narration": (
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ),
}


@lru_cache(maxsize=24)
def _installed(style, override):
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    paths = [Path(override)] if override else []
    paths.extend(windows / name for name in _WINDOWS_FACES.get(style, ()))
    paths.extend(Path(p) for p in _OTHER_FACES.get(style, ()))
    return tuple(p for p in paths if p.is_file())


_ROUNDED = "ResourceHanRoundedCN-Medium.ttf"
_BOLD = "ResourceHanRoundedCN-Bold.ttf"
_SERIF = "SourceHanSerifCN-Medium.otf"
_SANS = "SourceHanSansCN-Medium.otf"
_BUNDLED = {
    "dialogue": _ROUNDED,
    "rounded": _ROUNDED,
    "emphasis": _BOLD,
    "title": _BOLD,
    "pop": _BOLD,
    "effect": _BOLD,
    "sans": _SANS,
    "handwriting": "LXGWWenKai-Regular.ttf",
    "xiaolai": "Xiaolai-Regular.ttf",
    "thought": _SERIF,
    "serif": _SERIF,
    "narration": _SERIF,
}


def preferred_fonts(style, bundled=False):
    override = os.environ.get("AINIEE_MANGA_FONT_" + style.upper()) if style else None
    if not bundled:
        return _installed(style, override) if style else ()
    folder = Path(__file__).with_name("fonts")
    choices = [Path(override)] if override and Path(override).is_file() else []
    faces = [_BUNDLED.get(style, _ROUNDED)]
    if style == "xiaolai":
        faces.append(_BUNDLED["handwriting"])
    for name in dict.fromkeys((*faces, _SANS)):
        candidate = folder / name
        if candidate.is_file():
            choices.append(candidate)
    return (*choices, *_installed(style, None))
