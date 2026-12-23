"""Local font preferences and conservative style inference for traditional lettering."""

import os
import re
from functools import lru_cache
from pathlib import Path


def handwritten_ink(gray, ink):
    """Look for strokes that cluster near, but not exactly on, the writing axes."""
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
    straight = strength[minor < 0.0524 * major].sum()
    near = strength[minor < 0.325 * major].sum()
    return straight < 0.20 * total and near > 0.48 * total


def text_style(item, source):
    tone = item.tone.casefold()
    if item.block_type == "sfx":
        return "effect"
    if re.search(r"手写|手寫|手書|handwrit", tone) or (source and source.handwritten):
        return "handwriting"
    if re.search(r"内心|內心|心声|心聲|默念|thought|inner monologue", tone):
        return "thought"
    if item.block_type == "narration":
        return "narration"
    if re.search(r"大喊|怒吼|喊叫|shout|yell", tone) or (source and source.bold):
        return "emphasis"
    return "dialogue"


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


def preferred_fonts(style):
    if not style:
        return ()
    return _installed(style, os.environ.get("AINIEE_MANGA_FONT_" + style.upper()))
