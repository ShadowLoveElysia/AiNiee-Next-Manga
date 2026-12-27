"""CPU-only cross-checks for the host-verified manga-ocr-charspot-v2-base ONNX bundle."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from threading import Lock

from PIL import Image

from . import vision_models
from .errors import DomainError
from .quality import Box

_LOCK = Lock()
_CELL = 16
_BUDGET = 256
_MAX_CROP_PIXELS = 8_000_000
_FILES = ("model.onnx", "config.json", "vocab.json")


@dataclass(frozen=True)
class Reading:
    text: str
    glyphs: list[dict]
    rejected: int


def mode() -> str:
    selected = os.environ.get("AINIEE_MANGA_CHARSPOT_MODE")
    if (
        selected in {"auto", "all"}
        and os.environ.get("AINIEE_MANGA_PRESET") in {"quality", "highres"}
        and vision_models.model_enabled("charspot")
    ):
        return selected
    return "off"


def _directory():
    folder = Path(os.environ.get("AINIEE_MANGA_CHARSPOT_DIR", ""))
    if mode() != "off" and folder.is_absolute() and all((folder / name).is_file() for name in _FILES):
        return folder
    return None


def available() -> bool:
    return _directory() is not None and find_spec("onnxruntime") is not None


@lru_cache(maxsize=1)
def _reader(folder):
    import onnxruntime as ort

    config = json.loads((folder / "config.json").read_bytes())
    vocabulary = json.loads((folder / "vocab.json").read_bytes())["characters"]
    if (
        config["model"] != "manga-ocr-charspot-v2-base"
        or config["input"]["cell"] != _CELL
        or config["input"]["budget_cells"] != _BUDGET
        or not isinstance(vocabulary, list)
        or len(vocabulary) + 1 != config["n_cls"]
        or not all(isinstance(c, str) and len(c) == 1 for c in vocabulary)
        or [vocabulary[i] for i in config["mark_ids"]] != ["゛", "゜"]
    ):
        raise DomainError("MODEL_INVALID", "Unexpected CharSpot configuration")
    # The unused class precedes the 12 two- and three-character punctuation classes and final rejection.
    vocabulary.append("")
    for length in (2, 3):
        vocabulary.extend("".join(chars) for chars in product("!?", repeat=length))
    if config["rej_id"] != len(vocabulary) or config["n_out"] != len(vocabulary) + 1:
        raise DomainError("MODEL_INVALID", "Inconsistent CharSpot vocabulary")
    vocabulary.append("")

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = min(8, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.force_spinning_stop", "1")
    session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
    return session, vocabulary


def _prepare(image):
    import numpy as np

    w, h = image.size
    if min(w, h) <= 0 or w * h > _MAX_CROP_PIXELS:
        raise DomainError("OCR_LIMIT", "Invalid CharSpot crop size", 422)
    # Maximize the common scale in a grid of at most 256 cells. Compare integer multiples of w*h
    # so exact grid boundaries cannot gain a padding row through floating-point rounding.
    span = max(min(w * rows, h * (_BUDGET // rows)) for rows in range(1, _BUDGET + 1))
    width, height = max(1, round(_CELL * span / h)), max(1, round(_CELL * span / w))
    pw, ph = _CELL * ((span + h - 1) // h), _CELL * ((span + w - 1) // w)
    # The reference pipeline always resizes horizontally first, independent of the Pillow release.
    with (
        image.convert("RGB") as rgb,
        rgb.resize((width, h), Image.Resampling.BICUBIC) as horizontal,
        horizontal.resize((width, height), Image.Resampling.BICUBIC) as resized,
    ):
        pixels = np.asarray(resized)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
        canvas = np.empty((ph, pw, 3), dtype=np.uint8)
        canvas[:] = np.median(border, axis=0)
        canvas[:height, :width] = pixels
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), (width, height)


def _decode(outputs, vocabulary, content_size, page_box):
    import numpy as np

    boxes, scores, ids, order = outputs
    count = ids.size
    if (
        count > 4096
        or boxes.shape != (count, 4)
        or not ids.shape == scores.shape == order.shape == (count,)
        or ids.dtype.kind not in "iu"
        or order.dtype.kind not in "iu"
        or not np.isfinite(boxes).all()
        or not np.isfinite(scores).all()
        or not np.array_equal(np.sort(order), np.arange(count))
        or np.any((ids < 0) | (ids >= len(vocabulary)))
    ):
        raise DomainError("MODEL_INVALID", "Unexpected CharSpot output")

    left, top, right, bottom = page_box
    width, height = content_size
    sx, sy = (right - left) / width, (bottom - top) / height
    glyphs = []
    for k in order:
        char = vocabulary[ids[k]]
        if not char:
            continue
        x, y, r, b = map(float, boxes[k])
        x, y = max(0, left, left + x * sx), max(0, top, top + y * sy)
        r, b = min(right, left + r * sx), min(bottom, top + b * sy)
        if x >= r or y >= b:
            raise DomainError("OCR_FAILED", "CharSpot glyph outside the crop", 422)
        # Preserve same-box voicing marks as separate raw observations for later alignment.
        glyphs.append({"char": char, "box": [x, y, r, b], "score": float(scores[k])})
    return Reading("".join(item["char"] for item in glyphs), glyphs, count - len(glyphs))


def read_crop(image: Image.Image, page_box: Box) -> Reading:
    """Map model pixels directly into the working page, including crops enlarged before recognition."""
    folder = _directory()
    if folder is None:
        raise DomainError("OCR_MISSING", "CharSpot is unavailable in this preset", 422)
    left, top, right, bottom = page_box
    # A synthetic border added to a row at the page edge may start outside the working image.
    if right <= max(0, left) or bottom <= max(0, top):
        raise DomainError("OCR_FAILED", "Invalid CharSpot crop bounds", 422)
    with _LOCK:
        try:
            pixels, size = _prepare(image)
            session, vocabulary = _reader(folder)
            outputs = session.run(["boxes", "scores", "ids", "order"], {"img": pixels})
            vision_models.note_device("CharSpot", session.get_providers())
            return _decode(outputs, vocabulary, size, page_box)
        except DomainError:
            raise
        except (OSError, ImportError) as exc:
            raise DomainError("OCR_MISSING", "Cannot load CharSpot ONNX", 422) from exc
        except Exception as exc:
            raise DomainError("OCR_FAILED", "CharSpot could not read the crop", 422) from exc
