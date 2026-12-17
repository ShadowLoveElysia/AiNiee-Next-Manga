"""Optional local inference. Model paths are resolved from verified host receipts only."""

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import RLock, local

from PIL import Image

from .errors import DomainError

_LOCK = RLock()
_FILES = {"ctd": "comic-text-detector.onnx", "bubble-seg": "model_dynamic.onnx", "lama": "lama_fp32.onnx"}


def _model(key):
    home = Path(os.environ.get("AINIEE_MANGA_HOME") or Path.home() / ".ainiee-next/manga")
    folder = home / "models" / key
    receipt = folder / "active.json"
    if not receipt.is_file():
        return None
    try:
        info = json.loads(receipt.read_text(encoding="utf-8"))
        checksum = info["sha256"]
        if not re.fullmatch("[a-f0-9]{64}", checksum) or info["name"] != _FILES[key]:
            raise ValueError
        path = folder / checksum / _FILES[key]
        if path.resolve() != path.absolute() or path.stat().st_size != info["size"]:
            raise ValueError
        return path
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise DomainError("MODEL_INVALID", f"Verify the installed {key} model") from exc


def providers():
    import onnxruntime as ort

    if (
        os.environ.get("AINIEE_MANGA_DEVICE") != "cpu"
        and "CUDAExecutionProvider" in ort.get_available_providers()
    ):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


@lru_cache(maxsize=2)
def _session(path, mtime, gpu):
    import onnxruntime as ort

    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != path.parent.name:
            raise DomainError("MODEL_INVALID", "Installed model checksum mismatch")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=providers() if gpu else ["CPUExecutionProvider"]
    )


_cpu_only = set()
_observed = local()


def note_device(name, active, fallback=False):
    label = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
    if label == "CPU" and fallback:
        label = "CPU_FALLBACK" if fallback is True else "CPU_UNAVAILABLE"
    _observed.devices = {**getattr(_observed, "devices", {}), name: label}


def device_snapshot():
    return dict(getattr(_observed, "devices", {}))


def reset_devices():
    _observed.devices = {}


def recognition_revision(ocr):
    from . import hayai
    from importlib.metadata import version, PackageNotFoundError

    try:
        package = version("rapidocr-onnxruntime")
    except PackageNotFoundError:
        package = None
    paths = [Path(os.environ["AINIEE_MANGA_REC_MODEL"])] if os.environ.get("AINIEE_MANGA_REC_MODEL") else []
    if ocr == "hayai":
        paths.extend(hayai._MODEL.glob("*"))
        ctd = _model("ctd")
        if ctd:
            paths.append(ctd)
    return [
        package,
        [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(paths) if p.is_file()],
    ]


def _infer(path, prepare):
    with _LOCK:
        try:
            stamp = path.stat().st_mtime_ns
            gpu = len(providers()) > 1 and path not in _cpu_only
            try:
                session = _session(path, stamp, gpu)
                outputs = session.run(None, prepare(session.get_inputs()))
                note_device(
                    path.name,
                    session.get_providers(),
                    True if path in _cpu_only else "unavailable" if gpu else False,
                )
                return outputs
            except Exception:
                if not gpu:
                    raise
                _cpu_only.add(path)
                _session.cache_clear()
                session = _session(path, stamp, False)
                note_device(path.name, session.get_providers(), True)
                return session.run(None, prepare(session.get_inputs()))
        except DomainError:
            raise
        except Exception as exc:
            raise DomainError("MODEL_INVALID", "Local model inference failed") from exc


def _predict(key, image):
    import numpy as np
    import cv2

    meta = {}

    def prepare(inputs):
        _, _, h, w = inputs[0].shape
        if not isinstance(h, int) or not isinstance(w, int):
            h = w = 1024 if key == "ctd" else 640
        scale = min(w / image.width, h / image.height)
        tw, th = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        left, top = ((w - tw) // 2, (h - th) // 2) if key == "bubble-seg" else (0, 0)
        meta.update(scale=scale, left=left, top=top, tw=tw, th=th, w=w, h=h)
        pixels = np.full((h, w, 3), 114, np.uint8)
        pixels[top : top + th, left : left + tw] = np.asarray(image.convert("RGB").resize((tw, th)))
        return {inputs[0].name: np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], np.float32) / 255.0}

    outputs = _infer(_model(key), prepare)
    raw = next((x[0] for x in outputs if x.ndim == 3), None)
    if raw is None:
        raise DomainError("MODEL_INVALID", "Detector output is missing")
    if raw.shape[0] < raw.shape[1]:
        raw = raw.T
    scores = raw[:, 4].copy()
    if key == "ctd":
        scores *= raw[:, 5:].max(axis=1)
    rows = raw[(scores > 0.35) & np.isfinite(raw).all(axis=1)]
    if not len(rows):
        return [], outputs, meta
    scores = rows[:, 4] if key == "bubble-seg" else rows[:, 4] * rows[:, 5:].max(axis=1)
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.35, 0.4)
    found = []
    for i in np.asarray(keep).ravel()[:256]:
        x, y, w, h = boxes[i]
        x, y = x - meta["left"], y - meta["top"]
        left, t, r, b = (round(float(v) / meta["scale"]) for v in (x, y, x + w, y + h))
        box = max(0, left), max(0, t), min(image.width, r), min(image.height, b)
        if box[2] - box[0] >= 9 and box[3] - box[1] >= 9:
            found.append((box, rows[i]))
    return found, outputs, meta


def text_regions(image):
    if _model("ctd") is None:
        return [], None
    import cv2
    import numpy as np

    boxes, outputs, meta = _predict("ctd", image)
    segmentation = next((o[0, 0] for o in outputs if o.ndim == 4 and o.shape[1] == 1), None)
    mask = None
    if segmentation is not None:
        heat = cv2.resize(segmentation, (meta["w"], meta["h"]))[: meta["th"], : meta["tw"]]
        mask = Image.fromarray((cv2.resize(heat, image.size) > 0.35).astype(np.uint8) * 255)
    return [box for box, _ in boxes], mask


def balloons(image):
    if _model("bubble-seg") is None:
        return []
    import cv2
    import numpy as np

    found, outputs, meta = _predict("bubble-seg", image)
    proto = next((x[0] for x in outputs if x.ndim == 4), None)
    if proto is None:
        raise DomainError("MODEL_INVALID", "Segmentation masks are missing")
    results = []
    for (x, y, r, b), row in found:
        if (r - x) * (b - y) > 8_000_000:
            continue
        logits = row[-len(proto) :] @ proto.reshape(len(proto), -1)
        plane = cv2.resize(logits.reshape(proto.shape[1:]), (meta["w"], meta["h"]))
        region = plane[meta["top"] : meta["top"] + meta["th"], meta["left"] : meta["left"] + meta["tw"]]
        x0, y0 = int(x * meta["scale"]), int(y * meta["scale"])
        crop = region[y0 : max(y0 + 1, round(b * meta["scale"])), x0 : max(x0 + 1, round(r * meta["scale"]))]
        if crop.size:
            mask = (cv2.resize(crop, (r - x, b - y)) > 0).astype(np.uint8) * 255
            results.append(((x, y, r, b), mask))
    return results


def inpaint(original, box, pixels):
    path = _model("lama")
    if path is None:
        return None
    import numpy as np

    x, y, r, b = box
    pad = min(160, max(32, (r - x + b - y) // 3))
    area = max(0, x - pad), max(0, y - pad), min(original.width, r + pad), min(original.height, b + pad)
    frame = original.crop(area).convert("RGB")
    pos = x - area[0], y - area[1]
    mask = Image.new("L", frame.size)
    mask.paste(Image.fromarray(pixels), pos)

    def prepare(inputs):
        rgb = np.asarray(frame.resize((512, 512)), dtype=np.float32).transpose(2, 0, 1)[None] / 255
        alpha = (
            np.asarray(mask.resize((512, 512), Image.Resampling.NEAREST), dtype=np.float32)[None, None] / 255
        )
        return {
            node.name: alpha if "mask" in node.name.lower() or node.shape[1] == 1 else rgb for node in inputs
        }

    output = _infer(path, prepare)[0][0]
    if output.shape[0] == 3:
        output = output.transpose(1, 2, 0)
    if not np.isfinite(output).all():
        raise DomainError("MODEL_INVALID", "Invalid inpainting result")
    if output.max() <= 1.5:
        output = output * 255
    tile = Image.fromarray(np.clip(output, 0, 255).astype(np.uint8)).resize(frame.size)
    return tile.crop((pos[0], pos[1], pos[0] + r - x, pos[1] + b - y))
