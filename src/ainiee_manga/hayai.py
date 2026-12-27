"""Optional Hayai ONNX recognizer. Never resolve model code from a project directory."""

import os
import sys
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock

from PIL import Image

from .errors import DomainError

_LOCK = Lock()
PRECISIONS = ("int8", "fp32")


@dataclass(frozen=True)
class Model:
    precision: str
    directory: Path
    site: Path

    @property
    def files(self):
        suffix = "" if self.precision == "fp32" else "_int8"
        return tuple(
            self.directory / name
            for name in (
                f"hayai_prefill{suffix}.onnx",
                f"hayai_decode{suffix}.onnx",
                "hayai_onnx_config.json",
                "tokenizer.json",
                "pos_embedding.npy",
            )
        )

    def ready(self):
        return (
            ((self.site / "hayai_onnx.py").is_file() or find_spec("hayai_ocr") is not None)
            and find_spec("tokenizers") is not None
            and all(path.is_file() for path in self.files)
        )

    @property
    def revision(self):
        policy = "auto512-pad-1" if self.precision == "fp32" else "auto384-pad0"
        return f"hayai-2.7-{self.precision}-naflex-1-{policy}-single-pass"


def selection() -> Model:
    precision = os.environ.get("AINIEE_MANGA_HAYAI_PRECISION", "int8")
    if precision not in PRECISIONS:
        raise DomainError("HAYAI_MISSING", "Unsupported Hayai precision", 422)
    home = Path(
        os.environ.get("AINIEE_MANGA_HAYAI_HOME")
        or Path.home() / ".ainiee-next" / "manga" / "hayai" / f"v2.7-{precision}"
    )
    return Model(precision, Path(os.environ.get("AINIEE_MANGA_HAYAI_MODEL") or home / "model"), home / "site")


def available():
    from .vision_models import model_enabled

    if not model_enabled("hayai"):
        return False
    try:
        return selection().ready()
    except DomainError:
        return False


@lru_cache(maxsize=1)
def _adapter(site):
    entry = site / "hayai_onnx.py"
    if not entry.is_file():
        from hayai_ocr import onnx

        return onnx
    # The pinned ONNX implementation is self-contained. Importing the top-level package requires Torch.
    for wheel in sorted(site.glob("*.whl")):
        if not wheel.name.startswith("hayai_ocr-") and str(wheel) not in sys.path:
            sys.path.append(str(wheel))
    spec = spec_from_file_location("_ainiee_hayai_onnx", entry)
    if not spec or not spec.loader:
        raise ImportError("ONNX module unavailable")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _load(model, active):
    if not model.ready():
        raise DomainError("HAYAI_MISSING", f"Configure a local Hayai {model.precision.upper()} model", 422)
    return _adapter(model.site).HayaiONNXPipeline(
        model_dir=str(model.directory), precision=model.precision, providers=list(active)
    )


def _reader(cpu=False, *, model=None):
    from .vision_models import model_enabled, providers

    if not model_enabled("hayai"):
        raise DomainError("HAYAI_MISSING", "Hayai is disabled in this preset", 422)
    return _load(model or selection(), ("CPUExecutionProvider",) if cpu else tuple(providers()))


def _budget(adapter, image, meta, precision):
    w, h = image.size
    options = meta["patch_size"], meta["min_patches"], meta["max_scale"]
    original = adapter._select_best_max_patches(h, w, *options)[0]
    if precision == "int8" or original == 128 or 0.77 <= w / h <= 1.30:
        return original
    # Supernova's fifth tier is restricted to non-square crops. This is a single choice, not a retry.
    th, tw, *_ = adapter._naflex_target_size(h, w, 384, *options)
    scale = min(th / h, tw / w)
    aspect = max(h, w) / min(h, w)
    if scale < 1.05 or (aspect >= 5.5 and scale < 1.55) or (aspect >= 7.5 and scale < 2.0):
        return 512
    return original


@dataclass(frozen=True)
class CropRead:
    text: str
    precision: str
    max_patches: int | None
    tokens: int | None = None
    worst_nll: float | None = None
    mean_nll: float | None = None
    min_gap: float | None = None
    truncated: bool | None = None


class _Scores:
    def __init__(self, meta):
        self.end = {meta["eos_token_id"], meta["pad_token_id"]}
        self.bos = meta["bos_token_id"]
        self.truncated = None
        self.values = []
        self.valid = True

    def observe(self, logits):
        import numpy as np

        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] < 2:
            self.valid = False
            return
        row = logits[0].astype(np.float64)
        if not np.isfinite(row).all():
            self.valid = False
            return
        token = int(row.argmax())
        self.truncated = token not in self.end
        if self.truncated and token != self.bos:
            nll = float(np.log(np.exp(row - row[token]).sum()))
            gap = float(row[token] - np.partition(row, -2)[-2])
            self.values.append((nll, gap))

    def summary(self):
        if not self.valid or self.truncated is None:
            return {}
        result = dict(tokens=len(self.values), truncated=self.truncated)
        if self.values:
            nll, gaps = zip(*self.values)
            result.update(worst_nll=max(nll), mean_nll=sum(nll) / len(nll), min_gap=min(gaps))
        return result


class _CropSession:
    """Single-crop adapter for the pinned ONNX graph. Share the sessions, never mutate the cached reader."""

    def __init__(self, session, scores, *, pad=False):
        self.session = session
        self.scores = scores
        self.pad = pad

    def run(self, outputs, feed):
        if self.pad:
            h, w = feed["spatial_shapes"][0]
            feed["pixel_values"][0, int(h * w) :] = -1.0
        result = self.session.run(outputs, feed)
        if self.scores is not None:
            self.scores.observe(result[0])
        return result


def _decode(reader, region, model, detailed):
    fp32 = model.precision == "fp32"
    scores = _Scores(reader.meta) if detailed else None
    budget = None
    if fp32 or detailed:
        budget = _budget(_adapter(model.site), region, reader.meta, model.precision)
        # Keep preprocessing bound to the shared reader so the upstream positional cache is reused.
        view = copy(reader)
        view._preprocess = reader._preprocess
        view.prefill_sess = _CropSession(reader.prefill_sess, scores, pad=fp32)
        if detailed:
            view.decode_sess = _CropSession(reader.decode_sess, scores)
        reader = view
    text = reader.ocr(region, max_patches=budget if fp32 else "auto")
    if not isinstance(text, str):
        raise DomainError("OCR_FAILED", "Expected Hayai text", 422)
    return CropRead(text, model.precision, budget, **(scores.summary() if scores else {}))


def _read(image, *, detailed):
    from .vision_models import providers, note_device

    with _LOCK:
        try:
            model = selection()
            with image.convert("RGB") as region:
                active = providers()
                fallback = False
                requested = os.environ.get(
                    "AINIEE_MANGA_REQUESTED_DEVICE", os.environ.get("AINIEE_MANGA_DEVICE")
                )
                if len(active) > 1 or requested == "cuda":
                    fallback = "unavailable"
                try:
                    reader = _reader(model=model)
                    result = _decode(reader, region, model, detailed)
                except DomainError:
                    raise
                except Exception:
                    if len(active) == 1:
                        raise
                    reader = _reader(True, model=model)
                    result = _decode(reader, region, model, detailed)
                    fallback = True
                label = f"Hayai {model.precision.upper()}"
                for name, session in ((label, reader.prefill_sess), (label + " decode", reader.decode_sess)):
                    note_device(name, session.get_providers(), fallback)
                return result
        except DomainError:
            raise
        except (ImportError, OSError) as exc:
            raise DomainError("HAYAI_MISSING", "Cannot load Hayai ONNX", 422) from exc
        except Exception as exc:
            raise DomainError("OCR_FAILED", "Hayai could not recognize the region", 422) from exc


def read_crop(image: Image.Image) -> str:
    return _read(image, detailed=False).text


def read_crop_detail(image: Image.Image) -> CropRead:
    """Collect greedy token statistics from the same decode, without attributing tokens to characters."""
    return _read(image, detailed=True)
