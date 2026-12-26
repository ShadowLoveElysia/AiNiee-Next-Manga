"""Optional Hayai ONNX recognizer. No downloads or model code from a project directory."""

import os
import sys
from functools import lru_cache
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock

from PIL import Image

from .errors import DomainError

_HOME = Path(
    os.environ.get("AINIEE_MANGA_HAYAI_HOME")
    or Path.home() / ".ainiee-next" / "manga" / "hayai" / "v2.7-int8"
)
_MODEL = Path(os.environ.get("AINIEE_MANGA_HAYAI_MODEL") or _HOME / "model")
_SITE = _HOME / "site"
_LOCK = Lock()


def available():
    from .vision_models import model_enabled

    if not model_enabled("hayai"):
        return False
    package = (_SITE / "hayai_onnx.py").is_file() or find_spec("hayai_ocr") is not None
    required = (
        "hayai_prefill_int8.onnx",
        "hayai_decode_int8.onnx",
        "hayai_onnx_config.json",
        "tokenizer.json",
        "pos_embedding.npy",
    )
    return (
        package
        and find_spec("tokenizers") is not None
        and all((_MODEL / name).is_file() for name in required)
    )


@lru_cache(maxsize=1)
def _reader(cpu=False):
    if not available():
        raise DomainError("HAYAI_MISSING", "Configure a local Hayai ONNX model", 422)
    entry = _SITE / "hayai_onnx.py"
    if entry.is_file():
        # The pinned ONNX implementation is self-contained. Importing the top-level package requires Torch.
        for wheel in sorted(_SITE.glob("*.whl")):
            if not wheel.name.startswith("hayai_ocr-") and str(wheel) not in sys.path:
                sys.path.append(str(wheel))
        spec = spec_from_file_location("_ainiee_hayai_onnx", entry)
        if not spec or not spec.loader:
            raise ImportError("ONNX module unavailable")
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = mod.HayaiONNXPipeline
    else:
        from hayai_ocr.onnx import HayaiONNXPipeline

        cls = HayaiONNXPipeline
    from .vision_models import providers

    return cls(
        model_dir=str(_MODEL), precision="int8", providers=["CPUExecutionProvider"] if cpu else providers()
    )


def read_crop(image: Image.Image) -> str:
    with _LOCK:
        try:
            with image.convert("RGB") as region:
                from .vision_models import providers, note_device

                # The pinned ONNX reader uses greedy argmax without a repetition penalty.
                fallback = False
                try:
                    reader = _reader()
                    text = reader.ocr(region, max_patches="auto")
                except Exception:
                    if len(providers()) == 1:
                        raise
                    reader = _reader(True)
                    text = reader.ocr(region, max_patches="auto")
                    fallback = True
                for label, attr in (("Hayai", "prefill_sess"), ("Hayai decode", "decode_sess")):
                    session = getattr(reader, attr, None)
                    if session is not None:
                        note_device(
                            label,
                            session.get_providers(),
                            True if fallback else "unavailable" if len(providers()) > 1 else False,
                        )
            if isinstance(text, str):
                return text
        except DomainError:
            raise
        except (ImportError, OSError) as exc:
            raise DomainError("HAYAI_MISSING", "Cannot load Hayai ONNX", 422) from exc
        except Exception as exc:
            raise DomainError("OCR_FAILED", "Hayai could not recognize the region", 422) from exc
    raise DomainError("OCR_FAILED", "Expected Hayai text", 422)
