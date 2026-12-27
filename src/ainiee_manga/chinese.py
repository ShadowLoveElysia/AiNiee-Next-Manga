"""Local word boundaries for automatic Chinese lettering."""

import re
import sys
from collections.abc import Callable
from functools import lru_cache

_HAN = re.compile(r"[㐀-鿿]+")
_CLASSIFIER = re.compile(r"[一二两兩三四五六七八九十几幾每这這那][个個位件只隻次天本张張条條种種杯圈名点點]")
# U+30FB is also a bullet in Chinese lists.
KANA = re.compile(r"[ぁ-ゖゝ-ゟァ-ヺヽ-ヿ]")
_DIALOGUE_MARK = re.compile(
    r"(?:https?://|www\.)[^\s，。！？、]+|(?<=[㐀-鿿）》〉」』】”’])([;:]|\.(?![.0-9A-Za-z_/\\-]))",
    re.IGNORECASE,
)
_FULL_WIDTH = str.maketrans(".:;", "。：；")
_quote_normalizer: Callable[[str], str] | None = None


def configure_quotes(normalize: Callable[[str], str]) -> None:
    """The managed host supplies the same quote conversion used for Japanese novels."""
    global _quote_normalizer
    _quote_normalizer = normalize


def lettering_items(items, project, options):
    """Apply the saved preference to render copies only, before fitting and readback."""
    from .bridge.translator import _chinese
    from .errors import DomainError
    from .ocr_text import japanese

    if not options or not options.japanese_quotes:
        return items
    target = project.target_language.strip().casefold()
    if not _chinese(target) and target not in {"繁体中文", "簡體中文", "yue"}:
        return items
    source = project.source_language.strip().casefold()
    if not japanese(source) and source != "auto":
        return items
    if _quote_normalizer is None:
        raise DomainError("HOST_UNAVAILABLE", "Japanese quote style requires a compatible host")
    result = []
    for item in items:
        if (
            item.locked
            or item.keep_original
            or (item.is_mark and not item.mark_translated)
            or (source == "auto" and not KANA.search(item.source_text))
        ):
            result.append(item)
            continue
        text = _quote_normalizer(item.target_text)
        result.append(item if text == item.target_text else item.model_copy(update={"target_text": text}))
    return result


def dialogue_marks(text):
    """Use one display character per source index. Leave Latin and numeric separators alone."""
    return _DIALOGUE_MARK.sub(lambda m: m[0].translate(_FULL_WIDTH) if m[1] else m[0], text)


@lru_cache(maxsize=1)
def _iterator():
    """Use the system ICU dictionary without distributing a second word database."""
    import ctypes as c

    suffix = ""
    try:
        if sys.platform == "win32":
            lib = c.CDLL("icu.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        elif sys.platform == "darwin":
            lib = c.CDLL("/usr/lib/libicucore.A.dylib")
        else:
            from ctypes.util import find_library

            path = find_library("icuuc")
            if not path:
                return None
            lib = c.CDLL(path)
            version = re.search(r"\.so\.(\d+)", path)
            if version and not hasattr(lib, "ubrk_open"):
                suffix = "_" + version[1]
        begin, advance, close = (getattr(lib, "ubrk_" + key + suffix) for key in ("open", "next", "close"))
    except (AttributeError, OSError):
        return None
    begin.restype = c.c_void_p
    begin.argtypes = [c.c_int32, c.c_char_p, c.c_void_p, c.c_int32, c.POINTER(c.c_int32)]
    advance.argtypes = close.argtypes = [c.c_void_p]
    advance.restype = c.c_int32
    close.restype = None
    return begin, advance, close


def _dictionary_cuts(text):
    import ctypes as c

    api = _iterator()
    if not api:
        return set()
    begin, advance, close = api
    encoded = text.encode("utf-16")[2:]
    status = c.c_int32()
    handle = begin(1, b"zh", encoded, len(encoded) // 2, c.byref(status))  # UBRK_WORD
    if not handle:
        return set()
    try:
        if status.value > 0:
            return set()
        # ICU counts UTF-16 code units. Keep Python offsets for the script and editor.
        cuts = set()
        offset = 0
        boundary = advance(handle)
        for i, char in enumerate(text):
            if offset == boundary:
                boundary = advance(handle)
            elif i and "㐀" <= text[i - 1] <= "鿿" and "㐀" <= char <= "鿿":
                cuts.add(i)
            offset += 1 + (ord(char) > 0xFFFF)
        return cuts
    finally:
        close(handle)


def word_penalties(text, source):
    """Names shared with kana text outrank dictionary guesses. All are soft if space runs out."""
    if not _HAN.search(text):
        return {}
    costs = dict.fromkeys(_dictionary_cuts(text), 2.6)
    for match in re.finditer(r"([㐀-鿿])\1(?!\1)", text):
        costs[match.start() + 1] = 2.6
    for match in _CLASSIFIER.finditer(text):
        costs[match.start() + 1] = 3.0
        if text.startswith("人", match.end()) and match[0][-1] in "个個位名":
            costs[match.end()] = 2.6
    if KANA.search(source):
        for term in set(_HAN.findall(source)):
            if 2 <= len(term) <= 6:
                for match in re.finditer(term, text):
                    costs.update(dict.fromkeys(range(match.start() + 1, match.end()), 5.0))
    return costs
