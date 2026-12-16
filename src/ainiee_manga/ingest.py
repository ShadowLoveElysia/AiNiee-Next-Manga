"""Read folders and CBZ/ZIP files as an ordered volume without extracting archive paths."""

from __future__ import annotations

import hashlib
import io
from contextlib import contextmanager
import json
import os
import re
import stat
import zlib
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from .assets import MAX_UPLOAD_BYTES, ingest_asset, is_link
from .errors import DomainError
from .models import MAX_IMPORT_PAGES, EditResult, ImportPages

if TYPE_CHECKING:
    from .store import ProjectStore

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_ENTRIES = 10_000
MAX_VOLUME_BYTES = 2 * 1024**3
MAX_VOLUME_PIXELS = 4_000_000_000
MAX_ARCHIVE_READ = 16 * 1024**2


class _ArchiveInput(io.BufferedReader):
    # ZipFile reads the entire central directory before infolist() can enforce entry limits.
    def read(self, size: int = -1) -> bytes:
        if size > MAX_ARCHIVE_READ:
            raise DomainError("VOLUME_TOO_LARGE", "Archive directory exceeds the byte limit", 413)
        return super().read(size)


def _collect[T](project: ProjectStore, entries: Iterable[T], opener: Callable[[T], BinaryIO]) -> list[str]:
    asset_ids = []
    pixels = total = 0
    for entry in entries:
        with opener(entry) as stream:
            asset = ingest_asset(project, stream)
        total += asset.byte_length
        pixels += asset.display_size.width * asset.display_size.height
        if pixels > MAX_VOLUME_PIXELS or total > MAX_VOLUME_BYTES:
            raise DomainError("VOLUME_TOO_LARGE", "Volume exceeds its pixel or byte limit", 413)
        asset_ids.append(asset.id)
    return asset_ids


def _natural_key(name: str) -> tuple:
    # Compare digit runs by significant length then digits, without unbounded int conversions.
    def component(part: str) -> tuple:
        fields = re.split(r"([0-9]+)", part.casefold())
        result = []
        for i, token in enumerate(fields):
            if i % 2:
                digits = token.lstrip("0")
                result.append((len(digits), digits))
            else:
                result.append(token)
        return tuple(result)

    return tuple(component(part) for part in name.split("/")), name


def _directory(source: Path) -> Iterator[tuple[str, int, Path]]:
    pending = [source]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                path = Path(entry.path)
                if is_link(path):
                    raise DomainError("INPUT_UNSAFE", "Input contains a link or junction", 422)
                if entry.is_dir(follow_symlinks=False):
                    if not entry.name.startswith(".") and path.suffix.lower() != ".amproj":
                        pending.append(path)
                    yield path.relative_to(source).as_posix() + "/", 0, path
                elif entry.is_file(follow_symlinks=False):
                    yield path.relative_to(source).as_posix(), entry.stat(follow_symlinks=False).st_size, path


def _members(archive: ZipFile) -> Iterator[tuple[str, int, ZipInfo]]:
    for item in archive.infolist():
        name = item.orig_filename.replace("\\", "/")
        mode = stat.S_IFMT(item.external_attr >> 16)
        if (
            name.startswith("/")
            or ".." in name.split("/")
            or ":" in name
            or "\x00" in name
            or mode not in {0, stat.S_IFREG, stat.S_IFDIR}
            or item.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise DomainError("ARCHIVE_UNSAFE", "Archive contains an unsafe path or link", 422)
        if item.flag_bits & 1 or item.compress_type not in {ZIP_DEFLATED, ZIP_STORED}:
            raise DomainError("ARCHIVE_UNSUPPORTED", "Expected unencrypted stored or deflated entries", 415)
        yield name, item.file_size, item


def _ordered[T](entries: Iterable[tuple[str, int, T]], names: list[str] | None = None) -> list[T]:
    pages: dict[str, T] = {}
    total = 0
    for index, (name, size, ref) in enumerate(entries, start=1):
        total += size
        if index > MAX_ENTRIES or total > MAX_VOLUME_BYTES:
            raise DomainError("VOLUME_TOO_LARGE", "Volume exceeds its entry or byte limit", 413)
        if len(name) > 4096:
            raise DomainError("INPUT_UNSAFE", "Page path exceeds the length limit", 422)
        if name.endswith("/"):
            continue
        path = PurePosixPath(name)
        if (
            path.suffix.lower() not in IMAGE_SUFFIXES
            or "__MACOSX" in path.parts
            or path.name.startswith("._")
        ):
            continue
        if size > MAX_UPLOAD_BYTES or len(pages) >= MAX_IMPORT_PAGES:
            raise DomainError("VOLUME_TOO_LARGE", "Volume exceeds its page count or page size limit", 413)
        key = path.as_posix()
        if key in pages:
            raise DomainError("DUPLICATE_PAGE", "Duplicate image path in volume", 422)
        pages[key] = ref
    if not pages:
        raise DomainError("VOLUME_EMPTY", "No supported pages found", 422)
    ordered = sorted(pages, key=_natural_key)
    if names is not None:
        names.extend(ordered)
    return [pages[name] for name in ordered]


@contextmanager
def _inputs(source, names):
    if is_link(source):
        raise DomainError("INPUT_UNSAFE", "Source must not be a link or junction", 422)
    if source.is_file() and source.suffix.lower() in {".cbz", ".zip"}:
        if source.stat().st_size > MAX_VOLUME_BYTES:
            raise DomainError("VOLUME_TOO_LARGE", "Archive exceeds the byte limit", 413)
        try:
            with _ArchiveInput(io.FileIO(source, "r")) as reader, ZipFile(reader) as archive:
                yield _ordered(_members(archive), names), archive.open
        except (BadZipFile, EOFError, NotImplementedError, UnicodeError, zlib.error) as exc:
            raise DomainError("ARCHIVE_INVALID", "Cannot read the ZIP or CBZ archive", 422) from exc
    else:
        if source.is_dir():
            paths = _ordered(_directory(source), names)
        elif source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
            paths = [source]
            names.append(source.name)
        else:
            raise DomainError("INPUT_UNSUPPORTED", "Expected an image, folder, ZIP or CBZ", 415)
        yield paths, lambda path: path.open("rb")


def matches_volume(project: ProjectStore, source: Path) -> bool:
    from .delivery import _source_names

    pages = project.bootstrap(project.project_id).pages
    saved = _source_names(project)
    names = []
    with _inputs(source, names) as (entries, opener):
        if names != [saved.get(p.id) for p in pages]:
            return False
        for page, entry in zip(pages, entries, strict=True):
            with opener(entry) as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != page.source.content_hash:
                    return False
    return True


def import_volume(project: ProjectStore, source: Path) -> EditResult:
    """Stage assets, then publish every page in one revision and undo step."""
    if project.metadata().revision != 0:
        raise DomainError("PROJECT_NOT_EMPTY", "A volume import requires a new project")
    names = []
    with _inputs(source, names) as (entries, opener):
        asset_ids = _collect(project, entries, opener)
    request = ImportPages(asset_ids=asset_ids, expected_revision=0, client_edit_id="volume_import")
    result = project.edit(project.project_id, request, "import_many")
    with (project.root / "source-names.json").open("x", encoding="utf-8") as output:
        json.dump(dict(zip(project.metadata().page_order, names, strict=True)), output, ensure_ascii=False)
    return result
