"""Content-addressed originals and metadata-free, display-oriented PNG working images."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import AsyncIterable
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from .errors import DomainError
from .models import Asset, Size

if TYPE_CHECKING:
    from .store import ProjectStore, Store

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_PAGE_PIXELS = 80_000_000
FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def blob_path(root: Path, digest: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DomainError("HASH_INVALID", "Invalid asset hash", 422)
    path = root
    for part in ("blobs", "sha256", digest[:2], digest):
        path /= part
        if is_link(path):
            raise DomainError("ASSET_PATH_UNSAFE", "Asset paths must not contain links", 422)
    return path


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_blob(root: Path, digest: str) -> Path:
    path = blob_path(root, digest)
    if not path.is_file():
        raise DomainError("ASSET_UNAVAILABLE", "Stored asset is unavailable", 503)
    if _digest(path) != digest:
        raise DomainError("ASSET_CORRUPT", "Stored asset hash mismatch", 503)
    return path


def verify_page_source(project: ProjectStore, page) -> None:
    """Recheck both immutable blobs before a late OCR or rendering result can be committed."""
    current = project.page(page.id)
    if (
        current.revision != page.revision
        or current.source.content_hash != page.source.content_hash
        or current.source.working_hash != page.source.working_hash
    ):
        raise DomainError("EDIT_CONFLICT", "Page changed while processing")
    for digest in {page.source.content_hash, page.source.working_hash}:
        verified_blob(project.root, digest)


def _publish(root: Path, staged: Path, digest: str) -> None:
    target = blob_path(root, digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            staged.rename(target)
        else:
            target.hardlink_to(staged)
    except FileExistsError:
        verified_blob(root, digest)


def _normalize(original: Path, working: Path) -> tuple[str, Size, Size, int, list[int]]:
    try:
        with Image.open(original, formats=list(FORMATS)) as image:
            width, height = image.size
            if width * height > MAX_PAGE_PIXELS:
                raise DomainError("IMAGE_TOO_LARGE", "Image exceeds the pixel limit", 413)
            if getattr(image, "n_frames", 1) != 1:
                raise DomainError("IMAGE_UNSUPPORTED", "Only single-frame images are supported", 415)
            mime = FORMATS[image.format]
            orientation = image.getexif().get(274, 1)
            # Some JPEG encoders emit 0 for an unspecified orientation. Pillow displays it unrotated.
            if mime == "image/jpeg" and type(orientation) is int and orientation == 0:
                orientation = 1
            if type(orientation) is not int or orientation not in range(1, 9):
                raise DomainError("IMAGE_ORIENTATION_INVALID", "Invalid EXIF orientation", 422)
            ImageOps.exif_transpose(image, in_place=True)
            rgba = image.convert("RGBA")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DomainError("IMAGE_TOO_LARGE", "Image exceeds the decoder limits", 413) from exc
    except (OSError, SyntaxError, ValueError, TypeError, OverflowError) as exc:
        raise DomainError("IMAGE_INVALID", "Cannot decode image as PNG, JPEG or WebP", 422) from exc
    with rgba, working.open("xb") as stream:
        rgba.info.clear()
        rgba.save(stream, format="PNG")
        stream.flush()
        os.fsync(stream.fileno())
        display = Size(width=rgba.width, height=rgba.height)

    # Affine [a,b,c,d,e,f]: x'=a*x+c*y+e; y'=b*x+d*y+f, on pixel edges.
    transforms = {
        1: [1, 0, 0, 1, 0, 0],
        2: [-1, 0, 0, 1, width, 0],
        3: [-1, 0, 0, -1, width, height],
        4: [1, 0, 0, -1, 0, height],
        5: [0, 1, 1, 0, 0, 0],
        6: [0, 1, -1, 0, height, 0],
        7: [0, -1, -1, 0, height, width],
        8: [0, -1, 1, 0, 0, width],
    }
    return mime, Size(width=width, height=height), display, orientation, transforms[orientation]


def _write(stream: BinaryIO, chunk: bytes) -> None:
    if stream.tell() + len(chunk) > MAX_UPLOAD_BYTES:
        raise DomainError("UPLOAD_TOO_LARGE", "Upload exceeds the byte limit", 413)
    stream.write(chunk)


def _register(project: ProjectStore, original: Path) -> Asset:
    size = original.stat().st_size
    if not size:
        raise DomainError("UPLOAD_EMPTY", "Upload is empty", 422)
    digest = _digest(original)
    asset_id = f"asset_{project.project_id.removeprefix('project_')}_{digest}"
    try:
        existing = project.asset(asset_id)
    except DomainError as exc:
        if exc.code != "ASSET_NOT_FOUND":
            raise
    else:
        verified_blob(project.root, digest)
        verified_blob(project.root, existing.working_hash)
        return existing

    working = original.with_name("working.png")
    mime, encoded, display, orientation, transform = _normalize(original, working)
    working_hash = _digest(working)
    _publish(project.root, original, digest)
    _publish(project.root, working, working_hash)
    url = f"/v1/assets/{asset_id}"
    return project.add_asset(
        Asset(
            id=asset_id,
            project_id=project.project_id,
            content_hash=digest,
            working_hash=working_hash,
            mime=mime,
            byte_length=size,
            encoded_size=encoded,
            display_size=display,
            orientation=orientation,
            encoded_to_page=transform,
            url=url,
            working_url=f"{url}/working",
        )
    )


def ingest_asset(project: ProjectStore, stream: BinaryIO) -> Asset:
    with tempfile.TemporaryDirectory(dir=project.root, prefix=".upload-") as folder:
        original = Path(folder) / "source"
        with original.open("xb") as handle:
            while chunk := stream.read(1024 * 1024):
                _write(handle, chunk)
            handle.flush()
            os.fsync(handle.fileno())
        return _register(project, original)


async def upload_asset(store: Store, project_id: str, chunks: AsyncIterable[bytes]) -> Asset:
    project = await run_in_threadpool(store.project, project_id)
    with tempfile.TemporaryDirectory(dir=project.root, prefix=".upload-") as folder:
        original = Path(folder) / "source"
        with original.open("xb") as handle:
            async for chunk in chunks:
                await run_in_threadpool(_write, handle, chunk)
            await run_in_threadpool(handle.flush)
            await run_in_threadpool(os.fsync, handle.fileno())
        return await run_in_threadpool(_register, project, original)
