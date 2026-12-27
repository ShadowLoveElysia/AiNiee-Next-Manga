"""Export a coherent reviewed volume, never a partial selection of pages."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

from PIL import Image, ImageChops

from .assets import is_link, verified_blob
from .errors import DomainError
from .margins import keep
from .models import Bootstrap
from .planning import stale_pages
from .review import export_asset_id
from .storage import publish_directory

if TYPE_CHECKING:
    from .store import ProjectStore


def _output_path(root: Path, destination: Path) -> Path:
    if destination.exists() or is_link(destination):
        raise DomainError("DESTINATION_EXISTS", "Choose a new export path")
    absolute = Path(os.path.abspath(destination))
    target = destination.resolve()
    if absolute != target and any(path.suffix.lower() == ".amproj" for path in absolute.parents):
        raise DomainError("UNSAFE_PATH", "Project export paths must not contain links", 422)
    for path in (target, *target.parents):
        if path == root or path.suffix.lower() == ".amproj":
            if path != root or root / "exports" not in target.parents:
                raise DomainError(
                    "UNSAFE_PATH", "Use an external destination or this project's exports directory", 422
                )
    return target


def _pages(
    project: ProjectStore, snapshot: Bootstrap, *, selected: dict[str, str] | None = None
) -> Iterator[tuple[str, Path]]:
    width = max(4, len(str(len(snapshot.pages))))
    for index, page in enumerate(snapshot.pages, start=1):
        asset = project.asset(export_asset_id(page) if selected is None else selected[page.id])
        if asset.project_id != project.project_id or asset.display_size != page.size:
            raise DomainError("ASSET_MISMATCH", "Export asset does not match the page", 422)
        path = verified_blob(project.root, asset.working_hash)
        if page.script and asset.id != page.source.id:
            size = (page.size.width, page.size.height)
            protected = [it.approx_bbox for it in page.script.items if keep(it, size)]
            if protected:
                _check_protected_pixels(page, verified_blob(project.root, page.source.working_hash), path, protected)
        yield f"{index:0{width}d}.png", path
    if project.metadata().revision != snapshot.project.revision:
        raise DomainError("EDIT_CONFLICT", "Project changed while exporting. Review and retry")


def _check_protected_pixels(page, source, path, protected):
    # A candidate from an older worker or a manual import may predate the protection checks.
    with Image.open(source, formats=["PNG"]) as original, Image.open(path, formats=["PNG"]) as candidate:
        for box in protected:
            with original.crop(box) as before, candidate.crop(box) as after:
                with ImageChops.difference(before, after) as delta:
                    if delta.getbbox(alpha_only=False):
                        raise DomainError(
                            "PAGE_NEEDS_REVIEW", "Protected artwork changed", details={"page_id": page.id}
                        )


def _write_cbz(target: Path, pages: Iterator[tuple[str, Path]]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ainiee-", dir=target.parent) as folder:
        archive_path = Path(folder) / "volume.cbz"
        with ZipFile(archive_path, "x") as archive:
            for name, image in pages:
                archive.write(image, arcname=name)
        # POSIX rename can replace a file created concurrently. Link the finished archive exclusively.
        try:
            if os.name == "nt":
                archive_path.rename(target)
            else:
                os.link(archive_path, target)
        except FileExistsError as exc:
            raise DomainError("DESTINATION_EXISTS", "Choose a new export path") from exc


def export_volume(project: ProjectStore, destination: Path) -> int:
    target = _output_path(project.root.resolve(), destination)
    snapshot = project.bootstrap(project.project_id)
    if not snapshot.pages:
        raise DomainError("PROJECT_EMPTY", "No pages to export", 422)
    stale = stale_pages(snapshot.pages)
    if stale:
        raise DomainError(
            "CONTEXT_STALE", "Review pages with changed prior context", details={"page_ids": sorted(stale)}
        )
    pages = _pages(project, snapshot)
    if target.suffix.lower() == ".cbz":
        _write_cbz(target, pages)
    else:
        with publish_directory(target) as staging:
            for name, image in pages:
                shutil.copyfile(image, staging / name)
    return len(snapshot.pages)
