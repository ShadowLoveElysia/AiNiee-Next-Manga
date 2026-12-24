"""Back up committed SQLite state, then copy only the immutable assets it references."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from .assets import blob_path, verified_blob
from .errors import DomainError
from .models import Asset, Bootstrap
from .storage import publish_directory
from .store import SCHEMA_VERSION, ProjectStore


def _inventory(project: ProjectStore) -> dict[str, Asset]:
    with project.connect() as conn:
        if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise DomainError("PROJECT_CORRUPT", "SQLite quick check failed", 422)
        assets = {}
        for key, body in conn.execute("SELECT id,body FROM assets"):
            asset = Asset.model_validate_json(body)
            if key != asset.id or asset.project_id != project.project_id:
                raise DomainError("ASSET_MISMATCH", "Asset index does not match this project", 422)
            assets[key] = asset
        return assets


def _check(project: ProjectStore, source_root: Path | None = None) -> Bootstrap:
    snapshot = project.bootstrap(project.project_id)
    assets = _inventory(project)
    for page in snapshot.pages:
        if page.project_id != project.project_id or page.source != assets.get(page.source.id):
            raise DomainError("ASSET_MISMATCH", "Page source does not match the asset index", 422)
        if any(
            candidate.asset_id not in assets
            or (candidate.clean_plate and candidate.clean_plate not in assets)
            or any(layer.asset_id not in assets for layer in candidate.ink)
            for candidate in page.candidates
        ):
            raise DomainError("ASSET_MISSING", "A candidate references a missing asset", 422)
    digests = {value for asset in assets.values() for value in (asset.content_hash, asset.working_hash)}
    for digest in sorted(digests):
        if source_root is not None:
            target = blob_path(project.root, digest)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = blob_path(source_root, digest)
            if not source.is_file():
                raise DomainError("ASSET_UNAVAILABLE", "Cannot back up a missing asset", 503)
            shutil.copyfile(source, target)
        verified_blob(project.root, digest)
    return snapshot


def verify_project(project: ProjectStore) -> Bootstrap:
    return _check(project)


def _write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_views(root: Path, snapshot: Bootstrap):
    _write_json(
        root / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "project_id": snapshot.project.id,
            "snapshot_cursor": snapshot.snapshot_cursor,
            "project": snapshot.project.model_dump(),
        },
    )
    for index, page in enumerate(snapshot.pages, 1):
        directory = root / "pages" / f"{index:04}"
        directory.mkdir(parents=True)
        _write_json(directory / "meta.json", page.model_dump(exclude={"script"}))
        if page.script:
            _write_json(directory / "script.json", page.script.model_dump())


def snapshot_project(project: ProjectStore, destination: Path) -> Bootstrap:
    if destination.resolve().is_relative_to(project.root):
        raise DomainError("UNSAFE_PATH", "Keep backups outside the original project", 422)
    with publish_directory(destination) as root:
        with project.connect() as source, closing(sqlite3.connect(root / "state.sqlite")) as target:
            source.backup(target)
        frozen = ProjectStore(root)
        # Include assets reachable only through history, including undone page imports.
        snapshot = _check(frozen, source_root=project.root)
        from .delivery import _source_names

        names = _source_names(project)
        if names:
            _write_json(
                root / "source-names.json", {p.id: names[p.id] for p in snapshot.pages if p.id in names}
            )
        _write_views(root, snapshot)
    return snapshot
