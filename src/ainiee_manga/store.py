"""Portable project state. An edit and its history, receipt and event commit together."""

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path

from .errors import DomainError
from .jobs import exclusive, summaries
from .models import (
    MAX_IMPORT_PAGES,
    Asset,
    Bootstrap,
    ChangeLanguages,
    CreateProject,
    EditResult,
    History,
    InstanceBootstrap,
    LocalCandidate,
    Page,
    Project,
    RevisionRequest,
)
from .planning import CONTEXT_PAGES, HostScript, context_digest
from .ocr_decisions import decide, restore_scripts
from .review import apply_review, invalidate_render
from .storage import EventStore, encode, identifier, now, publish_directory

SCHEMA_VERSION = 1


class ProjectStore(EventStore):
    def __init__(self, root: Path):
        if root.is_symlink() or root.is_junction() or not (root / "state.sqlite").is_file():
            raise DomainError("PROJECT_NOT_FOUND", "Expected a local project with state.sqlite", 404)
        self.root = root.resolve()
        super().__init__(self.root / "state.sqlite")
        with self.connect() as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                raise DomainError("SCHEMA_UNSUPPORTED", "Unsupported project schema", 422)
            self.project_id = self._document(conn)[0].id
            if not re.fullmatch(r"project_[0-9a-f]{32}", self.project_id):
                raise DomainError("PROJECT_INVALID", "Invalid project identifier", 422)
            self.cursor(conn, self.project_id)

    @classmethod
    def create(cls, root: Path, request: CreateProject):
        if (
            root.is_symlink()
            or root.is_junction()
            or (root.exists() and (not root.is_dir() or any(root.iterdir())))
        ):
            raise DomainError("DESTINATION_EXISTS", "Creation requires a new or empty directory")
        root.mkdir(parents=True, exist_ok=True)
        stamp = now()
        project = Project(
            **request.model_dump(), id=identifier("project"), created_at=stamp, updated_at=stamp
        )
        db = EventStore(root.resolve() / "state.sqlite")
        with db.connect(initialize=True) as conn:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.execute(
                "CREATE TABLE document (id TEXT PRIMARY KEY, body TEXT NOT NULL, position INTEGER NOT NULL)"
            )
            conn.execute("CREATE TABLE pages (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            conn.execute("CREATE TABLE assets (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            conn.execute("""CREATE TABLE receipts (
                edit_id TEXT PRIMARY KEY, digest TEXT NOT NULL, result TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE history (
                idx INTEGER PRIMARY KEY, id TEXT NOT NULL, label TEXT NOT NULL, pages TEXT NOT NULL,
                ts TEXT NOT NULL, before_body TEXT NOT NULL, after_body TEXT NOT NULL)""")
            conn.execute("INSERT INTO document VALUES (?,?,0)", (project.id, project.model_dump_json()))
            db.init_stream(conn, project.id)
        (root / "manifest.json").write_text(
            encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "project_id": project.id,
                    "created_at": stamp,
                    "source_language": project.source_language,
                    "target_language": project.target_language,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return cls(root)

    @staticmethod
    def _document(conn) -> tuple[Project, int]:
        row = conn.execute("SELECT body,position FROM document").fetchone()
        if row is None:
            raise DomainError("PROJECT_INVALID", "Missing project metadata", 422)
        return Project.model_validate_json(row[0]), row[1]

    def _check_id(self, project_id):
        if project_id != self.project_id:
            raise DomainError("PROJECT_NOT_FOUND", "Project not found", 404)

    def metadata(self) -> Project:
        with self.connect() as conn:
            return self._document(conn)[0]

    def bootstrap(self, project_id: str) -> Bootstrap:
        self._check_id(project_id)
        with self.connect() as conn:
            project, _ = self._document(conn)
            pages = {
                row[0]: Page.model_validate_json(row[1]) for row in conn.execute("SELECT id,body FROM pages")
            }
            if len(pages) != len(project.page_order) or set(pages) != set(project.page_order):
                raise DomainError("PROJECT_INVALID", "The page index is inconsistent", 422)
            restore_scripts(conn, pages)
            return Bootstrap(
                project=project,
                pages=[pages[key] for key in project.page_order],
                snapshot_cursor=self.cursor(conn, project_id),
                tasks=summaries(conn),
            )

    @staticmethod
    def _page(conn, page_id: str) -> Page:
        row = conn.execute("SELECT body FROM pages WHERE id=?", (page_id,)).fetchone()
        if row is None:
            raise DomainError("PAGE_NOT_FOUND", "Page not found", 404)
        page = Page.model_validate_json(row[0])
        restore_scripts(conn, {page.id: page}, page.id)
        return page

    def page(self, page_id: str) -> Page:
        with self.connect() as conn:
            return self._page(conn, page_id)

    @classmethod
    def _previous(cls, conn, project: Project, page_id: str):
        index = project.page_order.index(page_id)
        return [
            page.script
            for key in project.page_order[max(0, index - CONTEXT_PAGES) : index]
            if (page := cls._page(conn, key)).script and not page.language_stale
        ]

    def previous(self, page_id: str):
        with self.connect() as conn:
            project, _ = self._document(conn)
            if page_id not in project.page_order:
                raise DomainError("PAGE_NOT_FOUND", "Page not found", 404)
            from .margins import marked

            previous = self._previous(conn, project, page_id)
            # Exclude marks from provider context even for scripts saved before the mark flag existed.
            for script in previous:
                page = self._page(conn, script.page_id)
                for item in script.items:
                    if marked(item, (page.size.width, page.size.height)):
                        item.is_mark = True
            return previous

    @staticmethod
    def _asset(conn, asset_id: str) -> Asset:
        row = conn.execute("SELECT body FROM assets WHERE id=?", (asset_id,)).fetchone()
        if row is None:
            raise DomainError("ASSET_NOT_FOUND", "Asset does not belong to this project", 404)
        return Asset.model_validate_json(row[0])

    def asset(self, asset_id: str) -> Asset:
        with self.connect() as conn:
            return self._asset(conn, asset_id)

    def add_asset(self, asset: Asset) -> Asset:
        self._check_id(asset.project_id)
        with self.connect(write=True) as conn:
            conn.execute("INSERT OR IGNORE INTO assets VALUES (?,?)", (asset.id, asset.model_dump_json()))
            return self._asset(conn, asset.id)

    @classmethod
    def _languages(cls, conn, project: Project, request: ChangeLanguages):
        fields = {"source_language", "target_language"}
        before = {"languages": project.model_dump(include=fields), "renders": {}}
        after = {"languages": request.model_dump(include=fields), "renders": {}}
        if before == after:
            return before, after
        # Keep only the affected review fields in history, never a second copy of the whole script.
        for key in project.page_order:
            page = cls._page(conn, key)
            if not page.script:
                continue
            changes = invalidate_render(page)
            fields = set(changes)
            before["renders"][key] = dict(page.model_dump(include=fields), language_stale=page.language_stale)
            after["renders"][key] = dict(
                page.model_copy(update=changes).model_dump(include=fields), language_stale=True
            )
        return before, after

    @staticmethod
    def _changes(conn, project, request, action, page):
        if action == "languages" and isinstance(request, ChangeLanguages):
            return ProjectStore._languages(conn, project, request)
        if action == "rename":
            return {"name": project.name}, {"name": request.name}
        if action in {"import", "import_many"}:
            ids = [request.asset_id] if action == "import" else request.asset_ids
            if len(project.page_order) + len(ids) > MAX_IMPORT_PAGES:
                raise DomainError("VOLUME_TOO_LARGE", "The project exceeds its page limit", 413)
            pages = []
            for key in ids:
                source = ProjectStore._asset(conn, key)
                item = Page(
                    id=identifier("page"), project_id=project.id, source=source, size=source.display_size
                )
                pages.append(item.model_dump())
            return {"remove": [page["id"] for page in pages]}, {"insert": pages}
        if action == "compose" and page:
            from .preview import SaveDrawing

            if not isinstance(request, SaveDrawing):
                raise DomainError("EDIT_UNSUPPORTED", "Expected a local drawing")
            updated = apply_review(page, request, "script")
            plate = ProjectStore._asset(conn, request.clean_plate)
            if plate.project_id != project.id or plate.display_size != page.size:
                raise DomainError("ASSET_MISMATCH", "Invalid plate")
            candidate = LocalCandidate(
                client_edit_id=request.client_edit_id,
                expected_revision=page.revision,
                asset_id=request.asset_id,
                clean_plate=request.clean_plate,
                ink=request.ink,
                script_hash=updated.script_hash,
                script_revision=updated.script_revision,
            )
            after = apply_review(updated, candidate, "candidate", ProjectStore._asset(conn, request.asset_id))
            return {"page": page.model_dump()}, {"page": after.model_dump()}
        if action in {"script", "candidate", "accept", "text_presence"} and page:
            if isinstance(request, HostScript) or (page.tracks_context and action == "accept"):
                binding = request.script if isinstance(request, HostScript) else page.script
                if binding is None or binding.context_digest != context_digest(
                    ProjectStore._previous(conn, project, page.id)
                ):
                    raise DomainError("CONTEXT_STALE", "Earlier page context changed")
            original = page.model_dump()
            asset = ProjectStore._asset(conn, request.asset_id) if action == "candidate" else None
            if isinstance(request, LocalCandidate):
                plate = ProjectStore._asset(conn, request.clean_plate)
                if plate.project_id != project.id or plate.display_size != page.size:
                    raise DomainError("ASSET_MISMATCH", "Invalid clean plate")
            updated = apply_review(page, request, action, asset)
            return {"page": original}, {"page": updated.model_dump()}
        raise DomainError("EDIT_UNSUPPORTED", "Unsupported edit", 422)

    def edit(
        self, project_id: str, request: RevisionRequest, action: str, page_id: str | None = None
    ) -> EditResult:
        self._check_id(project_id)
        digest = hashlib.sha256(
            encode(
                {
                    "action": action,
                    "page_id": page_id,
                    "request": request.model_dump(),
                }
            ).encode()
        ).hexdigest()
        lock = exclusive(self) if action in {"languages", "undo", "redo", "ocr_review"} else nullcontext()
        with lock, self.connect(write=True) as conn:
            receipt = conn.execute(
                "SELECT digest,result FROM receipts WHERE edit_id=?", (request.client_edit_id,)
            ).fetchone()
            if receipt:
                if receipt["digest"] != digest:
                    raise DomainError(
                        "IDEMPOTENCY_CONFLICT", "Edit identity was already used for different content"
                    )
                return EditResult.model_validate_json(receipt["result"])
            project, position = self._document(conn)
            if project.read_only:
                raise DomainError("PROJECT_READ_ONLY", "This project is read-only", 403)
            page = self._page(conn, page_id) if page_id is not None else None
            actual = page.revision if page else project.revision
            if actual != request.expected_revision:
                raise DomainError(
                    "EDIT_CONFLICT",
                    "The document changed; keep the local draft and reload",
                    details={"remote_revision": actual, "expected_revision": request.expected_revision},
                )
            if action in {"undo", "redo"}:
                index = position if action == "undo" else position + 1
                row = conn.execute("SELECT * FROM history WHERE idx=?", (index,)).fetchone()
                if row is None:
                    raise DomainError("HISTORY_EMPTY", "No history step in this direction")
                step = row["id"]
                change = json.loads(row["before_body"] if action == "undo" else row["after_body"])
                position += -1 if action == "undo" else 1
            else:
                if action == "ocr_review" and page:
                    before, change = decide(conn, self.root, project, page, request)
                else:
                    before, change = self._changes(conn, project, request, action, page)
                step = None
                if change != before:
                    step = identifier("edit")
                    touched = (
                        before.get("remove")
                        or list(before.get("renders", {}))
                        or ([page_id] if page_id else [])
                    )
                    if action == "import":
                        page_id = touched[0]
                    conn.execute("DELETE FROM history WHERE idx>?", (position,))
                    position += 1
                    conn.execute(
                        "INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                        (
                            position,
                            step,
                            f"edit.{action}",
                            encode(touched),
                            now(),
                            encode(before),
                            encode(change),
                        ),
                    )
            if step:
                self._publish(conn, project, change, position, step)
            result = EditResult(
                project_revision=project.revision,
                page_id=page_id,
                page_revision=self._page(conn, page_id).revision if page_id else None,
                history_step_id=step,
                changed=step is not None,
            )
            conn.execute(
                "INSERT INTO receipts VALUES (?,?,?)",
                (request.client_edit_id, digest, result.model_dump_json()),
            )
            return result

    def _publish(self, conn, project, change, position, step):
        project.revision += 1
        project.updated_at = now()
        removed = change.get("remove", [])
        if removed:
            keys = set(removed)
            project.page_order = [key for key in project.page_order if key not in keys]
            conn.executemany("DELETE FROM pages WHERE id=?", [(key,) for key in removed])
        if "name" in change:
            project.name = change["name"]
        writes = {page["id"]: page for page in change.get("insert", [])}
        if "insert" in change:
            project.page_order.extend(writes)
        if "page" in change:
            writes = {change["page"]["id"]: change["page"]}
        if "languages" in change:
            project.source_language = change["languages"]["source_language"]
            project.target_language = change["languages"]["target_language"]
            writes = change["renders"]
        for key, body in writes.items():
            if "renders" in change:
                body = {**self._page(conn, key).model_dump(), **body}
                if not body["language_stale"]:
                    del body["language_stale"]
            body["revision"] = project.revision
            conn.execute("INSERT OR REPLACE INTO pages VALUES (?,?)", (key, encode(body)))
        conn.execute(
            "UPDATE document SET body=?,position=? WHERE id=?",
            (project.model_dump_json(), position, project.id),
        )
        self.emit(
            conn,
            project.id,
            "project.changed",
            project.id,
            {
                "revision": project.revision,
                "pages_changed": [{"id": key, "revision": project.revision} for key in writes],
                "pages_removed": removed,
                "history_step_id": step,
            },
        )

    def history(self, project_id: str) -> History:
        self._check_id(project_id)
        with self.connect() as conn:
            project, position = self._document(conn)
            entries = [
                {
                    "id": row["id"],
                    "label_key": row["label"],
                    "pages": json.loads(row["pages"]),
                    "created_at": row["ts"],
                }
                for row in conn.execute("SELECT id,label,pages,ts FROM history ORDER BY idx")
            ]
            return History(
                entries=entries,
                position=position,
                can_undo=position > 0,
                can_redo=position < len(entries),
                project_revision=project.revision,
            )


class Store(EventStore):
    """The service catalog can be rebuilt from the immediate .amproj children."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        super().__init__(self.root / "index.sqlite")
        self._projects: dict[str, ProjectStore] = {}
        with self.connect(initialize=True) as conn:
            self.init_stream(conn, "instance")
            conn.execute("CREATE TABLE IF NOT EXISTS instance (id TEXT PRIMARY KEY)")
            conn.execute("CREATE TABLE IF NOT EXISTS catalog (id TEXT PRIMARY KEY, directory TEXT NOT NULL)")
            row = conn.execute("SELECT id FROM instance").fetchone()
            self.instance_id = row[0] if row else identifier("instance")
            if not row:
                conn.execute("INSERT INTO instance VALUES (?)", (self.instance_id,))
            for directory in sorted(self.root.glob("*.amproj")):
                self._register(conn, ProjectStore(directory))
            for row in conn.execute("SELECT id FROM catalog").fetchall():
                if row[0] not in self._projects:
                    conn.execute("DELETE FROM catalog WHERE id=?", (row[0],))
                    self.emit(conn, "instance", "project.removed", row[0], {"id": row[0]})

    def _register(self, conn, project):
        key = project.project_id
        if key in self._projects:
            raise DomainError("DUPLICATE_PROJECT", "Keep snapshots outside the worker's project directory")
        added = conn.execute("INSERT OR IGNORE INTO catalog VALUES (?,?)", (key, project.root.name))
        if added.rowcount:
            self.emit(conn, "instance", "project.created", key, {"id": key})
        else:
            conn.execute("UPDATE catalog SET directory=? WHERE id=?", (project.root.name, key))
        self._projects[key] = project

    def create_project(self, request) -> Project:
        folder = self.root / f"{identifier('volume')}.amproj"
        with publish_directory(folder) as staging:
            ProjectStore.create(staging, request)
        project = ProjectStore(folder)
        with self.connect(write=True) as conn:
            self._register(conn, project)
        return project.metadata()

    def project(self, project_id: str) -> ProjectStore:
        project = self._projects.get(project_id)
        if project is None or not project.database.is_file():
            raise DomainError("PROJECT_NOT_FOUND", "Project not found", 404)
        return project

    def instance_bootstrap(self) -> InstanceBootstrap:
        known = {p.root for p in self._projects.copy().values()}
        for directory in self.root.glob("*.amproj"):
            if directory in known or not (directory / "state.sqlite").is_file():
                continue
            project = ProjectStore(directory)
            with self.connect(write=True) as conn:
                if project.project_id not in self._projects:
                    self._register(conn, project)
        with self.connect() as conn:
            projects = [
                self.project(row[0]).metadata() for row in conn.execute("SELECT id FROM catalog ORDER BY id")
            ]
            return InstanceBootstrap(projects=projects, snapshot_cursor=self.cursor(conn, "instance"))

    def bootstrap(self, project_id: str) -> Bootstrap:
        return self.project(project_id).bootstrap(project_id)

    def asset(self, asset_id: str) -> Asset:
        match = re.fullmatch(r"asset_([0-9a-f]{32})_[0-9a-f]{64}", asset_id)
        if not match:
            raise DomainError("ASSET_NOT_FOUND", "Asset not found", 404)
        return self.project(f"project_{match[1]}").asset(asset_id)

    def edit(self, project_id, request, action, page_id=None) -> EditResult:
        return self.project(project_id).edit(project_id, request, action, page_id)

    def history(self, project_id) -> History:
        return self.project(project_id).history(project_id)

    def events(self, stream_id, after):
        if stream_id == "instance":
            return super().events(stream_id, after)
        return self.project(stream_id).events(stream_id, after)
