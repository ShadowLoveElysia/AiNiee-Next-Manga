"""Headless project commands. No API credentials are accepted as command arguments."""

import argparse
import os
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError

from . import __version__
from .errors import DomainError, validation_issues
from .models import (
    AcceptCandidate,
    AddCandidate,
    ConfirmTextPresence,
    CreateProject,
    PageScript,
    RevisionRequest,
    SetScript,
)
from .storage import encode, identifier, publish_directory
from .store import ProjectStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ainiee-manga")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    server = commands.add_parser("serve", help="run the authenticated loopback worker")
    server.add_argument("--data-dir", type=Path, required=True)
    server.add_argument("--port", type=int, default=8767)
    server.add_argument("--web-host-root", type=Path, help="enable web jobs using this trusted host")
    server.add_argument("--vision-model", help="vision model for explicitly enabled web jobs")

    web = commands.add_parser("webui", help="run this worker and a trusted local WebUI together")
    web.add_argument("--host-root", type=Path, required=True)
    web.add_argument("--data-dir", type=Path, required=True)
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--vision-model", help="enable confirmed cloud jobs for this session")

    create = commands.add_parser("import", help="create a new .amproj from images, a folder, ZIP or CBZ")
    create.add_argument("source", type=Path)
    create.add_argument("project", type=Path)
    create.add_argument("--name")
    create.add_argument("--source-language", default="auto")
    create.add_argument("--target-language", default="Chinese")

    def project_command(name, help_text, *, page=False, edit=False):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("project", type=Path)
        if page:
            command.add_argument("page_id")
        if edit:
            command.add_argument(
                "--revision", type=int, required=True, help="expected page or project revision"
            )
            command.add_argument("--edit-id", help="reuse the same ID when retrying the same operation")
        return command

    project_command("status", "list page IDs, revisions and review state without dialogue")
    project_command("verify", "check database, references and content hashes")
    project_command("snapshot", "save a portable backup with readable views").add_argument(
        "destination", type=Path
    )
    project_command("export", "export reviewed PNGs to a new directory or .cbz").add_argument(
        "destination", type=Path
    )
    blend = project_command(
        "blend", "blend two current candidates through a local mask", page=True, edit=True
    )
    blend.add_argument("base")
    blend.add_argument("overlay")
    blend.add_argument("mask", type=Path)
    layout = project_command("layout", "read or preview scoped layout suggestions", page=True)
    layout.add_argument("--item", action="append", required=True)
    layout.add_argument("--proposal", type=Path)
    layout.add_argument("--apply", action="store_true", help="explicitly commit the selected proposal")
    delivery = project_command("deliver", "export a reading copy and quality reports without approving pages")
    delivery.add_argument("job_id")
    delivery.add_argument("destination", type=Path)
    script = project_command("set-script", "apply a PageScript JSON document", edit=True)
    script.add_argument("file", type=Path)
    script.add_argument("--unlock", action="append", default=[], metavar="ITEM_ID")

    candidate = project_command("candidate", "attach an image for review", page=True, edit=True)
    candidate.add_argument("image", type=Path)
    candidate.add_argument("--script-revision", type=int, required=True)
    candidate.add_argument("--script-hash", required=True)
    accept = project_command("accept", "accept a current candidate", page=True, edit=True)
    accept.add_argument("candidate_id")
    project_command("no-text", "explicitly confirm an unlettered page", page=True, edit=True)
    project_command("undo", "undo a project edit", edit=True)
    project_command("redo", "redo a project edit", edit=True)
    strips = project_command("strips", "plan text-aware slices in oriented page coordinates", page=True)
    strips.add_argument("--max-height", type=int, default=2048)
    strips.add_argument("--overlap", type=int, default=128)
    from .mode_cli import add_commands

    add_commands(project_command)
    return parser


def _serve(args):
    import uvicorn

    from .api import create_app

    token = os.environ.get("AINIEE_MANGA_TOKEN", "")
    if not 1 <= args.port <= 65535:
        raise DomainError("PORT_INVALID", "Choose a port from 1 to 65535")
    from .desk import WebExecution

    execution = None
    if args.web_host_root or args.vision_model:
        if not args.web_host_root:
            raise DomainError("OPTIONS_REQUIRED", "Specify --web-host-root for the vision model", 422)
        execution = WebExecution(host_root=args.web_host_root.resolve(), vision_model=args.vision_model)
    uvicorn.run(
        create_app(args.data_dir, token, execution=execution),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )


def _new_project(args):
    from .ingest import import_volume

    if args.source.is_dir() and args.project.resolve().is_relative_to(args.source.resolve()):
        raise DomainError("UNSAFE_PATH", "Keep the project outside the input folder")
    request = CreateProject(
        name=args.name or args.project.stem,
        source_language=args.source_language,
        target_language=args.target_language,
    )
    with publish_directory(args.project) as staging:
        project = ProjectStore.create(staging, request)
        import_volume(project, args.source)
        return _status(project.bootstrap(project.project_id))


def _status(snapshot):
    from .planning import stale_pages

    stale = stale_pages(snapshot.pages)
    return {
        "project_id": snapshot.project.id,
        "revision": snapshot.project.revision,
        "snapshot_cursor": snapshot.snapshot_cursor,
        "pages": [
            {
                "page_id": page.id,
                "context_stale": page.id in stale,
                "language_stale": page.language_stale,
                "revision": page.revision,
                "size": page.size.model_dump(),
                "source_sha256": page.source.content_hash,
                "working_sha256": page.source.working_hash,
                "text_presence": page.text_presence,
                "script_revision": page.script_revision,
                "script_hash": page.script_hash,
                "candidates": [item.model_dump() for item in page.candidates],
                "active_page_final": page.active_page_final,
            }
            for page in snapshot.pages
        ],
    }


def _plan(project, args):
    from PIL import Image

    from .assets import verified_blob
    from .strips import plan_strips

    page = project.page(args.page_id)
    boxes = {item.item_id: item.approx_bbox for item in page.script.items} if page.script else {}
    with Image.open(verified_blob(project.root, page.source.working_hash)) as image:
        plan = plan_strips(image, boxes, max_height=args.max_height, overlap=args.overlap)
    return {"page_id": page.id, "revision": page.revision, "strips": [asdict(part) for part in plan]}


def _edit(project, args):
    action = args.command
    page_id = getattr(args, "page_id", None)
    common = {"client_edit_id": args.edit_id or identifier("edit"), "expected_revision": args.revision}
    if action == "set-script":
        action = "script"
        if not args.file.is_file() or args.file.stat().st_size > 16 * 1024**2:
            raise DomainError("SCRIPT_FILE_INVALID", "Expected a PageScript JSON file up to 16 MiB", 422)
        script = PageScript.model_validate_json(args.file.read_bytes())
        page_id = script.page_id
        request = SetScript(**common, script=script, unlock_item_ids=args.unlock)
    elif action == "no-text":
        action = "text_presence"
        request = ConfirmTextPresence(**common, text_presence="none_confirmed")
    elif action == "candidate":
        from .assets import ingest_asset

        project.page(page_id)
        with args.image.open("rb") as stream:
            asset = ingest_asset(project, stream)
        request = AddCandidate(
            **common, asset_id=asset.id, script_revision=args.script_revision, script_hash=args.script_hash
        )
    elif action == "accept":
        request = AcceptCandidate(**common, candidate_id=args.candidate_id)
    else:
        request = RevisionRequest(**common)
    result = project.edit(project.project_id, request, action, page_id)
    return {"edit_id": request.client_edit_id, **result.model_dump()}


def _run(args):
    if args.command == "webui":
        from .webui import serve_webui

        return serve_webui(args.host_root, args.data_dir, args.port, args.vision_model)
    if args.command == "serve":
        return _serve(args)
    if args.project.suffix.lower() != ".amproj":
        raise DomainError("PROJECT_PATH_INVALID", "Use a .amproj directory")
    if args.command == "import":
        return _new_project(args)
    project = ProjectStore(args.project)
    if args.command == "status":
        return _status(project.bootstrap(project.project_id))
    if args.command == "strips":
        return _plan(project, args)
    if args.command == "verify":
        from .snapshot import verify_project

        return _status(verify_project(project))
    if args.command == "snapshot":
        from .snapshot import snapshot_project

        if args.destination.suffix.lower() != ".amproj":
            raise DomainError("PROJECT_PATH_INVALID", "Snapshot destination must end in .amproj")
        return _status(snapshot_project(project, args.destination))
    if args.command == "blend":
        from .rendering import blend_candidates

        return blend_candidates(
            project, args.page_id, args.base, args.overlay, args.mask, args.revision, args.edit_id
        )
    if args.command == "layout":
        from .suggestions import context, apply

        if args.proposal:
            if not args.proposal.is_file() or args.proposal.stat().st_size > 1024 * 1024:
                raise DomainError("SCRIPT_FILE_INVALID", "Expected a proposal up to 1 MiB")
            return apply(
                project, args.page_id, args.proposal.read_bytes(), allowed=args.item, commit=args.apply
            )
        if args.apply:
            raise DomainError("OPTIONS_REQUIRED", "Specify a proposal")
        return context(project, args.page_id, args.item)
    if args.command == "deliver":
        from .delivery import deliver

        return deliver(project, args.job_id, args.destination)
    if args.command == "export":
        from .export import export_volume

        return {"pages_exported": export_volume(project, args.destination)}
    if args.command in {"set-script", "no-text", "candidate", "accept", "undo", "redo"}:
        return _edit(project, args)
    from .mode_cli import execute

    return execute(project, args)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
        if result is not None:
            print(encode(result))
        return 0
    except DomainError as exc:
        error = {"code": exc.code, "message": str(exc), "details": exc.details}
    except ValidationError as exc:
        error = {"code": "VALIDATION_ERROR", "issues": validation_issues(exc.errors(include_input=False))}
    except (OSError, sqlite3.Error) as exc:
        error = {"code": "STORAGE_ERROR", "type": type(exc).__name__, "errno": getattr(exc, "errno", None)}
    print(encode(error), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
