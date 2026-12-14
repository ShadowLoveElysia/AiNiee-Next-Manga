"""Mode A commands. The local workbench shares the same selection and start checks."""

from pathlib import Path

from .assets import ingest_asset, is_link
from .errors import DomainError
from .jobs import Journal, Options, exclusive, summaries
from .planning import stale_pages
from .providers import CloudProvider, require_credentials
from .rendering import audit_candidate, read_mask
from .store import ProjectStore


def add_commands(project_command):
    run = project_command("run", "plan a volume or explicitly authorize Mode A")
    resume = project_command("resume", "continue a paused job from its receipts")
    resume.add_argument("job_id")
    resume.add_argument(
        "--retry-unknown", action="store_true", help="authorize another attempt after checking billing"
    )
    for cmd in (run, resume):
        cmd.add_argument(
            "--allow-cloud",
            action="store_true",
            help=(
                "send images and text to external services. Providers may retain inputs to train future "
                "models. Generated images may carry invisible watermarks. Do not use for confidential work."
            ),
        )
        cmd.add_argument("--host-root", type=Path, help="trusted AiNiee-Next installation with its own .venv")
        cmd.add_argument("--max-calls", type=int, help="total stage budget; resume may raise this limit")
        cmd.add_argument("--timeout", type=float, default=180)
    run.add_argument("--page-id", help="process only one page")
    run.add_argument("--vision-model", help="VLM identifier for recognition and verification")
    run.add_argument("--volume-index", type=int, default=1)
    run.add_argument("--until", choices=["recognize", "translate", "review"], default="review")
    run.add_argument("--retries", type=int, default=1)
    run.add_argument(
        "--accept-passed", action="store_true", help="adopt only results that pass pixel and text checks"
    )
    run.add_argument(
        "--redraw", action="store_true", help="request fresh renders even for previously accepted pages"
    )
    run.add_argument(
        "--replan", action="store_true", help="recognize again and refresh scripts, preserving locked items"
    )
    run.add_argument("--mask", type=Path, help="confirmed grayscale PNG for one page, applied locally")
    run.add_argument(
        "--strip-height", type=int, help="split tall pages for rendering at the chosen maximum height"
    )
    jobs = project_command("jobs", "show job summaries, or attempts and quality reports for one job")
    jobs.add_argument("job_id", nargs="?")
    cancel = project_command("cancel", "stop before the next stage")
    cancel.add_argument("job_id")
    skip = project_command("skip-unknown", "leave the unconfirmed page for review without resubmitting")
    skip.add_argument("job_id")
    transcript = project_command(
        "transcript", "write a completed transcription to a new local JSON file", page=True
    )
    transcript.add_argument("job_id")
    transcript.add_argument("destination", type=Path)
    audit = project_command("audit", "check local pixels without an OCR request or adoption", page=True)
    audit.add_argument("candidate_id")


def _selection(project, args):
    snapshot = project.bootstrap(project.project_id)
    if getattr(args, "expected_cursor", snapshot.snapshot_cursor) != snapshot.snapshot_cursor:
        raise DomainError("EDIT_CONFLICT", "Review the latest project and job state before submitting")
    selected = [page for page in snapshot.pages if not args.page_id or args.page_id == page.id]
    if not selected:
        raise DomainError("PAGE_NOT_FOUND", "No matching page in this project", 404)
    stale = stale_pages(snapshot.pages)
    planning = [
        page
        for page in selected
        if page.text_presence != "none_confirmed"
        and (args.replan or not page.script or page.language_stale or args.until == "recognize")
    ]
    rendering = [
        page
        for page in selected
        if page.text_presence != "none_confirmed"
        and args.until == "review"
        and (args.redraw or args.replan or not page.active_page_final)
    ]
    preview = {
        "selected": len(selected),
        "recognition_pages": len(planning),
        "translation_pages": len(planning) if args.until != "recognize" else 0,
        "render_pages": len(rendering),
        "stale_context": [p.id for p in selected if p.id in stale],
    }
    return selected, preview


def start_run(project, journal, args):
    pages, preview = _selection(project, args)
    if args.mask and (len(pages) != 1 or not args.page_id):
        raise DomainError("MASK_PAGE_REQUIRED", "Bind a mask to a single page using --page-id", 422)
    if args.until != "review" and (args.mask or args.strip_height or args.accept_passed or args.redraw):
        raise DomainError("RENDER_OPTIONS_INVALID", "Rendering options require --until review", 422)
    if not args.allow_cloud:
        return {"dry_run": True, **preview}
    if not args.vision_model or args.max_calls is None:
        raise DomainError(
            "OPTIONS_REQUIRED", "Specify --vision-model and --max-calls to authorize a run", 422
        )
    if preview["translation_pages"] and not args.host_root:
        raise DomainError("HOST_REQUIRED", "Select the trusted AiNiee-Next root for translation", 422)
    options = Options(
        vision_model=args.vision_model,
        until=args.until,
        volume_index=args.volume_index,
        max_calls=args.max_calls,
        retries=args.retries,
        accept_passed=args.accept_passed,
        replan=args.replan,
        redraw=args.redraw,
        strip_height=args.strip_height,
    )
    CloudProvider(options.vision_model, timeout=args.timeout)
    require_credentials(
        vision=bool(preview["recognition_pages"] or preview["render_pages"]),
        edit=bool(preview["render_pages"]),
    )
    if args.mask:
        if is_link(args.mask) or not args.mask.is_file():
            raise DomainError("MASK_INVALID", "Choose an existing grayscale mask file", 422)
        with args.mask.open("rb") as stream:
            options.mask_id = ingest_asset(project, stream).id
        size = pages[0].size
        with read_mask(project, options.mask_id, (size.width, size.height)):
            pass
    return journal.start(options, [page.id for page in pages])


def _transcript(journal, args):
    destination = args.destination
    if destination.suffix.lower() != ".json" or destination.resolve().is_relative_to(journal.project.root):
        raise DomainError("UNSAFE_PATH", "Choose a new JSON file outside this project", 422)
    if destination.exists() or is_link(destination):
        raise DomainError("DESTINATION_EXISTS", "Choose a new transcript file")
    from .planning import Transcript

    transcript = Transcript.model_validate(journal.transcript(args.job_id, args.page_id))
    with destination.open("x", encoding="utf-8") as output:
        output.write(transcript.model_dump_json(indent=2) + "\n")
    return {"page_id": transcript.page_id, "items": len(transcript.items)}


def execute(project: ProjectStore, args):
    journal = Journal(project)
    if args.command == "jobs":
        if args.job_id:
            return journal.details(args.job_id)
        with project.connect() as conn:
            return {"jobs": summaries(conn)}
    if args.command == "skip-unknown":
        with exclusive(project):
            return journal.skip_unknown(args.job_id).summary()
    if args.command == "cancel":
        journal.cancel(args.job_id)
        return {"id": args.job_id, "cancel_requested": True}
    if args.command == "transcript":
        return _transcript(journal, args)
    if args.command == "audit":
        return audit_candidate(project, args.page_id, args.candidate_id)
    if args.command == "run" and not args.allow_cloud:
        return start_run(project, journal, args)
    if not args.allow_cloud:
        raise DomainError("CLOUD_AUTHORIZATION_REQUIRED", "Resume requires --allow-cloud", 422)
    from .pipeline import Pipeline

    with exclusive(project):
        if args.command == "run":
            job = start_run(project, journal, args)
        else:
            old = journal.get(args.job_id)
            CloudProvider(old.options.vision_model, timeout=args.timeout)
            job = journal.resume(args.job_id, retry_unknown=args.retry_unknown, max_calls=args.max_calls)
        return Pipeline(project, job, args.host_root, args.timeout).execute()
