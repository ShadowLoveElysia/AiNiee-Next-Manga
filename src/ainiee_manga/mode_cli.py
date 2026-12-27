"""Translation commands. The local workbench shares the same selection and start checks."""

from pathlib import Path
from typing import get_args

from .assets import ingest_asset, is_link
from .ocr_recheck import authorize
from .errors import DomainError
from .jobs import Journal, Options, Traditional, exclusive, summaries
from .planning import VisionPage, bind_observations, digest, stale_pages
from .models import FontPreset, LetteringOptions, Punctuation
from .providers import CloudProvider, require_credentials, vision_service
from .rendering import audit_candidate, read_mask
from .store import ProjectStore


def add_commands(project_command):
    run = project_command("run", "preview or explicitly authorize translation")
    run.add_argument("--engine", choices=["direct", "traditional"], default="direct")
    run.add_argument("--ocr", choices=["rapidocr", "hayai", "cloud_ocr", "vision"], default="rapidocr")
    run.add_argument("--direction", choices=["auto", "horizontal", "vertical"], default="auto")
    run.add_argument("--font-preset", choices=get_args(FontPreset), default="auto")
    run.add_argument("--punctuation", choices=get_args(Punctuation), default="breaks")
    run.add_argument("--no-auto-repair", action="store_true", help="disable local recovery passes")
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
        cmd.add_argument(
            "--local-only",
            action="store_true",
            help="run local OCR or typeset saved scripts without provider requests",
        )
        cmd.add_argument(
            "--allow-images",
            action="store_true",
            help="authorize traditional OCR uploads to the configured vision endpoint",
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
    for name in ("pause", "terminate"):
        project_command(name, "interrupt a job at the next checkpoint").add_argument("job_id")
    skip = project_command("skip-unknown", "leave the unconfirmed page for review without resubmitting")
    skip.add_argument("job_id")
    transcript = project_command(
        "transcript", "write a completed transcription to a new local JSON file", page=True
    )
    transcript.add_argument("job_id")
    transcript.add_argument("destination", type=Path)
    queue = project_command("ocr-review", "write the local OCR review queue to a new JSON file", page=True)
    queue.add_argument("destination", type=Path)
    resolve = project_command("ocr-resolve", "apply one local ResolveOCR JSON decision", page=True)
    resolve.add_argument("decision", type=Path)
    audit = project_command("audit", "check local pixels without an OCR request or adoption", page=True)
    audit.add_argument("candidate_id")


def _selection(project, args):
    snapshot = project.bootstrap(project.project_id)
    if getattr(args, "expected_cursor", snapshot.snapshot_cursor) != snapshot.snapshot_cursor:
        raise DomainError("EDIT_CONFLICT", "Review the latest project and job state before submitting")
    if snapshot.project.read_only and (args.allow_cloud or getattr(args, "local_only", False)):
        raise DomainError("PROJECT_READ_ONLY", "This project is read-only", 403)
    from .language import DRAFT_ONLY, REUSE_ONLY

    plan = getattr(args, "language", None)
    refresh = args.replan or bool(plan and plan.refresh_ocr)
    selected = [page for page in snapshot.pages if not args.page_id or args.page_id == page.id]
    if not selected:
        raise DomainError("PAGE_NOT_FOUND", "No matching page in this project", 404)
    stale = stale_pages(snapshot.pages)
    planning = [
        page
        for page in selected
        if page.text_presence != "none_confirmed"
        and (refresh or not page.script or page.language_stale or args.until == "recognize")
        and (refresh or args.until == "recognize" or not page.active_page_final)
    ]
    if plan and plan.stage in DRAFT_ONLY:
        planning = []
    elif plan and plan.stage in {"translate", "bilingual", "extract"}:
        planning = [p for p in selected if p.text_presence != "none_confirmed"]
    rendering = [
        page
        for page in selected
        if page.text_presence != "none_confirmed"
        and args.until == "review"
        and (args.redraw or refresh or not page.active_page_final)
    ]
    needs_ocr = len(planning)
    if (
        plan
        and not refresh
        and plan.stage not in REUSE_ONLY
        and plan.stage != "bilingual"
    ):
        from .language import language_status

        saved = set(language_status(project, snapshot)["recognized"])
        needs_ocr = sum(not p.script and p.id not in saved for p in planning)
    preview = {
        "selected": len(selected),
        "recognition_pages": 0 if plan and plan.stage in REUSE_ONLY else needs_ocr,
        "translation_pages": len(planning) if args.until != "recognize" else 0,
        "render_pages": len(rendering),
        "stale_context": [p.id for p in selected if p.id in stale],
    }
    return selected, preview


def start_run(project, journal, args):
    from .language import LanguagePlan, REUSE_ONLY

    if isinstance(getattr(args, "language", None), dict):
        args.language = LanguagePlan.model_validate(args.language)
    plan = getattr(args, "language", None)
    if plan:
        if plan.stage == "ocr":
            args.until = "recognize"
        elif plan.stage in {"audit", "extract", "compare", "fix", "review", "translate"}:
            args.until = "translate"
        if plan.stage == "render":
            args.redraw = True
        if plan.stage == "bilingual" and (not args.traditional or args.traditional.ocr != "vision"):
            raise DomainError("OPTIONS_REQUIRED", "Choose full-page vision", 422)
        if plan.stage in REUSE_ONLY and args.traditional and args.traditional.sends_images:
            raise DomainError("OPTIONS_REQUIRED", "Use saved OCR without an image provider", 422)
        if plan.stage != "run" and (args.replan or not args.traditional or getattr(args, "reviewed", None)):
            raise DomainError("OPTIONS_REQUIRED", "Invalid stage combination", 422)
    pages, preview = _selection(project, args)
    if (
        plan
        and plan.stage in {"audit", "compare", "review", "fix", "extract", "translate", "ocr"}
        and getattr(args, "visual_service", None)
    ):
        raise DomainError("OPTIONS_REQUIRED", "Visual review requires rendering", 422)
    if args.mask and (len(pages) != 1 or not args.page_id):
        raise DomainError("MASK_PAGE_REQUIRED", "Bind a mask to a single page using --page-id", 422)
    if args.until != "review" and (args.mask or args.strip_height or args.accept_passed or args.redraw):
        raise DomainError("RENDER_OPTIONS_INVALID", "Rendering options require --until review", 422)
    traditional = getattr(args, "traditional", None)
    local = getattr(args, "local_only", False)
    if traditional:
        if args.mask or args.strip_height or args.accept_passed:
            raise DomainError(
                "RENDER_OPTIONS_INVALID", "Traditional jobs use local region masks and manual approval", 422
            )
        preview.update(engine="traditional", direction=traditional.direction, ocr=traditional.ocr)
    if local and (args.allow_cloud or not traditional):
        raise DomainError(
            "OPTIONS_REQUIRED", "Local-only runs require traditional mode without --allow-cloud", 422
        )
    if not args.allow_cloud and not local:
        return {"dry_run": True, **preview}
    local_model = getattr(args, "local_model", None)
    if local_model and (not local or not getattr(args, "local_translator", None)):
        raise DomainError("OPTIONS_REQUIRED", "Local translation needs an installed model and local mode")
    if plan and plan.affected and len(pages) != 1:
        raise DomainError("OPTIONS_REQUIRED", "Select one page to retry selected regions", 422)
    if plan and plan.stage in {"review", "fix", "compare", "extract", "bilingual"} and local:
        raise DomainError("CLOUD_DISABLED", "This stage requires explicit authorization", 403)
    if plan and plan.auto_review and local:
        raise DomainError("CLOUD_DISABLED", "Review requires text authorization", 403)
    if plan and plan.stage == "translate" and local and not local_model:
        raise DomainError("CLOUD_DISABLED", "Authorize text translation or select a local model", 403)
    if local and preview["translation_pages"] and not local_model:
        raise DomainError("CLOUD_DISABLED", "A missing or outdated script requires consent to send text", 403)
    reviewed = None
    region_id = getattr(args, "region_id", None)
    if region_id:
        from .models import check_region, Line
        from .planning import Transcript

        page = pages[0]
        if (
            len(pages) != 1
            or len(args.reviewed) != 1
            or page.text_presence == "none_confirmed"
            or page.language_stale
        ):
            raise DomainError("EDIT_CONFLICT", "Refresh this page")
        if page.script and any(i.item_id == region_id and i.locked for i in page.script.items):
            raise DomainError("SCRIPT_LOCK_CONFLICT", "Cannot replace locked text")
        line = args.reviewed[0]
        check_region(line.approx_bbox, page)
        if line.is_mark or line.reading_order != 1:
            raise DomainError("VALIDATION_ERROR", "Only the selected text may be submitted", 422)
        reviewed = Transcript(
            page_id=page.id,
            source_sha256=page.source.content_hash,
            items=[Line(item_id=region_id, **line.model_dump())],
        )
    elif getattr(args, "reviewed", None):
        page = pages[0]
        if len(pages) != 1 or page.script or page.text_presence == "none_confirmed":
            raise DomainError("EDIT_CONFLICT", "Reviewed draft requires an unscripted page")
        reviewed = bind_observations(page, VisionPage(has_text=True, items=args.reviewed))
    target = None
    from .vision_models import vision_ocr_fallback_enabled

    fallback = bool(plan and plan.ocr_fallback)
    if fallback and (
        not traditional or traditional.sends_images
        or not vision_ocr_fallback_enabled()
        or not getattr(args, "vision_service", None)
    ):
        raise DomainError("OPTIONS_REQUIRED", "Vision fallback needs local OCR and a supported preset", 422)
    if fallback or (traditional and traditional.sends_images) or (
        not traditional and getattr(args, "vision_service", None)
    ):
        if local or not args.allow_images or not args.allow_cloud or reviewed:
            raise DomainError("CLOUD_DISABLED", "Authorize image uploads separately", 403)
        if not args.vision_model:
            raise DomainError("VISION_MODEL_REQUIRED", "Provide --vision-model", 422)
        service = getattr(args, "vision_service", None) or vision_service(args.vision_model)
        service.check()
        target = digest([service.url, service.model])
    if traditional and not reviewed and preview["recognition_pages"] and traditional.ocr != "vision":
        if traditional.ocr == "hayai":
            from .hayai import available as has_hayai

            if not has_hayai():
                raise DomainError("HAYAI_MISSING", "Install Hayai ONNX first", 422)
        from .local_ocr import available

        if not available():
            raise DomainError("OCR_MISSING", "Install RapidOCR or supply scripts", 422)
    if (not traditional and not args.vision_model) or (args.max_calls is None and not local):
        raise DomainError(
            "OPTIONS_REQUIRED", "Specify --vision-model and --max-calls to authorize a run", 422
        )
    if preview["translation_pages"] and not args.host_root and not local_model:
        raise DomainError("HOST_REQUIRED", "Select the trusted AiNiee-Next root for translation", 422)
    visual = getattr(args, "visual_service", None)
    if plan and plan.visual_api and not visual:
        raise DomainError("OPTIONS_REQUIRED", "Missing visual review preset", 422)
    if visual:
        if (
            local
            or not args.allow_images
            or not args.allow_cloud
            or (traditional and not traditional.visual_check)
        ):
            raise DomainError("CLOUD_DISABLED", "Review requires explicit image authorization", 403)
        visual.check()
    recheck, recheck_target = authorize(args, mode=traditional, language=plan, total=args.max_calls)
    options = Options(
        language=plan,
        ocr_recheck=recheck,
        recheck_target=recheck_target,
        visual_target=digest([visual.url, visual.model]) if visual else None,
        traditional=traditional,
        region_id=region_id,
        region_revision=pages[0].revision if region_id else None,
        mark_id=getattr(args, "mark_id", None),
        mark_revision=pages[0].revision if getattr(args, "mark_id", None) else None,
        local_only=local,
        local_model=local_model,
        recognition_target=target,
        vision_model=traditional.ocr if traditional and not target else args.vision_model,
        until=args.until,
        volume_index=args.volume_index,
        max_calls=1 if local and args.max_calls is None else args.max_calls,
        retries=args.retries,
        accept_passed=args.accept_passed,
        replan=args.replan,
        redraw=args.redraw,
        strip_height=args.strip_height,
    )
    if not traditional:
        CloudProvider(options.vision_model, timeout=args.timeout)
        require_credentials(
            vision=not target and bool(preview["recognition_pages"] or preview["render_pages"]),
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
    job = journal.start(
        options,
        [page.id for page in pages],
        reviewed=reviewed,
        page_revisions={page.id: page.revision for page in pages}
        if plan or recheck or options.replan or (traditional and traditional.workflow != "manual")
        else None,
    )
    job._recheck_grant = recheck_target
    return job


def _write_source(journal, args):
    destination = args.destination
    if destination.suffix.lower() != ".json" or destination.resolve().is_relative_to(journal.project.root):
        raise DomainError("UNSAFE_PATH", "Choose a new JSON file outside this project", 422)
    if destination.exists() or is_link(destination):
        raise DomainError("DESTINATION_EXISTS", "Choose a new transcript file")
    from .planning import Transcript

    if args.command == "ocr-review":
        from .ocr_decisions import review_page

        data = review_page(journal.project, args.page_id)
    else:
        data = Transcript.model_validate(journal.transcript(args.job_id, args.page_id))
    with destination.open("x", encoding="utf-8") as output:
        output.write(data.model_dump_json(indent=2) + "\n")
    return {"page_id": data.page_id, "items": len(data.items)}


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
    if args.command in {"cancel", "pause", "terminate"}:
        journal.control(args.job_id, args.command)
        return {"id": args.job_id, args.command + "_requested": True}
    if args.command in {"transcript", "ocr-review"}:
        return _write_source(journal, args)
    if args.command == "ocr-resolve":
        from .ocr_decisions import ResolveOCR

        path = args.decision
        if not path.is_file() or is_link(path) or path.stat().st_size > 256 * 1024:
            raise DomainError("SCRIPT_FILE_INVALID", "Expected a local OCR decision file", 422)
        command = ResolveOCR.model_validate_json(path.read_bytes())
        return project.edit(project.project_id, command, "ocr_review", args.page_id).model_dump()
    if args.command == "audit":
        return audit_candidate(project, args.page_id, args.candidate_id)
    if args.command == "run":
        lettering = LetteringOptions(
            font=args.font_preset,
            punctuation=args.punctuation,
            japanese_quotes=getattr(args, "japanese_quotes", False),
        )
        if (
            args.direction != "auto" or args.ocr != "rapidocr" or lettering != LetteringOptions()
        ) and args.engine != "traditional":
            raise DomainError("OPTIONS_REQUIRED", "Local lettering requires --engine traditional", 422)
        args.traditional = (
            Traditional(
                direction=args.direction,
                ocr=args.ocr,
                auto_repair=not args.no_auto_repair,
                visual_check=bool(getattr(args, "visual_service", None)),
                workflow="auto"
                if getattr(args, "language", None) and args.language.stage in {"run", "render", "bilingual"}
                else "manual",
                lettering=lettering,
            )
            if args.engine == "traditional"
            else None
        )
        if not args.allow_cloud and not args.local_only:
            return start_run(project, journal, args)
    if not args.allow_cloud and not args.local_only:
        raise DomainError("CLOUD_AUTHORIZATION_REQUIRED", "Resume requires --allow-cloud", 422)
    from .pipeline import Pipeline

    with exclusive(project):
        if args.command == "run":
            job = start_run(project, journal, args)
        else:
            old = journal.get(args.job_id)
            if old.options.local_model and not getattr(args, "local_translator", None):
                raise DomainError("OPTIONS_REQUIRED", "Use the host CLI to resume local translation")
            if old.options.local_only != args.local_only or (args.local_only and args.allow_cloud):
                raise DomainError(
                    "CLOUD_AUTHORIZATION_REQUIRED", "Use the same authorization as the original job", 422
                )
            if old.options.language and old.options.language != getattr(args, "language", None):
                raise DomainError("HOST_RULES_CHANGED", "Use original job settings")
            if old.options.visual_target and not args.allow_images:
                raise DomainError("CLOUD_DISABLED", "Confirm visual review", 403)
            if old.options.recognition_target:
                if not args.allow_images:
                    raise DomainError("CLOUD_DISABLED", "Resume requires --allow-images", 403)
                service = getattr(args, "vision_service", None) or vision_service(old.options.vision_model)
                if digest([service.url, service.model]) != old.options.recognition_target:
                    raise DomainError(
                        "PROVIDER_ENDPOINT_INVALID", "Cannot resume with a different image provider", 422
                    )
            if old.options.visual_target:
                visual = getattr(args, "visual_service", None)
                if not visual or digest([visual.url, visual.model]) != old.options.visual_target:
                    raise DomainError("PROVIDER_ENDPOINT_INVALID", "Visual review preset changed", 422)
            if not old.options.traditional:
                CloudProvider(
                    old.options.vision_model,
                    timeout=args.timeout,
                    service=getattr(args, "vision_service", None),
                )
            _, target = authorize(
                args, mode=old.options.traditional, language=old.options.language,
                total=old.options.max_calls, previous=old.options,
            )
            job = journal.resume(
                args.job_id, retry_unknown=args.retry_unknown, max_calls=args.max_calls, recheck_target=target
            )
        pipeline = Pipeline(
            project,
            job,
            args.host_root,
            args.timeout,
            service=getattr(args, "vision_service", None),
            visual_service=getattr(args, "visual_service", None),
        )
        if job.options.local_model:
            pipeline.host = args.local_translator
            pipeline.rules = pipeline.host.rules
        return pipeline.execute()
