"""Publish an unattended reading copy without changing manual approval or strict export."""

import json
from html import escape
from pathlib import Path

from .errors import DomainError
from .export import _output_path, _pages, _write_cbz
from .jobs import FINISHED, Journal
from .margins import pending_review
from .planning import stale_pages
from .review import _matches_script, export_asset_id
from .storage import encode, publish_directory


def _source_names(project):
    path = project.root / "source-names.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024**2:
        return {}
    names = json.loads(path.read_text(encoding="utf-8"))
    return names if isinstance(names, dict) else {}


def _choose(page, result, reports, stale):
    if not stale:
        try:
            approved = export_asset_id(page)
            if page.script and any(pending_review(item) for item in page.script.items):
                return approved, "warning", ["uncertain_ocr"], page.active_page_final
            return approved, "approved", [], page.active_page_final
        except DomainError as exc:
            if exc.code != "PAGE_NEEDS_REVIEW":
                raise
    issues = result.get("issues", [])
    if stale or page.language_stale:
        return page.source.id, "original", ["stale"], None
    if (
        result.get("state") == "auto_blank"
        and page.script is None
        and page.revision == result.get("page_revision")
    ):
        return page.source.id, "blank", [], None
    if result.get("state") == "preserved" and page.script and result.get("script_hash") == page.script_hash:
        from .margins import keep

        if all(keep(it, (page.size.width, page.size.height)) for it in page.script.items):
            return page.source.id, "preserved", [], None
    if result.get("blocked"):
        return page.source.id, "original", issues or ["unverified"], None
    # Only consider candidates tied to this job. The last render attempt may have produced no image.
    choices = {c.id: c for c in page.candidates if c.status != "stale" and _matches_script(page, c)}
    for record in [result, *reversed(reports)]:
        candidate = choices.get(record.get("candidate_id"))
        if candidate:
            warnings = list(dict.fromkeys([*issues, *record.get("issues", [])]))
            if not record.get("qa_passed", record.get("passed")) and not warnings:
                warnings.append("unverified")
            return candidate.asset_id, "warning" if warnings else "automatic", warnings, candidate.id
    return page.source.id, "original", issues or ["no_candidate"], None


def report_for(project, job_id):
    from .ocr_decisions import resolved_items

    journal = Journal(project)
    job = journal.get(job_id)
    if job.status not in FINISHED or job.options.until != "review":
        raise DomainError("JOB_INCOMPLETE", "Finish rendering before delivery")
    snapshot = project.bootstrap(project.project_id)
    if [p.id for p in snapshot.pages] != job.pages or not job.pages:
        raise DomainError("VOLUME_CHANGED", "A complete, unchanged page list is required")
    reports = {}
    for entry in journal.details(job_id)["reports"]:
        reports.setdefault(entry["page_id"], []).append(entry)
    names = _source_names(project)
    stale = stale_pages(snapshot.pages)
    with project.connect() as conn:
        resolved = resolved_items(conn, snapshot.pages)
    rows, assets = [], {}
    for number, page in enumerate(snapshot.pages, 1):
        result = job.results.get(page.id, {})
        history = reports.get(page.id, [])
        reviewed = set(resolved.get(page.id, ()))
        if result.get("uncertain") and reviewed.issuperset(result["uncertain"]):
            issues = [reason for reason in result.get("issues", []) if reason != "uncertain_ocr"]
            result = {**result, "issues": issues}
            if (
                not issues and not result.get("candidate_id") and not history and page.script
                and all(i.keep_original for i in page.script.items)
            ):
                result.update(state="preserved", script_hash=page.script_hash)
        asset, state, issues, candidate = _choose(page, result, history, page.id in stale)
        checked = next(
            (
                entry
                for entry in reversed(history)
                if entry.get("candidate_id") == (candidate or result.get("candidate_id"))
                and entry.get("script_hash") == page.script_hash
                and page.id not in stale
                and not page.language_stale
            ),
            {},
        )
        suspects = checked.get("item_issues", {}) if state in {"original", "warning"} else {}
        if reviewed:
            suspects = {
                key: remaining for key, codes in suspects.items()
                if (remaining := [code for code in codes if code != "uncertain_ocr" or key not in reviewed])
            }
        if page.script and "uncertain_ocr" in issues:
            for item in page.script.items:
                if pending_review(item):
                    labels = suspects.setdefault(item.item_id, [])
                    if "uncertain_ocr" not in labels:
                        labels.append("uncertain_ocr")
        if (
            result.get("item_id")
            and page.script
            and any(it.item_id == result["item_id"] for it in page.script.items)
        ):
            suspects = {result["item_id"]: issues}
        assets[page.id] = asset
        filename = names.get(page.id)
        if not isinstance(filename, str):
            filename = f"{number:04d}.png"
        rows.append(
            dict(
                number=number,
                filename=filename,
                page_id=page.id,
                state=state,
                issues=issues,
                candidate_id=candidate,
                inspection_id=checked.get("candidate_id") if checked else None,
                item_issues=suspects,
                repairs=checked.get("repairs", {}),
                recovered=result.get("recovered", 0),
            )
        )
    warnings = sum(row["state"] == "warning" for row in rows)
    missing = sum(row["state"] == "original" for row in rows)
    return (
        snapshot,
        assets,
        dict(
            job_id=job.id,
            project_id=project.project_id,
            revision=snapshot.project.revision,
            pages=rows,
            warnings=warnings,
            originals=missing,
            repaired_items=sum(len(row["repairs"]) + row["recovered"] for row in rows),
            status="completed_with_issues" if warnings or missing else "completed",
        ),
    )


def deliver(project, job_id, destination: Path):
    target = _output_path(project.root.resolve(), destination)
    snapshot, assets, report = report_for(project, job_id)
    with publish_directory(target) as folder:
        _write_cbz(folder / "volume.cbz", _pages(project, snapshot, selected=assets))
        (folder / "report.json").write_text(encode(report), encoding="utf-8")
        lines = [
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>漫画翻译报告</title>',
            "<style>body{font:16px/1.6 system-ui;margin:4vw;max-width:1080px}td,th{padding:8px 20px;"
            "text-align:left;border-bottom:1px solid #ccc}th{background:#e7f2ed}</style>",
            f"<h1>{escape(snapshot.project.name)}</h1>",
            f"<p>共 {len(snapshot.pages)} 页，建议精修 {report['warnings']} 页，原图占位 {report['originals']} 页，自动处理 {report['repaired_items']} 处。</p>",
            "<p>在 GUI / WebUI 打开对应工程，按下表页码定位并精修。</p>",
            "<table><tr><th>页码</th><th>原始文件</th><th>处理</th><th>问题</th></tr>",
        ]
        for row in report["pages"]:
            if row["issues"]:
                action = "保留原图" if row["state"] == "original" else "保留译图"
                lines.append(
                    f"<tr><td>{row['number']}</td><td>{escape(row['filename'])}</td>"
                    f"<td>{action}</td><td>{escape(', '.join(row['issues']))}</td></tr>"
                )
        (folder / "report.html").write_text("\n".join(lines) + "</table></html>", encoding="utf-8")
        if project.metadata().revision != snapshot.project.revision:
            raise DomainError("EDIT_CONFLICT", "Project changed during delivery")
    return report
