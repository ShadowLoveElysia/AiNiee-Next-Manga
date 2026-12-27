"""Language-only work shares the journal, source bindings, validation and undo history with rendering."""

from .assets import verify_page_source
from .errors import DomainError
from .host import HostTranslator
from .language import evidence, from_script, references, saved_transcript
from .margins import confirmed_source, keep
from .models import PageScript
from .planning import HostScript, checked_translation, context_digest, digest


def translator(root, options, role="text", timeout=180):
    kw = {"volume_index": options.volume_index, "timeout": timeout}
    if options.language:
        kw.update(language=options.language, role=role)
    return HostTranslator(root, **kw)


def commit(project, page, script, job_id):
    verify_page_source(project, page)
    if page.script and script.model_dump() == page.script.model_dump() and not page.language_stale:
        return page
    request = HostScript(
        client_edit_id="script_" + digest([job_id, page.revision, script.model_dump()]),
        expected_revision=page.revision,
        script=script,
    )
    receipt = project.edit(page.project_id, request, "script", page.id)
    edited = project.page(page.id)
    if edited.revision != receipt.page_revision:
        raise DomainError("EDIT_CONFLICT", "Page changed while saving translation")
    return edited


class LanguageSession:
    def __init__(self, run):
        self.run = run
        self.opts = run.job.options
        self.plan = self.opts.language
        self.stage = self.plan.stage if self.plan else "run"
        self.history = []
        self.refs = []
        self._series = None
        self.clients = {}
        self.audit_result = {}

    def client(self, role):
        run = self.run
        if not run.host_root:
            raise DomainError("HOST_REQUIRED", "Select a trusted host", 422)
        if role not in self.clients:
            client = translator(run.host_root, self.opts, role, run.timeout)
            code = client.describe(run.metadata)
            field = "review_rules" if role == "review" else "advice_rules"
            existing = getattr(run.job, field)
            if existing and existing != code:
                raise DomainError("HOST_RULES_CHANGED", "Selected rules or preset changed")
            setattr(run.job, field, code)
            self.clients[role] = client
        client = self.clients[role]
        client.references = self.refs
        client.memory = run.job.story
        return client

    def advise(self, op, items=()):
        client = self.client("rules")
        return client.advise(self.run.metadata, op, items, rules_digest=self.run.job.advice_rules)

    def observe(self, page):
        if page.script and not page.language_stale and self.plan and self.plan.consistency:
            self.history.append(page.script)
            self.history = self.history[-150:]

    def context(self, page, transcript=None):
        run = self.run
        if not self.plan or not self.plan.consistency:
            return
        if self._series is None:
            self._series = evidence(run.project, run.metadata, self.plan, self.opts.volume_index)
            if len(run.job.pages) == 1:
                order = run.metadata.page_order
                i = order.index(page.id)
                for key in order[max(0, i - 100) : i]:
                    self.observe(run.project.page(key))
        sources = [*self._series, *self.history]
        if transcript:
            self.refs = references(sources, transcript)
        else:
            self.refs = [
                [i.speaker, i.source_text[:240], i.target_text[:240], i.tone[:100], i.addressee]
                for p in sources[-3:]
                for i in p.items
                if not i.keep_original and not i.is_mark
            ][-12:]
        if page.script and (self.opts.region_id or self.opts.mark_id):
            skip = self.opts.region_id or self.opts.mark_id
            self.refs.extend(
                [
                    [it.speaker, it.source_text[:200], it.target_text[:200], it.tone[:100], it.addressee]
                    for it in page.script.items
                    if it.item_id != skip and not it.keep_original and not it.is_mark
                ][:8]
            )
        if not run.job.generated_memory:
            summaries = [
                s.page_summary[:500] for s in sources[-6:]
                if s.page_summary and all(not i.is_mark and not i.keep_original for i in s.items)
            ]
            roles = [
                (i.speaker, i.addressee, i.tone)
                for s in sources[-5:]
                for i in s.items
                if (i.speaker or i.addressee) and not i.is_mark and not i.keep_original
            ]
            run.job.story = {
                "story_summary": "\n".join(summaries),
                "character_info": str(roles[-20:]) if roles else "",
            }
        if run.host and not self.opts.local_model:
            run.host.references = self.refs
            run.host.memory = run.job.story

    def audit(self, script):
        items = [
            it.model_dump() for it in script.items
            if not it.keep_original and (it.mark_translated or (not it.is_mark and confirmed_source(it)))
        ]
        self.audit_result = self.advise("audit", items) if items else {"hits": [], "conflicts": []}
        if self.plan and self.plan.consistency:
            known = {i["item_id"] for i in self.audit_result["hits"]}
            for it in script.items:
                if it.item_id in known or it.is_mark or it.keep_original or not it.speaker:
                    continue
                names = {
                    row[2]
                    for row in self.refs
                    if len(row) >= 5
                    and row[0] == it.speaker
                    and row[1] == it.source_text
                    and row[4] == it.addressee
                }
                if len(names) == 1 and it.target_text not in names:
                    self.audit_result["conflicts"].append(
                        dict(
                            item_id=it.item_id,
                            src=it.source_text,
                            dst=next(iter(names)),
                            info=it.speaker,
                            code="speaker_mismatch",
                            locked=it.locked,
                        )
                    )
        return self.audit_result

    def review(self, page, script):
        run = self.run
        client = self.client("review")
        items = [
            it.model_dump()
            for it in script.items
            if not it.locked
            and not keep(it, (page.size.width, page.size.height))
            and (not self.plan.affected or it.item_id in self.plan.affected)
        ]
        if not items:
            return script
        fingerprint = digest(["review-v1", page.id, items, run.job.review_rules, self.refs, run.job.story])
        data = run.call(
            "review", fingerprint, lambda: client.advise(run.metadata, "review", items, run.job.review_rules)
        )
        targets = data["targets"]
        if set(targets) != {it["item_id"] for it in items}:
            raise DomainError("HOST_ITEMS_INVALID", "Mismatched review", 422)
        result = script.model_dump()
        for it in result["items"]:
            if it["item_id"] in targets:
                it["target_text"] = targets[it["item_id"]]
        return PageScript.model_validate(result)

    def extract(self, page):
        run = self.run
        transcript = saved_transcript(run.project, page)
        if not transcript:
            raise DomainError("TRANSCRIPT_NOT_FOUND", "Run recognition first", 422)
        items = [i.model_dump() for i in transcript.items if confirmed_source(i)]
        if not items:
            return {"state": "no_text"}
        run._prepare_host()
        self.context(page, transcript)
        fingerprint = digest(["extract-v1", page.id, items, run.rules, self.refs])
        data = run.call(
            "extract", fingerprint, lambda: run.host.advise(run.metadata, "extract", items, run.rules)
        )
        return {"state": "extracted", **data}

    def inspect(self, page, previous):
        run = self.run
        if not page.script or page.language_stale:
            raise DomainError("SCRIPT_NOT_FOUND", "Translate this page first", 422)
        transcript = from_script(page)
        self.context(page, transcript)
        before = page.script
        if self.stage == "audit":
            report = self.audit(before)
            self.observe(page)
            return {"state": "needs_review" if report["conflicts"] else "checked", **report}
        if self.stage == "review":
            proposed = self.review(page, before)
        else:
            proposed = run._translate(page, transcript, previous, propose=True)
        self.observe(page)
        return {
            "state": "proposal",
            "context": context_digest(previous),
            "revision": page.revision,
            "script_hash": page.script_hash,
            "proposal": proposed.model_dump(),
            **self.audit(proposed),
        }

    def report(self, page, result):
        if self.audit_result:
            result.update(self.audit_result)
            if self.audit_result["conflicts"]:
                result.setdefault("issues", []).append("term_mismatch")
                result.update(state="needs_review", qa_passed=False)
        self.observe(page)
        self.audit_result = {}
        return result


def accept_proposal(project, job, page_id, items=None):
    page = project.page(page_id)
    row = job.results.get(page_id, {})
    if (
        job.status not in {"completed", "needs_review"}
        or project.metadata().read_only
        or row.get("state") != "proposal"
        or page.revision != row.get("revision")
        or page.script_hash != row.get("script_hash")
        or not page.script
        or page.language_stale
    ):
        raise DomainError("EDIT_CONFLICT", "The draft changed after comparison")
    proposal = PageScript.model_validate(row["proposal"])
    transcript = from_script(page)
    previous = project.previous(page_id)
    if row.get("context") != context_digest(previous):
        raise DomainError("CONTEXT_STALE", "Previous dialogue changed. Compare again.")
    checked = checked_translation(page, transcript, proposal, proposal.rules_digest, previous)
    selected = set(items or [i.item_id for i in page.script.items])
    changes = {i.item_id: i.target_text for i in checked.items}
    if not selected.issubset(changes):
        raise DomainError("HOST_ITEMS_INVALID", "Unknown proposal item", 422)
    merged = page.script.model_copy(
        update={
            "context_digest": context_digest(previous),
            "items": [
                i.model_copy(update={"target_text": changes[i.item_id]})
                if i.item_id in selected and not i.locked and not keep(i, (page.size.width, page.size.height))
                else i
                for i in page.script.items
            ],
        }
    )
    return commit(project, page, merged, job.id).revision
