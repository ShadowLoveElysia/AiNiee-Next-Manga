"""Version 1 stdin bridge. Only this program runs in the AiNiee-Next environment."""

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit


COMIC_CUES = (
    "仅对中文漫画对白，按原文的语气和语义停顿翻译。用全角逗号标出自然换列点，"
    "例如称呼之后、分句之间。短句无需硬加逗号。不要按固定字数切分，不要拆开人名、"
    "词组或数字和单位。保留问号、叹号、省略号、拖音、数值、单位和原有的数字分隔符。"
    "普通对白末尾通常不加句号。不要自行换行或输出排版说明。保持原有条目顺序、数量和返回格式。"
)


def _chinese(language):
    return language.strip().casefold().replace("_", "-").split("-")[0] in {
        "zh",
        "chinese",
        "simplified chinese",
        "traditional chinese",
        "中文",
        "简体中文",
        "繁體中文",
    }


def add_comic_cues(task, language):
    if not _chinese(language):
        return
    from ModuleFolders.Infrastructure.Tokener.Tokener import Tokener

    if COMIC_CUES in (task.system_prompt or ""):
        return
    task.system_prompt = (task.system_prompt or "").rstrip() + "\n\n" + COMIC_CUES
    task.request_tokens_consume = Tokener.calculate_tokens(task, task.messages, task.system_prompt)


class StageFailure(Exception):
    def __init__(self, diagnostic):
        self.diagnostic = diagnostic


class Rejected(Exception):
    """A completed text response failed the host checks."""


def _language(value):
    from ModuleFolders.Service.TaskExecutor.TranslatorUtil import map_language_code_to_name

    code = value.strip().lower()
    code = {
        "chinese": "zh",
        "traditional chinese": "zh-Hant",
        "zh-hans": "zh-Hans",
        "zh-hant": "zh-Hant",
    }.get(code, code)
    return map_language_code_to_name(code)


def _configuration(settings, request):
    from ModuleFolders.Domain.PromptBuilder.DynamicGlossary import (
        apply_dynamic_glossary,
        filter_legacy_references_for_prompt,
    )
    from ModuleFolders.Infrastructure.TaskConfig.TaskConfig import TaskConfig
    from ModuleFolders.Infrastructure.TaskConfig.TaskType import TaskType

    config = TaskConfig()
    config.initialize(settings)
    config.active_rules_profile = settings.get("active_rules_profile", "default")
    config.source_language = _language(request["source_language"])
    config.target_language = _language(request["target_language"])
    # Resolve the timeline before TextProcessor compiles exclusions and replacements.
    config.dynamic_glossary_volume = request["volume_index"]
    apply_dynamic_glossary(config, config.dynamic_glossary_volume)
    filter_legacy_references_for_prompt(config)
    config.dynamic_glossary_switch = False
    config.user_thread_counts = 1
    config.auto_set_output_path = False
    plan = request.get("language") or {}
    config.rag_enabled = bool(
        plan.get("consistency", True)
        and (plan["rag"] if plan.get("rag") is not None else settings.get("rag_enabled", False))
    )
    if request.get("role") == "rules":
        config.disable_rule_runtime_payload()
        return config
    config.prepare_for_translation(TaskType.TRANSLATION)
    enabled = plan.get("tools")
    if enabled is None:
        enabled = getattr(config, "translation_consistency_enhancement", False)
    config.translation_consistency_enhancement = bool(
        request.get("role", "text") == "text"
        and plan.get("consistency", True)
        and enabled
        and config.platforms[config.target_platform].get("api_format") == "OpenAI"
    )
    if not config.model or not config.target_language:
        raise ValueError("Incomplete translation configuration")
    return config


def _fingerprint(config):
    from ModuleFolders.Infrastructure.TaskConfig.TaskConfig import (
        RULE_CHILD_SWITCH_KEYS,
        RULE_RUNTIME_DATA_KEYS,
    )

    keys = (
        *RULE_CHILD_SWITCH_KEYS,
        *RULE_RUNTIME_DATA_KEYS,
        "active_profile",
        "active_rules_profile",
        "source_language",
        "target_language",
        "dynamic_glossary_volume",
        "prompt_dictionary_switch",
        "translation_prompt_selection",
        "translation_memory_switch",
        "translation_consistency_enhancement",
        "rag_enabled",
        "auto_process_text_code_segment",
        "pre_line_counts",
        "tokens_limit_switch",
        "lines_limit",
        "tokens_limit",
        "chunk_soft_limit_extra_lines",
        "line_split_optimization_mode",
        "few_shot_and_example_switch",
        "response_check_switch",
        "target_platform",
        "model",
        "sdk_request_mode",
        "enable_prompt_caching",
        "enable_stream_api",
    )
    body = {key: getattr(config, key, None) for key in keys}
    body.update({key: value for key, value in vars(config).items() if key.startswith("character_recall_")})
    platform = config.platforms.get(getattr(config, "target_platform", None), {})
    body["inference"] = {
        key: platform.get(key)
        for key in (
            "api_format",
            "region",
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "think_switch",
            "think_depth",
            "thinking_budget",
            "structured_output_mode",
            "max_output_tokens",
        )
    }
    origin = urlsplit(getattr(config, "base_url", "") or "")
    body["origin"] = [origin.scheme, origin.hostname, origin.port, origin.path]
    templates = sorted(Path("Resource/Prompt/Translate").glob("*.txt"))
    body["templates"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in templates}
    body["protocol"] = 2
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _batches(config, request):
    from ModuleFolders.Base.PluginManager import PluginManager
    from ModuleFolders.Infrastructure.Cache.CacheFile import CacheFile
    from ModuleFolders.Infrastructure.Cache.CacheItem import CacheItem, TranslationStatus
    from ModuleFolders.Infrastructure.Cache.CacheManager import CacheManager
    from ModuleFolders.Infrastructure.TaskConfig.TaskType import TaskType
    from ModuleFolders.Service.TaskExecutor.TaskExecutor import TaskExecutor
    from ModuleFolders.Service.TaskExecutor.TranslatorTask import TranslatorTask
    from ModuleFolders.Service.TaskExecutor.TranslatorUtil import get_source_language_for_file

    manager = CacheManager(subscribe_events=False)
    file = CacheFile(storage_path="page.txt", file_project_type="Txt")
    previous = request["previous"]
    for row in request.get("references", []):
        file.items.append(
            CacheItem(
                text_index=len(file.items) + 1,
                source_text=row[1],
                translated_text=row[2],
                translation_status=TranslationStatus.TRANSLATED,
            )
        )
    for page in previous:
        for item in page["items"]:
            file.items.append(
                CacheItem(
                    text_index=len(file.items) + 1,
                    source_text=item["source_text"],
                    translated_text=item["target_text"],
                    translation_status=TranslationStatus.TRANSLATED,
                )
            )
    for item in request["items"]:
        file.items.append(
            CacheItem(
                text_index=len(file.items) + 1,
                source_text=item["source_text"],
                extra={
                    "item_id": item["item_id"],
                    "speaker": item["speaker"],
                    "tone": item["tone"],
                    "addressee": item.get("addressee", ""),
                },
            )
        )
    manager.project.add_file(file)
    executor = TaskExecutor(PluginManager(), manager, None, None)
    executor.config = config
    executor.build_translation_memory_index()
    memory = None
    if config.translation_consistency_enhancement:
        from ModuleFolders.Service.TaskExecutor.ConsistencyMemory import ConsistencyMemory

        memory = ConsistencyMemory(manager.project, config, False)
        memory.state.update(request.get("memory", {}))
    executor.request_limiter.set_limit(
        config.tpm_limit,
        config.rpm_limit,
        getattr(config, "enable_rate_limit", False),
        getattr(config, "custom_rpm_limit", 0),
        getattr(config, "custom_tpm_limit", 0),
    )
    token_mode = config.tokens_limit_switch
    chunks, contexts, _, _ = manager.generate_item_chunks(
        "token" if token_mode else "line",
        config.tokens_limit if token_mode else config.lines_limit,
        config.pre_line_counts,
        TaskType.TRANSLATION,
        chunk_soft_limit_extra_lines=config.chunk_soft_limit_extra_lines,
        line_split_optimization_mode=config.line_split_optimization_mode,
    )
    source = get_source_language_for_file(config.source_language, config.target_language, [])
    summaries = [page["page_summary"][:1024] for page in previous if page["page_summary"]]
    for number, (chunk, context) in enumerate(zip(chunks, contexts, strict=True), 1):
        task = TranslatorTask(config, executor.plugin_manager, executor.request_limiter, source)
        task.task_id = f"page-{number}"
        task.file_path_full = file.storage_path
        task.set_items(chunk)
        task.manga_memory = memory
        task._runtime_rag_project = manager.project
        if memory:
            task.set_consistency_context_provider(lambda: dict(memory.state))
        task.set_previous_items(context)
        before, after = executor._build_character_recall_window(file.storage_path, chunk)
        hints = [*summaries, *(item.translated_text for item in context[-5:] if item.translated_text)]
        if request.get("references"):
            refs = json.dumps(request["references"], ensure_ascii=False)
            hints.append("历史称呼及相似对白，仅作参考，当前术语优先 " + refs)
        if not memory and request.get("memory"):
            from ModuleFolders.Domain.PromptBuilder.PromptBuilder import PromptBuilder

            hints.append(PromptBuilder.build_translation_consistency_context(config, request["memory"]))
        for index, item in enumerate(chunk, 1):
            speaker, tone = item.extra["speaker"], item.extra["tone"]
            if speaker and getattr(config, "character_recall_switch", True):
                before.append(CacheItem(source_text=speaker))
            recipient = item.extra.get("addressee", "")
            if recipient:
                before.append(CacheItem(source_text=recipient))
            if speaker or tone or recipient:
                hints.append(
                    json.dumps(
                        {"line": index, "speaker": speaker, "tone": tone, "addressee": recipient},
                        ensure_ascii=False,
                    )
                )
        task.set_character_recall_items(before, after)
        task.set_translation_memory_provider(executor.get_translation_memory_references)
        task.set_source_context_items([CacheItem(source_text=hint) for hint in hints])
        task.prepare(config.target_platform)
        if request.get("compact_dialogue"):
            add_comic_cues(task, request["target_language"])
        yield task


def _checked_lines(task, content):
    from ModuleFolders.Domain.ResponseChecker.ResponseChecker import ResponseChecker
    from ModuleFolders.Domain.ResponseExtractor.ResponseExtractor import ResponseExtractor

    source = task.source_text_dict
    extracted = ResponseExtractor.text_extraction(task, source, content)
    if not isinstance(extracted, dict) or len(extracted) != len(task.items):
        raise Rejected
    response = ResponseExtractor.normalize_numbered_prefixes(task, extracted, source)
    passed, _ = ResponseChecker.check_response_content(
        task,
        task.config,
        task.placeholder_order,
        content,
        response,
        source,
        task.source_lang,
    )
    if not passed:
        raise Rejected
    numbered = ResponseExtractor.remove_numbered_prefix(task, response, source)
    restored = task.text_processor.restore_all(
        task.config,
        numbered,
        task.prefix_codes,
        task.suffix_codes,
        task.placeholder_order,
        task.affix_whitespace_storage,
    )
    if restored.keys() != source.keys() or any(not value.strip() for value in restored.values()):
        raise Rejected
    return [restored[str(index)] for index in range(len(task.items))]


def _translate(config, request):
    targets = {}
    try:
        return _translate_batches(config, request, targets)
    except StageFailure:
        raise
    except Exception:
        raise StageFailure({"reason": "prepare", "partial": bool(targets)}) from None


def _translate_batches(config, request, targets):
    from ModuleFolders.Infrastructure.Cache.CacheItem import TranslationStatus
    from ModuleFolders.Infrastructure.LLMRequester.LLMRequester import LLMRequester

    config.apikey_index = request["cursor"] % len(config.apikey_list)
    for task in _batches(config, request):
        tokens = task.request_tokens_consume or 0
        if tokens >= task.request_limiter.max_tokens:
            raise Rejected
        while not task.request_limiter.check_limiter(tokens):
            time.sleep(0.1)
        # The TUI task's normal completion path posts source and translation to a Web server.
        # The bridge reuses the host requester and checks without that side effect or hidden retries.
        platform = config.get_platform_configuration("translationReq")
        platform["runtime_overrides"].update(retry_count=1, enable_retry_backoff=False)
        for attempt in range(3):
            evidence = {}
            platform["_attempt_diagnostic"] = evidence
            try:
                if task.manga_memory:
                    from ModuleFolders.Infrastructure.LLMRequester.OpenaiRequester import OpenaiRequester

                    failed, _, answer, inp, out = OpenaiRequester().request_openai_tool_call(
                        task.messages,
                        task.system_prompt,
                        platform,
                        task._build_translation_consistency_tools(),
                        "submit_translation_consistency",
                    )
                    if not failed:
                        content = task._normalize_translation_from_tool(answer["translation"])
                else:
                    failed, _, content, inp, out = LLMRequester().sent_request(
                        task.messages, task.system_prompt, platform
                    )
            except Exception:
                raise StageFailure({"reason": "unconfirmed", "partial": bool(targets)}) from None
            if not failed:
                break
            if evidence.get("reason") != "connect" or attempt == 2:
                raise StageFailure({"reason": "unconfirmed", **evidence, "partial": bool(targets)})
            time.sleep(0.5 * 2**attempt)
        try:
            if not content:
                raise Rejected
            checked = _checked_lines(task, content)
            for field, value in (("input_tokens", inp), ("output_tokens", out)):
                request[field] = request.get(field, 0) + int(value or 0)
            for item, text in zip(task.items, checked, strict=True):
                item.translated_text = text
                item.translation_status = TranslationStatus.TRANSLATED
                targets[item.extra["item_id"]] = text
            if task.manga_memory:
                request["memory"] = task.manga_memory.commit(
                    task.items, answer.get("story_summary"), answer.get("character_info")
                )
        except Exception:
            raise StageFailure({"reason": "decode", "partial": bool(targets)}) from None
    return targets


def _run(request):
    from Tools.APIServer.comic_language import selected_config, guide, audit, analyze

    settings = selected_config(request)
    config = _configuration(settings, request)
    digest = _fingerprint(config)
    if request.get("compact_dialogue") and _chinese(request["target_language"]):
        digest = hashlib.sha256((digest + COMIC_CUES).encode()).hexdigest()
    result = {"version": 1, "rules_digest": digest}
    if request.get("rules_digest") and digest != request["rules_digest"]:
        return 3, None
    if request["operation"] == "audit":
        result["extra"] = audit(config, request["items"])
    elif request["operation"] == "guide":
        result["extra"] = guide(config, request)
    elif request["operation"] in {"review", "extract"}:
        try:
            result["extra"] = analyze(config, settings, request)
        except (ValueError, KeyError, TypeError):
            return 5, {"reason": "decode"}
        except Exception:
            return 5, {"reason": "unconfirmed"}
    elif request["operation"] == "translate":
        if digest != request["rules_digest"]:
            return 3, None
        try:
            result["targets"] = _translate(config, request)
            result["cursor"] = config.apikey_index
            result["extra"] = {
                k: request[k] for k in ("memory", "input_tokens", "output_tokens") if k in request
            }
        except StageFailure as exc:
            return 5, exc.diagnostic
        except Exception:
            return 5, {"reason": "unconfirmed"}
    return 0, result


def main():
    # Keep imported host diagnostics off the protocol stream, including direct descriptor writes.
    output = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(Path.cwd()))
    with os.fdopen(output, "wb") as stream:
        try:
            request = json.load(sys.stdin)
            if request["version"] != 1 or request["operation"] not in {
                "describe",
                "translate",
                "guide",
                "review",
                "audit",
                "extract",
            }:
                return 2
            status, result = _run(request)
        except Exception:
            return 2
        if result is not None:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode())
        return status


if __name__ == "__main__":
    raise SystemExit(main())
