"""Text-only bridge to a trusted AiNiee-Next installation, isolated from the worker."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal

from pydantic import Field, ValidationError

from .errors import DomainError
from .models import FailureInfo, Digest, Id, Model, PageScript, Project, Revision, ScriptItem, Text
from .planning import CONTEXT_PAGES
from .storage import encode

if TYPE_CHECKING:
    from .planning import Transcript

_BRIDGE = Path(__file__).with_name("bridge") / "translator.py"
_LIMIT_BYTES = 16 * 1024 * 1024


class _Result(Model):
    version: Literal[1]
    rules_digest: Digest
    targets: dict[Id, Text] = Field(default_factory=dict, max_length=1000)
    cursor: Revision = 0
    extra: dict = Field(default_factory=dict)


def _environment() -> dict[str, str]:
    # The host reads its own active profile. Do not forward worker credentials or Python overrides.
    allowed = {
        "APPDATA",
        "HOME",
        "LANG",
        "LOCALAPPDATA",
        "PATH",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
    }
    return {key: value for key, value in os.environ.items() if key.upper() in allowed} | {
        "AINIEE_BACKEND_WORKER": "1",
    }


def host_python(root: Path) -> Path:
    # The managed worker already runs under the host interpreter, including portable desktop installs.
    if os.environ.get("AINIEE_MANGA_MANAGED_ROOT") == str(root.resolve()):
        return Path(sys.executable)
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise DomainError("HOST_UNAVAILABLE", "Expected AiNiee-Next and its installed .venv", 422)
    return python


class HostTranslator:
    def __init__(
        self, root: Path, *, volume_index: int = 1, timeout: float = 180, language=None, role="text"
    ):
        self.language = language
        self.compact_dialogue = False
        self.role = role
        self.memory = {}
        self.metrics = {}
        self.references = []
        self.root = root.resolve()
        self.python = host_python(self.root)
        module = self.root / "ModuleFolders/Service/TaskExecutor/TranslatorTask.py"
        if not module.is_file() or not _BRIDGE.is_file():
            raise DomainError("HOST_UNAVAILABLE", "Expected AiNiee-Next and its installed .venv", 422)
        if type(volume_index) is not int or volume_index < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise DomainError("HOST_OPTIONS_INVALID", "Invalid volume index or timeout", 422)
        self.volume_index = volume_index
        self.timeout = timeout
        self._cursor = 0
        self._lock = Lock()

    def _invoke(self, project: Project, operation: str, **data) -> _Result:
        payload = encode(
            {
                "version": 1,
                **({"compact_dialogue": True} if self.compact_dialogue else {}),
                **({"language": self.language.model_dump(), "role": self.role} if self.language else {}),
                "operation": operation,
                "volume_index": self.volume_index,
                "source_language": project.source_language,
                "target_language": project.target_language,
                **data,
            }
        ).encode()
        if len(payload) > _LIMIT_BYTES:
            raise DomainError("HOST_INPUT_TOO_LARGE", "Host input exceeds 16 MiB", 413)
        try:
            result = subprocess.run(
                [str(self.python), "-I", "-B", "-X", "utf8", str(_BRIDGE)],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=self.root,
                env=_environment(),
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            code = (
                "OUTCOME_UNKNOWN" if operation in {"translate", "review", "extract"} else "HOST_UNAVAILABLE"
            )
            raise DomainError(
                code, "Host timed out while awaiting a response", 504, {"reason": "timeout"}
            ) from None
        except OSError:
            raise DomainError("HOST_UNAVAILABLE", "Cannot start the host interpreter", 503) from None
        if result.returncode == 2:
            raise DomainError(
                "HOST_CONFIGURATION", "Check the active translation profile and host dependencies", 422
            )
        if result.returncode == 3:
            raise DomainError("HOST_RULES_CHANGED", "Translation settings changed during the run")
        if result.returncode == 4:
            raise DomainError("HOST_CHECK_FAILED", "The host rejected the translated text", 422)
        if result.returncode == 5 and operation in {"translate", "review", "extract"}:
            try:
                info = FailureInfo.model_validate_json(result.stdout)
            except ValidationError:
                info = FailureInfo(reason="unconfirmed")
            code = "OUTCOME_UNKNOWN"
            if not info.partial:
                code = {
                    "connect": "HOST_CONNECT",
                    "rejected": "HOST_REJECTED",
                    "decode": "HOST_CHECK_FAILED",
                    "prepare": "HOST_CONFIGURATION",
                }.get(info.reason, code)
            raise DomainError(code, "Text translation interrupted", 409, info.model_dump(exclude_none=True))
        if result.returncode != 0:
            code = (
                "OUTCOME_UNKNOWN" if operation in {"translate", "review", "extract"} else "HOST_UNAVAILABLE"
            )
            raise DomainError(code, "The host did not confirm the operation", 503)
        try:
            return _Result.model_validate_json(result.stdout)
        except ValidationError:
            code = "OUTCOME_UNKNOWN" if operation in {"translate", "review", "extract"} else "HOST_PROTOCOL"
            raise DomainError(code, "Invalid host response", 502, {"reason": "protocol"}) from None

    def describe(self, project: Project) -> str:
        return self._invoke(project, "describe").rules_digest

    def advise(self, project, operation, items=(), rules_digest=None, **extra):
        return self._invoke(
            project,
            operation,
            items=items,
            rules_digest=rules_digest,
            references=self.references,
            memory=self.memory,
            **extra,
        ).extra

    def translate(
        self, project: Project, transcript: Transcript, previous: list[PageScript], rules_digest: str
    ) -> PageScript:
        lines = sorted(transcript.items, key=lambda line: line.reading_order)
        ids = {line.item_id for line in lines}
        if (
            not lines
            or len(ids) != len(lines)
            or len({item.reading_order for item in lines}) != len(lines)
            or not re.fullmatch("[a-f0-9]{64}", rules_digest)
        ):
            raise DomainError("HOST_INPUT_INVALID", "Expected identified lines and a rules digest", 422)
        history = [
            {
                "page_summary": page.page_summary,
                "items": [
                    {"source_text": item.source_text, "target_text": item.target_text} for item in page.items
                ],
            }
            for page in previous[-CONTEXT_PAGES:]
        ]
        with self._lock:
            result = self._invoke(
                project,
                "translate",
                rules_digest=rules_digest,
                cursor=self._cursor,
                items=[
                    item.model_dump(
                        include={"item_id", "source_text", "speaker", "tone", "addressee", "block_type"}
                    )
                    for item in lines
                ],
                previous=history,
                references=self.references,
                memory=self.memory,
            )
            self._cursor = result.cursor
            self.memory = result.extra.get("memory", self.memory)
            self.metrics = {k: result.extra.get(k, 0) for k in ("input_tokens", "output_tokens")}
        if result.rules_digest != rules_digest or result.targets.keys() != ids:
            raise DomainError("OUTCOME_UNKNOWN", "Inconsistent rules digest or item IDs", 502)
        return PageScript(
            page_id=transcript.page_id,
            source_sha256=transcript.source_sha256,
            page_summary=transcript.page_summary,
            rules_digest=rules_digest,
            items=[
                ScriptItem(**line.model_dump(), target_text=result.targets[line.item_id]) for line in lines
            ],
        )
