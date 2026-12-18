"""Generate versioned contracts from the worker's runtime models."""

import json
import secrets
import tempfile
from pathlib import Path

from ainiee_manga.api import create_app
from ainiee_manga.models import Event, Heartbeat, PageScript, StreamReset
from ainiee_manga.planning import Transcript, VisionPage
from ainiee_manga.quality import QAReport
from ainiee_manga.suggestions import Proposal


def main():
    root = Path(__file__).resolve().parents[1]
    temporary = root / "tmp" / "test"
    temporary.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary) as directory:
        spec = create_app(Path(directory), secrets.token_urlsafe(32)).openapi()
    schema = "https://json-schema.org/draft/2020-12/schema"
    outputs = {
        "openapi.json": spec,
        "layout-proposal.schema.json": {"$schema": schema, **Proposal.model_json_schema()},
        "transcript.schema.json": {"$schema": schema, **Transcript.model_json_schema()},
        "observations.schema.json": {"$schema": schema, **VisionPage.model_json_schema()},
        "qa-report.schema.json": {"$schema": schema, **QAReport.model_json_schema()},
        "events.schema.json": {
            "$schema": schema,
            "title": "AiNiee Manga SSE payloads",
            "oneOf": [
                Event.model_json_schema(),
                Heartbeat.model_json_schema(),
                StreamReset.model_json_schema(),
            ],
        },
        "page-script.schema.json": {"$schema": schema, **PageScript.model_json_schema()},
    }
    (root / "contracts").mkdir(exist_ok=True)
    for filename, data in outputs.items():
        (root / "contracts" / filename).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
