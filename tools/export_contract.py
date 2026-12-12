"""Generate versioned contracts from the worker's runtime models."""

import json
import secrets
import tempfile
from pathlib import Path

from ainiee_manga.api import create_app
from ainiee_manga.models import Event, Heartbeat, PageScript, StreamReset


def main():
    root = Path(__file__).resolve().parents[1]
    temporary = root / "tmp" / "test"
    temporary.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary) as directory:
        spec = create_app(Path(directory), secrets.token_urlsafe(32)).openapi()
    schema = "https://json-schema.org/draft/2020-12/schema"
    outputs = {
        "openapi.json": spec,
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
    for filename, data in outputs.items():
        (root / "contracts" / filename).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
