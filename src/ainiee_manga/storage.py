"""Local SQLite transactions, event replay and publication of complete directories."""

import json
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .errors import DomainError
from .models import Event


def now() -> str:
    return datetime.now(UTC).isoformat()


def identifier(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@contextmanager
def publish_directory(destination: Path):
    """Stage beside the destination, keeping failures out of the project catalog."""

    def check_destination():
        if destination.exists() or destination.is_symlink() or destination.is_junction():
            raise DomainError("DESTINATION_EXISTS", "Choose a new output directory")

    check_destination()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".ainiee-", dir=destination.parent))
    try:
        yield staging
        check_destination()
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise


class EventStore:
    def __init__(self, database: Path):
        self.database = database

    @contextmanager
    def connect(self, write=False, initialize=False):
        if any(path.is_symlink() or path.is_junction() for path in (self.database, self.database.parent)):
            raise DomainError("UNSAFE_PATH", "Database links are not supported", 422)
        mode = "rwc" if initialize else "rw"
        conn = sqlite3.connect(f"{self.database.as_uri()}?mode={mode}", uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("PRAGMA foreign_keys=ON")
            if initialize:
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE" if write or initialize else "BEGIN")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def init_stream(conn, stream_id):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS streams (id TEXT PRIMARY KEY, epoch TEXT NOT NULL, seq INTEGER NOT NULL)"
        )
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
            stream_id TEXT NOT NULL REFERENCES streams(id), seq INTEGER NOT NULL,
            body TEXT NOT NULL, PRIMARY KEY(stream_id,seq))""")
        conn.execute("INSERT OR IGNORE INTO streams VALUES (?,?,0)", (stream_id, identifier("epoch")))

    @staticmethod
    def cursor(conn, stream_id: str) -> str:
        row = conn.execute("SELECT epoch,seq FROM streams WHERE id=?", (stream_id,)).fetchone()
        if row is None:
            raise DomainError("STREAM_NOT_FOUND", "Stream not found", 404)
        return f"{stream_id}:{row['epoch']}:{row['seq']}"

    @staticmethod
    def emit(conn, stream_id: str, event_type: str, project_id: str, data: dict):
        conn.execute("UPDATE streams SET seq=seq+1 WHERE id=?", (stream_id,))
        row = conn.execute("SELECT epoch,seq FROM streams WHERE id=?", (stream_id,)).fetchone()
        event = Event(
            stream_id=stream_id,
            epoch=row["epoch"],
            seq=row["seq"],
            type=event_type,
            project_id=project_id,
            ts=now(),
            data=data,
        )
        conn.execute("INSERT INTO events VALUES (?,?,?)", (stream_id, row["seq"], event.model_dump_json()))

    def events(self, stream_id: str, after: str | None) -> tuple[str, list[Event]]:
        with self.connect() as conn:
            current = self.cursor(conn, stream_id)
            _, epoch, latest = current.split(":")
            sequence = 0
            if after:
                parts = after.split(":")
                if len(parts) != 3 or len(parts[2]) > 16 or not parts[2].isascii() or not parts[2].isdigit():
                    raise DomainError("CURSOR_INVALID", "Invalid event cursor")
                if parts[:2] != [stream_id, epoch]:
                    raise DomainError("CURSOR_MISMATCH", "Cursor belongs to a different stream or epoch")
                sequence = int(parts[2])
                if sequence > int(latest):
                    raise DomainError("CURSOR_AHEAD", "Cursor is ahead of this stream")
            rows = conn.execute(
                "SELECT body FROM events WHERE stream_id=? AND seq>? ORDER BY seq LIMIT 200",
                (stream_id, sequence),
            ).fetchall()
            return current, [Event.model_validate_json(row[0]) for row in rows]
