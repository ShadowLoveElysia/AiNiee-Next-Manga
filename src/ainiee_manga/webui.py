"""Run a trusted local WebUI and the independent worker for one terminal session."""

import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import uvicorn

from .api import create_app
from .desk import WebExecution
from .errors import DomainError
from .host import host_python


def serve_webui(root: Path, data: Path, port: int, model: str | None):
    root = root.resolve()
    python = host_python(root)
    dist = root / "Tools/WebUI/dist"
    if not (root / "Tools/APIServer/server.py").is_file() or not (dist / "index.html").is_file():
        raise DomainError("WEBUI_MISSING", "Build Tools/WebUI in the selected host first", 422)
    if not 1 <= port <= 65535:
        raise DomainError("PORT_INVALID", "Choose a port from 1 to 65535", 422)

    token = secrets.token_urlsafe(48)
    execution = WebExecution(host_root=root, vision_model=model) if model else None
    app = create_app(data, token, execution=execution)
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", access_log=False, log_level="warning", timeout_graceful_shutdown=3
        )
    )
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        child_env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(("AINIEE_MANGA_", "PYTHON", "VIRTUAL_ENV"))
        }
        child_env.update(AINIEE_MANGA_TOKEN=token, AINIEE_MANGA_PORT=str(channel.getsockname()[1]))
        args = [
            str(python),
            "-B",
            "-m",
            "Tools.APIServer.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--serve-web",
            "--web-dist",
            str(dist),
        ]
        service = Thread(target=server.run, kwargs={"sockets": [channel]}, daemon=True)
        service.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not service.is_alive() or time.monotonic() > deadline:
                    raise DomainError("WORKER_START_FAILED", "Worker startup failed", 503)
                time.sleep(0.05)
            with subprocess.Popen(args, cwd=root, env=child_env) as child:
                print(f"WebUI  http://127.0.0.1:{port}/#/manga", file=sys.stderr, flush=True)
                try:
                    while child.poll() is None:
                        if not service.is_alive():
                            raise DomainError("WORKER_STOPPED", "Manga worker stopped unexpectedly", 503)
                        time.sleep(0.3)
                    if child.returncode:
                        raise DomainError("WEBUI_FAILED", "WebUI process failed", 503)
                except KeyboardInterrupt:
                    # The terminal sends the same interrupt to the foreground host.
                    try:
                        child.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                finally:
                    if child.poll() is None:
                        child.terminate()
        finally:
            server.should_exit = True
            service.join(timeout=6)
