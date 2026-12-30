import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture()
def web():
    """A small stand-in of the backend: start(key) -> port; answers /api/health, jobs and training runs."""
    servers = []

    def start(key="", jobs=(), runs=(), health=None):
        answers = {"/api/health": health or {"status": "ok", "solver": "real"}, "/api/jobs": list(jobs),
                   "/api/training/runs": {"runs": list(runs)}}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                ok = not key or self.headers.get("Authorization") == f"Bearer {key}"
                body = json.dumps(answers.get(self.path, {}) if ok else {"detail": "key"}).encode()
                self.send_response(200 if ok else 401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return s.server_address[1]
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()
