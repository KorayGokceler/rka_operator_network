"""Run by the build on Windows with the Python of the installed application: windows_check.py <application folder>

Starts the server as the window does and goes through the work of an engineer: geometry with Gmsh, a solver job, its
result. No network."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

app = Path(sys.argv[1])
sys.path.insert(0, str(app / "desktop"))
os.environ["RKA_DATA_DIR"] = tempfile.mkdtemp(prefix="Çözüm Gökhan ")       # letters and a space, as in a user name

from crest_desktop.local import LocalServer  # noqa: E402


def main() -> int:
    server = LocalServer()
    base, key = server.start().split("/?token=")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path: str, body: object = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with opener.open(req, timeout=120) as r:
            return json.load(r)

    health = call("/api/health")
    print("health", health)
    assert health["solver"] == "real", "the solver of the installation is not used"
    geom = call("/api/geometries/generate", {"shape": "sphere", "params": {"radius": 0.5}, "mesh": {"edge_length_m": 0.12}})
    print("geometry", geom["n_triangles"], "triangles")
    for method in ("mom", "mlfma"):
        job = call("/api/jobs", {"geometry_id": geom["id"], "config": {
            "frequency_hz": 3e8, "method": method,
            "excitation": {"mode": "monostatic", "theta_deg": 90, "phi_deg": {"start": 0, "stop": 90, "step": 10}, "polarizations": ["theta"]}}})
        for _ in range(240):
            job = call(f"/api/jobs/{job['id']}")
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.5)
        print(method, job["status"], job.get("error"), job.get("summary"))
        assert job["status"] == "completed"
    server.stop()
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
