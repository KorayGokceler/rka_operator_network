from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE = """
import json, sys, urllib.request, urllib.error
sys.path.insert(0, "desktop")
from crest_desktop import local, paths
s = local.LocalServer()
url = s.start()
base, key = url.split("/?token=")
def status(path, headers={}):
    try:
        return urllib.request.urlopen(urllib.request.Request(base + path, headers=headers), timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code
out = dict(no_key=status("/api/health"), key=status("/api/health", {"Authorization": "Bearer " + key}), again=local.running() == url,
           file_mode=oct((paths.user_dir() / "desktop" / "server.json").stat().st_mode & 0o777))
s.stop()
out["after"] = local.running()
print(json.dumps(out))
"""


def test_server_in_the_application(tmp_path):
    env = {**os.environ, "RKA_DATA_DIR": str(tmp_path / "Gökhan"), "NO_PROXY": "127.0.0.1"}
    r = subprocess.run([sys.executable, "-c", CODE], cwd=REPO, env=env, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["no_key"] == 401 and out["key"] == 200 and out["again"] is True and out["after"] is None
    if os.name != "nt":
        assert out["file_mode"] == "0o600"
