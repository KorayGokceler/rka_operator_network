"""Data library: folders added in the UI, and the Google Drive connection against a made-up Google."""
from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest
from fastapi.testclient import TestClient

from backend.app import drive as gd
from backend.app.library import get_library
from backend.app.main import create_app
from backend.tests.conftest import make_settings
from backend.tests.test_demo import _write_shard

CLIENT = json.dumps({"installed": {"client_id": "id.apps", "client_secret": "s"}})


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        yield c


def _wait(fn, timeout=20.0):
    t0 = time.monotonic()
    while not (r := fn()):
        assert time.monotonic() - t0 < timeout
        time.sleep(0.05)
    return r


def test_folder_added_in_the_ui_feeds_the_catalogue_and_survives_a_restart(client, tmp_path):
    lab = tmp_path / "lab"
    _write_shard(lab / "sub" / "a.h5")
    b = client.get("/api/library/browse", params={"path": str(lab)}).json()
    assert b["folders"] == ["sub"] and b["parent"] == str(tmp_path)
    assert client.get("/api/library/browse", params={"path": str(lab / "sub")}).json()["files"][0]["name"] == "a.h5"

    r = client.post("/api/library/folders", json={"path": str(lab)})
    assert r.status_code == 200, r.text
    _wait(lambda: client.get("/api/datasets/catalog").json()["n_files"] == 1)
    row = next(x for x in client.get("/api/library").json()["folders"] if x["path"] == str(lab))
    assert row == {"path": str(lab), "exists": True, "removable": True, "own": False, "n_files": 1, "size_bytes": row["size_bytes"]}
    assert client.post("/api/library/folders", json={"path": str(lab)}).status_code == 409

    with TestClient(create_app(make_settings(tmp_path))) as again:
        assert str(lab) in [x["path"] for x in again.get("/api/library").json()["folders"]]

    assert client.post("/api/library/folders/remove", json={"path": str(lab)}).status_code == 200
    assert _wait(lambda: client.get("/api/datasets/catalog").json()["n_files"] == 0 or None) and (lab / "sub" / "a.h5").is_file()


@pytest.mark.parametrize("path,status", [("lab", 422), ("/", 422), ("/yok/boyle/bir/yer", 404)])
def test_bad_folders_are_refused(client, path, status):
    assert client.post("/api/library/folders", json={"path": path}).status_code == status


def test_installation_folders_cannot_be_removed(client):
    p = client.get("/api/library").json()["folders"][0]["path"]
    assert client.post("/api/library/folders/remove", json={"path": p}).status_code == 404


class FakeGoogle:
    """Token endpoint, file metadata and downloads; every download breaks off once in the middle."""

    def __init__(self, files: dict[str, tuple[str, bytes]], md5: str | None = None):
        self.files, self.md5, self.requests, self.broken = files, md5, [], set()

    def __call__(self, req: urllib.request.Request, timeout: float = 0):
        self.requests.append(req)
        u = urllib.parse.urlsplit(req.full_url)
        if req.full_url == gd.TOKEN_URL:
            self.token = dict(urllib.parse.parse_qsl(req.data.decode()))
            return self._r(json.dumps({"access_token": "tok", "expires_in": 3600, "refresh_token": "r"}).encode())
        assert req.get_header("Authorization") == "Bearer tok" and u.netloc == "www.googleapis.com"
        name, data = self.files[u.path.rsplit("/", 1)[1]]
        if "alt=media" not in u.query:
            return self._r(json.dumps({"name": name, "size": str(len(data)), "md5Checksum": self.md5 or hashlib.md5(data).hexdigest()}).encode())
        lo = int(req.get_header("Range")[6:-1])
        if name not in self.broken:
            self.broken.add(name)
            return self._r(data[lo:len(data) // 2], fail=True)
        return self._r(data[lo:], 206)

    @staticmethod
    def _r(data: bytes, status: int = 200, fail: bool = False):
        class R(io.BytesIO):
            def read(self, n=-1):
                b = super().read(n)
                if fail and not b:
                    raise ConnectionResetError("koptu")
                return b
        r = R(data)
        r.status = status
        return r


def _drive(client):
    d = gd.get_drive(get_library(client.app.state.rka.settings))
    d.retry_wait = 0.01
    return d


def _pick(client, **answer) -> dict[str, str]:
    url = client.post("/api/library/drive/connect").json()["url"]
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    back = q["redirect_uri"] + "?" + urllib.parse.urlencode({"state": q["state"], **answer})
    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(back, timeout=10).read()
    return q


def test_drive_files_are_picked_downloaded_and_checked(client, tmp_path):
    assert client.get("/api/library").json()["drive"]["configured"] is False
    assert client.post("/api/library/drive/connect").status_code == 409
    assert client.post("/api/library/drive/client", json={"text": '{"web": {"client_id": "x"}}'}).status_code == 422
    assert client.post("/api/library/drive/client", json={"text": CLIENT}).status_code == 200

    src = tmp_path / "src.h5"
    _write_shard(src)
    d = _drive(client)
    d.open = g = FakeGoogle({"abcde1": ("../kötü/ad.h5", src.read_bytes()), "abcde2": ("notlar.txt", b"x")})
    q = _pick(client, code="kod", picked_file_ids="abcde1,abcde2")
    assert q["scope"] == gd.SCOPE and q["trigger_onepick"] == "true" and q["redirect_uri"].startswith("http://127.0.0.1:")
    assert g.token["code"] == "kod" and len(g.token["code_verifier"]) >= 43

    v = _wait(lambda: (x := client.get("/api/library").json()["drive"]) and all(i["state"] in ("done", "failed") for i in x["downloads"]) and x)
    good, bad = v["downloads"]
    assert v["sign_in"] == "done" and good["state"] == "done", v
    assert bad["state"] == "failed" and ".h5" in bad["error"]
    got = d.folder / ".._kötü_ad.h5" if (d.folder / ".._kötü_ad.h5").exists() else d.folder / "_kötü_ad.h5"
    assert good["path"] == str(got) and got.read_bytes() == src.read_bytes() and got.parent == d.folder   # resumed after the break
    _wait(lambda: client.get("/api/datasets/catalog").json()["n_files"] == 1)
    assert "tok" not in json.dumps(v) and not list(d.folder.glob("*.part"))


def test_a_damaged_download_is_not_kept(client):
    client.post("/api/library/drive/client", json={"text": CLIENT})
    d = _drive(client)
    d.open = FakeGoogle({"abcde1": ("a.h5", b"0123456789")}, md5="0" * 32)
    _pick(client, code="k", picked_file_ids="abcde1")
    it = _wait(lambda: next((x for x in client.get("/api/library").json()["drive"]["downloads"] if x["state"] == "failed"), None))
    assert "aynı değil" in it["error"] and not list(d.folder.iterdir())


def test_a_foreign_answer_and_a_refusal(client):
    client.post("/api/library/drive/client", json={"text": CLIENT})
    d = _drive(client)
    d.open = FakeGoogle({})
    url = client.post("/api/library/drive/connect").json()["url"]
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    with pytest.raises(urllib.error.HTTPError):                       # wrong state: somebody else's request
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q["redirect_uri"] + "?code=x&state=y", timeout=10)
    assert client.get("/api/library").json()["drive"]["sign_in"] == "waiting" and not d.open.requests
    _pick(client, error="access_denied")
    v = _wait(lambda: (x := client.get("/api/library").json()["drive"])["sign_in"] == "failed" and x)
    assert "iptal" in v["error"]


def test_drive_needs_the_browser_on_the_same_computer(client):
    client.post("/api/library/drive/client", json={"text": CLIENT})
    assert client.post("/api/library/drive/connect", headers={"X-Forwarded-For": "1.2.3.4"}).status_code == 409
