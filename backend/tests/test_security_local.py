"""The sign-in port of Google Drive and the memory numbers of every system."""
from __future__ import annotations

import socket
import urllib.error
import urllib.parse
import urllib.request

import pytest
from fastapi.testclient import TestClient

from backend.app import drive as gd
from backend.app.main import create_app
from backend.app.routers import system
from backend.tests.conftest import make_settings
from backend.tests.test_library import CLIENT, FakeGoogle, _drive


@pytest.mark.parametrize("name", ["CON.h5", "nul.hdf5", "com1.h5", "LPT9", "aux.tar.h5"])
def test_device_names_of_windows_are_not_used(name):
    assert gd.safe_name(name) == f"_{name}"
    assert gd.safe_name("console.h5") == "console.h5"


def test_the_sign_in_port_survives_an_idle_and_an_odd_request(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        c.post("/api/library/drive/client", json={"text": CLIENT})
        d = _drive(c)
        d.open = FakeGoogle({})
        url = c.post("/api/library/drive/connect").json()["url"]
        redirect = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))["redirect_uri"]
        u = urllib.parse.urlsplit(redirect)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with socket.create_connection((u.hostname, u.port)):               # sends nothing
            with pytest.raises(urllib.error.HTTPError) as e:               # answered after the time limit
                opener.open(redirect + "?code=x&state=%C3%A9", timeout=30)
        assert e.value.code == 400 and not d.open.requests
        c.post("/api/library/drive/cancel")


def test_memory_numbers_without_proc_or_sysconf(monkeypatch):
    total, available = system._meminfo()
    assert total > 0 and 0 < available <= total
    monkeypatch.delattr("os.sysconf", raising=False)                       # as on Windows
    assert system._meminfo()[0] == total
    monkeypatch.setattr("psutil.virtual_memory", lambda: (_ for _ in ()).throw(OSError()))
    assert system._meminfo() == (0, 0)
