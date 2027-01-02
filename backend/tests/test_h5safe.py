"""Outside HDF5 files that refer to other files are refused before anything of them is read."""
from __future__ import annotations

import hashlib

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import datasets as ds
from backend.app.h5safe import UnsafeFile, check_untrusted_h5
from backend.app.main import create_app
from backend.app.targets import ssh
from backend.tests.conftest import make_settings


def _secret(tmp_path):
    with h5py.File(tmp_path / "secret.h5", "w") as f:
        f["x"] = np.arange(4.0)
    (tmp_path / "secret.bin").write_bytes(np.arange(4.0).tobytes())


def _make(path, kind, tmp_path):
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "rka-surrogate"
        g = f.create_group("designs/d000000")
        g.attrs["status"] = "ok"
        if kind == "link":
            g["vertices"] = h5py.ExternalLink(str(tmp_path / "secret.h5"), "x")
        elif kind == "storage":
            g.create_dataset("vertices", (4,), "f8", external=[(str(tmp_path / "secret.bin"), 0, 32)])
        elif kind == "virtual":
            layout = h5py.VirtualLayout((4,), "f8")
            layout[:] = h5py.VirtualSource(str(tmp_path / "secret.h5"), "x", (4,))
            g.create_virtual_dataset("vertices", layout)
        elif kind == "soft-to-link":
            f["elsewhere"] = h5py.ExternalLink(str(tmp_path / "secret.h5"), "/")
            g["vertices"] = h5py.SoftLink("/elsewhere/x")


@pytest.mark.parametrize("kind", ["link", "storage", "virtual", "soft-to-link"])
def test_references_to_other_files_are_refused(tmp_path, kind):
    _secret(tmp_path)
    _make(tmp_path / "bad.h5", kind, tmp_path)
    with pytest.raises(UnsafeFile, match="reddedildi"):
        check_untrusted_h5(tmp_path / "bad.h5")
    with pytest.raises(UnsafeFile):
        ds.Shards([tmp_path / "bad.h5"])


def test_ordinary_files_pass_and_a_changed_one_is_checked_again(tmp_path):
    _secret(tmp_path)
    p = tmp_path / "ok.h5"
    with h5py.File(p, "w") as f:
        g = f.create_group("a")
        g.create_dataset("d", data=np.arange(10), compression="gzip")
        f["again"] = g                      # hard link and a loop
        g["loop"] = f["/"]
        f["soft"] = h5py.SoftLink("/a/d")
        f["dangling"] = h5py.SoftLink("/nowhere")
    check_untrusted_h5(p)
    with h5py.File(p, "a") as f:
        f["new"] = h5py.ExternalLink("secret.h5", "x")
    with pytest.raises(UnsafeFile):
        check_untrusted_h5(p)
    (tmp_path / "text.h5").write_text("not hdf5")
    with pytest.raises(OSError):
        check_untrusted_h5(tmp_path / "text.h5")


def test_the_api_refuses_such_a_data_set(tmp_path):
    _secret(tmp_path)
    shards = tmp_path / "shards"
    shards.mkdir()
    _make(shards / "bad.h5", "link", tmp_path)
    with TestClient(create_app(make_settings(tmp_path, dataset_dirs=[shards]))) as c:
        r = c.get("/api/datasets/designs", params={"file": str(shards / "bad.h5")})
        assert r.status_code == 422 and "reddedildi" in r.json()["detail"], r.text
        r = c.post("/api/training/staging", json={"shards": [str(shards / "bad.h5")]})
        assert r.status_code == 422 and "reddedildi" in r.json()["detail"], r.text


@pytest.mark.parametrize("kind", ["link", "virtual"])
def test_a_result_of_a_remote_target_is_checked(tmp_path, monkeypatch, kind):
    _secret(tmp_path)
    _make(tmp_path / "remote.h5", kind, tmp_path)
    data = (tmp_path / "remote.h5").read_bytes()
    target = ssh.SshTarget.__new__(ssh.SshTarget)

    def run(script, folder, *args, **kw):
        if script == ssh.RESULT:
            return [str(len(data)), hashlib.sha256(data).hexdigest()], b""
        return ["ok"], data[args[0]:args[0] + args[1]]
    monkeypatch.setattr(target, "_run", run, raising=False)
    monkeypatch.setattr(target, "_folder", lambda h: "/r/job", raising=False)
    with pytest.raises(ssh.TargetError, match="reddedildi"):
        target.fetch({"dir": str(tmp_path)})
    assert not (tmp_path / "result.h5").exists() and not (tmp_path / "result.h5.part").exists()


def test_a_shard_on_a_network_drive_is_checked_after_the_copy(tmp_path):
    """start_run does not read it over the network; the training process refuses its local copy."""
    from backend.app.train_worker import Status, stage
    _secret(tmp_path)
    _make(tmp_path / "bad.h5", "link", tmp_path)
    dst = tmp_path / "local" / "bad.h5"
    with pytest.raises(UnsafeFile):
        stage({"staging": [{"src": str(tmp_path / "bad.h5"), "dst": str(dst), "staged": True}]}, Status(tmp_path))
    assert dst.is_file()
