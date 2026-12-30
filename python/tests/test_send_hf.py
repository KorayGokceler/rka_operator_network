"""cluster/truba/hf_copy.py against a small stand-in for the Hugging Face library."""
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "cluster" / "truba" / "hf_copy.py"
spec = importlib.util.spec_from_file_location("hf_copy", SRC)
hf_copy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_copy)


class Op:
    def __init__(self, path_in_repo, path_or_fileobj):
        self.name, self.data = path_in_repo, path_or_fileobj
        self.upload_info = types.SimpleNamespace(sha256=hashlib.sha256(path_or_fileobj).digest())


class Hub:
    def __init__(self, private=True):
        self.files, self.private, self.fail, self.sent, self.lfs = {}, private, 0, 0, True

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, rid, *, repo_type, private, exist_ok):
        assert rid == "someone/rka-veri" and repo_type == "dataset" and private and exist_ok

    def repo_info(self, rid, *, repo_type):
        return types.SimpleNamespace(private=self.private)

    def list_repo_tree(self, rid, *, repo_type, recursive):
        return [types.SimpleNamespace(path="a_folder")] + [types.SimpleNamespace(
            path=k, size=len(v), lfs=types.SimpleNamespace(sha256=hashlib.sha256(v).hexdigest()) if self.lfs else None)
            for k, v in self.files.items()]

    def preupload_lfs_files(self, rid, ops, *, repo_type, free_memory):
        if self.fail:
            self.fail -= 1
            raise ConnectionError("cut")
        self.sent += 1

    def create_commit(self, rid, ops, *, repo_type, commit_message):
        for op in ops:
            self.files[op.name] = bytes(op.data)

    def hf_hub_download(self, rid, name, *, repo_type, local_dir):
        p = Path(local_dir) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.files[name])
        return str(p)


@pytest.fixture(autouse=True)
def _library(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(CommitOperationAdd=Op))


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "uav2_x.h5"
    p.write_bytes(os.urandom(5 * 2**20 + 123))
    return p


def _up(hub, src):
    return hf_copy.upload(str(src), api=hub, part=2**20, say=lambda s: None, wait=0)


def _down(hub, src, dest):
    return Path(hf_copy.download(src.name, str(dest), api=hub, say=lambda s: None, wait=0))


@pytest.mark.parametrize("lfs", [True, False])
def test_there_and_back_with_cuts(tmp_path, src, lfs):
    hub = Hub()
    hub.fail = 3
    folder = _up(hub, src)
    assert hub.sent == 6 and len(hub.files) == 7
    out = _down(hub, src, tmp_path / "colab")
    assert out.read_bytes() == src.read_bytes() and os.listdir(tmp_path / "colab") == [src.name]
    del hub.files[folder + hf_copy.DONE]                             # stopped before the end: only what is missing
    del hub.files[folder + "part-1M-0002"]
    with pytest.raises(FileNotFoundError):
        _down(hub, src, tmp_path / "early")
    hub.lfs = lfs
    _up(hub, src)
    assert hub.sent == 7 and _down(hub, src, tmp_path / "again").read_bytes() == src.read_bytes()


def test_public_repository_and_damage(tmp_path, src):
    hub = Hub(private=False)
    with pytest.raises(SystemExit, match="public"):
        _up(hub, src)
    assert not hub.files
    hub = Hub()
    folder = _up(hub, src)
    hub.files[folder + "part-1M-0001"] = bytes(2**20)
    with pytest.raises(OSError, match="damaged"):
        _down(hub, src, tmp_path / "bad")
    assert not (tmp_path / "bad" / src.name).exists()


def test_move_big_frees_the_source(tmp_path):
    src, dst = tmp_path / "a.h5", tmp_path / "drive" / "a.h5"
    dst.parent.mkdir()
    data = os.urandom(9 * 2**20 + 77)
    src.write_bytes(data)
    left = []
    n = hf_copy.move_big(str(src), str(dst), step=2**20, say=lambda *a, **k: left.append(src.stat().st_blocks * 512 if src.exists() else 0))
    assert n == len(data) and dst.read_bytes() == data and not src.exists() and os.listdir(dst.parent) == ["a.h5"]
    assert left[4] <= len(data) - 5 * 2**20 + 2**16                  # five steps later their space is free
