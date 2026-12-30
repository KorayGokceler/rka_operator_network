"""bf16 is chosen only where the GPU has it in hardware (stand-ins for torch and nvidia-smi; no GPU needed)."""
from __future__ import annotations

import types
from typing import Any, Optional

import pytest
import torch

from backend.app import autotune as at
from backend.app import autotune_worker, train_worker


def fake_cuda(monkeypatch, major: int, old_torch: bool = False, available: bool = True) -> None:
    """torch.cuda of a GPU with compute capability <major>.x; ``is_bf16_supported()`` says yes by emulation."""
    def new(including_emulation: bool = True) -> bool:
        return major >= 8 or including_emulation

    def old() -> bool:
        return True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", old if old_torch else new)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (major, 5))


@pytest.mark.parametrize("old_torch", [False, True])
@pytest.mark.parametrize("major,want", [(7, "16-mixed"), (8, "bf16-mixed"), (9, "bf16-mixed")])
def test_train_worker_precision(monkeypatch, tmp_path, major, want, old_torch):
    fake_cuda(monkeypatch, major, old_torch)
    for asked, expected in (("auto", want), (None, want), ("bf16-mixed", want), ("16-mixed", "16-mixed"),
                            ("32-true", "32-true")):
        cfg = {"train": {"precision": asked}, "data": {}}
        assert train_worker.resolve_device(cfg, {"device": "gpu"}, train_worker.Status(tmp_path)) == "gpu"
        assert cfg["train"]["precision"] == expected, asked


def test_torch_bf16_without_gpu_and_on_rocm(monkeypatch):
    fake_cuda(monkeypatch, 9, available=False)
    assert at.torch_bf16(torch) is False
    fake_cuda(monkeypatch, 0, old_torch=True)
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    assert at.torch_bf16(torch) is True


@pytest.mark.parametrize("major", [7, 8])
def test_probe_reports_hardware_bf16(monkeypatch, tmp_path, major):
    """The probe writes the answer that autotune.tune() uses for train.precision."""
    fake_cuda(monkeypatch, major)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "stand-in")

    class Stop(Exception):
        pass
    seen: dict[str, Any] = {}
    p = autotune_worker.Probe.__new__(autotune_worker.Probe)
    p.d, p.trials = tmp_path, []
    p.req = {"device": "gpu", "config": {"data": {"shards": [], "cache_dir": None}}}

    def stop(self: Any, *_: Any) -> None:                     # the result dict exists by now: read it and leave
        import sys
        seen.update(sys._getframe(1).f_locals["res"])
        raise Stop
    monkeypatch.setattr(autotune_worker.Probe, "_train_ids", stop)
    with pytest.raises(Stop):
        p.run()
    assert seen["bf16"] is (major >= 8)


@pytest.mark.parametrize("name,cap,want", [
    ("Tesla T4", 7.5, False), ("NVIDIA L4", 8.9, True), ("anything", 7.5, False), ("Tesla T4", None, False),
    ("NVIDIA L4", None, True), ("Tesla V100-SXM2-16GB", None, False), ("Tesla P100-PCIE-16GB", None, False),
    ("NVIDIA GeForce GTX 1660 Ti", None, False), ("NVIDIA GeForce RTX 2080 Ti", None, False),
    ("NVIDIA TITAN RTX", None, False), ("Quadro RTX 6000", None, False), ("NVIDIA GeForce RTX 3060", None, True),
    ("NVIDIA GeForce RTX 5090", None, True), ("NVIDIA A100-SXM4-40GB", None, True), ("NVIDIA RTX A4000", None, True),
    ("NVIDIA RTX 2000 Ada Generation", None, True), ("NVIDIA RTX 6000 Ada Generation", None, True),
    ("NVIDIA RTX PRO 6000 Blackwell", None, True), ("NVIDIA H100 80GB HBM3", None, True), ("NVIDIA L40S", None, True)])
def test_name_and_compute_capability(monkeypatch, name: str, cap: Optional[float], want: bool):
    monkeypatch.setattr(at, "_compute_capability", lambda index: cap)
    assert at.bf16_supported(name) is want


def test_compute_capability_from_nvidia_smi(monkeypatch):
    monkeypatch.setattr(at, "_CC_CACHE", {})
    monkeypatch.setattr(at.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(at.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="7.5\n"))
    assert at.bf16_supported("NVIDIA L4", 0) is False
