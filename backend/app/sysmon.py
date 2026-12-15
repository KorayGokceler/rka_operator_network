"""Server resource usage for the "Model eğitimi" page: total / per-core CPU, RAM and every NVIDIA GPU.

A daemon thread samples every ``interval_s`` seconds into a ring buffer (``history_s`` long), so a reloaded page shows
the last minutes at once. CPU and memory come from psutil when it is installed, else from /proc (Linux). GPUs come from
NVML (``pynvml`` / ``nvidia-ml-py``) when importable, else from ``nvidia-smi --query-gpu``; without either (or without a
GPU) the GPU list is simply empty. Nothing here may raise into a request.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any, Optional

log = logging.getLogger("rka.sysmon")

GPU_FIELDS = ("index", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw",
              "power.limit")


def _num(x: str) -> Optional[float]:
    try:
        v = float(x.strip())
    except (ValueError, AttributeError):
        return None                      # "[N/A]", "[Not Supported]", ...
    return v if v == v else None


def parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    """Rows of ``nvidia-smi --query-gpu=<GPU_FIELDS> --format=csv,noheader,nounits`` -> GPU dicts (MiB -> bytes)."""
    out = []
    for line in text.strip().splitlines():
        p = [c.strip() for c in line.split(",")]
        if len(p) < len(GPU_FIELDS):
            continue
        idx = _num(p[0])
        used, total = _num(p[3]), _num(p[4])
        out.append({"index": int(idx) if idx is not None else len(out), "name": p[1],
                    "util_percent": _num(p[2]),
                    "memory_used_bytes": None if used is None else int(used * 2 ** 20),
                    "memory_total_bytes": None if total is None else int(total * 2 ** 20),
                    "temperature_c": _num(p[5]), "power_w": _num(p[6]), "power_limit_w": _num(p[7])})
    return out


class _GpuReader:
    """NVML if available, else nvidia-smi; remembers that there is no GPU tool (retries once a minute)."""

    def __init__(self) -> None:
        self.source: Optional[str] = None
        self._nvml: Any = None
        self._retry_at = 0.0
        try:
            import pynvml  # type: ignore[import-not-found]
            pynvml.nvmlInit()
            self._nvml = pynvml
            self.source = "nvml"
        except Exception:  # noqa: BLE001 - not installed / no driver
            self._nvml = None

    def _read_nvml(self) -> list[dict[str, Any]]:
        n = self._nvml
        out = []
        for i in range(n.nvmlDeviceGetCount()):
            h = n.nvmlDeviceGetHandleByIndex(i)

            def safe(fn: Any, *a: Any) -> Any:
                try:
                    return fn(*a)
                except Exception:  # noqa: BLE001 - field not supported on this GPU
                    return None
            name = safe(n.nvmlDeviceGetName, h)
            util = safe(n.nvmlDeviceGetUtilizationRates, h)
            mem = safe(n.nvmlDeviceGetMemoryInfo, h)
            temp = safe(n.nvmlDeviceGetTemperature, h, 0)
            pw = safe(n.nvmlDeviceGetPowerUsage, h)
            pl = safe(n.nvmlDeviceGetEnforcedPowerLimit, h)
            out.append({"index": i, "name": name.decode() if isinstance(name, bytes) else (name or f"GPU {i}"),
                        "util_percent": None if util is None else float(util.gpu),
                        "memory_used_bytes": None if mem is None else int(mem.used),
                        "memory_total_bytes": None if mem is None else int(mem.total),
                        "temperature_c": None if temp is None else float(temp),
                        "power_w": None if pw is None else pw / 1000.0,
                        "power_limit_w": None if pl is None else pl / 1000.0})
        return out

    def read(self) -> list[dict[str, Any]]:
        if self._nvml is not None:
            try:
                return self._read_nvml()
            except Exception as exc:  # noqa: BLE001 - driver went away: fall back to nvidia-smi
                log.warning("NVML okunamadı (%s); nvidia-smi denenecek", exc)
                self._nvml = None
        if time.time() < self._retry_at:
            return []
        exe = shutil.which("nvidia-smi")
        if not exe:
            self._retry_at, self.source = time.time() + 60.0, None
            return []
        try:
            r = subprocess.run([exe, f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            self._retry_at, self.source = time.time() + 60.0, None
            return []
        if r.returncode != 0:
            self._retry_at, self.source = time.time() + 60.0, None
            return []
        self.source = "nvidia-smi"
        return parse_nvidia_smi(r.stdout)


class _CpuReader:
    """Total and per-core CPU utilisation since the previous call (psutil, else /proc/stat deltas)."""

    def __init__(self) -> None:
        try:
            import psutil  # type: ignore[import-untyped]
            self._ps: Any = psutil
            psutil.cpu_percent(percpu=True)          # prime the counters
        except Exception:  # noqa: BLE001
            self._ps = None
        self._prev: Optional[list[tuple[int, int]]] = None
        if self._ps is None:
            self._prev = self._proc_stat()

    @staticmethod
    def _proc_stat() -> Optional[list[tuple[int, int]]]:
        try:
            rows = []
            with open("/proc/stat", "r") as fh:
                for line in fh:
                    if not line.startswith("cpu"):
                        break
                    v = [int(x) for x in line.split()[1:]]
                    idle = v[3] + (v[4] if len(v) > 4 else 0)
                    rows.append((sum(v), idle))
            return rows or None
        except (OSError, ValueError):
            return None

    def read(self) -> tuple[Optional[float], list[float]]:
        if self._ps is not None:
            per = [float(x) for x in self._ps.cpu_percent(percpu=True)]
            return (sum(per) / len(per) if per else None), per
        cur = self._proc_stat()
        prev, self._prev = self._prev, cur
        if not cur or not prev or len(cur) != len(prev):
            return None, []
        pct = []
        for (t1, i1), (t0, i0) in zip(cur, prev):
            dt = t1 - t0
            pct.append(100.0 * (1.0 - (i1 - i0) / dt) if dt > 0 else 0.0)
        return pct[0], pct[1:]

    def memory(self) -> dict[str, Optional[int]]:
        if self._ps is not None:
            vm = self._ps.virtual_memory()
            return {"total_bytes": int(vm.total), "available_bytes": int(vm.available),
                    "used_bytes": int(vm.total - vm.available)}
        total = avail = 0
        try:
            with open("/proc/meminfo", "r") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total = int(line.split()[1]) * 1024
                    elif line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return {"total_bytes": None, "available_bytes": None, "used_bytes": None}
        return {"total_bytes": total, "available_bytes": avail, "used_bytes": total - avail}


class SystemMonitor:
    def __init__(self, interval_s: float = 2.0, history_s: float = 300.0):
        self.interval_s = max(0.5, float(interval_s))
        self.history: deque[dict[str, Any]] = deque(maxlen=max(2, int(round(history_s / self.interval_s))))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cpu: Optional[_CpuReader] = None
        self._gpu: Optional[_GpuReader] = None
        self.latest: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------------------------------------ sampling
    def sample(self) -> dict[str, Any]:
        if self._cpu is None:
            self._cpu = _CpuReader()
        if self._gpu is None:
            self._gpu = _GpuReader()
        total, per = self._cpu.read()
        mem = self._cpu.memory()
        try:
            gpus = self._gpu.read()
        except Exception as exc:  # noqa: BLE001
            log.warning("GPU bilgisi okunamadı: %s", exc)
            gpus = []
        try:
            load = list(os.getloadavg())
        except (OSError, AttributeError):
            load = None
        s = {"t": time.time(), "cpu_percent": total, "per_core_percent": per, "cpu_count": os.cpu_count() or 1,
             "load_avg": load, "memory": mem, "gpus": gpus, "gpu_source": self._gpu.source}
        with self._lock:
            self.latest = s
            self.history.append({"t": s["t"], "cpu": total,
                                 "mem": None if not mem["total_bytes"] else 100.0 * (mem["used_bytes"] or 0) / mem["total_bytes"],
                                 "gpu": [g["util_percent"] for g in gpus],
                                 "gpu_mem": [None if not g["memory_total_bytes"] or g["memory_used_bytes"] is None
                                             else 100.0 * g["memory_used_bytes"] / g["memory_total_bytes"] for g in gpus]})
        return s

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception:  # noqa: BLE001 - keep sampling
                log.exception("sistem örneklemesi başarısız")
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="sysmon", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    # ------------------------------------------------------------------------------------------------ snapshots
    def snapshot(self, history: bool = True) -> dict[str, Any]:
        self.start()
        with self._lock:
            cur = self.latest
        if cur is None or time.time() - cur["t"] > 3 * self.interval_s:
            cur = self.sample()                 # first request / stalled thread: sample now
        with self._lock:
            hist = list(self.history) if history else []
        return {**cur, "interval_s": self.interval_s, "history": hist}

    def gpu_count(self) -> int:
        with self._lock:
            cur = self.latest
        if cur is None:
            cur = self.sample()
        return len(cur["gpus"])


_MON: Optional[SystemMonitor] = None
_MLOCK = threading.Lock()


def get_monitor() -> SystemMonitor:
    global _MON
    with _MLOCK:
        if _MON is None:
            _MON = SystemMonitor(float(os.environ.get("RKA_SYSMON_INTERVAL", "2")),
                                 float(os.environ.get("RKA_SYSMON_HISTORY", "300")))
        return _MON
