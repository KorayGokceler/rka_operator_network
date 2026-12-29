"""Facts about this computer (Linux, WSL2, Windows, macOS).

Everything goes through ``Host``, so the tests can stand in another computer. Nothing here raises when a program, file
or interface is missing: the answer is then None / empty.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Sequence

UNLIMITED = 1 << 60          # cgroup v1 writes "no limit" as a huge number
GB = 1024 ** 3


@dataclass
class Result:
    code: Optional[int]      # None: the program could not be started or did not answer in time
    out: str = ""
    err: str = ""
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.code == 0


def _decode(raw: Optional[bytes]) -> str:
    raw = raw or b""
    if raw.count(b"\0") > len(raw) // 4:                 # wsl.exe writes UTF-16
        return raw.decode("utf-16-le", "replace").lstrip("\ufeff")
    return raw.decode("utf-8", "replace")


class Host:
    """The real computer."""

    def __init__(self) -> None:
        self.system = platform.system()                  # Linux, Windows, Darwin
        self.machine = platform.machine()
        self.env: dict[str, str] = dict(os.environ)

    def which(self, name: str) -> Optional[str]:
        return shutil.which(name)

    def run(self, cmd: Sequence[str], timeout: float = 20.0) -> Result:
        try:
            p = subprocess.run(list(cmd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            return Result(None, timed_out=True)
        except (OSError, ValueError) as exc:
            return Result(None, err=str(exc))
        return Result(p.returncode, _decode(p.stdout), _decode(p.stderr))

    def read(self, path: str) -> Optional[str]:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return None

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def listdir(self, path: str) -> list[str]:
        try:
            return sorted(os.listdir(path))
        except OSError:
            return []

    def cpu_count(self) -> int:
        return os.cpu_count() or 1

    def affinity(self) -> Optional[int]:
        try:
            return len(os.sched_getaffinity(0))          # type: ignore[attr-defined]  # Linux only
        except (AttributeError, OSError):
            return None

    def disk_free(self, path: Path) -> Optional[int]:
        p = Path(path).expanduser().absolute()
        while not p.exists() and p != p.parent:
            p = p.parent
        try:
            return int(shutil.disk_usage(p).free)
        except OSError:
            return None

    def win_memory(self) -> tuple[Optional[int], Optional[int]]:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (n, ctypes.c_uint64) for n in ("total", "avail", "page_total", "page_avail", "virt_total", "virt_avail",
                                               "ext")]
        st = Status()
        st.length = ctypes.sizeof(st)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):       # type: ignore[attr-defined]
                return int(st.total), int(st.avail)
        except (AttributeError, OSError):
            pass
        return None, None

    def win_cpu_feature(self, number: int) -> Optional[bool]:
        import ctypes
        try:
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(number))   # type: ignore[attr-defined]
        except (AttributeError, OSError):
            return None

    @property
    def is_x86(self) -> bool:
        return self.machine.lower() in ("x86_64", "amd64")

    @property
    def is_wsl(self) -> bool:
        return self.system == "Linux" and "microsoft" in (self.read("/proc/version") or "").lower()


# ----------------------------------------------------------------------------------------------- system, processor
def os_info(h: Host) -> dict[str, Any]:
    info: dict[str, Any] = {"system": h.system, "machine": h.machine, "name": h.system, "wsl": None,
                            "container": None}
    if h.system == "Linux":
        m = re.search(r'^PRETTY_NAME="?([^"\n]+)', h.read("/etc/os-release") or "", re.M)
        info["name"] = m.group(1) if m else "Linux"
        if h.is_wsl:
            info["wsl"] = 2 if "wsl2" in (h.read("/proc/version") or "").lower() or h.exists("/dev/dxg") else 1
        if h.env.get("APPTAINER_CONTAINER") or h.env.get("SINGULARITY_CONTAINER"):
            info["container"] = "apptainer"
        elif h.exists("/.dockerenv"):
            info["container"] = "docker"
    elif h.system == "Windows":
        info["name"] = f"Windows {platform.release()}".strip() if platform.system() == "Windows" else "Windows"
    elif h.system == "Darwin":
        v = h.run(["sw_vers", "-productVersion"])
        info["name"] = f"macOS {v.out.strip()}".strip()
    return info


def cpu_name(h: Host) -> str:
    if h.system == "Linux":
        m = re.search(r"^model name\s*:\s*(.+)$", h.read("/proc/cpuinfo") or "", re.M)
        return m.group(1).strip() if m else h.machine
    if h.system == "Darwin":
        return h.run(["sysctl", "-n", "machdep.cpu.brand_string"]).out.strip() or h.machine
    return h.env.get("PROCESSOR_IDENTIFIER") or h.machine


def cpu_features(h: Host) -> dict[str, Optional[bool]]:
    """avx2 / fma / avx512f; None: could not be found out."""
    unknown: dict[str, Optional[bool]] = {"avx2": None, "fma": None, "avx512f": None}
    if not h.is_x86:
        return {k: False for k in unknown}
    if h.system == "Linux":
        m = re.search(r"^flags\s*:\s*(.+)$", h.read("/proc/cpuinfo") or "", re.M)
        if not m:
            return unknown
        flags = set(m.group(1).split())
        return {k: k in flags for k in unknown}
    if h.system == "Darwin":
        r = h.run(["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"])
        flags = set(r.out.lower().split())
        return {k: k in flags for k in unknown} if flags else unknown
    if h.system == "Windows":                                  # PF_AVX2 = 40, PF_AVX512F = 41; no flag for FMA
        return {"avx2": h.win_cpu_feature(40), "fma": None, "avx512f": h.win_cpu_feature(41)}
    return unknown


# -------------------------------------------------------------------------------- cores and memory really available
def _int(text: Optional[str]) -> Optional[int]:
    try:
        return int((text or "").strip())
    except ValueError:
        return None


def _cgroup_dirs(h: Host, controller: str) -> tuple[int, list[str]]:
    """(cgroup version, folders of this process from the innermost up): a limit of any parent counts too."""
    base, rel, version = "/sys/fs/cgroup", "/", 2
    lines = [ln.split(":", 2) for ln in (h.read("/proc/self/cgroup") or "").splitlines() if ln.count(":") >= 2]
    v1 = next((p for _, names, p in lines if controller in names.split(",")), None)
    if v1 is not None:
        base, rel, version = f"/sys/fs/cgroup/{controller}", v1, 1
    else:
        rel = next((p for _, names, p in lines if names == ""), "/")
    p = PurePosixPath("/" + rel.lstrip("/"))
    dirs = [base + str(x) if str(x) != "/" else base for x in [p, *p.parents] if ".." not in x.parts]
    return version, dirs or [base]


def cgroup_cpus(h: Host) -> Optional[float]:
    if h.system != "Linux":
        return None
    version, dirs = _cgroup_dirs(h, "cpu")
    found = []
    for d in dirs:
        if version == 2:
            parts = (h.read(f"{d}/cpu.max") or "").split()
            quota, period = (_int(parts[0]), _int(parts[1])) if len(parts) == 2 else (None, None)
        else:
            quota, period = _int(h.read(f"{d}/cpu.cfs_quota_us")), _int(h.read(f"{d}/cpu.cfs_period_us"))
        if quota and period and quota > 0:
            found.append(quota / period)
    return min(found) if found else None


def cgroup_memory(h: Host) -> tuple[Optional[int], Optional[int]]:
    """(limit, still free below that limit); page cache that can be dropped counts as free."""
    if h.system != "Linux":
        return None, None
    version, dirs = _cgroup_dirs(h, "memory")
    names = (("memory.max", "memory.current", "inactive_file") if version == 2
             else ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"))
    best: tuple[Optional[int], Optional[int]] = (None, None)
    for d in dirs:
        limit = _int(h.read(f"{d}/{names[0]}"))
        if limit is None or limit >= UNLIMITED:
            continue
        m = re.search(rf"^{names[2]} (\d+)$", h.read(f"{d}/memory.stat") or "", re.M)
        used = max(0, (_int(h.read(f"{d}/{names[1]}")) or 0) - (int(m.group(1)) if m else 0))
        free = max(0, limit - used)
        best = (min(limit, best[0] or limit), free if best[1] is None else min(free, best[1]))
    return best


def slurm_limits(h: Host) -> tuple[Optional[int], Optional[int]]:
    """(cores, memory in bytes) of the Slurm job this runs in."""
    if not h.env.get("SLURM_JOB_ID"):
        return None, None
    cpus = _int(h.env.get("SLURM_CPUS_PER_TASK")) or _int(h.env.get("SLURM_CPUS_ON_NODE"))
    mb = _int(h.env.get("SLURM_MEM_PER_NODE"))
    if not mb and _int(h.env.get("SLURM_MEM_PER_CPU")):
        mb = (_int(h.env.get("SLURM_MEM_PER_CPU")) or 0) * (_int(h.env.get("SLURM_CPUS_ON_NODE")) or cpus or 1)
    return cpus, mb * 1024 ** 2 if mb else None


def cpus(h: Host) -> dict[str, Any]:
    total, aff, cg, (sl, _) = h.cpu_count(), h.affinity(), cgroup_cpus(h), slurm_limits(h)
    limits = {"affinity": aff, "cgroup": cg, "slurm": sl}
    usable = min([float(total)] + [float(v) for v in limits.values() if v])
    return {"total": total, "usable": max(1, int(usable)), "limits": {k: v for k, v in limits.items() if v}}


def memory(h: Host) -> dict[str, Any]:
    total: Optional[int] = None
    avail: Optional[int] = None
    if h.system == "Linux":
        text = h.read("/proc/meminfo") or ""
        kb = {k: int(v) * 1024 for k, v in re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)", text, re.M)}
        total, avail = kb.get("MemTotal"), kb.get("MemAvailable")
    elif h.system == "Darwin":
        total = _int(h.run(["sysctl", "-n", "hw.memsize"]).out)
        vm = h.run(["vm_stat"]).out
        page = re.search(r"page size of (\d+)", vm)
        pages = [int(x) for x in re.findall(r"^Pages (?:free|inactive|speculative|purgeable):\s+(\d+)", vm, re.M)]
        if page and pages:
            avail = int(page.group(1)) * sum(pages)
    elif h.system == "Windows":
        total, avail = h.win_memory()
    (cg, cg_free), (_, sl) = cgroup_memory(h), slurm_limits(h)
    limits = {k: v for k, v in {"cgroup": cg, "slurm": sl}.items() if v and (not total or v < total)}
    usable = [x for x in (avail, cg_free if "cgroup" in limits else None, limits.get("slurm")) if x is not None]
    return {"total": total, "usable": min(usable) if usable else None, "limits": limits}


# --------------------------------------------------------------------------------------------------- graphics cards
def nvidia_smi(h: Host) -> Optional[str]:
    found = h.which("nvidia-smi")
    if found:
        return found
    for p in ("/usr/lib/wsl/lib/nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe",
              r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
        if h.exists(p):
            return p
    return None


def nvidia(h: Host) -> dict[str, Any]:
    """{"smi": path, "driver": "580.95", "gpus": [...], "error": text}; asked from the driver, not from PyTorch."""
    smi = nvidia_smi(h)
    out: dict[str, Any] = {"smi": smi, "driver": None, "gpus": [], "error": None}
    if not smi:
        return out
    cols = "index,name,memory.total,memory.free,driver_version,compute_cap"
    r = h.run([smi, f"--query-gpu={cols}", "--format=csv,noheader,nounits"], timeout=30)
    if not r.ok:
        out["error"] = (r.err or r.out).strip()[:300] or "nvidia-smi yanıt vermedi"
        return out

    def num(text: str) -> Optional[float]:
        try:
            return float(text)                              # "[N/A]" on boards that share the system memory
        except ValueError:
            return None
    for line in r.out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 6:
            continue
        total, free = num(p[2]), num(p[3])
        out["driver"] = p[4]
        out["gpus"].append({"index": int(num(p[0]) or 0), "name": p[1], "compute_capability": num(p[5]),
                            "memory_total_mb": int(total) if total is not None else None,
                            "memory_free_mb": int(free) if free is not None else None})
    return out


def other_gpus(h: Host) -> list[str]:
    """Graphics cards PyTorch here does not use: "amd", "apple", "intel"."""
    names = ""
    found = []
    if h.system == "Linux":
        vendors = {(h.read(f"/sys/class/drm/{c}/device/vendor") or "").strip().lower()
                   for c in h.listdir("/sys/class/drm") if re.fullmatch(r"card\d+", c)}
        found = [n for v, n in (("0x1002", "amd"), ("0x8086", "intel")) if v in vendors]
        if "amd" not in found and h.exists("/dev/kfd"):
            found.insert(0, "amd")
    elif h.system == "Darwin":
        if h.machine == "arm64":
            return ["apple"]
        names = h.run(["system_profiler", "SPDisplaysDataType"], timeout=30).out
    elif h.system == "Windows":
        names = h.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                       "(Get-CimInstance Win32_VideoController).Name"], timeout=30).out
    if re.search(r"\bAMD\b|Radeon", names):
        found.append("amd")
    if re.search(r"\bIntel\b", names):
        found.append("intel")
    return found


# ------------------------------------------------------------------------------------------------------- containers
@dataclass
class Docker:
    cli: Optional[str] = None
    state: str = "missing"          # missing, stopped, denied, windows, ok
    detail: str = ""
    version: str = ""
    desktop: bool = False
    rootless: bool = False
    gpu: Optional[str] = None       # how cards are passed in: "gpus" (--gpus all), "cdi", None
    cpus: Optional[int] = None      # of the machine the containers run in (Docker Desktop: a virtual machine)
    memory: Optional[int] = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return self.state == "ok"


def docker(h: Host) -> Docker:
    import json
    cli = h.which("docker")
    if not cli:
        return Docker()
    d = Docker(cli=cli, state="stopped")
    r = h.run([cli, "info", "--format", "{{json .}}"], timeout=30)
    try:
        info = json.loads(r.out.strip().splitlines()[-1])
        assert isinstance(info, dict)
    except (ValueError, IndexError, AssertionError):
        info = {}
    errors = " ".join(info.get("ServerErrors") or []) + r.err
    if not info.get("ServerVersion"):
        d.detail = "yanıt vermedi (zaman aşımı)" if r.timed_out else errors.strip()[:300]
        if "permission denied" in errors.lower():
            d.state = "denied"
        return d
    d.raw, d.version = info, str(info["ServerVersion"])
    d.desktop = "docker desktop" in str(info.get("OperatingSystem", "")).lower()
    d.rootless = any("rootless" in str(x) for x in info.get("SecurityOptions") or [])
    d.cpus, d.memory = info.get("NCPU"), info.get("MemTotal")
    d.state = "windows" if info.get("OSType") == "windows" else "ok"
    cdi = any("nvidia.com/gpu" in str(x.get("ID", "")) for x in info.get("DiscoveredDevices") or [] if isinstance(x, dict))
    if "nvidia" in (info.get("Runtimes") or {}) or (d.desktop and (h.system == "Windows" or h.is_wsl)):
        d.gpu = "gpus"
    elif cdi:
        d.gpu = "cdi"
    return d


def apptainer(h: Host) -> dict[str, Any]:
    for name in ("apptainer", "singularity"):
        cli = h.which(name)
        if cli:
            r = h.run([cli, "--version"])
            return {"cli": cli, "version": r.out.strip() if r.ok else None}
    return {"cli": None, "version": None}
