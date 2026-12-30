"""``rka doctor``: can this computer run the product, and how?"""
from __future__ import annotations

import json
import socket
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import host as hw
from . import server, solver
from .host import GB, Host

OK, INFO, WARN, FAIL = "ok", "info", "warn", "fail"
LABEL = {OK: "[tamam]", INFO: "[bilgi]", WARN: "[uyarı]", FAIL: "[HATA ]"}

# the CUDA image: PyTorch 2.15 with CUDA 13.2 (Dockerfile)
MIN_DRIVER = 580
MIN_COMPUTE_CAPABILITY = 7.5                  # Turing: RTX 20, GTX 16, T4
MODULES = ("fastapi", "uvicorn", "pydantic", "multipart", "numpy", "scipy", "h5py", "gmsh")


@dataclass
class Check:
    id: str
    status: str
    title: str
    detail: str = ""
    hint: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    runtime: Optional[str] = None             # what `rka up` would use: docker, apptainer, local; image: we are in it
    gpu: bool = False

    def add(self, *a: str) -> None:
        self.checks.append(Check(*a))

    @property
    def ok(self) -> bool:
        return self.runtime is not None and not any(c.status == FAIL for c in self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 1

    def as_json(self) -> str:
        return json.dumps({"ok": self.ok, "exit_code": self.exit_code, "runtime": self.runtime, "gpu": self.gpu,
                           "checks": [asdict(c) for c in self.checks], "facts": self.facts}, indent=2)


def gb(n: Optional[float]) -> str:
    return "?" if n is None else f"{n / GB:.1f} GB"


def find_repo(h: Host) -> Optional[Path]:
    """The checkout: RKA_REPO, else around this file, else around the current folder."""
    here = Path(__file__).resolve()
    starts = [Path(h.env["RKA_REPO"]).expanduser()] if h.env.get("RKA_REPO") else [here.parent, Path.cwd()]
    for s in starts:
        for d in (s, *s.parents):
            if (d / "Dockerfile").is_file() and (d / "backend" / "app" / "main.py").is_file():
                return d
    return None


# --------------------------------------------------------------------------------------------- decisions (also `up`)
def gpu_plan(nv: dict[str, Any]) -> tuple[bool, str]:
    """(may the CUDA image use the cards, why not)."""
    if not nv["gpus"]:
        return False, "NVIDIA kartı bulunamadı"
    try:
        driver = int(str(nv["driver"]).split(".")[0])
    except ValueError:
        driver = 0
    if driver and driver < MIN_DRIVER:
        return False, f"NVIDIA sürücüsü eski ({nv['driver']}); CUDA imajı {MIN_DRIVER} ya da yenisini ister"
    if all(g["compute_capability"] and g["compute_capability"] < MIN_COMPUTE_CAPABILITY for g in nv["gpus"]):
        return False, "kart Turing kuşağından eski; güncel CUDA imajı bu kartı desteklemez"
    return True, ""


def docker_gpu_hint(h: Host, d: hw.Docker) -> str:
    if d.ok and d.gpu is None and not d.desktop:
        return "Docker kartı konteynere veremiyor: nvidia-container-toolkit kurun ve Docker'ı yeniden başlatın"
    return ""


def python_ready(h: Host, python: str) -> dict[str, Any]:
    """Which packages of the backend are missing in this Python?"""
    names = (*MODULES, "torch")
    code = f"import importlib.util as u, sys; print(sys.version.split()[0], *[m for m in {names!r} if u.find_spec(m) is None])"
    r = h.run([python, "-c", code], timeout=60)
    if not r.ok or not r.out.split():
        return {"python": python, "version": None, "missing": None}
    version, *missing = r.out.split()
    return {"python": python, "version": version, "missing": missing}


def local_python(h: Host, repo: Optional[Path]) -> str:
    if h.env.get("RKA_PYTHON"):
        return h.env["RKA_PYTHON"]
    if repo is not None:
        for p in (repo / ".venv" / "bin" / "python", repo / ".venv" / "Scripts" / "python.exe"):
            if p.is_file():
                return str(p)
    return sys.executable


def port_state(port: int, key: str = "") -> str:
    """"free", "ours" (our server answers) or "busy"."""
    answer, why = server.health(port, key, timeout=2)
    if answer or why == "key":
        return "ours"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):                       # Windows shares ports otherwise
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)      # a port in TIME_WAIT is free
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return "busy"
    return "free"


def find_sif(h: Host, repo: Optional[Path]) -> Optional[Path]:
    for p in ([Path(h.env["RKA_SIF"]).expanduser()] if h.env.get("RKA_SIF") else
              [Path.cwd() / "rka.sif", *([repo / "rka.sif"] if repo else [])]):
        if p.is_file():
            return p
    return None


# ----------------------------------------------------------------------------------------------------------- report
def examine(h: Host, *, data: Path, port: int) -> Report:
    rep = Report()
    repo = find_repo(h)

    info = hw.os_info(h)
    rep.facts["os"] = info
    text = info["name"] + (f" (WSL{info['wsl']})" if info["wsl"] else "") + f", {info['machine']}"
    if info["wsl"] == 1:
        rep.add("os", FAIL, "İşletim sistemi", text, "WSL1 yetmez; PowerShell'de `wsl --set-version <dağıtım> 2` çalıştırın.")
    elif info["system"] not in ("Linux", "Windows", "Darwin"):
        rep.add("os", FAIL, "İşletim sistemi", text, "Bu işletim sistemi desteklenmiyor.")
    else:
        rep.add("os", OK, "İşletim sistemi", text + (f", {info['container']} konteyneri içinde" if info["container"] else ""))

    feats = hw.cpu_features(h)
    rep.facts["cpu"] = {"name": hw.cpu_name(h), "features": feats}
    if not h.is_x86:
        rep.add("cpu", WARN, "İşlemci", f"{rep.facts['cpu']['name']} (x86 değil)",
                "İmaj yalnız x86-64 içindir; ARM'da öykünmeyle yavaş çalışması beklenir, denenmedi.")
    elif feats["avx2"] is False or feats["fma"] is False:
        rep.add("cpu", FAIL, "İşlemci", f"{rep.facts['cpu']['name']}: AVX2/FMA yok",
                "Hazır çözücü AVX2 ister. Eski işlemciler için derleyin: "
                "docker build -t rka:cpu --build-arg RKA_MARCH=x86-64-v2 .")
    else:
        on = [k.upper() for k in ("avx2", "avx512f") if feats[k]]
        rep.add("cpu", OK if feats["avx2"] else WARN, "İşlemci",
                rep.facts["cpu"]["name"] + (": " + ", ".join(on) if on else ": AVX2 olup olmadığı anlaşılamadı"))

    n = hw.cpus(h)
    rep.facts["cores"] = n
    names = {"affinity": "işlemci ataması", "cgroup": "konteyner/cgroup sınırı", "slurm": "Slurm sınırı"}
    why = ", ".join(names[k] for k, v in n["limits"].items() if v < n["total"])
    rep.add("cores", OK if n["usable"] >= 2 else WARN, "Çekirdek",
            f"{n['usable']} kullanılabilir" + (f" (makinede {n['total']}; {why})" if why else ""))
    m = hw.memory(h)
    rep.facts["memory"] = m
    why = ", ".join(f"{names[k]} {gb(v)}" for k, v in m["limits"].items())
    low = m["usable"] is not None and m["usable"] < 4 * GB
    rep.add("memory", WARN if low or m["usable"] is None else OK, "Bellek",
            f"{gb(m['usable'])} boş, toplam {gb(m['total'])}" + (f" ({why})" if why else ""),
            "Büyük çözümler ve eğitim için yetmez." if low else "")
    free = h.disk_free(data)
    rep.facts["disk"] = {"path": str(data), "free": free}
    few = free is not None and free < 10 * GB
    rep.add("disk", WARN if few or free is None else OK, "Disk", f"{data}: {gb(free)} boş",
            "İmaj ve veri için en az 10 GB, CUDA imajıyla 30 GB ayırın." if few else "")

    nv = hw.nvidia(h)
    rep.facts["nvidia"] = nv
    cuda, why = gpu_plan(nv)
    d = hw.docker(h)
    ap = hw.apptainer(h)
    if nv["gpus"]:
        cards = "; ".join(g["name"] + (f" {g['memory_total_mb'] / 1024:.0f} GB" if g["memory_total_mb"] else "")
                          for g in nv["gpus"])
        hint = "" if not why else f"{why}. Sürücüyü yenileyin; o zamana kadar işlemci imajı kullanılır."
        rep.add("gpu", OK if cuda else WARN, "Ekran kartı", f"{cards}, sürücü {nv['driver']}", hint)
    elif nv["error"]:
        rep.add("gpu", WARN, "Ekran kartı", f"nvidia-smi hata verdi: {nv['error']}", "NVIDIA sürücüsünü denetleyin.")
    others = hw.other_gpus(h)
    rep.facts["other_gpus"] = others
    if "amd" in others:
        rep.add("gpu_amd", INFO, "AMD kartı", "bulundu, henüz desteklenmiyor; hesap işlemcide yapılır")
    if "apple" in others:
        rep.add("gpu_apple", INFO, "Apple GPU", "bulundu, henüz desteklenmiyor; hesap işlemcide yapılır")
    if not nv["gpus"] and not nv["error"]:
        rep.add("gpu", INFO, "Ekran kartı", "NVIDIA kartı yok; çözücü ve küçük tahminler işlemcide çalışır, "
                "büyük model eğitimi pratik olmaz")

    # ways to run
    in_image = h.env.get("RKA_IN_IMAGE") == "1"          # `docker run ... rka doctor`: nothing to start from here
    rep.facts["docker"] = {k: v for k, v in asdict(d).items() if k != "raw"}
    windows = h.system == "Windows"
    state = {
        "missing": (INFO, "kurulu değil", "Docker Desktop kurun (WSL2 ile)." if windows or h.system == "Darwin"
                    else "Docker Engine kurun ya da kümede Apptainer kullanın."),
        "stopped": (WARN, "kurulu ama çalışmıyor" + (f": {d.detail}" if d.detail else ""),
                    "Docker Desktop'ı açın." if windows or h.system == "Darwin" else "sudo systemctl start docker"),
        "denied": (WARN, "çalışıyor ama bu kullanıcının izni yok",
                   "sudo usermod -aG docker $USER  (sonra oturumu kapatıp açın)"),
        "windows": (WARN, "Windows konteyneri kipinde", "Docker Desktop menüsünden 'Switch to Linux containers' seçin."),
        "ok": (OK, f"çalışıyor ({d.version}{', Docker Desktop' if d.desktop else ''}{', rootless' if d.rootless else ''})", ""),
    }[d.state]
    if not in_image:
        rep.add("docker", state[0], "Docker", state[1], state[2])
    if d.ok and d.desktop and d.memory:
        rep.add("docker_vm", WARN if d.memory < 6 * GB else INFO, "Docker sanal makinesi",
                f"{d.cpus} çekirdek, {gb(d.memory)} bellek",
                "Belleği Docker Desktop ayarlarından ya da %UserProfile%\\.wslconfig ile artırın." if d.memory < 6 * GB else "")
    if d.ok and cuda and docker_gpu_hint(h, d):
        rep.add("docker_gpu", WARN, "Docker ve ekran kartı", "kart konteynere verilemiyor", docker_gpu_hint(h, d))
    rep.facts["apptainer"] = ap
    sif = find_sif(h, repo)
    rep.facts["sif"] = str(sif) if sif else None
    if ap["version"]:
        rep.add("apptainer", OK, "Apptainer", ap["version"] + (f", imaj {sif}" if sif else ", rka.sif imajı yok"),
                "" if sif else "İmajı docs/KURULUM.md'deki gibi hazırlayıp RKA_SIF ile gösterin.")

    path = solver.find(h, repo)
    local = False
    if windows:
        rep.facts["solver"] = None                      # native Windows: only the container
    elif path is None:
        rep.facts["solver"] = None
        rep.add("solver", FAIL if in_image else INFO, "Çözücü", "bu bilgisayarda derlenmiş çözücü yok (konteyner kendi çözücüsünü taşır)")
    else:
        s = rep.facts["solver"] = solver.check(h, path)
        if s["ok"]:
            local = True
            rep.add("solver", OK, "Çözücü", f"rka_solve {s['version']}, küçük küre çözüldü ({path})")
        else:
            ill = s["error"] == "illegal_instruction"
            rep.add("solver", FAIL if in_image else WARN, "Çözücü", f"{path} çalışmıyor: " + ("başka bir işlemci için derlenmiş" if ill else str(s["error"])),
                    "Çözücüyü bu bilgisayarda yeniden derleyin." if ill else "")
    if not windows and repo is not None and not in_image:
        py = rep.facts["python"] = python_ready(h, local_python(h, repo))
        missing = py["missing"]
        if missing is None or [x for x in missing if x != "torch"]:
            local = False
            rep.add("python", INFO, "Yerel Python ortamı", f"{py['python']}: " + (
                "çalışmıyor" if missing is None else "eksik paketler: " + ", ".join(missing)) + " (konteynerle gerekmez)")
        else:
            rep.add("python", OK if local else INFO, "Yerel Python ortamı", f"Python {py['version']}, paketler tam" + (
                "" if "torch" not in missing else " (torch yok: model eğitimi ve tahmini çalışmaz)"))
    else:
        local = False

    if h.system != "Windows":
        try:
            mode = data.stat().st_mode & 0o777
        except OSError:
            mode = 0
        if mode & 0o077:
            rep.add("data_mode", WARN, "Veri klasörü izinleri", f"{data}: {mode:o}, başka kullanıcılar da okuyabilir",
                    f"Yalnız size açık olsun: chmod -R go-rwx '{data}'")

    key = ""
    try:
        key = (data / server.KEY_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        pass
    p = rep.facts["port"] = {"number": port, "state": port_state(port, key)}
    rep.add("port", *{"free": (OK, f"Port {port}", "boş", ""),
                      "ours": (INFO, f"Port {port}", "RKA zaten çalışıyor", "`rka status` adresi yazar."),
                      "busy": (FAIL, f"Port {port}", "başka bir program kullanıyor", "Başka bir port seçin: --port 8010")}[p["state"]])

    if in_image:
        rep.runtime, rep.gpu = "image", cuda and h.env.get("RKA_TORCH_VARIANT", "").startswith("cu")
    elif d.ok:
        rep.runtime, rep.gpu = "docker", cuda and d.gpu is not None
    elif ap["version"] and sif:
        rep.runtime, rep.gpu = "apptainer", cuda
    elif local:
        rep.runtime, rep.gpu = "local", cuda
    return rep


def text(rep: Report) -> str:
    lines = ["RKA - bilgisayar denetimi", ""]
    for c in rep.checks:
        lines.append(f"{LABEL[c.status]} {c.title}: {c.detail}")
        if c.hint:
            lines.append(f"          -> {c.hint}")
    lines.append("")
    if rep.ok and rep.runtime == "image":
        lines.append(f"Sonuç: RKA imajının içindesiniz ve çalışıyor ({'ekran kartıyla' if rep.gpu else 'işlemciyle'}).")
    elif rep.ok:
        how = {"docker": "Docker", "apptainer": "Apptainer", "local": "yerel Python ortamı"}[str(rep.runtime)]
        lines.append(f"Sonuç: hazır. `rka up` {how} ile, {'ekran kartıyla' if rep.gpu else 'işlemciyle'} başlatır.")
    elif rep.runtime is None:
        lines.append("Sonuç: hazır değil. Çalışan bir Docker, imajı hazır bir Apptainer ya da tam bir yerel kurulum gerekli "
                     "(docs/KURULUM.md).")
    else:
        lines.append("Sonuç: hazır değil. Yukarıdaki [HATA ] satırlarını giderin.")
    return "\n".join(lines)
