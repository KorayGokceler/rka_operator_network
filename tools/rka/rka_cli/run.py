"""``rka up`` / ``status`` / ``down``."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from . import doctor, server, solver
from . import host as hw
from .host import Host

WORK_VOLUME = "rka-work"
IMAGE_UID = 1000                 # the image's own user
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU")


class Stop(Exception):
    """A problem the user can solve; the text is printed without a traceback."""


@dataclass
class Options:
    data: Path
    work: Optional[Path] = None
    datasets: list[Path] = field(default_factory=list)
    port: int = 8000
    runtime: str = "auto"        # auto, docker, apptainer, local
    gpu: str = "auto"            # auto, on, off
    image: Optional[str] = None
    build: bool = False
    name: str = "rka"
    dry_run: bool = False
    timeout: float = 180.0
    python: Optional[str] = None
    hardening: bool = True       # docker: no capabilities, no new privileges, read-only image (--no-hardening)


# ------------------------------------------------------------------------------------------------ remembered start
def state_file(h: Host) -> Path:
    if h.env.get("RKA_STATE_DIR"):
        base = Path(h.env["RKA_STATE_DIR"])
    elif h.system == "Windows" and h.env.get("LOCALAPPDATA"):
        base = Path(h.env["LOCALAPPDATA"]) / "rka"
    else:
        base = Path.home() / ".config" / "rka"
    return base / "state.json"


def load_state(h: Host) -> dict[str, Any]:
    try:
        d = json.loads(state_file(h).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(h: Host, state: dict[str, Any]) -> None:
    f = state_file(h)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(state, indent=2), encoding="utf-8")


def stored_key(state: dict[str, Any]) -> str:
    try:
        return (Path(state["data"]) / server.KEY_FILE).read_text(encoding="utf-8").strip()
    except (KeyError, OSError):
        return ""


# ------------------------------------------------------------------------------------------------------- commands
def show(h: Host, cmd: Sequence[str]) -> str:
    """One line to paste into the shell of this system."""
    if h.system != "Windows":
        return shlex.join(cmd)
    return " ".join("'" + a.replace("'", "''") + "'" if re.search(r"[^\w\\/:.=+-]", a) or not a else a for a in cmd)


def mount(**fields: Any) -> str:
    """Value of docker --mount (one CSV record: a path with a comma or colon stays whole)."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow([k if v is True else f"{k}={v}" for k, v in fields.items()])
    return buf.getvalue()


def dataset_mounts(paths: Sequence[Path]) -> list[tuple[Path, str]]:
    """Every data set folder gets its own read-only place /datasets/<name>."""
    out: list[tuple[Path, str]] = []
    used: set[str] = set()
    for p in paths:
        base = re.sub(r"[^\w.-]+", "_", p.name) or "veri"
        name, i = base, 2
        while name in used:
            name, i = f"{base}_{i}", i + 1
        used.add(name)
        out.append((p, f"/datasets/{name}"))
    return out


def container_env(o: Options, runtime: str) -> dict[str, str]:
    env = {"RKA_PUBLIC_PORT": str(o.port)}
    if runtime == "apptainer":
        env["RKA_PORT"] = str(o.port)                    # shares the network of the computer
    if o.datasets:
        env["RKA_DATASET_DIRS"] = ",".join(["/data/datasets", *(t for _, t in dataset_mounts(o.datasets))])
    return env


def image_name(o: Options, gpu: bool) -> str:
    return o.image or ("rka:cuda" if gpu else "rka:cpu")


def build_command(h: Host, repo: Path, image: str, gpu: bool) -> list[str]:
    cmd = ["docker", "build", "-t", image]
    if gpu:
        cmd += ["--build-arg", "TORCH_VARIANT=cu132"]
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = ""
    if len(head) == 40:
        cmd += ["--build-arg", f"GIT_COMMIT={head}"]
    if not h.is_x86:
        cmd += ["--platform", "linux/amd64"]
    return cmd + [str(repo)]


def docker_command(h: Host, o: Options, d: hw.Docker, gpu: bool, user: Optional[str]) -> list[str]:
    cmd = ["docker", "run", "-d", "--init", "--name", o.name, "-p", f"127.0.0.1:{o.port}:8000", "--shm-size", "4g"]
    if o.hardening:              # the application writes /data, /work and /tmp only
        cmd += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "4096", "--read-only",
                "--tmpfs", "/tmp"]
    if gpu:
        cmd += ["--device", "nvidia.com/gpu=all"] if d.gpu == "cdi" else ["--gpus", "all"]
    if user:
        cmd += ["--user", user]
    if not h.is_x86:
        cmd += ["--platform", "linux/amd64"]
    cmd += ["--mount", mount(type="bind", source=o.data, target="/data")]
    if o.work:
        cmd += ["--mount", mount(type="bind", source=o.work, target="/work")]
    else:                                                # Docker's own disk: fast on Windows and macOS too
        cmd += ["--mount", mount(type="volume", source=WORK_VOLUME, target="/work")]
    for p, target in dataset_mounts(o.datasets):
        cmd += ["--mount", mount(type="bind", source=p, target=target, readonly=True)]
    for k, v in container_env(o, "docker").items():
        cmd += ["-e", f"{k}={v}"]
    return cmd + [image_name(o, gpu)]


def docker_user(h: Host, d: hw.Docker, data: Path) -> Optional[str]:
    """--user, so that the files in the data folder belong to the person who started it (None: the image's user)."""
    if h.system != "Linux" or not hasattr(os, "getuid"):
        return None                                      # Docker Desktop maps the owner itself
    if d.rootless:
        return "0:0"                                     # root in a rootless container is the user outside
    uid, gid = os.getuid(), os.getgid()
    if uid != 0:
        return f"{uid}:{gid}"
    try:                                                 # started by root (rented servers): the owner of the folder
        st = data.stat()
    except OSError:
        return None                                      # does not exist yet: prepare_data gives it to the image's user
    return f"{st.st_uid}:{st.st_gid}"


def apptainer_command(h: Host, o: Options, cli: str, sif: str, gpu: bool) -> tuple[list[str], dict[str, str]]:
    """(command, variables for the container). --cleanenv keeps PYTHONPATH and friends of the cluster out."""
    cmd = [cli, "run", "--cleanenv"] + (["--nv"] if gpu else [])
    work = o.work or o.data / "work"
    for src, target, mode in [(o.data, "/data", ""), (work, "/work", ""),
                              *((p, t, ":ro") for p, t in dataset_mounts(o.datasets))]:
        if re.search(r"[:,]", str(src)):
            raise Stop(f"Apptainer ':' ve ',' içeren klasör adlarını bağlayamaz: {src}")
        cmd += ["--bind", f"{src}:{target}{mode}"]
    env = container_env(o, "apptainer")
    env.update({k: h.env[k] for k in (*SLURM_VARS, "CUDA_VISIBLE_DEVICES") if h.env.get(k)})
    return cmd + [sif], env


# ------------------------------------------------------------------------------------------------------------- up
def choose(h: Host, o: Options, repo: Optional[Path]) -> tuple[str, bool, hw.Docker, dict[str, Any], list[str]]:
    """(runtime, use the cards, docker, apptainer, remarks for the user)."""
    d, ap = hw.docker(h), hw.apptainer(h)
    sif = o.image if o.image and Path(o.image).is_file() else doctor.find_sif(h, repo)
    runtime, notes = o.runtime, []
    if runtime == "auto":
        if d.ok:
            runtime = "docker"
        elif ap["version"] and sif:
            runtime = "apptainer"
        elif h.system != "Windows":
            runtime = "local"
            notes.append("Çalışan bir Docker/Apptainer yok; yerel Python ortamı denenecek.")
    if runtime in ("auto", "docker") and not d.ok:
        raise Stop({"missing": "Docker kurulu değil.", "denied": "Docker'a erişim izniniz yok (sudo usermod -aG docker $USER).",
                    "windows": "Docker Windows konteyneri kipinde; Linux konteynerlerine geçin."}.get(
                        d.state, "Docker çalışmıyor; önce Docker'ı başlatın.") + " Ayrıntı: rka doctor")
    if runtime == "apptainer" and not ap["version"]:
        raise Stop("Apptainer bulunamadı.")
    if runtime == "local" and h.system == "Windows":
        raise Stop("Çözücü doğrudan Windows'ta çalışmaz; Docker Desktop (WSL2) kullanın. docs/KURULUM.md")

    gpu = False
    if o.gpu != "off":
        gpu, why = doctor.gpu_plan(hw.nvidia(h))
        if gpu and runtime == "docker" and d.gpu is None:
            gpu, why = False, doctor.docker_gpu_hint(h, d) or "Docker kartı konteynere veremiyor"
        if o.gpu == "on" and not gpu:
            raise Stop(f"Ekran kartı kullanılamaz: {why}.")
        if not gpu:
            notes.append(f"İşlemciyle çalışacak: {why}.")
    return runtime, gpu, d, ap, notes


def prepare_data(h: Host, o: Options) -> str:
    """Creates the folders and the access key; returns the key."""
    root = h.system == "Linux" and hasattr(os, "getuid") and os.getuid() == 0
    new = not o.data.exists() or not any(o.data.iterdir())
    try:
        server.make_folders(o.data, o.work or o.data)
        key, _ = server.load_or_create_key(o.data)
        if root and new and o.runtime == "docker" and o.data.stat().st_uid == 0:
            for p in [o.data, *o.data.rglob("*"), *([o.work] if o.work else [])]:   # the image does not run as root
                os.chown(p, IMAGE_UID, IMAGE_UID)
    except OSError as exc:
        raise Stop(f"Veri klasörü hazırlanamadı ({o.data}): {exc}") from exc
    return key


def wait_ready(port: int, key: str, timeout: float, alive: Any) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if server.health(port, key, timeout=3)[0]:
            return True
        if not alive():
            return False
        time.sleep(1.0)
    return False


def announce(h: Host, port: int, key: str) -> None:
    print(f"\nRKA hazır. Tarayıcıda açın:\n\n    {server.address(port, key)}\n")
    if h.env.get("SSH_CONNECTION"):
        host = h.env["SSH_CONNECTION"].split()
        name = host[2] if len(host) > 2 else "<sunucu>"
        print("Bu bir uzak sunucu. Önce kendi bilgisayarınızda şunu açık bırakın, sonra adresi orada açın:\n\n"
              f"    ssh -N -L {port}:127.0.0.1:{port} <kullanıcı>@{name}\n")
    print("Adresteki anahtar parola yerine geçer; paylaşmayın. Durdurmak için: rka down")


def docker_state(h: Host, name: str) -> Optional[str]:
    """running, exited, ... of the container; None: there is none."""
    r = h.run(["docker", "container", "inspect", "-f", "{{.State.Status}}", name])
    return r.out.strip() if r.ok else None


def up(h: Host, o: Options) -> int:
    mask = os.umask(0o077)               # the data folder and the key: for this user only
    try:
        return _up(h, o)
    finally:
        os.umask(mask)


def _up(h: Host, o: Options) -> int:
    repo = doctor.find_repo(h)
    for p in o.datasets:
        if not p.is_dir():
            raise Stop(f"Veri seti klasörü yok: {p}")
    runtime, gpu, d, ap, notes = choose(h, o, repo)
    o.runtime = runtime
    for n in notes:
        print(n)
    if runtime == "docker":
        return _up_docker(h, o, repo, d, gpu)
    if runtime == "apptainer":
        return _up_apptainer(h, o, repo, str(ap["cli"]), gpu)
    return _up_local(h, o, repo, gpu)


def _check_port(o: Options) -> None:
    st = doctor.port_state(o.port)
    if st != "free":
        raise Stop(f"Port {o.port} dolu" + (" (orada bir RKA sunucusu çalışıyor; `rka status`)" if st == "ours" else "")
                   + ". Başka bir port seçin: --port 8010")


def _up_docker(h: Host, o: Options, repo: Optional[Path], d: hw.Docker, gpu: bool) -> int:
    image = image_name(o, gpu)
    have = h.run(["docker", "image", "inspect", "-f", "ok", image]).ok
    build = None
    if o.build or not have:
        if repo is None:
            raise Stop(f"{image} imajı yok ve proje klasörü bulunamadı. Komutu proje klasöründe çalıştırın.")
        build = build_command(h, repo, image, gpu)
    run = docker_command(h, o, d, gpu, docker_user(h, d, o.data))
    if o.dry_run:
        for c in (build, run):
            if c:
                print(show(h, c))
        return 0
    status = docker_state(h, o.name)
    if status == "running":
        state = load_state(h)
        if state.get("name") == o.name and stored_key(state):
            print("RKA zaten çalışıyor.")
            announce(h, int(state["port"]), stored_key(state))
            return 0
        raise Stop(f"'{o.name}' adlı bir konteyner zaten çalışıyor. Durdurmak için: docker stop {o.name}")
    _check_port(o)
    if build:
        print(f"{image} imajı hazırlanıyor (yalnız ilk seferde; internet ister, uzun sürebilir)\n  {show(h, build)}", flush=True)
        if subprocess.call(build) != 0:
            raise Stop("İmaj hazırlanamadı; hata yukarıda.")
    if status is not None:
        h.run(["docker", "rm", o.name], timeout=60)
    key = prepare_data(h, o)
    run = docker_command(h, o, d, gpu, docker_user(h, d, o.data))      # the owner may be known only now
    r = h.run(run, timeout=120)
    if not r.ok:
        h.run(["docker", "rm", "-f", o.name], timeout=60)
        raise Stop(f"Konteyner başlatılamadı: {(r.err or r.out).strip()[-600:]}")
    save_state(h, {"runtime": "docker", "name": o.name, "port": o.port, "data": str(o.data), "image": image})
    print("Başlatılıyor ...", flush=True)
    if not wait_ready(o.port, key, o.timeout, lambda: docker_state(h, o.name) == "running"):
        log = h.run(["docker", "logs", "--tail", "40", o.name])
        raise Stop(f"Sunucu {o.timeout:.0f} saniyede yanıt vermedi. Son kayıtlar:\n{log.out}{log.err}")
    announce(h, o.port, key)
    return 0


def _spawn(cmd: Sequence[str], env: dict[str, str], log: Path, cwd: Path) -> subprocess.Popen:
    with open(log, "ab") as fh:
        return subprocess.Popen(list(cmd), cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=fh,
                                stderr=subprocess.STDOUT, start_new_session=True)


def _up_process(h: Host, o: Options, cmd: Sequence[str], env: dict[str, str], key: str, runtime: str) -> int:
    log = o.data / "rka.log"
    p = _spawn(cmd, env, log, o.data)
    save_state(h, {"runtime": runtime, "pid": p.pid, "port": o.port, "data": str(o.data)})
    print("Başlatılıyor ...", flush=True)
    if not wait_ready(o.port, key, o.timeout, lambda: p.poll() is None):
        if p.poll() is None:
            p.terminate()
        tail = "\n".join((h.read(str(log)) or "").splitlines()[-30:])
        raise Stop(f"Sunucu başlamadı. Kayıt dosyası: {log}\n{tail}")
    announce(h, o.port, key)
    return 0


def _up_apptainer(h: Host, o: Options, repo: Optional[Path], cli: str, gpu: bool) -> int:
    sif = o.image or doctor.find_sif(h, repo)
    if not sif:
        raise Stop("rka.sif imajı bulunamadı. docs/KURULUM.md'deki gibi hazırlayıp --image ya da RKA_SIF ile gösterin.")
    cmd, inner = apptainer_command(h, o, cli, str(sif), gpu)
    prefix = "SINGULARITYENV_" if Path(cli).name.startswith("singularity") else "APPTAINERENV_"
    outer = {prefix + k: v for k, v in inner.items()}
    if o.dry_run:
        print(" ".join([*(f"{k}={shlex.quote(v)}" for k, v in outer.items()), show(h, cmd)]))
        return 0
    _check_port(o)
    if o.work is None:
        o.work = o.data / "work"
    key = prepare_data(h, o)
    return _up_process(h, o, cmd, {**h.env, **outer}, key, "apptainer")


def _up_local(h: Host, o: Options, repo: Optional[Path], gpu: bool) -> int:
    if repo is None:
        raise Stop("Proje klasörü bulunamadı. Komutu proje klasöründe çalıştırın.")
    python = o.python or doctor.local_python(h, repo)
    cmd = [python, "-m", "backend", "--no-access-log"]
    if o.dry_run:
        print(f"cd {shlex.quote(str(repo))} && RKA_HOST=127.0.0.1 RKA_PORT={o.port} "
              f"RKA_DATA_DIR={shlex.quote(str(o.data))} {show(h, cmd)}")
        return 0
    path = solver.find(h, repo)
    if path is None:
        raise Stop("Yerel kurulum eksik: derlenmiş çözücü yok. Docker kurmak en kolay yoldur; elle derleme README.md'de.")
    py = doctor.python_ready(h, python)
    missing = [m for m in py["missing"] or [] if m != "torch"]
    if py["missing"] is None or missing:
        raise Stop(f"Yerel kurulum eksik: {python} " + ("çalışmıyor." if not missing else
                   f"içinde şu paketler yok: {', '.join(missing)}. (pip install -r backend/requirements.txt)"))
    if not (Path(h.env.get("RKA_FRONTEND_DIST") or repo / "frontend" / "dist") / "index.html").is_file():
        raise Stop("Yerel kurulum eksik: arayüz derlenmemiş (cd frontend && npm ci && npm run build).")
    _check_port(o)
    if o.work is None:
        o.work = o.data / "work"
    key = prepare_data(h, o)
    n = hw.cpus(h)
    base = {**h.env, "RKA_SOLVER_PATH": str(path.resolve())}
    if o.datasets:
        base["RKA_DATASET_DIRS"] = ",".join([str(o.data / "datasets"), *map(str, o.datasets)])
    if gpu and "torch" not in (py["missing"] or []):
        base.setdefault("RKA_SURROGATE_DEVICE", "cuda")
    env = server.server_env(base, data=o.data, work=o.work, host="127.0.0.1", port=o.port, key=key, code=repo,
                            cpus=n["usable"], cpus_total=n["total"])
    return _up_process(h, o, cmd, env, key, "local")


# --------------------------------------------------------------------------------------------------- status, down
def is_ours(h: Host, pid: int) -> bool:
    """Is this process still the one `rka up` started (process numbers are used again)?"""
    r = h.run(["ps", "-o", "stat=", "-o", "command=", "-p", str(pid)])
    if not r.ok or r.out.strip().startswith("Z"):        # ended, its parent has not noticed yet
        return False
    return bool(re.search(r"-m backend\b|apptainer|singularity|rka-entry", r.out, re.I))


def active_work(port: int, key: str) -> list[str]:
    """Names of the running solutions and trainings."""
    out = []
    try:
        out += [str(j.get("name") or j.get("id")) for j in server.get_json(f"http://127.0.0.1:{port}/api/jobs", key)
                if j.get("status") in ("running", "queued")]
        runs = server.get_json(f"http://127.0.0.1:{port}/api/training/runs", key)["runs"]
        out += [str(r.get("name") or r.get("id")) for r in runs if r.get("status") in ("running", "starting", "stopping")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return out


def running(h: Host, state: dict[str, Any]) -> bool:
    if state.get("runtime") == "docker":
        return docker_state(h, str(state.get("name"))) == "running"
    return bool(state.get("pid")) and is_ours(h, int(state["pid"]))


def status(h: Host, as_json: bool = False) -> int:
    state = load_state(h)
    up_ = bool(state) and running(h, state)
    key = stored_key(state)
    answer = server.health(int(state["port"]), key)[0] if up_ else None
    if as_json:
        print(json.dumps({"running": up_, "healthy": bool(answer), "health": answer,
                          **{k: state.get(k) for k in ("runtime", "port", "data")}}))
    elif not up_:
        print("RKA çalışmıyor. Başlatmak için: rka up")
    elif not answer:
        print(f"RKA başlatılmış ama yanıt vermiyor (port {state['port']}).")
    else:
        work = active_work(int(state["port"]), key)
        print(f"RKA çalışıyor ({state['runtime']}). Veri klasörü: {state['data']}\n"
              f"Süren işler: {', '.join(work) if work else 'yok'}\n\n    {server.address(int(state['port']), key)}\n")
    return 0 if answer else 1


def down(h: Host, force: bool = False) -> int:
    state = load_state(h)
    if not state or not running(h, state):
        if state.get("runtime") == "docker" and docker_state(h, str(state.get("name"))) is not None:
            h.run(["docker", "rm", str(state["name"])], timeout=60)
        state_file(h).unlink(missing_ok=True)
        print("RKA zaten çalışmıyor.")
        return 0
    work = active_work(int(state["port"]), stored_key(state))
    if work and not force:
        raise Stop(f"Süren işler var: {', '.join(work)}. Bitmelerini bekleyin ya da yine de durdurun: rka down --force")
    if state["runtime"] == "docker":
        r = h.run(["docker", "stop", "-t", "30", str(state["name"])], timeout=90)
        if not r.ok:
            raise Stop(f"Konteyner durdurulamadı: {r.err.strip()}")
        h.run(["docker", "rm", str(state["name"])], timeout=60)
    else:
        pid = int(state["pid"])
        os.kill(pid, signal.SIGTERM)
        end = time.monotonic() + 30
        while time.monotonic() < end and is_ours(h, pid):
            time.sleep(0.3)
        if is_ours(h, pid):
            raise Stop(f"Sunucu 30 saniyede durmadı (süreç no {pid}).")
    state_file(h).unlink(missing_ok=True)
    print(f"RKA durduruldu. Verileriniz duruyor: {state['data']}")
    return 0
