"""A machine reached with the system ``ssh`` program. Solver jobs only (first version).

Login is left to ssh: ~/.ssh/config, ssh-agent and known_hosts of the user the server runs as. Nothing secret is read or
stored here, ssh never asks a question (BatchMode) and an unknown host key is refused.

On the target only a POSIX shell, coreutils and the solver are needed:

    <root>/jobs/<job id>-<digest of job.json>/   job.json, solver.out, solver.log, result.h5, pid, exit_code
    <root>/cache/<sha256>.<ext>                  input files, copied once

Every step is one ssh call of a fixed script; names and paths are passed as quoted arguments, never pasted into the
script. A step that was cut off is simply repeated: uploads and downloads continue at the size reached (sha256 checked
at the end) and a job is started at most once (``mkdir started``). The solver runs in its own session under a small
shell runner, so it does not depend on the connection or on this server.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath
from typing import IO, Any, Optional

from ..h5safe import check_untrusted_h5
from . import procs
from .base import SOLVER_LOG, SOLVER_OUT, Handle, JobSpec, JobState, Target, TargetError, TargetUnreachable

log = logging.getLogger("rka.targets")

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
HOST_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,252}$")          # no leading "-": it would be an ssh option
USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
KEYS = {"id", "type", "label", "host", "user", "port", "root", "solver", "threads", "max_jobs", "poll_s", "paths",
        "max_upload_mb"}
INPUT_FILES = (("mesh", "file"), ("solver", "initial_guess"), ("outputs", "apply_operator"))    # of job.json
OPTIONS = ("-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
           "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", "-o", "ForwardAgent=no", "-o", "ForwardX11=no",
           "-o", "ClearAllForwardings=yes", "-o", "ControlMaster=no")
MARK = b"RKA1 "                    # first line of our answer; whatever the login shell prints before it is ignored
TAIL_MAX = 4 * 2 ** 20             # bytes of solver.out / solver.log per poll
CHUNK = 64 * 2 ** 20               # bytes of result.h5 per ssh call
CUT = 75                           # exit code of our scripts: the input ended too early

# ------------------------------------------------------------------------------------------------ remote scripts
LIB = r"""
expand() { case "$1" in "~") printf %s "$HOME";; "~/"*) printf %s "$HOME/${1#??}";; *) printf %s "$1";; esac; }
token() { # boot id + start time of a process: tells it from a later one with the same pid
  if [ -r "/proc/$1/stat" ]; then
    tk=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
    set -- ${tk##*) }
    [ "$1" != Z ] && echo "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null).${20}"
  else ps -o lstart= -p "$1" 2>/dev/null | tr -d ' :'; fi; }
alive() { p=; t=; read p t 2>/dev/null < pid; [ -n "$p" ] && [ -n "$t" ] && [ "$(token "$p")" = "$t" ]; }
size() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }
sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | cut -d' ' -f1; }
"""
# the runner: $1 threads, then the solver command; cwd = job folder
RUN = LIB + r"""
threads=$1; shift
c=; stop=0
trap 'stop=1; [ -n "$c" ] && kill -TERM "$c" 2>/dev/null' TERM
echo "$$ $(token $$)" > pid.tmp && mv pid.tmp pid
[ "$threads" -gt 0 ] || threads=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
"$@" --config job.json --output result.h5 --threads "$threads" </dev/null >solver.out 2>solver.log &
c=$!
echo "$c" > child
[ $stop = 1 ] && kill -TERM "$c" 2>/dev/null
while :; do wait "$c"; rc=$?; kill -0 "$c" 2>/dev/null || break; done
echo $rc > exit_code.tmp && mv exit_code.tmp exit_code
"""
# $1 root, $2 name, $3 bytes of job.json (stdin), $4 runner, $5 threads, then the solver command
START = LIB + r"""
d=$(expand "$1")/jobs/$2; n=$3; run=$4; th=$5; shift 5
s=$(expand "$1"); shift; set -- "$s" "$@"
umask 077
mkdir -p "$d" && cd "$d" || exit 73
d=$(pwd)
cat > "job.json.$$"
[ "$(size "job.json.$$")" = "$n" ] || { rm -f "job.json.$$"; exit 75; }
if mkdir started 2>/dev/null; then
  mv "job.json.$$" job.json
  own=; command -v setsid >/dev/null 2>&1 && own=setsid
  nohup $own sh -c "$run" rka-job "$th" "$@" </dev/null >/dev/null 2>&1 &
else rm -f "job.json.$$"; fi
i=0; while [ ! -s pid ] && [ $i -lt 50 ]; do sleep 0.2; i=$((i+1)); done
[ -s pid ] && echo "RKA1 ok $d" || echo "RKA1 nostart"
"""
# $1 folder, $2 $3 bytes of solver.out / solver.log we already have, $4 at most
STATE = LIB + r"""
cd "$1" 2>/dev/null || { echo "RKA1 gone 0 0 0"; exit 0; }
if [ -s exit_code ]; then st="exit $(cat exit_code)"
elif alive; then st="run 0"
elif [ -s exit_code ]; then st="exit $(cat exit_code)"
else st="lost 0"; fi
a=$(( $(size solver.out) - $2 )); [ $a -gt 0 ] || a=0; [ $a -le $4 ] || a=$4
b=$(( $(size solver.log) - $3 )); [ $b -gt 0 ] || b=0; [ $b -le $4 ] || b=$4
echo "RKA1 $st $a $b"
[ $a = 0 ] || tail -c +$(($2+1)) solver.out | head -c $a
[ $b = 0 ] || tail -c +$(($3+1)) solver.log | head -c $b
"""
# $1 folder, $2 TERM | KILL
STOP = LIB + r"""
cd "$1" 2>/dev/null || exit 0
[ -s exit_code ] && exit 0
alive || exit 0
if [ "$2" = KILL ]; then
  kill -KILL -- "-$p" 2>/dev/null
  kill -KILL "$p" "$(cat child 2>/dev/null)" 2>/dev/null
else kill -TERM "$p"; fi
exit 0
"""
# $1 folder -> size and digest of result.h5
RESULT = LIB + r"""
cd "$1" 2>/dev/null || { echo "RKA1 none"; exit 0; }
[ -f result.h5 ] || { echo "RKA1 none"; exit 0; }
[ -s result.sha ] || { sha result.h5 > result.sha.tmp && mv result.sha.tmp result.sha; }
echo "RKA1 $(size result.h5) $(cat result.sha)"
"""
# $1 folder, $2 offset, $3 bytes
READ = r"""
cd "$1" || exit 73
echo "RKA1 data"
tail -c +$(($2+1)) result.h5 | head -c "$3"
"""
CLEAN = r"""
[ -d "$1/started" ] && rm -rf -- "$1"
exit 0
"""
# $1 root, $2 name in the cache -> have <path> | part <bytes>
CACHED = LIB + r"""
d=$(expand "$1")/cache
umask 077
mkdir -p "$d" && cd "$d" || exit 73
if [ -f "$2" ]; then echo "RKA1 have $(pwd)/$2"; else echo "RKA1 part $(size "$2.part")"; fi
"""
# $1 root, $2 name, $3 bytes, $4 sha256; stdin: the bytes after the ones already in <name>.part
RECEIVE = LIB + r"""
cd "$(expand "$1")/cache" || exit 73
cat >> "$2.part"
[ "$(size "$2.part")" -ge "$3" ] || exit 75
if [ "$(sha "$2.part")" = "$4" ]; then mv "$2.part" "$2"; echo "RKA1 have $(pwd)/$2"
else rm -f "$2.part"; echo "RKA1 bad"; fi
"""
# $1 path -> size of an existing file
STAT = LIB + r"""
f=$(expand "$1")
if [ -f "$f" ] && [ -r "$f" ]; then echo "RKA1 $(size "$f") $f"; else echo "RKA1 none"; fi
"""
# $1 root, $2 solver
PROBE = LIB + r"""
echo "RKA1 probe"
echo "hostname=$(hostname 2>/dev/null || uname -n)"
echo "os=$(uname -srm)"
echo "cpu_count=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
awk '/^MemTotal:/{print "memory_total_kb=" $2} /^MemAvailable:/{print "memory_available_kb=" $2}' /proc/meminfo 2>/dev/null
r=$(expand "$1"); while [ ! -d "$r" ] && [ "$r" != "$(dirname "$r")" ]; do r=$(dirname "$r"); done
df -Pk "$r" 2>/dev/null | awk 'NR==2{print "disk_free_kb=" $4}'
command -v "$(expand "$2")" >/dev/null 2>&1 && echo "solver=1"
command -v nvidia-smi >/dev/null 2>&1 && \
  nvidia-smi --query-gpu=memory.total,memory.used,name --format=csv,noheader,nounits 2>/dev/null | sed 's/^/gpu=/'
exit 0
"""


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _reason(err: str) -> str:
    """ssh's own message -> a text for the UI (host and user names stay in the server log)."""
    low = err.lower()
    if "host key" in low:
        return "Sunucu anahtarı doğrulanmadı: bu bilgisayarın terminalinden bir kez ssh ile bağlanıp anahtarı onaylayın"
    if "permission denied" in low or "authentication" in low:
        return "SSH girişi reddedildi: anahtar ssh-agent'ta ya da ~/.ssh/config'de tanımlı olmalı"
    return "Hedefe SSH ile ulaşılamadı"


class SshTarget(Target):
    kind = "ssh"
    detached = True
    repeatable = True

    def __init__(self, spec: dict[str, Any]):
        """``spec``: one entry of the targets file (docs/HESAP_HEDEFLERI.md); ValueError when it is not valid."""
        unknown = set(spec) - KEYS
        if unknown:
            raise ValueError(f"bilinmeyen alan: {', '.join(sorted(map(str, unknown)))}")

        def text(key: str, default: Any = None, regex: Optional[re.Pattern[str]] = None) -> Any:
            v = spec.get(key, default)
            if v is None:
                return None
            if not isinstance(v, str) or not v or any(ord(c) < 32 for c in v) or regex and not regex.match(v):
                raise ValueError(f"'{key}' geçersiz")
            return v

        def number(key: str, default: float, lo: float, hi: float) -> float:
            v = spec.get(key, default)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ValueError(f"'{key}' {lo:g} ile {hi:g} arasında bir sayı olmalı")
            return v

        def absolute(p: Any) -> bool:
            return isinstance(p, str) and p.startswith(("/", "~/")) and not any(ord(c) < 32 for c in p)

        self.id = text("id", "", ID_RE)
        self.host = text("host", "", HOST_RE)
        self.user = text("user", None, USER_RE)
        self.port = int(number("port", 0, 0, 65535))
        self.label = (text("label") or self.id)[:80]
        self.root = text("root", "~/rka_jobs").rstrip("/")
        if not absolute(self.root):
            raise ValueError("'root' / ya da ~/ ile başlamalı")
        solver = spec.get("solver", "rka_solve")
        self.solver: list[str] = [solver] if isinstance(solver, str) else solver     # a list: e.g. a container command
        if not isinstance(self.solver, list) or not self.solver or not all(
                isinstance(x, str) and x and "\0" not in x for x in self.solver):
            raise ValueError("'solver' bir yol ya da komut listesi olmalı")
        self.threads = int(number("threads", 0, 0, 4096))
        self.max_jobs = int(number("max_jobs", 1, 1, 64))
        self.poll_s = float(number("poll_s", 3.0, 0.05, 600))
        self.max_upload = int(number("max_upload_mb", 2048, 0, 1e9) * 2 ** 20)
        paths = spec.get("paths") or []
        if not isinstance(paths, list) or not all(
                isinstance(p, dict) and isinstance(p.get("local"), str) and Path(p["local"]).expanduser().is_absolute()
                and absolute(p.get("target")) for p in paths):
            raise ValueError("'paths' {\"local\": ..., \"target\": ...} listesi olmalı (mutlak yollar)")
        self.paths = [(Path(p["local"]).expanduser().resolve(), p["target"].rstrip("/")) for p in paths]
        self.probe_timeout_s = 20.0
        self._closed = threading.Event()
        self._calls: set[subprocess.Popen] = set()            # running ssh programs
        self._put_lock = threading.Lock()
        self._digests: dict[tuple[str, int, int], str] = {}

    # ---------------------------------------------------------------------------------------------- ssh
    def command(self, script: str, *args: Any) -> list[str]:
        remote = " ".join(["exec", "sh", "-c", shlex.quote(script), "rka", *(shlex.quote(str(a)) for a in args)])
        cmd = [os.environ.get("RKA_SSH") or "ssh", *OPTIONS]
        if self.port:
            cmd += ["-p", str(self.port)]
        if self.user:
            cmd += ["-l", self.user]
        return cmd + ["--", self.host, remote]

    def _run(self, script: str, *args: Any, stdin: Optional[IO[bytes]] = None, timeout: float = 60.0,
             cancel: Optional[threading.Event] = None, partial: bool = False,
             answer: bool = True) -> tuple[list[str], bytes]:
        """One ssh call -> (words of the answer line, bytes after it). ``partial``: a cut call returns what arrived."""
        try:
            proc = procs.spawn(self.command(script, *args), stdin=stdin if stdin is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            log.warning("hedef %s: ssh başlatılamadı: %s", self.id, exc)
            raise TargetUnreachable("ssh programı bulunamadı") from exc
        self._calls.add(proc)
        t_end = time.monotonic() + timeout
        why = None
        while True:
            try:
                out, err = proc.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if self._closed.is_set() or cancel is not None and cancel.is_set():
                    why = "Yarıda bırakıldı"
                elif time.monotonic() > t_end:
                    why = "Hedef zamanında yanıt vermedi"
                if why:
                    proc.kill()
                    out, err = proc.communicate()
                    break
        self._calls.discard(proc)
        rc = proc.returncode
        text = err.decode("utf-8", errors="replace").strip()
        i = 0 if out.startswith(MARK) else out.find(b"\n" + MARK) + 1
        found = out.startswith(MARK, i) and out.find(b"\n", i) >= 0
        head, data = out[i:].split(b"\n", 1) if found else (b"", b"")
        words = head.decode("utf-8", errors="surrogateescape").split(" ")[1:]
        cut = why is not None or rc < 0 or rc in (255, CUT)
        if cut and not (partial and found and data):
            if text:
                log.warning("hedef %s: %s", self.id, text[-500:])
            raise TargetUnreachable(why or _reason(text))
        if not cut and rc != 0:
            raise TargetError(f"Hedefte komut başarısız ({rc}): {text.splitlines()[-1][:200] if text else ''}")
        if answer and not words:
            log.warning("hedef %s: beklenmeyen yanıt: %r", self.id, out[-300:])
            raise TargetError("Hedeften beklenmeyen bir yanıt geldi")
        return words, data

    def close(self) -> None:
        self._closed.set()
        for proc in list(self._calls):              # their threads may not get another turn before the server exits
            proc.kill()

    # ---------------------------------------------------------------------------------------------- hardware
    def probe(self) -> dict[str, Any]:
        _, data = self._run(PROBE, self.root, self.solver[0], timeout=self.probe_timeout_s)
        kv: dict[str, str] = {}
        gpus = []

        def mib(x: str) -> Optional[int]:
            return int(x) * 2 ** 20 if x.strip().isdigit() else None
        for line in data.decode("utf-8", errors="replace").splitlines():
            k, _, v = line.partition("=")
            if k == "gpu" and v.count(",") >= 2:
                total, used, name = v.split(",", 2)
                gpus.append({"name": name.strip()[:100], "memory_total_bytes": mib(total.strip()),
                             "memory_used_bytes": mib(used.strip())})
            elif v:
                kv[k] = v.strip()[:200]

        def num(key: str, factor: int = 1) -> Optional[int]:
            return int(kv[key]) * factor if kv.get(key, "").isdigit() else None
        return {"hostname": kv.get("hostname"), "os": kv.get("os"), "cpu_count": num("cpu_count"),
                "memory_total_bytes": num("memory_total_kb", 1024),
                "memory_available_bytes": num("memory_available_kb", 1024),
                "disk_free_bytes": num("disk_free_kb", 1024), "gpus": gpus, "solver": kv.get("solver") == "1"}

    # ---------------------------------------------------------------------------------------------- input files
    def _digest(self, path: Path) -> str:
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        if key not in self._digests:
            self._digests[key] = file_digest(path)
        return self._digests[key]

    def _stat(self, name: str) -> list[str]:
        """[size, path...] of a file on the target, or ["none"]."""
        if any(ord(c) < 32 for c in name):                   # the answer is one line
            return ["none"]
        return self._run(STAT, name)[0]

    def place(self, name: str, cancel: Optional[threading.Event] = None) -> str:
        """Path on the target of an input file: ``target:/abs/path`` (already there), a file under one of ``paths``
        (same size on both sides), else a copy in the content-addressed cache."""
        if name.startswith("target:"):
            words = self._stat(name[len("target:"):])
            if words[0] == "none":
                raise TargetError("Dosya hedefte bulunamadı")
            return " ".join(words[1:])
        path = Path(name).resolve()
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise TargetError(f"Girdi dosyası okunamadı: {exc.strerror}") from exc
        for local, remote in self.paths:
            if path.is_relative_to(local):
                words = self._stat(f"{remote}/{path.relative_to(local).as_posix()}")
                if words[0] == str(size):
                    return " ".join(words[1:])
                log.warning("hedef %s: %s orada yok ya da boyutu farklı", self.id, path.name)
        if size > self.max_upload:
            raise TargetError(f"Dosya kopyalanmak için çok büyük ({size / 2**30:.1f} GiB); hedefe elle koyup 'paths' ile "
                              "tanımlayın")
        digest = self._digest(path)
        cached = digest + (path.suffix.lower() if EXT_RE.match(path.suffix) else "")
        with self._put_lock:
            for _ in range(2):
                words, _ = self._run(CACHED, self.root, cached, cancel=cancel)
                if words[0] == "part":
                    with open(path, "rb", buffering=0) as fh:
                        fh.seek(min(int(words[1]), size))
                        words, _ = self._run(RECEIVE, self.root, cached, size, digest, stdin=fh, cancel=cancel,
                                             timeout=120 + size / 20_000)
                if words[0] == "have":
                    return " ".join(words[1:])
        raise TargetError("Dosya hedefe bozuk ulaştı")

    # ---------------------------------------------------------------------------------------------- jobs
    def submit(self, spec: JobSpec) -> Handle:
        if spec.kind != "solve":
            raise TargetError("Bu hedefte yalnızca çözüm çalıştırılabilir")
        raw = (spec.dir / "job.json").read_bytes()
        name = f"{re.sub(r'[^A-Za-z0-9_-]', '_', spec.id)[:64]}-{hashlib.sha256(raw).hexdigest()[:10]}"
        job = json.loads(raw)
        for section, key in INPUT_FILES:
            sec = job.get(section)
            if isinstance(sec, dict) and sec.get(key):
                sec[key] = self.place(str(sec[key]), spec.cancel)
        body = json.dumps(job, ensure_ascii=False).encode()
        with tempfile.TemporaryFile() as fh:
            fh.write(body)
            fh.seek(0)
            try:
                words, _ = self._run(START, self.root, name, len(body), RUN, spec.threads, *self.solver, stdin=fh)
            except TargetUnreachable as exc:
                exc.maybe_started = True
                raise
        if words[0] != "ok":
            raise TargetError("İş hedefte başlatılamadı")
        logging.getLogger("rka.audit").info("sent_to_target", extra={"audit": {"object": spec.id, "target": self.id}})
        return {"id": spec.id, "name": name, "remote": " ".join(words[1:]), "dir": str(spec.dir)}

    def attach(self, handle: Handle) -> bool:
        return self._folder(handle) is not None

    @staticmethod
    def _folder(handle: Handle) -> Optional[str]:
        """The job folder on the target; None when the handle does not name one."""
        remote, name = handle.get("remote"), handle.get("name")
        ok = isinstance(remote, str) and isinstance(name, str) and remote.startswith("/") \
            and PurePosixPath(remote).parts[-2:] == ("jobs", name)
        return remote if ok else None

    def poll(self, handle: Handle) -> JobState:
        files = [Path(handle["dir"]) / n for n in (SOLVER_OUT, SOLVER_LOG)]
        while True:
            have = [f.stat().st_size if f.exists() else 0 for f in files]
            words, data = self._run(STATE, self._folder(handle), *have, TAIL_MAX, timeout=120)
            state, code, *n = words[0], *map(int, words[1:4])
            if len(data) != sum(n):
                raise TargetUnreachable("Hedeften eksik yanıt geldi")
            for f, part in zip(files, (data[:n[0]], data[n[0]:])):
                if part:
                    with open(f, "ab") as fh:
                        fh.write(part)
            if state == "run":
                return JobState(True)
            if not data:                                     # ended and everything it wrote is here
                break
        if state == "exit":
            return JobState(False, code)
        return JobState(False, message="Hedefteki iş klasörü bulunamadı" if state == "gone" else
                        "İş hedefte yarıda kesildi (makine yeniden başlamış ya da bellek yetmemiş olabilir)")

    def stop(self, handle: Handle, force: bool = False) -> None:
        self._run(STOP, self._folder(handle), "KILL" if force else "TERM", answer=False)

    def fetch(self, handle: Handle, cancel: Optional[threading.Event] = None) -> None:
        dest = Path(handle["dir"]) / "result.h5"
        part = dest.with_name(dest.name + ".part")
        for _ in range(2):
            words, _ = self._run(RESULT, self._folder(handle), timeout=3600, cancel=cancel)
            if words[0] == "none":
                return
            size, digest = int(words[0]), words[1]
            while (have := part.stat().st_size if part.exists() else 0) < size:
                n = min(CHUNK, size - have)
                _, data = self._run(READ, self._folder(handle), have, n, timeout=60 + n / 20_000, cancel=cancel,
                                    partial=True)
                if not data:
                    raise TargetUnreachable("Hedeften eksik yanıt geldi")
                with open(part, "ab") as fh:
                    fh.write(data)
            if have == size and file_digest(part) == digest:
                try:
                    check_untrusted_h5(part)
                except OSError as exc:
                    part.unlink()
                    raise TargetError("Hedeften gelen sonuç dosyası okunamadı ya da reddedildi") from exc
                part.replace(dest)
                return
            part.unlink()
        raise TargetError("Sonuç dosyası hedeften bozuk ulaştı")

    def cleanup(self, handle: Handle) -> None:
        if self._folder(handle):
            self._run(CLEAN, self._folder(handle), answer=False)
