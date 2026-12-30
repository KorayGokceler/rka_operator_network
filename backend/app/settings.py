"""Runtime settings (environment driven)."""
from __future__ import annotations

import itertools
import json
import logging
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import REPO_ROOT

log = logging.getLogger("rka.settings")

MOCK_SOLVER = REPO_ROOT / "backend" / "mock_solver.py"
SOLVER_CANDIDATES = ("build/*/apps/rka_solve/rka_solve", "build/apps/rka_solve/rka_solve")


class SolverMissing(FileNotFoundError):
    """No solver to run a job with; the text is shown to the user."""


def find_solver() -> Optional[Path]:
    """Locate the rka_solve binary: RKA_SOLVER_PATH, else build/**; None -> jobs fail (the mock is an explicit choice)."""
    env = os.environ.get("RKA_SOLVER_PATH")
    if env:
        p = Path(env).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        log.warning("RKA_SOLVER_PATH=%s çalıştırılabilir bir dosya değil; çözüm işleri başlatılamaz", env)
        return None
    for pattern in SOLVER_CANDIDATES:
        for p in sorted(REPO_ROOT.glob(pattern)):
            if p.is_file() and os.access(p, os.X_OK):
                return p.resolve()
    return None


def _test_sphere(n: int = 3) -> str:
    """OBJ text of a unit sphere: an octahedron with every edge split into ``n`` (8 n^2 triangles, closed)."""
    ids: dict[tuple[float, ...], int] = {}
    verts, faces = [], []

    def vid(*p: float) -> int:
        if p not in ids:
            r = sum(x * x for x in p) ** 0.5
            ids[p] = len(ids) + 1
            verts.append("v " + " ".join(f"{x / r:.9f}" for x in p))
        return ids[p]
    for sx, sy, sz in itertools.product((1, -1), repeat=3):
        def at(i: int, j: int) -> int:
            return vid(sx * i, sy * j, sz * (n - i - j))
        for i in range(n):
            for j in range(n - i):
                tris = [(at(i, j), at(i + 1, j), at(i, j + 1))]
                if i + j < n - 1:
                    tris.append((at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)))
                faces += [t if sx * sy * sz > 0 else t[::-1] for t in tris]
    return "\n".join(verts + ["f %d %d %d" % t for t in faces]) + "\n"


def check_solver(path: Path | str, timeout: float = 60.0) -> Optional[str]:
    """Run two tiny jobs (dense MoM and MLFMA); None if ``path`` works on this machine, else the reason.

    Finds a binary built for another CPU (illegal instruction), missing shared libraries and damaged files, which
    ``--version`` alone does not."""
    with tempfile.TemporaryDirectory(prefix="rka_check_") as tmp:
        d = Path(tmp)
        (d / "s.obj").write_text(_test_sphere())
        for method in ("mom", "mlfma"):
            job = {"mesh": {"file": str(d / "s.obj")}, "frequency_hz": 1.5e8, "method": method,
                   "excitation": {"mode": "monostatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta"]}}
            (d / "job.json").write_text(json.dumps(job))
            out = d / f"{method}.h5"
            try:
                r = subprocess.run([str(path), "--config", str(d / "job.json"), "--output", str(out), "--threads", "1"],
                                   capture_output=True, text=True, errors="replace", timeout=timeout)
            except subprocess.TimeoutExpired:
                return f"deneme çözümü {timeout:.0f} s içinde bitmedi"
            except OSError as exc:
                return f"çalıştırılamadı: {exc}"
            if r.returncode == -signal.SIGILL:
                return "bu işlemcide çalışmıyor (başka bir işlemci için derlenmiş)"
            if r.returncode != 0 or not out.is_file():
                tail = (r.stderr.strip() or r.stdout.strip()).splitlines()[-1:] or [""]
                return f"deneme çözümü başarısız ({method}, çıkış kodu {r.returncode}): {tail[0][:300]}"
    return None


def _paths(value: Optional[str]) -> list[Path]:
    """Folders separated by commas or os.pathsep."""
    if not value:
        return []
    parts = [x for chunk in value.split(",") for x in chunk.split(os.pathsep)]
    return [Path(x.strip()).expanduser() for x in parts if x.strip()]


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def private_umask() -> int:
    """New files and folders are for this user only (0600 / 0700); returns the earlier mask. RKA_UMASK (octal) for
    folders that a group shares. No effect on Windows: there the folder's own permissions decide."""
    try:
        mask = int(os.environ.get("RKA_UMASK") or "077", 8)
    except ValueError:
        mask = 0o077
    return os.umask(mask)


def env_token() -> str:
    return os.environ.get("RKA_TUNNEL_TOKEN", "").strip()


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: REPO_ROOT / "backend" / "data")
    solver_path: Optional[Path] = None
    mock_solver: bool = False                   # made-up results without rka_solve (RKA_MOCK_SOLVER=1): development only
    max_jobs: int = 1
    threads: int = 0                            # 0 -> cpu_count // max_jobs
    kill_timeout_s: float = 5.0                 # SIGTERM -> SIGKILL grace period
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    frontend_dist: Optional[Path] = None
    max_upload_bytes: int = 500 * 1024 * 1024
    gen_timeout_s: float = 600.0              # shape generation / mesh inspection worker timeout
    cad_timeout_s: float = 3600.0             # background CAD import / re-mesh worker timeout
    geom_jobs: int = 1                        # concurrent heavy geometry jobs (CAD import / re-mesh)
    dataset_dirs: list[Path] = field(default_factory=list)   # folders the "Veri seti" page lists shards from
    model_dirs: list[Path] = field(default_factory=list)     # folders of trained surrogate runs
    export_dir: Optional[Path] = None         # PNG exports of the UI (Colab: Drive rka/exports); None -> data_dir/exports
    surrogate_device: str = "cpu"
    # access key (tunnel_auth.py): required on every request that is not direct loopback ("" -> no key)
    tunnel_token: str = ""
    require_token: bool = False               # ask for the key on loopback too (servers with several users)
    trust_local_proxy: bool = False           # loopback proxy with its own login (Colab) passes without the key
    allow_no_token: bool = False              # serve other computers without a key
    allowed_hosts: list[str] = field(default_factory=list)   # host names that need no key besides addresses/localhost
    frame_ancestors: str = ""                 # pages that may show the interface in a frame ("" -> none)
    desktop: bool = False                     # started by the desktop application (its window needs 'unsafe-eval')
    version: str = "0.1.0"

    @property
    def solver_kind(self) -> str:
        return "mock" if self.mock_solver else "real" if self.solver_path else "none"

    @property
    def solver_threads(self) -> int:
        if self.threads > 0:
            return self.threads
        return max(1, (os.cpu_count() or 1) // max(1, self.max_jobs))

    def solver_command(self) -> list[str]:
        if self.mock_solver:
            import sys
            return [sys.executable, str(MOCK_SOLVER)]
        if self.solver_path:
            return [str(self.solver_path)]
        env = os.environ.get("RKA_SOLVER_PATH")
        raise SolverMissing((f"RKA_SOLVER_PATH={env} çalıştırılabilir bir dosya değil. " if env
                             else "Çözücü programı (rka_solve) bulunamadı. ")
                            + "Çözücüyü derleyin ya da yolunu RKA_SOLVER_PATH ile verin; yalnız arayüzü denemek için "
                              "sahte sonuç üreten çözücü RKA_MOCK_SOLVER=1 ile açılır.")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        dist = REPO_ROOT / "frontend" / "dist"
        if env.get("RKA_FRONTEND_DIST"):
            dist = Path(env["RKA_FRONTEND_DIST"])
        cors = env.get("RKA_CORS_ORIGINS")
        s = cls(
            data_dir=Path(env.get("RKA_DATA_DIR", REPO_ROOT / "backend" / "data")),
            solver_path=None if env_flag("RKA_MOCK_SOLVER") else find_solver(),
            mock_solver=env_flag("RKA_MOCK_SOLVER"),
            max_jobs=max(1, int(env.get("RKA_MAX_JOBS", "1"))),
            threads=int(env.get("RKA_THREADS", "0")),
            kill_timeout_s=float(env.get("RKA_KILL_TIMEOUT", "5")),
            frontend_dist=dist if dist.is_dir() else None,
            max_upload_bytes=int(float(env.get("RKA_MAX_UPLOAD_MB", "500")) * 1024 * 1024),
            gen_timeout_s=float(env.get("RKA_GEN_TIMEOUT", "600")),
            cad_timeout_s=float(env.get("RKA_CAD_TIMEOUT", "3600")),
            geom_jobs=max(1, int(env.get("RKA_GEOM_JOBS", "1"))),
        )
        s.dataset_dirs = _paths(env.get("RKA_DATASET_DIRS")) or [s.data_dir / "datasets"]
        s.model_dirs = _paths(env.get("RKA_MODEL_DIRS"))
        # PNG exports: RKA_EXPORT_DIR, else next to the first dataset folder (Colab: Drive MyDrive/rka/exports)
        if env.get("RKA_EXPORT_DIR"):
            s.export_dir = Path(env["RKA_EXPORT_DIR"]).expanduser()
        elif _paths(env.get("RKA_DATASET_DIRS")):
            s.export_dir = _paths(env.get("RKA_DATASET_DIRS"))[0] / "exports"
        else:
            s.export_dir = s.data_dir / "exports"
        s.surrogate_device = env.get("RKA_SURROGATE_DEVICE", "cpu")
        s.tunnel_token = env_token()
        s.require_token = env_flag("RKA_REQUIRE_TOKEN")
        s.trust_local_proxy = env_flag("RKA_TRUST_LOCAL_PROXY")
        s.allow_no_token = env_flag("RKA_ALLOW_NO_TOKEN")
        s.allowed_hosts = [h.strip() for h in env.get("RKA_ALLOWED_HOSTS", "").split(",") if h.strip()]
        s.frame_ancestors = env.get("RKA_FRAME_ANCESTORS", "")
        s.desktop = env_flag("RKA_DESKTOP")
        if cors:
            s.cors_origins = [o.strip() for o in cors.split(",") if o.strip()]
        return s
