"""Solver binary: instruction set of the build, the test run on this machine, the notebook's Drive cache."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from backend.app.settings import MOCK_SOLVER, _test_sphere, check_solver
from backend.tests.conftest import ROOT

GOOD = f'#!/bin/sh\nexec "{sys.executable}" "{MOCK_SOLVER}" "$@"\n'
OTHER_CPU = "#!/bin/sh\nkill -ILL $$\n"


def script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def test_check_sphere_is_a_closed_outward_mesh():
    v, f = [], []
    for line in _test_sphere(3).splitlines():
        kind, *x = line.split()
        (v if kind == "v" else f).append([float(t) if kind == "v" else int(t) - 1 for t in x])
    assert len(f) == 72 and len(v) == 38
    edges = [(t[i], t[(i + 1) % 3]) for t in f for i in range(3)]
    assert len(set(edges)) == len(edges) and all((b, a) in set(edges) for a, b in edges)
    for a, b, c in ([v[i] for i in t] for t in f):
        p, q = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
        n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
        assert sum(n[i] * (a[i] + b[i] + c[i]) for i in range(3)) > 0


def test_check_solver(tmp_path):
    assert check_solver(script(tmp_path / "good", GOOD)) is None
    assert "başka bir işlemci" in check_solver(script(tmp_path / "ill", OTHER_CPU))
    msg = check_solver(script(tmp_path / "lib", "#!/bin/sh\necho 'libhdf5.so: cannot open' >&2\nexit 127\n"))
    assert "127" in msg and "libhdf5.so" in msg
    assert "çalıştırılamadı" in check_solver(tmp_path / "missing")
    assert check_solver(script(tmp_path / "damaged", "\x7fELF garbage")) is not None
    assert "bitmedi" in check_solver(script(tmp_path / "slow", "#!/bin/sh\nexec sleep 5\n"), timeout=0.3)
    assert check_solver(script(tmp_path / "silent", "#!/bin/sh\nexit 0\n")) is not None      # no result file


@pytest.mark.real_solver
def test_check_real_solver():
    from backend.app.settings import find_solver
    assert check_solver(find_solver()) is None


def notebook_section(name: str, start: str, end: str) -> str:
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    code = next(s for s in ("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code") if start in s)
    return code[code.index(start):code.index(end)]


def test_notebook_solver_cache(tmp_path, monkeypatch):
    """Built once, reused after a test run; a cached binary of another CPU type is rebuilt, never used."""
    code = notebook_section("rka_sunum.ipynb", "# 4) çözücü", "# 5) arayüz")
    monkeypatch.delenv("RKA_SOLVER_PATH", raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    for d in ("backend", "python"):
        (root / d).symlink_to(ROOT / d)
    log: list[str] = []
    built = [GOOD]

    def sh(cmd: str, **_: object) -> str:
        log.append(cmd)
        if "--build" in cmd:
            script(root / "build/colab/apps/rka_solve/rka_solve", built[0])
        return ""

    def run() -> str:
        log.clear()
        ns = {"os": os, "sys": sys, "shutil": shutil, "subprocess": subprocess, "ROOT": str(root), "NPROC": 1,
              "WORK": str(tmp_path / "work"), "CACHE": str(tmp_path / "cache"), "sh": sh, "step": log.append,
              "tree_key": lambda *a: "tree0"}
        exec(code, ns)
        return ns["RKA_SOLVE"]
    (tmp_path / "work").mkdir()
    exe = run()
    configure = next(x for x in log if x.startswith("cmake -S"))
    assert exe == str(tmp_path / "work" / "rka_solve") and check_solver(exe) is None
    (cached,) = (tmp_path / "cache" / "solver").glob("tree0-*/rka_solve")
    level = cached.parent.name.removeprefix("tree0-")
    assert f"-DRKA_ARCH={level}" in configure if level.startswith("x86-64-v") else "-DRKA_NATIVE=ON" in configure
    run()
    assert not any("cmake" in x for x in log)                        # second start: from the cache
    cached.write_text(OTHER_CPU)
    exe = run()
    assert any("başka bir işlemci" in x for x in log) and any("--build" in x for x in log)
    assert check_solver(exe) is None and cached.read_text() == GOOD
    cached.unlink()
    built[0] = OTHER_CPU
    with pytest.raises(RuntimeError, match="çalışmıyor"):
        run()
    assert not cached.exists()                                       # a binary that fails is not cached
    monkeypatch.setenv("RKA_SOLVER_PATH", str(tmp_path / "none"))
    with pytest.raises(RuntimeError, match="kullanılamıyor"):
        run()


def test_notebook_picks_the_level_of_the_cpu(monkeypatch):
    code = notebook_section("rka_sunum.ipynb", "def cpu_target", "RKA_SOLVE = os.environ")
    v3 = "fpu avx2 fma bmi1 bmi2 f16c movbe"

    def target(flags: str, machine: str = "x86_64") -> tuple[str, str]:
        import io
        monkeypatch.setattr("platform.machine", lambda: machine)
        ns = {"os": os, "open": lambda _: io.StringIO(f"processor\t: 0\nflags\t\t: {flags}\n\n")}
        exec(code, ns)
        return ns["cpu_target"]()
    assert target(v3) == ("x86-64-v3", "-DRKA_NATIVE=OFF -DRKA_ARCH=x86-64-v3")
    assert target(v3 + " avx512f")[0] == "x86-64-v3"
    assert target(v3 + " avx512f avx512bw avx512cd avx512dq avx512vl")[0] == "x86-64-v4"
    old, other = target("fpu sse4_2"), target("fpu sse4_2 avx")
    assert old[1] == other[1] == "-DRKA_NATIVE=ON" and old[0] != other[0]
    assert target("asimd", "aarch64")[0].startswith("aarch64-")


def test_notebook_cache_key_depends_on_every_path():
    code = notebook_section("rka_sunum.ipynb", "def tree_key", "# 3) sistem")

    def key(trees: str, *paths: str) -> str:
        ns = {"sh": lambda cmd: trees, "ROOT": "."}
        exec(code, ns)
        return ns["tree_key"](*paths)
    a, b, c = "a" * 40, "b" * 40, "c" * 40
    assert key(a, "frontend") == a[:24]
    assert key(f"{a}\n{b}", "core", "CMakeLists.txt") != key(f"{a}\n{c}", "core", "CMakeLists.txt")


@pytest.mark.skipif(not shutil.which("cmake") or not shutil.which("c++"), reason="needs cmake and a C++ compiler")
def test_cmake_instruction_set(tmp_path):
    def flags(*args: str) -> str:
        d = tmp_path / f"b{len(list(tmp_path.iterdir()))}"
        r = subprocess.run(["cmake", "-S", str(ROOT), "-B", str(d), "-DRKA_BUILD_TESTS=OFF", *args],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            pytest.skip("solver dependencies are missing: " + r.stderr[-200:])
        return re.search(r"RKA instruction set: (.*) \(", r.stdout).group(1)
    if os.uname().machine == "x86_64":
        assert flags() == "-march=x86-64-v3"                         # default: portable
        assert flags("-DRKA_ARCH=x86-64-v2") == "-march=x86-64-v2"
    assert "native" in flags("-DRKA_NATIVE=ON")
    assert flags("-DRKA_X86_64=OFF") == "compiler default"           # what an ARM compiler gets
    assert flags("-DRKA_NATIVE=OFF", "-DCMAKE_CXX_FLAGS=-mcpu=generic -O2" if os.uname().machine != "x86_64"
                 else "-DCMAKE_CXX_FLAGS=-march=x86-64-v2") == "from CMAKE_CXX_FLAGS"
