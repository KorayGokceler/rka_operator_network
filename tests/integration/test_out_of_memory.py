"""Out of memory at any point, also inside a parallel region: one `error` event, exit code 1, no partial file."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

resource = pytest.importorskip("resource")  # address space limits: not on Windows
MESH = Path(__file__).resolve().parents[2] / "core" / "geometry" / "tests" / "data" / "sphere_v22.msh"

# An address space limit reaches the inside of a parallel loop only in a narrow window that depends on the machine.
# This allocator hits it every time: larger blocks are refused while an OpenMP region is running.
FAIL_IN_PARALLEL = """
#include <omp.h>
#include <stddef.h>
extern void* __libc_malloc(size_t);
void* malloc(size_t n) { return n > 4096 && omp_get_level() > 0 ? NULL : __libc_malloc(n); }
"""


def assert_clean_failure(p: subprocess.CompletedProcess, out: Path, context: str) -> list:
    events = [json.loads(line) for line in p.stdout.splitlines()]
    assert p.returncode == 1, context
    assert [e["event"] for e in events].count("error") == 1, context
    assert not out.exists() and not out.with_name(out.name + ".tmp").exists(), context
    return events


@pytest.mark.parametrize("threads", [1, 4])
def test_allocation_failure_inside_parallel_region(solver_bin, tmp_path, threads):
    cc = shutil.which("gcc")
    if cc is None or "gnu" not in subprocess.run([cc, "-dumpmachine"], capture_output=True, text=True).stdout:
        pytest.skip("needs gcc and glibc")
    (tmp_path / "fail.c").write_text(FAIL_IN_PARALLEL)
    shim = tmp_path / "fail.so"
    subprocess.run([cc, "-shared", "-fPIC", "-fopenmp", "-o", str(shim), str(tmp_path / "fail.c")], check=True)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"mesh": {"file": str(MESH)}, "frequency_hz": 1.5e8, "method": "mom",
                               "excitation": {"theta_deg": 0}}))
    out = tmp_path / "result.h5"
    p = subprocess.run([str(solver_bin), "--config", str(job), "--output", str(out), "--threads", str(threads)],
                       capture_output=True, text=True, timeout=120, check=False, env={"LD_PRELOAD": str(shim)})
    events = assert_clean_failure(p, out, f"rc={p.returncode} stderr={p.stderr[-600:]}")
    assert events[-1]["message"] == "Bellek yetersiz (std::bad_alloc)"
    assert any(e.get("stage") == "fill" for e in events), events


def test_memory_limit_is_reported_cleanly(solver_bin, tmp_path):
    pytest.importorskip("gmsh")
    from rka_py.geometry import generate

    # sphere r = 0.15 m, lambda/30 at 1 GHz (N ~ 9700): a few hundred MB, much of it allocated inside parallel loops
    mesh = tmp_path / "sphere.msh"
    generate("sphere", {"radius": 0.15}, 299_792_458.0 / 1e9 / 30, str(mesh))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"mesh": {"file": str(mesh)}, "frequency_hz": 1e9, "method": "mlfma",
                               "excitation": {"theta_deg": 0}}))
    out = tmp_path / "result.h5"
    failed_in_fill = 0
    limit = 150 * 2**20
    while limit < 8 * 2**30:
        # one thread: with several, the OpenMP runtime itself ends the process if it cannot start them
        p = subprocess.run([str(solver_bin), "--config", str(job), "--output", str(out), "--threads", "1"],
                           capture_output=True, text=True, timeout=600, check=False,
                           preexec_fn=lambda n=limit: resource.setrlimit(resource.RLIMIT_AS, (n, n)))
        if p.returncode == 0:
            break
        if p.stdout:  # below a few hundred MB the loader may fail before main() runs
            events = assert_clean_failure(p, out, f"limit {limit >> 20} MB: rc={p.returncode} stderr={p.stderr[-600:]}")
            failed_in_fill += any(e.get("stage") == "fill" for e in events)
        limit = int(limit * 1.3)
    else:
        pytest.fail("the job did not succeed with any limit")
    assert failed_in_fill, "no limit made the solver fail during the fill"
