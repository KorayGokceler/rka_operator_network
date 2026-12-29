"""Stand-ins for other computers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional, Union

from rka_cli.host import GB, Host, Result

CPU_FLAGS = "flags\t\t: fpu sse2 avx avx2 fma avx512f\n"
MEMINFO = f"MemTotal:       {32 * GB // 1024} kB\nMemFree:  1 kB\nMemAvailable:   {24 * GB // 1024} kB\n"
SMI = "0, NVIDIA GeForce RTX 4090, 24564, 23800, 580.95.05, 8.9\n"
Answer = Union[Result, Callable[[list], Result]]


class FakeHost(Host):
    def __init__(self, system: str = "Linux", machine: str = "x86_64", files: Optional[dict[str, str]] = None,
                 programs: Optional[dict[str, Answer]] = None, env: Optional[dict[str, str]] = None, cores: int = 8,
                 mem: tuple = (32 * GB, 24 * GB), avx2: Optional[bool] = True, disk: int = 200 * GB) -> None:
        self.system, self.machine, self.env = system, machine, dict(env or {})
        self.files = {"/proc/cpuinfo": "model name\t: Test CPU\n" + CPU_FLAGS, "/proc/meminfo": MEMINFO,
                      "/etc/os-release": 'PRETTY_NAME="Ubuntu 24.04 LTS"\n'} if system == "Linux" else {}
        self.files.update(files or {})
        self.programs = programs or {}
        self.cores, self.mem, self.avx2, self.disk = cores, mem, avx2, disk
        self.calls: list[list[str]] = []

    def which(self, name: str) -> Optional[str]:
        return name if name in self.programs else None

    def run(self, cmd, timeout: float = 20.0) -> Result:
        self.calls.append(list(cmd))
        a = self.programs.get(cmd[0])
        if a is None:
            return Result(None, err="not found")
        return a(list(cmd)) if callable(a) else a

    def read(self, path: str) -> Optional[str]:
        return self.files.get(path)

    def exists(self, path: str) -> bool:
        return path in self.files

    def listdir(self, path: str) -> list[str]:
        base = path.rstrip("/") + "/"
        return sorted({p[len(base):].split("/")[0] for p in self.files if p.startswith(base)})

    def cpu_count(self) -> int:
        return self.cores

    def affinity(self) -> Optional[int]:
        return self.cores if self.system == "Linux" else None

    def disk_free(self, path: Path) -> Optional[int]:
        return self.disk

    def win_memory(self):
        return self.mem

    def win_cpu_feature(self, number: int) -> Optional[bool]:
        return self.avx2 if number == 40 else False


class FakeDocker:
    """Program "docker": keeps the state of one container and the images."""

    def __init__(self, info: Optional[dict[str, Any]] = None, images: tuple = (), error: str = "") -> None:
        self.info = {"ServerVersion": "29.0", "OSType": "linux", "OperatingSystem": "Ubuntu", "Runtimes": {"runc": {}},
                     "NCPU": 8, "MemTotal": 32 * GB, "SecurityOptions": ["name=seccomp"], **(info or {})}
        self.images, self.error = set(images), error
        self.container: Optional[str] = None
        self.started: list[list[str]] = []

    def __call__(self, cmd: list) -> Result:
        if cmd[1] == "info":
            if self.error:
                return Result(1, json.dumps({"ServerErrors": [self.error]}), "")
            return Result(0, json.dumps(self.info) + "\n")
        if cmd[1:3] == ["image", "inspect"]:
            return Result(0 if cmd[-1] in self.images else 1)
        if cmd[1:3] == ["container", "inspect"]:
            return Result(0, self.container + "\n") if self.container else Result(1)
        if cmd[1] == "run":
            self.started.append(cmd)
            self.container = "running"
        elif cmd[1] == "stop":
            self.container = "exited"
        elif cmd[1] == "rm":
            self.container = None
        return Result(0, "")
