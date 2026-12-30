"""Parts that are downloaded on the user's computer: ``python -m crest_desktop.components gmsh|cuda|check``.

gmsh is published under the GPL and is therefore not part of our installer; PyTorch with CUDA is several GB and only
useful with an NVIDIA card."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

GMSH_LOCK = Path(__file__).with_name("gmsh.lock")   # the version of backend/requirements.txt, with the file hashes
TORCH = "2.15.0"
CUDA = "cu132"


def pip(*args: str) -> int:
    return subprocess.call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", *args])


def main() -> int:
    for what in sys.argv[1:] or ["check"]:
        if what == "gmsh":
            code = pip("--require-hashes", "--no-deps", "-r", str(GMSH_LOCK))
        elif what == "cuda":
            # torch from its own index only, then what it needs from PyPI
            wheel = f"torch=={TORCH}+{CUDA}"
            code = pip("--upgrade", "--no-deps", wheel, "--index-url", f"https://download.pytorch.org/whl/{CUDA}") or pip(wheel)
        elif what == "check":
            code = subprocess.call([sys.executable, "-c", "import gmsh, torch; print('gmsh', gmsh.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available())"])
        else:
            print("gmsh | cuda | check", file=sys.stderr)
            return 2
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
