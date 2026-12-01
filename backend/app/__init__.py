"""RKA backend application package.

Keep this module light: it is also imported by the geometry worker subprocess.
"""
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"

# Make ``rka_py`` importable when it is not pip-installed (editable or otherwise).
if importlib.util.find_spec("rka_py") is None and str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

__version__ = "0.1.0"
