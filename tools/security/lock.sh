#!/usr/bin/env bash
# Rewrites the hash-locked requirement files from the declared ranges (needs uv; run from anywhere).
#   tools/security/lock.sh            keep the locked versions where the ranges still allow them
#   tools/security/lock.sh --upgrade  take the newest versions; then run the tests
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 - "$tmp" <<'PY'
import sys, tomllib
out = sys.argv[1]
def lines(path):
    return [s for s in (x.split("#")[0].strip() for x in open(path, encoding="utf-8")) if s]
def project(folder):
    return tomllib.load(open(f"{folder}/pyproject.toml", "rb"))["project"]["dependencies"]
app = [r for r in lines("backend/requirements.txt") if not r.startswith(("pytest", "httpx"))] + project("python")
train = app + project("surrogate")
window = [r for r in train if not r.startswith("gmsh")] + lines("desktop/packaging/components.txt")
for name, reqs in (("app", app), ("train", train), ("window", window), ("gmsh", [r for r in app if r.startswith("gmsh")])):
    open(f"{out}/{name}.in", "w").write("\n".join(reqs) + "\n")
open(f"{out}/audit.in", "w").write("pip-audit>=2.9,<3\n")      # .github/workflows/security.yml
# an impossible marker takes a package, and what only it needs, out of the resolution
open(f"{out}/no-torch.txt", "w").write("torch ; sys_platform == 'never'\n")
open(f"{out}/no-torch-gmsh.txt", "w").write("torch ; sys_platform == 'never'\ngmsh ; sys_platform == 'never'\n")
PY

lock() {    # lock <name> <file> <first comment line> <uv options...>
  local name=$1 file=$2 title=$3; shift 3
  [ ! -f "$file" ] || cp "$file" "$tmp/$name.txt"            # uv keeps the versions it finds in the output file
  uv pip compile "$tmp/$name.in" --generate-hashes --no-header --no-annotate --quiet -o "$tmp/$name.txt" "$@" $UPGRADE
  python3 - "$tmp/$name.txt" "$file" "$title" <<'PY'
import re, sys
blocks = re.split(r"(?m)^(?=\S)", open(sys.argv[1], encoding="utf-8").read())
keep = [b for b in blocks if b.strip() and not b.startswith("#") and "sys_platform == 'never'" not in b]
head = (f"# {sys.argv[3]}\n# Exact versions with the SHA-256 of every file; install with: pip install --require-hashes --no-deps "
        "-r <this file>\n# Written by tools/security/lock.sh (do not edit by hand).\n")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(head + "".join(keep))
PY
  echo "$file"
}
UPGRADE=${1:-}
lock audit tools/security/audit.lock "pip-audit of the security workflow." --universal --python-version 3.12
lock app backend/requirements.lock "Backend without the training tab (container built without PyTorch)." \
  --universal --python-version 3.12
lock train backend/requirements-train.lock "Backend and surrogate; PyTorch and what only it needs are installed before." \
  --universal --python-version 3.12 --override "$tmp/no-torch.txt"
lock window desktop/packaging/windows.lock "Windows installer (Python 3.13), without PyTorch (installed before) and gmsh." \
  --python-platform windows --python-version 3.13 --override "$tmp/no-torch-gmsh.txt"
lock gmsh desktop/crest_desktop/gmsh.lock "gmsh, downloaded by the user's computer (GPL: not part of the installer)." \
  --python-platform windows --python-version 3.13 --no-deps
