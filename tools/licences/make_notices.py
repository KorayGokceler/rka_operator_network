#!/usr/bin/env python3
"""Third-party notices: ``python tools/licences/make_notices.py [--check] [--out FILE]``.

Sources: the installed Python distributions behind the product's requirements (run time, with their dependencies),
the production packages of ``frontend/package-lock.json`` (texts from ``frontend/node_modules``), and the hand-kept
``native.json`` (C++ libraries) and ``data.json``.  ``--check`` exits 1 for a licence outside the allow list of
``policy.json`` that is not a listed exception, for a licence that cannot be read, and for a package that is not
installed.  This is an inventory, not legal advice.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_EMAIL = re.compile(r"\s*[<(]?\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b[>)]?")
_TEXT_NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")

# free-text licence names of package metadata
_ALIASES = {
    "mit": "MIT", "mit license": "MIT", "expat": "MIT", "the mit license (mit)": "MIT",
    "apache 2.0": "Apache-2.0", "apache-2.0": "Apache-2.0", "apache software license": "Apache-2.0", "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "bsd": "BSD-3-Clause", "bsd license": "BSD-3-Clause", "bsd-3-clause": "BSD-3-Clause", "new bsd": "BSD-3-Clause",
    "new bsd license": "BSD-3-Clause", "3-clause bsd license": "BSD-3-Clause", "bsd 3-clause": "BSD-3-Clause",
    "isc license (iscl)": "ISC", "isc": "ISC",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0", "mpl-2.0": "MPL-2.0",
    "python software foundation license": "PSF-2.0", "psf-2.0": "PSF-2.0",
    "gplv2+": "GPL-2.0-or-later", "gnu general public license v2 or later (gplv2+)": "GPL-2.0-or-later",
}


def _clean(text: str) -> str:
    """Licence text without e-mail addresses (names and years stay: they are the attribution)."""
    return _EMAIL.sub("", text.replace("\r\n", "\n")).strip()


def licence_of(meta: Any) -> Optional[str]:
    """SPDX-like expression of a distribution's metadata, None if it cannot be told."""
    expr = meta.get("License-Expression")
    if expr:
        return expr.strip()
    text = (meta.get("License") or "").strip()
    if text and "\n" not in text and text.lower() in _ALIASES:
        return _ALIASES[text.lower()]
    classifiers = [c.rsplit("::", 1)[-1].strip().lower() for c in meta.get_all("Classifier", []) if c.startswith("License ::")]
    known = sorted({_ALIASES[c] for c in classifiers if c in _ALIASES})
    if known:
        return " AND ".join(known)
    return text if text and "\n" not in text and len(text) < 80 else None


def allowed(expression: Optional[str], allow: Iterable[str]) -> bool:
    """Every term of an AND expression must be allowed; one alternative of an OR is enough."""
    if not expression:
        return False
    allow = set(allow)
    alternatives = re.split(r"\s+OR\s+", expression.strip().strip("()"))
    return any(all(term.strip().strip("()") in allow for term in re.split(r"\s+AND\s+", alt)) for alt in alternatives)


def _requirement(line: str) -> Optional[tuple[str, set[str]]]:
    line = line.split("#", 1)[0].strip()
    m = re.match(r"^([A-Za-z0-9_.-]+)\s*(?:\[([^\]]*)\])?", line)
    if not m:
        return None
    return m.group(1), {e.strip() for e in (m.group(2) or "").split(",") if e.strip()}


def python_roots(root: Path = ROOT) -> list[tuple[str, set[str]]]:
    """Run-time requirements of the product (test and plot tools are not delivered)."""
    lines: list[str] = []
    req = root / "backend" / "requirements.txt"
    if req.is_file():
        lines += [x for x in req.read_text(encoding="utf-8").splitlines() if not x.startswith(("pytest", "httpx"))]
    for name in ("python", "surrogate"):
        project = root / name / "pyproject.toml"
        if project.is_file():
            p = tomllib.loads(project.read_text(encoding="utf-8"))["project"]
            lines += p.get("dependencies", []) + p.get("optional-dependencies", {}).get("geometry", [])
    return [r for r in map(_requirement, lines) if r]


def _wanted(requirement: str, extras: set[str]) -> bool:
    """Does the marker of a Requires-Dist line apply to this machine and these extras?"""
    if ";" not in requirement:
        return True
    marker = requirement.split(";", 1)[1].strip()
    try:
        from packaging.markers import Marker
        return any(Marker(marker).evaluate({"extra": e}) for e in (extras or {""}))
    except ImportError:  # pragma: no cover - without "packaging" only unconditional and requested-extra lines
        return any(f'extra == "{e}"' in marker or f"extra == '{e}'" in marker for e in extras)


def python_packages(roots: list[tuple[str, set[str]]]) -> list[dict[str, Any]]:
    queue, seen, out = list(roots), {}, {}
    while queue:
        name, extras = queue.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen and extras <= seen[key]:
            continue
        seen[key] = seen.get(key, set()) | extras
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            out[key] = {"name": key, "version": None, "licence": None, "texts": []}
            continue
        texts = []
        for f in sorted(dist.files or [], key=str):
            if f.name.upper().startswith(_TEXT_NAMES) and not f.name.endswith((".py", ".pyc")):
                path = Path(f.locate())
                if path.is_file():
                    texts.append(_clean(path.read_text(encoding="utf-8", errors="replace")))
        out[key] = {"name": key, "version": dist.version, "licence": licence_of(dist.metadata), "texts": texts}
        queue += [r for line in (dist.requires or []) if _wanted(line, seen[key]) and (r := _requirement(line))]
    return [out[k] for k in sorted(out)]


def npm_packages(lock: Path) -> list[dict[str, Any]]:
    if not lock.is_file():
        return []
    out = []
    for where, info in sorted(json.loads(lock.read_text(encoding="utf-8")).get("packages", {}).items()):
        if not where or info.get("dev") or info.get("devOptional"):
            continue
        folder = lock.parent / where
        texts = [_clean(p.read_text(encoding="utf-8", errors="replace"))
                 for p in sorted(folder.glob("*")) if p.is_file() and p.name.upper().startswith(_TEXT_NAMES)] if folder.is_dir() else []
        out.append({"name": where.split("node_modules/")[-1], "version": info.get("version"), "licence": info.get("license"), "texts": texts})
    return out


def collect(root: Path = ROOT, config: Path = HERE, roots: Optional[list] = None) -> dict[str, Any]:
    policy = json.loads((config / "policy.json").read_text(encoding="utf-8"))
    groups = {
        "Python": python_packages(python_roots(root) if roots is None else roots),
        "Web interface (npm)": npm_packages(root / "frontend" / "package-lock.json"),
        "C++ libraries": [], "Data": [],
    }
    for group, file in (("C++ libraries", "native.json"), ("Data", "data.json")):
        for e in json.loads((config / file).read_text(encoding="utf-8")) if (config / file).is_file() else []:
            texts = [_clean((config / e["text"]).read_text(encoding="utf-8", errors="replace"))] if e.get("text") else []
            extra = [f"{k}: {e[k]}" for k in ("use", "attribution", "url", "note") if e.get(k)]
            groups[group].append({"name": e["name"], "version": e.get("version"), "licence": e.get("licence"), "texts": texts, "extra": extra})
    findings, excepted = [], []
    for group, items in groups.items():
        for p in items:
            override = policy.get("overrides", {}).get(f"{p['name']}@{p['version']}")
            if override:
                p["licence"] = override["licence"]
                p.setdefault("extra", []).append(f"licence set by hand: {override['evidence']}")
            if allowed(p["licence"], policy["allow"]):
                continue
            exception = next((v for k, v in policy.get("exceptions", {}).items() if fnmatch.fnmatchcase(p["name"], k)), None) \
                if p["version"] is not None or group != "Python" else None
            row = {"group": group, "name": p["name"], "version": p["version"], "licence": p["licence"]}
            if exception:
                excepted.append(dict(row, **exception))
            else:
                findings.append(dict(row, problem="not installed: licence not read" if p["version"] is None and group == "Python"
                                     else "no licence information" if not p["licence"] else "not on the allow list"))
    return {"groups": groups, "findings": findings, "exceptions": excepted}


def render(data: dict[str, Any]) -> str:
    out = ["# Third-party notices", "",
           "Written by `tools/licences/make_notices.py`; do not edit. An inventory of the components the product uses and "
           "their licence texts, not legal advice. E-mail addresses are left out of the texts.", "",
           "## Listed exceptions (outside the allow list)", ""]
    out += [f"- **{e['name']}** ({e['licence'] or 'licence not stated'}) — {e['reason']}. Owner: {e['owner']}." for e in data["exceptions"]] or ["- none"]
    out += ["", "## Open findings", ""]
    out += [f"- {f['name']} {f['version'] or ''}: {f['problem']} ({f['licence'] or 'unknown'})" for f in data["findings"]] or ["- none"]
    texts: dict[str, int] = {}
    for group, items in data["groups"].items():
        out += ["", f"## {group}", "", "| Component | Version | Licence | Text |", "|---|---|---|---|"]
        for p in items:
            refs = []
            for t in p["texts"]:
                refs.append(f"[{texts.setdefault(t, len(texts) + 1)}](#text-{texts[t]})")
            out.append(f"| {p['name']} | {p['version'] or '—'} | {p['licence'] or 'unknown'} | {' '.join(refs) or '—'} |")
        notes = [(p["name"], p["extra"]) for p in items if p.get("extra")]
        for name, extra in notes:
            out += ["", f"**{name}**", ""] + [f"- {x}" for x in extra]
    out += ["", "## Licence texts"]
    for text, n in texts.items():
        fence = "~~~~"
        out += ["", f'<a id="text-{n}"></a>', f"### Text {n}", "", fence, text.replace(fence, "~~~"), fence]
    return "\n".join(out) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "THIRD_PARTY_NOTICES.md"))
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 on open findings")
    args = ap.parse_args(argv)
    data = collect()
    for f in data["findings"]:
        print(f"{f['group']}: {f['name']} {f['version'] or ''} - {f['problem']} ({f['licence'] or 'unknown'})", file=sys.stderr)
    if args.check:
        return 1 if data["findings"] else 0
    Path(args.out).write_text(render(data), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
