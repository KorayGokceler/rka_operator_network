#!/usr/bin/env python3
"""Test report (STR) from the results that tools/run_tests.py wrote.

    python tools/release/make_str.py test-results [more result folders] --out STR.md

Every figure comes from the result files: <suite>.json (version, commit, machine, date) and <suite>.xml (JUnit). The
report says, per requirement of docs/muhendislik/requirements.csv, whether its tests passed, failed or did not run.
Exit code 1 if a test failed or a result folder holds no result. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_trace  # noqa: E402

SUITE_DIRS = {"backend": "backend/tests/", "backend-real": "backend/tests/", "python": "python/tests/",
              "surrogate": "surrogate/tests/", "rka": "tools/rka/tests/", "desktop": "desktop/tests/",
              "release": "tools/release/tests/", "integration": "tests/integration/", "frontend": "frontend/",
              "cpp": ""}
PASS, FAIL, SKIP = "geçti", "kaldı", "atlandı"


def load(dirs: list[Path]) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str, str]]]:
    """(suite records, cases as (suite, classname, name, outcome, reason))."""
    suites, cases = [], []
    for d in dirs:
        for j in sorted(Path(d).rglob("*.json")):
            rec = json.loads(j.read_text(encoding="utf-8"))
            if not isinstance(rec, dict) or "suite" not in rec:
                continue
            suites.append(rec)
            xml = j.with_suffix(".xml")
            if rec.get("status") == "not run" or not xml.is_file():
                continue
            for case in ET.parse(xml).getroot().iter("testcase"):
                skip = case.find("skipped")
                if case.find("failure") is not None or case.find("error") is not None or case.get("status") == "fail":
                    outcome, reason = FAIL, ""
                elif skip is not None or case.get("status") in ("notrun", "disabled"):
                    text = (skip.get("message") or skip.text or "") if skip is not None else ""
                    outcome, reason = SKIP, " ".join(text.split()) or "neden belirtilmemiş"
                else:
                    outcome, reason = PASS, ""
                cases.append((rec["suite"], case.get("classname") or "", case.get("name") or "", outcome, reason))
    suites.sort(key=lambda r: (r["suite"], r.get("date_utc", "")))
    return suites, cases


def matches(ref: str, case: tuple[str, str, str, str, str]) -> bool:
    suite, classname, name = case[:3]
    if ref.startswith("gtest:"):
        want = ref[6:]
        if suite != "cpp":
            return False
        return name.startswith(want[:-1]) if want.endswith(".*") else name == want
    path, _, title = ref.partition("::")
    folder = SUITE_DIRS.get(suite)
    if not folder or not (path + "/").startswith(folder):
        return False
    if suite == "frontend":
        return path == "frontend/" + classname and (not title or name == title or name.endswith("> " + title))
    if not path.endswith(".py"):
        return path.rstrip("/") + "/" == folder           # a whole test folder
    # pytest names a module from its rootdir: "backend.tests.test_api", or "tests.test_ship" in python/
    parts = classname.split(".")
    while parts and parts[-1][:1].isupper():              # a test class
        parts.pop()
    cls, module = ".".join(parts), path[:-3].replace("/", ".")
    inside = bool(cls) and (module == cls or module.endswith("." + cls))
    return inside and (not title or name == title or name.startswith(title + "["))


def verdict(row: dict[str, str], cases: list[tuple[str, str, str, str, str]]) -> str:
    tests, documents, ci = [], [], []
    for ref in check_trace.refs(row["test"]):
        if ref.startswith("ci:"):
            ci.append(ref)
        elif ref.startswith("gtest:") or "::" in ref or "/tests" in ref or ".test." in ref:
            tests.append(ref)
        else:
            documents.append(ref)
    outcomes: list[str] = []
    missing = False
    for ref in tests:
        found = [c[3] for c in cases if matches(ref, c)]
        missing |= not found
        outcomes += found
    if FAIL in outcomes:
        return "KALDI"
    if tests:
        if not outcomes or set(outcomes) == {SKIP}:
            return "koşulmadı"
        return "eksik" if missing or SKIP in outcomes else "geçti"
    if ci:
        return "koşulmadı (CI adımı)"
    return "belge kanıtı" if documents else "test yok"


def report(suites: list[dict[str, Any]], cases: list[tuple[str, str, str, str, str]],
           rows: list[dict[str, str]]) -> str:
    versions = sorted({s.get("version", "?") for s in suites})
    commits = sorted({s.get("commit", "?") + (" (kaydedilmemiş değişikliklerle)" if s.get("dirty") else "")
                      for s in suites})
    out = ["# Yazılım test raporu (STR)", "",
           "| Doküman kodu | STR |", "|---|---|", f"| Ürün sürümü | {', '.join(versions)} |",
           f"| Commit | {', '.join(commits)} |", "| Durum | Taslak, onaylanmadı |",
           "| Hazırlayan | `tools/release/make_str.py` (test sonuç dosyalarından üretilir) |", "| Onaylayan | |", ""]
    if len(commits) > 1:
        out += ["**Uyarı: sonuçlar farklı commitlerden; bu rapor bir sürümün kanıtı olamaz.**", ""]
    if any(s.get("dirty") for s in suites):
        out += ["**Uyarı: kaydedilmemiş değişiklik varken koşulmuş; bu rapor bir sürümün kanıtı olamaz.**", ""]

    out += ["## Test grupları", "",
            "| Grup | Tarih (UTC) | Makine | Durum | Geçen | Kalan | Atlanan |", "|---|---|---|---|---|---|---|"]
    for s in suites:
        env = s.get("environment", {})
        machine = f"{env.get('system', '?')} {env.get('machine', '?')}, {env.get('cpus', '?')} CPU, Python {env.get('python', '?')}"
        status = {"passed": "geçti", "failed": "KALDI", "not run": "koşulmadı"}.get(s.get("status"), "?")
        if s.get("reason"):
            status += f" ({s['reason']})"
        out.append(f"| {s['suite']} | {s.get('date_utc', '?')} | {machine} | {status} | {s.get('passed', 0)} | "
                   f"{s.get('failed', 0)} | {s.get('skipped', 0)} |")
    not_given = [n for n in SUITE_DIRS if n not in {s["suite"] for s in suites}]
    if not_given:
        out += ["", f"Bu raporda sonucu olmayan gruplar (koşulmadı sayılır): {', '.join(not_given)}."]

    results = [(r, verdict(r, cases)) for r in rows]
    count: dict[str, int] = {}
    for _, v in results:
        count[v] = count.get(v, 0) + 1
    out += ["", "## Gereksinimler", "",
            "`geçti`: bağlı testlerin hepsi koştu ve geçti. `eksik`: bir kısmı atlandı ya da koşulmadı. `KALDI`: en az",
            "bir test başarısız. Gereksinim durumu (`karşılandı` vb.) requirements.csv'den alınır.", "",
            "Toplam: " + ", ".join(f"{n} {v}" for v, n in sorted(count.items())) + ".", "",
            "| Kimlik | Gereksinim | Durum | Bu koşuda |", "|---|---|---|---|"]
    out += [f"| {r['id']} | {r['text'].replace('|', '/')} | {r['status']} | {v} |" for r, v in results]

    for title, outcome in (("Başarısız testler", FAIL), ("Atlanan testler", SKIP)):
        hit = sorted({(c[0], f"{c[1]} :: {c[2]}", c[4]) for c in cases if c[3] == outcome})
        out += ["", f"## {title}", ""]
        out += [f"- {suite}: `{name}`" + (f" ({reason})" if reason else "") for suite, name, reason in hit] or ["Yok."]
    return "\n".join(out) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="+", type=Path, help="folders written by tools/run_tests.py")
    ap.add_argument("--out", type=Path, default=Path("STR.md"))
    ap.add_argument("--requirements", type=Path, default=check_trace.CSV)
    a = ap.parse_args(argv)
    suites, cases = load(a.results)
    if not suites:
        print(f"make_str: no result of tools/run_tests.py in {', '.join(map(str, a.results))}")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report(suites, cases, check_trace.load(a.requirements)), encoding="utf-8")
    failed = sum(c[3] == FAIL for c in cases) + sum(s.get("status") == "failed" for s in suites)
    print(f"make_str: {len(suites)} suites, {len(cases)} tests -> {a.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
