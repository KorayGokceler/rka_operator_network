"""The test report: sample results give the stored report; a failed test shows its requirement as not met."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_str  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"

REQUIREMENTS = """id;text;source;priority;method;code;test;status
AAA-01;Passing;x;Y;T;VERSION;backend/tests/test_one.py::test_ok|frontend/src/a.test.ts::adds;karşılandı
AAA-02;Failing;x;Y;T;VERSION;backend/tests/test_one.py::test_bad;karşılandı
AAA-03;Partly skipped;x;Y;T;VERSION;python/tests/test_two.py;kısmen
AAA-04;Not run;x;Y;T;VERSION;gtest:Sphere.*;karşılandı
AAA-05;Nothing;x;Y;A;VERSION;;doğrulanmadı
"""

XML = {
    "backend": """<testsuites><testsuite>
<testcase classname="backend.tests.test_one" name="test_ok[1]"/><testcase classname="backend.tests.test_one" name="test_ok[2]"/>
<testcase classname="backend.tests.test_one" name="test_bad"><failure message="boom"/></testcase>
</testsuite></testsuites>""",
    "python": """<testsuites><testsuite>
<testcase classname="tests.test_two" name="test_a"/>
<testcase classname="tests.test_two" name="test_b"><skipped message="needs gmsh"/></testcase>
</testsuite></testsuites>""",
    "frontend": """<testsuites><testsuite>
<testcase classname="src/a.test.ts" name="sum &gt; adds"/>
</testsuite></testsuites>""",
}


def results(folder: Path) -> Path:
    for suite, xml in XML.items():
        (folder / f"{suite}.xml").write_text(xml, encoding="utf-8")
        counts = {"passed": xml.count("<testcase") - xml.count("<failure") - xml.count("<skipped"),
                  "failed": xml.count("<failure"), "skipped": xml.count("<skipped")}
        (folder / f"{suite}.json").write_text(json.dumps({
            "suite": suite, "version": "9.9.9", "commit": "0123456", "dirty": False, "date_utc": "2026-01-02T03:04:05Z",
            "environment": {"system": "Linux", "machine": "x86_64", "cpus": 4, "python": "3.13.0"},
            "status": "failed" if counts["failed"] else "passed", **counts}), encoding="utf-8")
    return folder


def test_report_equals_the_stored_one(tmp_path):
    (tmp_path / "r.csv").write_text(REQUIREMENTS, encoding="utf-8")
    out = tmp_path / "STR.md"
    code = make_str.main([str(results(tmp_path)), "--out", str(out), "--requirements", str(tmp_path / "r.csv")])
    assert code == 1                                                       # a test failed
    assert out.read_text(encoding="utf-8") == (FIXTURES / "STR.md").read_text(encoding="utf-8")


def test_verdict_of_each_requirement(tmp_path):
    (tmp_path / "r.csv").write_text(REQUIREMENTS, encoding="utf-8")
    _, cases = make_str.load([results(tmp_path)])
    got = {r["id"]: make_str.verdict(r, cases) for r in make_str.check_trace.load(tmp_path / "r.csv")}
    assert got == {"AAA-01": "geçti", "AAA-02": "KALDI", "AAA-03": "eksik", "AAA-04": "koşulmadı", "AAA-05": "test yok"}


def test_no_results(tmp_path):
    assert make_str.main([str(tmp_path), "--out", str(tmp_path / "STR.md")]) == 1
