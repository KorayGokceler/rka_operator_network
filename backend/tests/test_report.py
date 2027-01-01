"""PDF reports: what stands on page 1, both languages, the same report twice, and what must not be in them."""
from __future__ import annotations

import base64
import re
import struct
import time
import zlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import pdf as pdf_module
from backend.app import report as rp
from backend.app.main import create_app
from backend.app.report_page import Format, Sheet, wrap
from backend.app.report_view import extent, render
from backend.tests.conftest import make_settings, wait_for
from rka_py.geometry.shapes import icosphere
from rka_py.io import write_result

WHEN = datetime(2026, 3, 4, 5, 6, tzinfo=timezone.utc)
# enough of a JPEG for its size: start, a frame header of 40 x 20 grey points, end
JPEG = b"\xff\xd8\xff\xc0" + struct.pack(">HBHHB", 11, 8, 20, 40, 1) + b"\x01\x11\x00\xff\xd9"


def pages(pdf: bytes) -> list[str]:
    """Text of every page, a line per piece of text, decoded with the character tables that a reader uses."""
    bodies = {int(n): body for n, body in re.findall(rb"(?s)\n(\d+) 0 obj\n(.*?)\nendobj", pdf)}

    def stream(n: int) -> bytes:
        return zlib.decompress(re.search(rb"(?s)stream\n(.*)\nendstream", bodies[n]).group(1))
    tables = {}
    for key, obj in ((b"R", 4), (b"B", 9)):
        cmap = stream(int(re.search(rb"/ToUnicode (\d+)", bodies[obj]).group(1)))
        tables[key] = {a: chr(int(b, 16)) for a, b in re.findall(rb"<(\w{4})> <(\w{4})>\n", cmap)}
    out = []
    for kid in re.findall(rb"(\d+) 0 R", re.search(rb"/Kids \[(.*?)\]", bodies[2]).group(1)):
        ops = stream(int(re.search(rb"/Contents (\d+)", bodies[int(kid)]).group(1)))
        out.append("\n".join("".join(tables[font].get(text[i:i + 4], "?") for i in range(0, len(text), 4))
                             for font, text in re.findall(rb"/(\w) [\d.]+ Tf .*? <(\w*)> Tj", ops)))
    return out


def flat(text: str) -> str:
    return " ".join(text.split())


def options(lang="tr", **kw) -> rp.Options:
    return rp.Options(lang, kw.pop("created", WHEN), "9.9.9", **kw)


def result(path, last=1e-5, frequency=3e8, refine=7, phi=(0.0, 30.0, 60.0, 90.0), version="0.2.0", factor=1.0):
    """A result file of a sphere with one direction per ``phi`` and both polarisations; ``last``: final residuals."""
    v, t = icosphere(0.5, refine)
    na = len(phi)
    sigma = np.zeros((na, 2, 2))
    sigma[:, 0, 0], sigma[:, 1, 1] = factor * np.linspace(0.5, 2.0, na), 0.25 * factor
    res = np.broadcast_to(np.asarray(last, float), (2 * na,))
    write_result(path, vertices=v, triangles=t, frequency_hz=frequency, theta_deg=np.full(na, 90.0), phi_deg=np.array(phi), polarizations=["theta", "phi"],
                 sigma_m2=sigma, far_field=np.sqrt(sigma / (4 * np.pi)).astype(complex), mode="monostatic", n_unknowns=3 * len(t) // 2,
                 residuals=[np.array([1.0, r]) for r in res], solver_version=version, config={"solver": {"tol": 1e-3}})
    return path


def job(ident="j_1", name="Küre ğüşıöçİ"):
    return {"id": ident, "name": name, "created_at": "2026-01-02T03:04:05Z", "finished_at": "2026-01-02T03:05:05Z"}


# ------------------------------------------------------------------------------------------------ one job
@pytest.mark.parametrize("lang", ["tr", "en"])
def test_same_job_gives_the_same_report_except_for_the_date(tmp_path, lang):
    path = result(tmp_path / "r.h5")
    first, again = (rp.job_report(job(), path, options(lang)) for _ in range(2))
    assert first == again
    later = rp.job_report(job(), path, options(lang, created=WHEN + timedelta(days=40)))
    a, b = ("\n".join(pages(x)).split("\n") for x in (first, later))
    changed = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    assert changed == [("Rapor tarihi: 04.03.2026 05:06 UTC", "Rapor tarihi: 13.04.2026 05:06 UTC") if lang == "tr" else
                       ("Date of the report: 2026-03-04 05:06 UTC", "Date of the report: 2026-04-13 05:06 UTC")]
    # nothing else of the file depends on the date: pictures, charts, tables
    def streams(pdf: bytes) -> list[bytes]:
        return [zlib.decompress(s) for s in re.findall(rb"(?s)stream\n(.*?)\nendstream", pdf)]
    assert sum(x != y for x, y in zip(streams(first), streams(later), strict=True)) <= 2       # page 1, the digits used


def test_turkish_letters_commas_and_digests(tmp_path):
    path = result(tmp_path / "r.h5")
    text = [flat(p) for p in pages(rp.job_report(job(), path, options(organisation="Örnek Çağrı A.Ş.")))]
    assert "Küre ğüşıöçİ" in text[0] and "Örnek Çağrı A.Ş." in text[0] and "Uyarı yok" in text[0]
    everything = " ".join(text)
    assert "300 MHz" in everything and "3,0 dBsm" in everything and not re.search(r"\d\.\d+ (dBsm|mm|m)\b", everything)
    from backend.app.optimize import file_sha256
    assert file_sha256(path) in everything.replace(" ", "")
    assert "\x00" not in everything and "?" not in everything                       # every letter has a glyph
    english = " ".join(flat(p) for p in pages(rp.job_report(job(), path, options("en"))))
    assert "3.0 dBsm" in english and "No warnings" in english and "Uyarı" not in english


@pytest.mark.parametrize(("lang", "said"), [
    ("tr", ["3 / 8 uyarım yakınsamadı", "rezidü 2,00e-01, tolerans 0,001", "güvenilir değildir", "φ=30° (θ)", "Ağ bu frekans için kaba", "gerçek değildir"]),
    ("en", ["3 of 8 excitations did not converge", "residual 2.00e-01, tolerance 0.001", "not reliable", "φ=30° (θ)", "The mesh is coarse", "not real"])])
def test_every_warning_is_on_page_one(tmp_path, lang, said):
    path = result(tmp_path / "r.h5", last=[1e-5, 1e-5, 0.2, 0.1, 1e-5, 0.05, 1e-5, 1e-5], refine=3, version="0.2.0-mock")
    text = pages(rp.job_report(job(), path, options(lang)))
    for s in said:
        assert s in flat(text[0]), s
    point = "Uyarılar 1. sayfadadır" if lang == "tr" else "See the warnings on page 1"
    assert all(point in t for t in text[1:])


def test_a_result_without_a_record_of_convergence_says_so(tmp_path):
    import h5py
    path = result(tmp_path / "r.h5")
    with h5py.File(path, "a") as f:
        del f["convergence"]
    assert "cannot be shown that the result converged" in flat(pages(rp.job_report(job(), path, options("en")))[0])


def test_geometry_can_be_left_out(tmp_path):
    path = result(tmp_path / "r.h5")
    with_, without = (rp.job_report(job(), path, options("en", geometry=g)) for g in (True, False))
    assert with_.count(b"/Subtype /Image") == 4 and without.count(b"/Subtype /Image") == 0
    assert "Dimensions" in " ".join(pages(with_)) and "Dimensions" not in " ".join(pages(without))


def test_cuts_of_a_grid_a_line_and_a_cloud():
    th, ph = (x.ravel() for x in np.meshgrid(np.arange(0, 100, 10.0), np.arange(0, 360, 5.0), indexing="ij"))
    found, total = rp.cuts(th, ph, 4)
    assert total == 10 and len(found) == 4 and [c.fixed for c in found] == [0, 30, 60, 90]
    assert all(c.axis == "phi" and np.all(np.diff(c.x(th, ph)) > 0) for c in found)
    assert rp.cuts(np.array([90.0]), np.array([0.0]), 4) == ([], 0)
    rng = np.random.default_rng(0)
    (only,), total = rp.cuts(rng.uniform(0, 180, 50), rng.uniform(0, 360, 50), 4)
    assert only.axis == "index" and total == 1 and len(only.rows) == 50


# ------------------------------------------------------------------------------------------------ comparison
def test_comparison_states_differences_and_what_is_not_comparable(tmp_path):
    a, b = result(tmp_path / "a.h5"), result(tmp_path / "b.h5", factor=0.1)
    first = flat(pages(rp.comparison_report([(job("j_a", "Bir"), a), (job("j_b", "İki"), b)], options()))[0])
    assert "Uyarı yok" in first and "−10,0" in first and "A · Bir" in first and "B · İki" in first
    c = result(tmp_path / "c.h5", frequency=2.9e8)
    d = result(tmp_path / "d.h5", phi=(0.0, 45.0, 90.0))
    first = flat(pages(rp.comparison_report([(job("j_a"), a), (job("j_c"), c), (job("j_d"), d)], options("en")))[0])
    assert "not computed at the same frequency" in first and "C: angles or kind of computation differ from A" in first


def test_the_most_warnings_possible_still_fit_on_page_one(tmp_path):
    jobs = []
    for i in range(rp.MAX_COMPARED):
        name = f"{i} " + "çok_uzun_bir_ad" * 12
        jobs.append((job(f"j_{i}", name[:200]), result(tmp_path / f"{i}.h5", last=0.1 + 0.1 * i, refine=2 + i, frequency=(3 + i) * 1e8, version="0.2.0-mock",
                                                       phi=tuple(range(0, 30 + 10 * i, 5)))))
    for lang in ("tr", "en"):
        text = pages(rp.comparison_report(jobs, options(lang, organisation="Kurum " * 20, logo=JPEG), "Karşılaştırma " * 8))
        everything = flat(text[0])
        assert all(s in everything for s in (["ABCD"[i] + ": " + f"{2 * len(range(0, 30 + 10 * i, 5))} / " for i in range(4)] if lang == "tr" else
                                             ["ABCD"[i] + ": " + f"{2 * len(range(0, 30 + 10 * i, 5))} of " for i in range(4)]))
        assert everything.count("λ/8") >= 4
        assert "A, B, C, D: " in everything                                         # the stand-in solver, said once for all


# ------------------------------------------------------------------------------------------------ routes
def test_routes(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        g = c.post("/api/geometries/generate", json={"shape": "sphere", "params": {"radius": 0.5}, "mesh": {"edge_length_m": 0.1}}).json()
        cfg = {"frequency_hz": 3e8, "excitation": {"mode": "bistatic", "theta_deg": [0, 90], "phi_deg": 0, "polarizations": ["theta"]},
               "observation": {"theta_deg": {"start": 0, "stop": 180, "step": 10}, "phi_deg": [0, 90]}}
        ids = []
        for k in range(2):
            ids.append(c.post("/api/jobs", json={"geometry_id": g["id"], "name": f"iş {k}", "config": cfg}).json()["id"])
            assert wait_for(c, ids[-1])["status"] == "completed"
        logo = base64.b64encode(JPEG).decode()
        r = c.post("/api/reports/jobs", json={"jobs": ids[:1], "organisation": "Kurum", "logo": logo})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "application/pdf" and ids[0] in r.headers["content-disposition"]
        assert r.content.startswith(b"%PDF-1.7") and r.content.count(b"/DCTDecode") == 1
        text = pages(r.content)
        assert "deneme çözücüsüyle" in flat(text[0]) and "Gözlem açısı θ" in " ".join(text)
        assert str(tmp_path) not in " ".join(text) and str(tmp_path).encode() not in r.content
        both = c.post("/api/reports/jobs", json={"jobs": ids, "lang": "en", "title": "Two runs"})
        assert both.status_code == 200 and "Two runs" in pages(both.content)[0]

        def refused(status, **body):
            r = c.post("/api/reports/jobs", json={"jobs": ids[:1], **body})
            assert r.status_code == status, r.text
        refused(422, jobs=[])
        refused(422, jobs=ids[:1] * 2)
        refused(422, jobs=[f"j_{i}" for i in range(5)])
        refused(422, lang="de")
        refused(422, logo=base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(40)).decode())
        refused(422, logo="not base64")
        refused(404, jobs=["j_missing"])
        c.app.state.rka.store.jobs[ids[1]]["status"] = "failed"
        refused(409, jobs=ids)
        assert c.post("/api/reports/optimizations/o_missing", json={}).status_code == 404


# ------------------------------------------------------------------------------------------------ design search
WORDS = re.compile(r"abupt|transformer|anchor|checkpoint|layer|epoch|genetic|genetik|population|nüfus|katman|dikkat|blok|block", re.I)


def test_search_report(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gmsh")
    from backend.app import demo as dm
    from backend.app import optimize as op
    from backend.tests import test_demo as td
    from backend.tests import test_demo_uav as tu
    from backend.tests.test_optimize import _body, _finish, _start
    td._write_shard(tmp_path / "shards" / "tiny.h5")
    tu._write_uav(tmp_path / "shards" / "uav.h5")
    td._write_run(tmp_path / "models" / "tiny_secretnet", str(tmp_path / "shards" / "tiny.h5"))
    tu._save_run(tmp_path / "models" / "uav_secretnet", {"data": dict(tu.DATA, shards=str(tmp_path / "shards" / "uav.h5")), "model": dict(tu.ABUPT)})
    settings = make_settings(tmp_path / "app", dataset_dirs=[tmp_path / "shards"], model_dirs=[tmp_path / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(settings)) as c:
        fams = {f["kind"]: f for f in c.get("/api/demo/families").json()["families"]}

        def report(rid, **body):
            r = c.post(f"/api/reports/optimizations/{rid}", json=body)
            assert r.status_code == 200, r.text
            text = [flat(p) for p in pages(r.content)]
            everything = " ".join(text)
            assert "secretnet" not in everything and str(tmp_path) not in everything and not WORDS.search(everything), WORDS.search(everything)
            return text, r.content

        fam = fams["morph"]
        small = {"generations": 2, "population": 4, "frequencies_hz": fam["frequencies_hz"][:1], "polarizations": ["theta"]}
        rid = _start(c, _body(fam, name="Arama", limit_db=1e-6, **small))
        run = op.get_optimizer(settings).get(rid)
        r = _finish(c, rid)
        name = fam["params"][0]["name"]
        text, pdf = report(rid, labels={name: "Kanat ölçüsü ğ"})
        best = r["top"][0]["n"]
        assert f"Tasarım {best} (modele göre en iyi) çözücüyle denetlenmedi" in text[0] and "doğruluğu ölçülmemiş" in text[0]
        assert "Kanat ölçüsü ğ" in " ".join(text) and "denetlenmedi" in text[0] and pdf.count(b"/Subtype /Image") == 2
        assert report(rid, labels={name: "Kanat ölçüsü ğ"})[0][1:] == text[1:]
        # checked with a solver that knows nothing of the model: both the verdict and the origin of the numbers are said
        c.post(f"/api/optimize/runs/{rid}/verify", json={"designs": [0, best]})
        t0 = time.monotonic()
        while any(v["state"] != "completed" for v in c.get(f"/api/optimize/runs/{rid}").json()["verifications"]):
            assert time.monotonic() - t0 < 60
            time.sleep(0.1)
        text, _ = report(rid, lang="en", geometry=False)
        assert f"Design {best}: the prediction differs from the solver by" in text[0] or f"Start, Design {best}: the prediction differs" in text[0]
        assert "the numbers are not real" in text[0] and "was not checked" not in text[0] and "full-wave solver" in text[0]
        run.data["state"] = "running"
        assert c.post(f"/api/reports/optimizations/{rid}", json={}).status_code == 409
        run.data["state"] = "stopped"
        # a measured model and a design outside its range
        run.data["model_accuracy"] = {"split": "test", "rms_db": 1.25, "sector_db": 0.8, "n_designs": 40}
        run.data["base"]["params"][name] = fam["params"][0]["hi"] * 3
        text, _ = report(rid, lang="tr")
        assert f"Başlangıç: “{name}” modelin aralığının dışında" in text[0] and "sonuna kadar yürütülmedi" in text[0]
        assert "modelin görmediği 40 tasarımda 1,25 dB (RMS)" in " ".join(text) and "ölçülmemiş" not in text[0]
        # the data set is gone: the report still comes and says that the range could not be checked
        run.data["request"]["family"] = "gone"
        text, pdf = report(rid, lang="en")
        assert "It could not be checked whether the designs lie in the valid range" in text[0] and b"/Subtype /Image" not in pdf

        fam = fams["remesh"]
        r = _finish(c, _start(c, _body(fam, generations=1, population=4, frequencies_hz=fam["frequencies_hz"][:1], polarizations=["phi"])))
        assert r["state"] == "done", r["error"]
        text, pdf = report(r["id"], lang="tr")
        assert pdf.count(b"/Subtype /Image") >= 1 and "Aranan aralık" in " ".join(text)
    dm._SERVICES.clear()


# ------------------------------------------------------------------------------------------------ building blocks
def test_numbers_of_both_languages():
    tr, en = Format("tr"), Format("en")
    assert [f.fixed(-1234.56, 1) for f in (tr, en)] == ["−1.234,6", "−1,234.6"]
    assert tr.fixed(-0.04, 1) == "0,0" and tr.fixed(0.04, 1, True) == "0,0" and tr.fixed(None) == tr.fixed(float("nan")) == "–"
    assert [f.percent(-2.6, 1, True) for f in (tr, en)] == ["−%2,6", "−2.6%"] and tr.percent(90) == "%90"
    assert [f.power(1.2e-3) for f in (tr, en)] == ["1,2e−03", "1.2e−03"]
    assert en.time("2026-01-02T03:04:05+03:00") == "2026-01-02 00:04 UTC" and tr.time("?") == "–"


def test_the_font_has_every_letter_used_and_long_words_are_cut():
    for font in pdf_module.fonts().values():
        assert not [c for c in "ğşıİçöüĞŞÇÖÜâîû θφσλ²₁₀×−–…→↑·•“”‘’°%≤" if ord(c) not in font.glyph]
        assert not [c for tr_en in rp.ASSUMPTIONS.values() for s in tr_en for c in s if ord(c) not in font.glyph]
    lines = wrap("a" * 300 + " son", 200, 9)
    assert "".join(lines).replace(" ", "") == "a" * 300 + "son" and all(pdf_module.fonts()["R"].width(x, 9) <= 200 for x in lines)
    assert pdf_module.clean("a\nb\tc\u0000d\u202e") == "a b c d " and pdf_module.clean("g\u0306") == "ğ"


def test_a_long_table_repeats_its_title_row():
    p = Sheet(Format("en"), "T", WHEN)
    p.table([("Column", 1, "left")], [[str(i)] for i in range(120)])
    text = pages(p.finish("x", ""))
    assert len(text) == 3 and all("Column" in t for t in text) and [t.split("\n")[1] for t in text][0] == "0"


def test_the_picture_is_solid_and_centred():
    v, t = icosphere(0.5, 9)
    w, h = extent(v, "top")
    g = np.frombuffer(render(v, t, "top", 200, 100, 0.0125), np.uint8).reshape(100, 200)
    dark = g < 255
    assert dark.sum() == pytest.approx(np.pi * (0.25 * (w + h) / 0.0125) ** 2, rel=0.04)
    y, x = np.nonzero(dark)
    assert abs(x.mean() - 99.5) < 0.6 and abs(y.mean() - 49.5) < 0.6
    assert all(dark[r, np.flatnonzero(dark[r])[0]:np.flatnonzero(dark[r])[-1] + 1].all() for r in range(100) if dark[r].any())
    # of two plates the one nearer to the viewer is seen
    quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    tilt = quad * 1.0
    tilt[:, 2] = 1 + 0.9 * quad[:, 0]
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    one = render(tilt, tri, "top", 60, 60, 0.02)
    two = render(np.concatenate([quad, tilt]), np.concatenate([tri, tri + 4]), "top", 60, 60, 0.02)
    assert one == two
