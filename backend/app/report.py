"""PDF reports that can be given to a customer: one solver job, 2 to 4 jobs side by side, or a design search.

Every number comes from the result files or the record of the search; a report adds no estimate. What limits the result
(an excitation that did not converge, a coarse mesh, a design outside the trained range, a value that only the model
gave) stands in a box on page 1, and the later pages point to it. Not in a report: how the model is built or trained,
its folder or file names, local paths, and any statement of compliance. The same inputs and ``created`` give the same
bytes.

Choice of the PDF route: pdf.py. reportlab (BSD, 2.0 MB) needs Pillow (7.4 MB) and charset-normalizer; fpdf2 is LGPL,
borb AGPL; weasyprint needs the Pango libraries; matplotlib is 9.6 MB and brings nine packages; a browser is not there
on a server. The fonts of pdf.py are 0.18 MB and there is no new package.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from rka_py.io import ResultFile, sigma_to_dbsm

from .demo_domain import FAR
from .optimize import file_sha256
from .report_page import AMBER, DASHES, DIM, LEFT, RED, SERIES, Cell, Curve, Format, Sheet
from .report_view import extent, render
from .results_bundle import ASSUMPTIONS
from .results_checks import MESH_LIMIT_WAVELENGTHS, boundary_edges, file_warnings, texts

MAX_COMPARED = 4
MAX_CUTS = 4                    # charts of one job
MAX_ROWS = 60                   # of the table of values
FLOOR_DB = 60.0                 # a chart shows this much below its highest value
NO_VALUE = -399.0               # sigma_to_dbsm writes -400 for sigma = 0
LETTERS = "ABCD"
SYMBOL = {"theta": "θ", "phi": "φ"}
SERIOUS = ("not_converged", "sensitive", "mock_solver", "check_failed", "no_record")


@dataclass
class Options:
    lang: str
    created: datetime
    version: str                                  # of the application
    organisation: str = ""
    logo: Optional[bytes] = None                  # JPEG
    geometry: bool = True                         # False: no picture, no dimensions


# ------------------------------------------------------------------------------------------------ data of a job
@dataclass
class Cut:
    axis: str                                     # "theta" | "phi" | "index"
    rows: np.ndarray                              # directions, in the order of the axis
    fixed: Optional[float]                        # value of the other angle

    def x(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        return theta[self.rows] if self.axis == "theta" else phi[self.rows] if self.axis == "phi" else self.rows + 1.0


def cuts(theta: np.ndarray, phi: np.ndarray, limit: int) -> tuple[list[Cut], int]:
    """Lines through a set of directions, at most ``limit`` of them, and how many there are."""
    th, ph = np.round(theta, 6), np.round(phi, 6)
    ut, up = np.unique(th), np.unique(ph)
    if len(th) < 2:
        return [], 0
    axis, along, fixed, values = ("phi", ph, th, ut) if len(up) >= len(ut) else ("theta", th, ph, up)
    found = []
    for v in values:
        rows = np.flatnonzero(fixed == v)
        if len(rows) > 1:
            found.append(Cut(axis, rows[np.argsort(along[rows], kind="stable")], float(v)))
    if not found or max(len(c.rows) for c in found) < 3 < len(th):
        return [Cut("index", np.arange(len(th)), None)], 1
    pick = np.unique(np.round(np.linspace(0, len(found) - 1, min(limit, len(found)))).astype(int))
    return [found[i] for i in pick], len(found)


class Solved:
    """What a report needs from a completed job."""

    def __init__(self, job: Mapping[str, Any], path: Path):
        self.id, self.name = str(job["id"]), str(job.get("name") or job["id"])
        self.created_at, self.finished_at = job.get("created_at"), job.get("finished_at")
        with ResultFile(path) as rf:
            self.warnings = file_warnings(rf)
            self.frequency, self.mode = rf.frequency_hz, rf.mode
            self.theta, self.phi, self.pols = rf.theta_deg, rf.phi_deg, rf.polarizations
            self.sigma, self.meta, self.origin, self.tolerance = rf.sigma_m2(), rf.meta, rf.provenance(), rf.tolerance
            self.obs = rf.obs_angles() if self.mode == "bistatic" else None
            self.v, self.t = rf.mesh()
            status = rf.convergence_status()
            self.ok, self.residual = status if status is not None else (None, None)
            self.iterations = rf.iterations() if status is not None else None
        if status is None:
            self.warnings.append({"code": "no_record"})
        self.sha256 = file_sha256(path)
        shape = (len(self.theta), len(self.pols))
        self.bad = ~self.ok.reshape(shape) if self.ok is not None and self.ok.size == shape[0] * shape[1] else np.zeros(shape, bool)
        self.edges = np.linalg.norm(self.v[self.t] - self.v[np.roll(self.t, -1, axis=1)], axis=2)
        self.wavelength = 299792458.0 / self.frequency

    def directions(self, incidence: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return (self.theta, self.phi) if self.obs is None else self.obs

    def dbsm(self, rx: str, tx: str, incidence: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Curve over ``directions`` and where it is not reliable."""
        ip, ir = self.pols.index(tx), 0 if rx == "theta" else 1
        if self.obs is None:
            return sigma_to_dbsm(self.sigma[:, ip, ir]), self.bad[:, ip]
        s = sigma_to_dbsm(self.sigma[incidence, ip, :, ir])
        return s, np.full(s.shape, self.bad[incidence, ip])

    def strongest(self, pol: str) -> tuple[float, float, int, int]:
        """Highest and mean (over m²) co-polar RCS in dBsm, and where the highest is: (incidence, observation)."""
        s = self.sigma[:, self.pols.index(pol), ..., 0 if pol == "theta" else 1]
        at = np.unravel_index(int(np.nanargmax(s)), s.shape)
        high, mean = sigma_to_dbsm(np.array([s[at], np.nanmean(s)]))
        return float(high), float(mean), int(at[0]), int(at[1]) if len(at) > 1 else 0


def same_angles(a: Solved, b: Solved) -> bool:
    pairs = [(a.theta, b.theta), (a.phi, b.phi), *(zip(a.obs, b.obs, strict=True) if a.obs and b.obs else [])]
    return a.mode == b.mode and all(len(x) == len(y) and np.allclose(x, y, atol=1e-6) for x, y in pairs)


# ------------------------------------------------------------------------------------------------ sentences
def warning_text(f: Format, w: Mapping[str, Any]) -> str:
    if w["code"] == "no_record":
        return f("Sonuç dosyasında yakınsama kaydı yok: sonucun yakınsadığı gösterilemez.",
                 "The result file holds no record of convergence: it cannot be shown that the result converged.")
    s = texts(dict(w), f.lang)
    if w["code"] == "not_converged":
        named = [f"θ={f.short(e['theta_deg'], 6)}° φ={f.short(e['phi_deg'], 6)}° ({SYMBOL[e['polarization']]})"
                 for e in w["excitations"][:4]]
        more = w["count"] - len(named)
        s = re.sub(r"(?<=\d)\.(?=\d)", ",", s) if f.tr else s
        return s + f(" Geliş yönleri: ", " Incidence: ") + ", ".join(named) + (f(f" ve {more} tane daha.", f" and {more} more.") if more > 0 else ".")
    return re.sub(r"(?<=\d)\.(?=\d)", ",", s) if f.tr else s


def serious(w: Mapping[str, Any]) -> bool:
    return w["code"] in SERIOUS


def _angle(f: Format, x: float) -> str:
    return f"{f.short(x, 6)}°"


def _angles(f: Format, a: np.ndarray) -> str:
    u = np.unique(np.round(a, 6))
    if len(u) <= 4:
        return ", ".join(_angle(f, x) for x in u)
    return f"{_angle(f, u[0])} … {_angle(f, u[-1])} ({f.whole(len(u))} {f('değer', 'values')})"


def _db(f: Format, x: Optional[float], digits: int = 1) -> str:
    return "–" if x is None or x <= NO_VALUE else f.fixed(x, digits)


def _mode(f: Format, s: Solved) -> str:
    return f("Tek durumlu (monostatik)", "Monostatic") if s.mode == "monostatic" else f("İki durumlu (bistatik)", "Bistatic")


def _where(f: Format, s: Solved, ia: int, io: int) -> str:
    th, ph = (s.theta[ia], s.phi[ia]) if s.obs is None else (s.obs[0][io], s.obs[1][io])
    return f"θ = {_angle(f, th)}, φ = {_angle(f, ph)}"


def _curve_name(rx: str, tx: str) -> str:
    return f"σ {SYMBOL[rx]}{SYMBOL[tx]}"


def _footer(o: Options, ident: str) -> str:
    return f"Crest Studio {o.version} · {ident}"


def _remark(f: Format) -> str:
    return f("Bu rapor bir hesabın sonucudur; ölçüm sonucu ya da uygunluk belgesi değildir.",
             "This report states the result of a computation; it is not a measurement and not a certificate.")


# ------------------------------------------------------------------------------------------------ parts of a page
PIXELS_PER_POINT = 2.4
AXES_HEIGHT = 30.0


def picture(p: Sheet, v: np.ndarray, t: np.ndarray, view: str, x: float, y: float, w: float, h: float,
            metres_per_point: Optional[float] = None, axes: bool = True) -> None:
    """The mesh in a box; ``axes``: the directions x, y, z in a strip below it."""
    h -= AXES_HEIGHT if axes else 0
    ew, eh = extent(v, view)
    k = metres_per_point or max(ew / (0.94 * w), eh / (0.94 * h), 1e-12)
    pw, ph = int(w * PIXELS_PER_POINT), int(h * PIXELS_PER_POINT)
    p.pdf.gray(x, y, w, h, pw, ph, render(v, t, view, pw, ph, k / PIXELS_PER_POINT))
    if axes:
        _axes(p, view, x + 18, y + h + AXES_HEIGHT - 11)


def _axes(p: Sheet, view: str, x: float, y: float) -> None:
    from .report_view import VIEWS
    right, up, _ = VIEWS[view]
    for i, name in enumerate("xyz"):
        a, b = 15 * right[i], -15 * up[i]
        if abs(a) + abs(b) > 1:
            p.pdf.line([(x, y), (x + a, y + b)], DIM, 0.8)
            p.pdf.text(x + 1.45 * a, y + 1.45 * b + 2.5, name, 7.5, color=DIM, align="center")


def _size(f: Format, v: np.ndarray, largest: float = 0.0) -> str:
    """``largest`` (m): of the shapes shown together, so that all have the same unit."""
    d = np.ptp(v, axis=0)
    unit, k = ("mm", 1000.0) if max(d.max(), largest) < 1 else ("m", 1.0)
    return " × ".join(f.fixed(k * x, 1 if k > 1 else 2) for x in d) + f" {unit} (x × y × z)"


def three_views(p: Sheet, v: np.ndarray, t: np.ndarray) -> None:
    """Top, side and front at one scale."""
    f, gap, h = p.f, 10.0, 128.0
    w = (p.width - 2 * gap) / 3
    names = (("top", f("Üstten", "Top") + " (x →, y ↑)"), ("side", f("Yandan", "Side") + " (x →, z ↑)"), ("front", f("Önden", "Front") + " (y →, z ↑)"))
    k = max(max(extent(v, n)[0] / (0.9 * w), extent(v, n)[1] / (0.9 * h)) for n, _ in names)
    p.need(h + 20)
    for i, (view, name) in enumerate(names):
        x = LEFT + i * (w + gap)
        picture(p, v, t, view, x, p.y + 12, w, h, max(k, 1e-12), axes=False)
        p.pdf.text(x, p.y + 9, name, 8.5, color=DIM)
    p.y += h + 18


def rcs_chart(p: Sheet, curves: Sequence[Curve], axis: str, bistatic: bool, height: float = 178) -> None:
    f = p.f
    name = {"theta": f("açısı θ", "angle θ"), "phi": f("açısı φ", "angle φ"), "index": ""}[axis]
    title = f("Yön numarası", "Direction number") if axis == "index" else \
        (f("Gözlem ", "Observation ") if bistatic else f("Geliş ", "Incidence ")) + name
    real = [c for c in curves if np.any(c.y > NO_VALUE)]
    for c in real:
        c.y = np.where(c.y > NO_VALUE, c.y, -1e4)
    if not real:
        p.note(f("Bu kesitte saçılan alan sıfırdır; çizilecek eğri yok.", "The scattered field is zero in this cut; there is no curve to draw."))
        return
    floor = float(np.ceil(max(np.nanmax(c.y) for c in real) / 10) * 10 - FLOOR_DB)
    shown = [c for c in real if np.nanmax(c.y) > floor]
    cut = p.chart(shown, title, "RCS (dBsm)", height, angle=axis != "index", floor=floor)
    left = [c.name for c in curves if not any(c is s for s in shown)]
    said = [f(f"{_db(f, floor, 0)} dBsm altındaki değerler çizilmedi.", f"Values below {_db(f, floor, 0)} dBsm are not drawn.")] if cut else []
    if left:
        said.append(f(f"Bu sınırın altında kaldığı için çizilmeyen: {', '.join(left)}.", f"Not drawn, below this limit everywhere: {', '.join(left)}."))
    if said:
        p.note(" ".join(said))


def job_curves(s: Solved, cut: Cut, incidence: int) -> list[Curve]:
    """Co-polar curves first, then the cross-polar ones."""
    x = cut.x(*s.directions())
    out = []
    for cross in (False, True):
        for tx in s.pols:
            rx = tx if not cross else ("phi" if tx == "theta" else "theta")
            i = (2 if cross else 0) + (tx == "phi")
            y, bad = s.dbsm(rx, tx, incidence)
            out.append(Curve(_curve_name(rx, tx), x, y[cut.rows], SERIES[i], DASHES[i], 0.9 if cross else 1.4, bad=bad[cut.rows]))
    return out


def cut_title(f: Format, c: Cut) -> str:
    if c.axis == "index":
        return f("Tüm yönler", "All directions")
    other, along = ("θ", "φ") if c.axis == "phi" else ("φ", "θ")
    return f(f"{other} = {_angle(f, c.fixed or 0.0)} kesiti, {along} değişiyor", f"Cut at {other} = {_angle(f, c.fixed or 0.0)}, {along} varies")


def values_table(p: Sheet, s: Solved, incidence: int, plan: Sequence[Cut]) -> None:
    """Numbers along the drawn cuts (every direction when there is no cut)."""
    f = p.f
    th, ph = s.directions()
    combos = [(rx, tx) for tx in s.pols for rx in (tx, "phi" if tx == "theta" else "theta")]
    n = len(th)
    lines = [c.rows for c in plan] or [np.arange(n)]
    most = MAX_ROWS // len(lines)
    rows = np.concatenate([x[np.unique(np.round(np.linspace(0, len(x) - 1, min(len(x), most))).astype(int))] for x in lines])
    data = [s.dbsm(rx, tx, incidence) for rx, tx in combos]
    out: list[list[Cell]] = []
    for i in rows:
        out.append([_angle(f, th[i]), _angle(f, ph[i])] + [
            (_db(f, float(y[i]), 2) + " *", RED) if bad[i] else _db(f, float(y[i]), 2) for y, bad in data])
    p.label(f("RCS değerleri (dBsm)", "RCS values (dBsm)"))
    p.table([("θ", 1, "right"), ("φ", 1, "right"), *((_curve_name(*c), 1, "right") for c in combos)], out, 8)
    notes = []
    if len(rows) < n:
        notes.append(f(f"{f.whole(n)} yönden {len(rows)} tanesi; tamamı sonuç paketindedir.",
                       f"{len(rows)} of {f.whole(n)} directions; all of them are in the results bundle."))
    if any(bad[rows].any() for _, bad in data):
        notes.append(f("* Bu uyarım yakınsamadı; değer güvenilir değildir.", "* This excitation did not converge; the value is not reliable."))
    if notes:
        p.note(" ".join(notes))


def settings_rows(f: Format, s: Solved) -> list[tuple[str, Cell]]:
    rows: list[tuple[str, Cell]] = [
        (f("Frekans", "Frequency"), f.frequency(s.frequency)), (f("Dalga boyu", "Wavelength"), f.length(s.wavelength)),
        (f("Hesap türü", "Kind"), _mode(f, s)),
        (f("Geliş açısı θ", "Incidence θ"), _angles(f, s.theta)), (f("Geliş açısı φ", "Incidence φ"), _angles(f, s.phi))]
    if s.obs is not None:
        rows += [(f("Gözlem açısı θ", "Observation θ"), _angles(f, s.obs[0])), (f("Gözlem açısı φ", "Observation φ"), _angles(f, s.obs[1]))]
    method = {"mom": f("Moment yöntemi (MoM)", "Method of moments (MoM)"),
              "mlfma": f("Çok seviyeli hızlı çok kutup yöntemi (MLFMA)", "Multilevel fast multipole algorithm (MLFMA)")}
    rows += [(f("Verici polarizasyonu", "Transmit polarization"), ", ".join(SYMBOL[p] for p in s.pols)),
             (f("Çözüm yöntemi", "Solution method"), method.get(str(s.meta.get("method")), "–")),
             (f("İntegral denklemi", "Integral equation"), str(s.meta.get("formulation") or "–")),
             (f("İstenen bağıl rezidü", "Requested relative residual"), f.power(s.tolerance))]
    return rows


def mesh_rows(f: Format, s: Solved) -> list[tuple[str, Cell]]:
    longest, n_open = float(s.edges.max()), boundary_edges(s.t)
    good = longest / s.wavelength <= MESH_LIMIT_WAVELENGTHS * (1 + 1e-9)
    rule = f("sağlanıyor", "met") if good else f("sağlanmıyor: ağ bu frekans için kaba", "not met: the mesh is coarse for this frequency")
    fine = lambda e: f"{f.length(e)} (λ/{f.fixed(s.wavelength / e, 1)})"           # noqa: E731
    return [(f("Üçgen sayısı", "Triangles"), f.whole(len(s.t))),
            (f("Bilinmeyen sayısı", "Unknowns"), f.whole(s.meta.get("n_unknowns"))),
            (f("En uzun kenar", "Longest edge"), fine(longest)), (f("Ortalama kenar", "Mean edge"), fine(float(s.edges.mean()))),
            (f("Kural: en uzun kenar en çok λ/8", "Rule: longest edge at most λ/8"), rule if good else (rule, RED)),
            (f("Yüzey", "Surface"), f("Kapalı", "Closed") if not n_open else
             (f(f"Açık ({f.whole(n_open)} sınır kenarı)", f"Open ({f.whole(n_open)} boundary edges)"), AMBER))]


def origin_rows(f: Format, s: Solved, version: str) -> list[tuple[str, Cell]]:
    commit, dirty = s.origin.get("git_commit"), s.origin.get("git_dirty") == 1
    mesh = s.origin.get("mesh_sha256")
    known = lambda x: str(x) if x and x != "unknown" else f("kayıt yok", "not recorded")        # noqa: E731
    return [(f("İş numarası", "Job number"), s.id), (f("Hesap bitti", "Computed"), f.time(s.finished_at or s.created_at)),
            (f("Uygulama sürümü", "Application version"), version), (f("Çözücü sürümü", "Solver version"), known(s.origin.get("solver_version"))),
            (f("Çözücü kaynak kaydı", "Solver source revision"), known(commit) + (f(" (yerel değişiklikle)", " (with local changes)") if dirty else "")),
            (f("Sonuç dosyası özeti (SHA-256)", "Digest of the result file (SHA-256)"), s.sha256),
            (f("Ağ dosyası özeti (SHA-256)", "Digest of the mesh file (SHA-256)"), known(mesh))]


def convergence(p: Sheet, s: Solved) -> None:
    f = p.f
    p.heading(f("Yakınsama", "Convergence"))
    if s.ok is None or s.residual is None:
        p.text(f("Sonuç dosyasında yakınsama kaydı yok.", "The result file holds no record of convergence."), color=RED)
        return
    res = s.residual[np.isfinite(s.residual)]
    good = int(s.ok.sum())
    count = f(f"{f.whole(good)} / {f.whole(s.ok.size)}", f"{f.whole(good)} of {f.whole(s.ok.size)}")
    rows: list[tuple[str, Cell]] = [(f("Yakınsayan uyarım", "Excitations that converged"), count if good == s.ok.size else (count, RED))]
    if res.size:
        rows.append((f("En büyük son rezidü", "Largest final residual"), f.power(float(res.max()))))
    rows.append((f("İstenen bağıl rezidü", "Requested relative residual"), f.power(s.tolerance)))
    if s.iterations is not None and s.iterations.size and s.iterations.max() > 0:
        rows.append((f("Yineleme sayısı (en az / ortanca / en çok)", "Iterations (least / median / most)"),
                     " / ".join(f.whole(x) for x in (s.iterations.min(), np.median(s.iterations), s.iterations.max()))))
    p.pairs(rows)
    drawn = np.isfinite(s.residual) & (np.nan_to_num(s.residual) > 0)
    if drawn.sum() > 1:
        at = np.flatnonzero(drawn)
        p.chart([Curve(f("Uyarımların son rezidüsü", "Final residual of the excitations"), at + 1.0, np.log10(s.residual[at]), dots=True,
                       bad=~s.ok[at])], f("Uyarım numarası", "Excitation number"), f("Bağıl rezidü", "Relative residual"), 170, log=True,
                level=(float(np.log10(s.tolerance)), f("istenen", "requested")))
    bad = next((w for w in s.warnings if w["code"] == "not_converged"), None)
    if bad:
        p.label(f("Yakınsamayan uyarımlar", "Excitations that did not converge"))
        named = bad["excitations"][:30]
        p.table([(f("Uyarım", "Excitation"), 1, "right"), ("θ", 1, "right"), ("φ", 1, "right"), (f("Verici", "Transmit"), 1, "right"),
                 (f("Son rezidü", "Final residual"), 1, "right")],
                [[f.whole(e["index"] + 1), _angle(f, e["theta_deg"]), _angle(f, e["phi_deg"]), SYMBOL[e["polarization"]], f.power(e["residual"])]
                 for e in named], 8)
        if bad["count"] > len(named):
            p.note(f(f"{f.whole(bad['count'])} uyarımdan ilk {len(named)} tanesi.", f"The first {len(named)} of {f.whole(bad['count'])}."))


def conventions(p: Sheet, model: bool = False) -> None:
    f = p.f
    p.heading(f("Varsayımlar ve tanımlar", "Assumptions and definitions"), 110)
    items = [*ASSUMPTIONS[f.lang],
             f("dBsm = 10 log₁₀(σ / 1 m²). Ortalamalar m² cinsinden alınır, sonra dBsm olarak yazılır.",
               "dBsm = 10 log₁₀(σ / 1 m²). Averages are taken in m² and then written in dBsm."),
             f("θ +z ekseninden, φ xy düzleminde +x ekseninden ölçülür. Geliş yönü, dalganın geldiği yöndür.",
               "θ is measured from the +z axis, φ in the xy plane from the +x axis. The incidence is the direction the wave comes from."),
             f("σ pq: p alıcı, q verici polarizasyonudur. θθ ve φφ eş, φθ ve θφ çapraz polarizasyondur.",
               "σ pq: p is the receive and q the transmit polarization. θθ and φφ are co-polar, φθ and θφ cross-polar.")]
    if model:
        items.append(f("Model tahmini, tam dalga çözücüsünün sonucunu yaklaşık olarak verir; karar çözücü sonucuna dayanmalıdır.",
                       "A model prediction approximates the result of the full-wave solver; decisions should rest on the solver result."))
    for s in [*items, _remark(f)]:
        p.text(s, 8.5, indent=10, bullet="•")


def _nothing_found(f: Format) -> str:
    return f("Uyarı yok: bütün uyarımlar yakınsadı, ağ bu frekans için yeterince ince ve yüzey kapalı.",
             "No warnings: every excitation converged, the mesh is fine enough for this frequency and the surface is closed.")


def _see_first(f: Format, warnings: Sequence[Any]) -> str:
    return f("Uyarılar 1. sayfadadır", "See the warnings on page 1") if warnings else ""


# ------------------------------------------------------------------------------------------------ one job
def job_report(job: Mapping[str, Any], path: Path, o: Options) -> bytes:
    f, s = Format(o.lang), Solved(job, path)
    p = Sheet(f, s.name, o.created, o.organisation, o.logo)
    p.head(f("Radar kesit alanı (RCS) hesap raporu", "Radar cross section (RCS) report"))
    p.text(f(f"Rapor tarihi: {f.time(o.created)}", f"Date of the report: {f.time(o.created)}"), 8.5, DIM)
    p.warnings(f("Uyarılar", "Warnings"), [(serious(w), warning_text(f, w)) for w in s.warnings], _nothing_found(f))
    facts = [(f("Frekans", "Frequency"), f.frequency(s.frequency), _mode(f, s))]
    for pol in s.pols:
        high, mean, ia, io = s.strongest(pol)
        mark = f("; yakınsamadı", "; not converged") if s.bad[ia, s.pols.index(pol)] else ""
        facts.append((f(f"En yüksek {_curve_name(pol, pol)}", f"Highest {_curve_name(pol, pol)}"), f"{_db(f, high)} dBsm",
                      _where(f, s, ia, io) + mark + f(f"; ortalama {_db(f, mean)} dBsm", f"; mean {_db(f, mean)} dBsm")))
    facts.append((f("Bilinmeyen", "Unknowns"), f.whole(s.meta.get("n_unknowns")), f(f"{f.whole(len(s.t))} üçgen", f"{f.whole(len(s.t))} triangles")))
    p.facts(facts)
    if o.geometry:
        h = min(360.0, p.bottom - p.y - 24)
        if h < 130:
            p.new_page()
            h = 360.0
        picture(p, s.v, s.t, "oblique", LEFT, p.y, p.width, h)
        p.y += h + 4
        p.note(f("Hesaplanan yüzey ağı. Boyutlar: ", "The surface mesh that was computed. Dimensions: ") + _size(f, s.v))

    p.new_page()
    p.heading(f("Ayarlar", "Settings"))
    p.pairs(settings_rows(f, s))
    p.heading(f("Ağ yeterliliği", "Adequacy of the mesh"))
    p.pairs(mesh_rows(f, s))
    if o.geometry:
        three_views(p, s.v, s.t)

    p.new_page()
    p.heading("RCS")
    n_inc = 1 if s.obs is None else len(s.theta)
    chosen = np.unique(np.round(np.linspace(0, n_inc - 1, min(n_inc, 2))).astype(int))
    plan, total = cuts(*s.directions(), MAX_CUTS // len(chosen))
    for ia in chosen:
        if s.obs is not None:
            p.label(f(f"Geliş yönü: θ = {_angle(f, s.theta[ia])}, φ = {_angle(f, s.phi[ia])}", f"Incidence: θ = {_angle(f, s.theta[ia])}, φ = {_angle(f, s.phi[ia])}"), 228)
        for c in plan:
            p.label(cut_title(f, c), 212)
            rcs_chart(p, job_curves(s, c, int(ia)), c.axis, s.obs is not None)
    if len(plan) < total or len(chosen) < n_inc:
        p.note(f(f"{f.whole(total * n_inc)} kesitten {len(plan) * len(chosen)} tanesi çizildi; tamamı sonuç paketindedir.",
                 f"{len(plan) * len(chosen)} of {f.whole(total * n_inc)} cuts are drawn; all of them are in the results bundle."))
    values_table(p, s, int(chosen[0]), plan)
    convergence(p, s)
    p.heading(f("Kaynak bilgileri", "Origin of the result"), 120)
    p.pairs(origin_rows(f, s, o.version), 8)
    conventions(p)
    return p.finish(_footer(o, s.id), _see_first(f, s.warnings))


# ------------------------------------------------------------------------------------------------ several jobs
def comparison_report(jobs: Sequence[tuple[Mapping[str, Any], Path]], o: Options, title: str = "") -> bytes:
    f, all_ = Format(o.lang), [Solved(j, path) for j, path in jobs]
    a = all_[0]
    name = lambda i: f(f"Tasarım {LETTERS[i]}", f"Design {LETTERS[i]}")           # noqa: E731
    p = Sheet(f, title or f("Tasarım karşılaştırması", "Design comparison"), o.created, o.organisation, o.logo)
    p.head(f("Radar kesit alanı (RCS) karşılaştırma raporu", "Radar cross section (RCS) comparison"))
    p.text(f(f"Rapor tarihi: {f.time(o.created)}", f"Date of the report: {f.time(o.created)}"), 8.5, DIM)

    warn: list[tuple[bool, str]] = []
    same = [same_angles(a, s) for s in all_]
    if not all(np.isclose(s.frequency, a.frequency, rtol=1e-6) for s in all_):
        warn.append((True, f("Tasarımlar aynı frekansta hesaplanmadı: farklar yalnız tasarımdan gelmez.",
                             "The designs were not computed at the same frequency: the differences do not come from the design alone.")))
    if not all(same):
        which = ", ".join(LETTERS[i] for i, x in enumerate(same) if not x)
        warn.append((True, f(f"{which}: açıları ya da hesap türü A ile aynı değil; A ile farkı yazılmadı ve eğrisi çizilmedi.",
                             f"{which}: angles or kind of computation differ from A; no difference to A is stated and no curve is drawn.")))
    found: dict[tuple[bool, str], list[str]] = {}
    for i, s in enumerate(all_):
        for w in s.warnings:
            found.setdefault((serious(w), warning_text(f, w)), []).append(LETTERS[i])
    warn += [(hard, f"{', '.join(who)}: {text}") for (hard, text), who in found.items()]
    warn.sort(key=lambda w: not w[0])
    p.warnings(f("Uyarılar", "Warnings"), warn, f(
        "Uyarı yok: bütün uyarımlar yakınsadı, ağlar yeterince ince, yüzeyler kapalı; tasarımlar aynı frekans ve açılarda hesaplandı.",
        "No warnings: every excitation converged, the meshes are fine enough, the surfaces are closed; the designs were computed at the same "
        "frequency and angles."))

    pols = [q for q in ("theta", "phi") if all(q in s.pols for s in all_)]
    columns = [(f("Tasarım", "Design"), 2.6, "left"), (f("Frekans", "Frequency"), 1.1, "right")]
    for q in pols:
        columns += [(f(f"En yüksek {_curve_name(q, q)}", f"Highest {_curve_name(q, q)}"), 1.1, "right"),
                    (f(f"Ortalama {_curve_name(q, q)}", f"Mean {_curve_name(q, q)}"), 1.1, "right"),
                    (f("A ile farkı (dB)", "Against A (dB)"), 1, "right")]
    rows: list[list[Cell]] = []
    for i, s in enumerate(all_):
        row: list[Cell] = [f"{LETTERS[i]} · {s.name}", f.frequency(s.frequency)]
        for q in pols:
            high, mean, _, _ = s.strongest(q)
            bad = bool(s.bad[:, s.pols.index(q)].any())
            cell = lambda x: (x + " *", RED) if bad else x                          # noqa: B023,E731
            row += [cell(_db(f, high)), cell(_db(f, mean)),
                    "–" if not i or not same[i] else cell(f.fixed(mean - a.strongest(q)[1], 1, True))]
        rows.append(row)
    p.label(f("Özet (dBsm)", "Summary (dBsm)"))
    p.table(columns, rows, 8.5)
    p.note(f("Ortalama, hesaplanan bütün yönlerin m² cinsinden ortalamasıdır; fark ortalamaların farkıdır.",
             "The mean is the average in m² over all computed directions; the difference is that of the means.")
           + (f(" * Yakınsamayan uyarım içerir; değer güvenilir değildir.", " * Includes excitations that did not converge; the value is not reliable.")
              if any(s.bad.any() for s in all_) else ""))

    if o.geometry:
        gap, w, h = 12.0, (p.width - 12) / 2, 165.0
        k = max(max(extent(s.v, "oblique")[0] / (0.9 * w), extent(s.v, "oblique")[1] / (0.9 * (h - AXES_HEIGHT))) for s in all_)
        largest = max(float(np.ptp(s.v, axis=0).max()) for s in all_)
        for i in range(0, len(all_), 2):
            if not i:
                p.heading(f("Geometriler", "Geometries"), h + 20)
                p.note(f("Hepsi aynı ölçekte ve aynı yönden.", "All at the same scale and from the same direction."))
            p.need(h + 30)
            for c, s in enumerate(all_[i:i + 2]):
                x = LEFT + c * (w + gap)
                p.pdf.text(x, p.y + 9, name(i + c), 9, "B")
                p.pdf.text(x, p.y + 20, _size(f, s.v, largest), 8, color=DIM)
                picture(p, s.v, s.t, "oblique", x, p.y + 22, w, h, max(k, 1e-12))
            p.y += h + 30

    p.heading("RCS", 250)
    drawn = [i for i, x in enumerate(same) if x]
    plan, total = cuts(*a.directions(), 2 if len(pols) > 1 else 3)
    if a.obs is not None and len(a.theta) > 1:
        p.note(f(f"Geliş yönü: θ = {_angle(f, a.theta[0])}, φ = {_angle(f, a.phi[0])} ({f.whole(len(a.theta))} yönden ilki).",
                 f"Incidence: θ = {_angle(f, a.theta[0])}, φ = {_angle(f, a.phi[0])} (the first of {f.whole(len(a.theta))})."))
    for c in plan:
        for q in pols:
            p.label(f"{_curve_name(q, q)} · {cut_title(f, c)}", 212)
            curves = []
            for i in drawn:
                y, bad = all_[i].dbsm(q, q)
                curves.append(Curve(name(i), c.x(*a.directions()), y[c.rows], SERIES[i], DASHES[i], 1.4, bad=bad[c.rows]))
            rcs_chart(p, curves, c.axis, a.obs is not None)
    if len(plan) < total:
        p.note(f(f"{f.whole(total)} kesitten {len(plan)} tanesi çizildi.", f"{len(plan)} of {f.whole(total)} cuts are drawn."))
    if not plan:
        p.note(f("Tek yön hesaplandı; çizilecek eğri yok.", "A single direction was computed; there is no curve to draw."))

    def side_by_side(title_: str, per_job: Iterable[list[tuple[str, Cell]]]) -> None:
        tables = [dict(r) for r in per_job]
        keys = list(dict.fromkeys(k for t in tables for k in t))
        p.heading(title_, 90)
        p.table([("", 1.5, "left"), *((name(i), 1.4, "left") for i in range(len(tables)))], [[k, *(t.get(k, "–") for t in tables)] for k in keys], 8)
    side_by_side(f("Ayarlar", "Settings"), [settings_rows(f, s) for s in all_])
    side_by_side(f("Ağ yeterliliği", "Adequacy of the meshes"), [mesh_rows(f, s) for s in all_])

    def converged(s: Solved) -> list[tuple[str, Cell]]:
        if s.ok is None or s.residual is None:
            return [(f("Yakınsayan uyarım", "Excitations that converged"), (f("kayıt yok", "not recorded"), RED))]
        res = s.residual[np.isfinite(s.residual)]
        n = f"{f.whole(s.ok.sum())} / {f.whole(s.ok.size)}"
        return [(f("Yakınsayan uyarım", "Excitations that converged"), n if s.ok.all() else (n, RED)),
                (f("En büyük son rezidü", "Largest final residual"), f.power(float(res.max())) if res.size else "–")]
    side_by_side(f("Yakınsama", "Convergence"), [converged(s) for s in all_])
    for i, s in enumerate(all_):
        p.heading(f"{f('Kaynak bilgileri', 'Origin of the result')}: {name(i)}", 130)
        p.pairs(origin_rows(f, s, o.version), 8)
    conventions(p)
    return p.finish(_footer(o, " + ".join(s.id for s in all_)), _see_first(f, warn))


# ------------------------------------------------------------------------------------------------ design search
@dataclass
class Search:
    """A finished search as the report needs it (routers/reports.py collects it)."""
    view: Mapping[str, Any]                       # Optimizer.view with "verifications"
    params: Sequence[Mapping[str, Any]]           # descriptions of the parameters; [] when the data set is gone
    absolute: bool                                # parameters are dimensions, not changes of a base shape
    domains: Mapping[int, Mapping[str, Any]]      # design -> demo_domain.domain, worst over the frequencies
    checks: Sequence[tuple[int, Mapping[str, Any]]]                # design, warning of one of its solver jobs
    shapes: Mapping[int, tuple[np.ndarray, np.ndarray]]


def _score(req: Mapping[str, Any], dbsm: float) -> float:
    return dbsm if req["goal"] == "min" else -dbsm if req["goal"] == "max" else abs(dbsm - (req.get("target_dbsm") or 0.0))


def main_design(view: Mapping[str, Any]) -> Optional[int]:
    """The design a report is about: the best one the solver has confirmed to converge, else the best by the model."""
    top = [t["n"] for t in view["top"]]
    solved = {v["n"]: v["solver_dbsm"] for v in view["verifications"]
              if v["n"] in top and v.get("solver_dbsm") is not None and not v.get("not_converged")}
    return min(solved, key=lambda n: _score(view["request"], solved[n])) if solved else top[0] if top else None


def _mean_curve(curves: Any) -> Optional[np.ndarray]:
    if not curves:
        return None
    s = np.array(curves, np.float64)
    return 10 * np.log10(np.maximum((10 ** (s.reshape(-1, s.shape[-1]) / 10)).mean(0), 1e-40))


def parameter(f: Format, spec: Mapping[str, Any], value: float, absolute: bool) -> str:
    """As the pages show it (frontend/src/lib/demo.ts): a dimension, or a change of the base shape."""
    unit = spec.get("unit") or ""
    if absolute:
        if spec.get("none_below") is not None and value < spec["none_below"]:
            return f("yok", "none")
        k = spec.get("display_scale") or 1.0
        x = value * k
        if unit == "m":
            return f"{f.fixed(1000 * x, 0)} mm" if spec["hi"] * k < 1.2 else f"{f.fixed(x, 2)} m"
        return f"{f.fixed(x, 1)}°" if unit == "deg" else f.percent(100 * x, 1) if unit == "-" else f.fixed(x, 2)
    if unit == "deg":
        return f"{f.fixed(value, 1, True)}°"
    if unit in ("-", ""):
        return f.percent(100 * value, 1, True)
    return f"{f.fixed(value, 3, True)} {unit}"


def search_report(search: Search, o: Options, labels: Optional[Mapping[str, str]] = None) -> bytes:
    f, d, labels = Format(o.lang), search.view, labels or {}
    req, base, top = d["request"], d["base"], list(d["top"])
    specs = {s["name"]: s for s in search.params}
    word = lambda n: labels.get(n, n)                                               # noqa: E731
    name = lambda n: f("Başlangıç", "Start") if n == 0 else f(f"Tasarım {n}", f"Design {n}")      # noqa: E731
    checked = {v["n"]: v for v in d["verifications"]}
    solved = {n: v for n, v in checked.items() if v.get("solver_dbsm") is not None}
    score = lambda x: _score(req, x)                                                # noqa: E731
    known = {0: base, **{t["n"]: t for t in top}}
    main = main_design(d)
    shown = [0] + [t["n"] for t in top[:10]] + [n for n in checked if n in known and n and n not in [t["n"] for t in top[:10]]]

    warn: list[tuple[bool, str]] = []
    who: dict[tuple[bool, str], list[int]] = {}
    say = lambda hard, n, text: who.setdefault((hard, text), []).append(n)          # noqa: E731
    if d["state"] == "failed":
        warn.append((True, f("Arama bir hatayla durdu; sonuçlar yarım kalmış bir aramadan gelir.", "The search ended with an error; the results come from an unfinished search.")))
    elif d["state"] == "stopped":
        warn.append((False, f("Arama sonuna kadar yürütülmedi; daha iyi tasarımlar görülmemiş olabilir.", "The search was stopped before its end; better designs may have been missed.")))
    if not top:
        warn.append((True, f("Koşulları sağlayan tasarım bulunamadı.", "No design met the constraints.")))
    elif top[0]["n"] not in solved:
        warn.append((True, f(f"{name(top[0]['n'])} (modele göre en iyi) çözücüyle denetlenmedi: değeri yalnız model tahminidir.",
                             f"{name(top[0]['n'])} (the best by the model) was not checked with the solver: its value is a model prediction only.")))
    if top and 0 not in solved:
        warn.append((False, f("Başlangıç tasarımı çözücüyle denetlenmedi: çözücüye göre kazanç yazılamaz.",
                              "The starting design was not checked with the solver: no gain by the solver can be stated.")))
    for n, v in checked.items():
        if n not in solved:
            say(True, n, f("çözücü denetimi tamamlanmadı.", "the check with the solver was not completed."))
        elif v.get("not_converged"):
            say(True, n, f("çözücü yakınsamadı; bu tasarım denetlenmiş sayılmaz.", "the solver did not converge; this design does not count as checked."))
        elif v.get("agrees") is False:
            say(True, n, f(f"tahmin çözücüden {f.fixed(abs(v['difference_db']), 1)} dB farklı (kabul edilen {f.fixed(v['limit_db'], 1)} dB); çözücü değeri esas alınmalıdır.",
                           f"the prediction differs from the solver by {f.fixed(abs(v['difference_db']), 1)} dB (accepted {f.fixed(v['limit_db'], 1)} dB); go by the solver value."))
    for n, w in search.checks:
        if w["code"] != "not_converged":                                            # said above for the design
            say(serious(w), n, warning_text(f, w))
    accuracy = d.get("model_accuracy")
    if not accuracy:
        warn.append((True, f("Modelin doğruluğu ölçülmemiş: tahminlerin hatası bilinmiyor.", "The accuracy of the model was not measured: the error of the predictions is not known.")))
    if not search.domains:
        warn.append((False, f("Tasarımların modelin geçerlilik aralığında olup olmadığı denetlenemedi: aramanın veri seti artık yok.",
                              "It could not be checked whether the designs lie in the valid range of the model: the data set of the search is gone.")))
    for n in shown:
        dom = search.domains.get(n)
        for r in dom["reasons"] if dom else []:
            hard = dom["status"] == "outside" and r["code"] != "far_from_training"
            if r["code"] == "frequency":
                text = f(f"frekans {f.frequency(r['value'])} modelin aralığının dışında ({f.frequency(r['lo'])} – {f.frequency(r['hi'])}).",
                         f"frequency {f.frequency(r['value'])} is outside the range of the model ({f.frequency(r['lo'])} – {f.frequency(r['hi'])}).")
            elif r["code"] == "parameter":
                text = f(f"“{word(r['name'])}” modelin aralığının dışında; tahmine güvenilmez.",
                         f"“{word(r['name'])}” is outside the range of the model; the prediction cannot be relied on.")
            else:
                text = f("modelin bildiği tasarımlardan uzak; tahmin güvenilir olmayabilir.", "far from the designs the model knows; the prediction may be unreliable.")
            say(hard, n, text)
    for (hard, text), ns in who.items():
        ns = sorted(set(ns))
        few = ", ".join(name(n) for n in ns[:5]) + (f(f" ve {len(ns) - 5} tasarım daha", f" and {len(ns) - 5} more designs") if len(ns) > 5 else "")
        warn.append((hard, f"{few}: {text}"))
    warn.sort(key=lambda w: not w[0])

    family = word(str(d["family_name"]))
    p = Sheet(f, str(d["name"] or (re.sub(r"(?<=\d)\.(?=\d)", ",", family) if f.tr else family)), o.created, o.organisation, o.logo)
    p.head(f("Tasarım optimizasyonu raporu", "Design optimization report"))
    p.text(f(f"Rapor tarihi: {f.time(o.created)}", f"Date of the report: {f.time(o.created)}"), 8.5, DIM)
    p.warnings(f("Uyarılar", "Warnings"), warn, f(
        "Uyarı yok: en iyi tasarım çözücüyle denetlendi, tahmin kabul edilen fark içinde ya da fark sınırı verilmedi, tasarımlar modelin aralığında.",
        "No warnings: the best design was checked with the solver, the prediction is within the accepted difference or no limit was given, and the "
        "designs lie in the range of the model."))
    gain = lambda values, n: values[n] - values[0] if n in values and 0 in values and None not in (values[n], values[0]) else None     # noqa: E731
    model_db = {n: x["value_dbsm"] for n, x in known.items()}
    solver_db = {n: v["solver_dbsm"] for n, v in solved.items() if not v.get("not_converged")}
    if main is not None:
        byModel, bySolver = f("model tahmini", "model prediction"), f("tam dalga çözücüsü", "full-wave solver")
        value = solver_db.get(main)
        p.facts([(f("Başlangıç", "Start"), f"{_db(f, solver_db.get(0, model_db[0]))} dBsm", bySolver if 0 in solver_db else byModel),
                 (name(main), f"{_db(f, value if value is not None else model_db[main])} dBsm", bySolver if value is not None else byModel),
                 (f("Değişim, çözücü", "Change, solver"), f"{f.fixed(gain(solver_db, main), 1, True)} dB",
                  bySolver if gain(solver_db, main) is not None else f("denetlenmedi", "not checked")),
                 (f("Değişim, model", "Change, model"), f"{f.fixed(gain(model_db, main), 1, True)} dB", byModel)])

    statistic = {"mean": f("ortalama RCS", "mean RCS"), "max": f("en yüksek RCS", "highest RCS"),
                 "p90": f("açıların %90'ında aşılmayan RCS", "RCS not exceeded at 90% of the angles")}[req["statistic"]]
    goal = {"min": f("En düşük: ", "Lowest: "), "max": f("En yüksek: ", "Highest: "),
            "target": f(f"{_db(f, req.get('target_dbsm'))} dBsm değerine en yakın: ", f"Closest to {_db(f, req.get('target_dbsm'))} dBsm: ")}[req["goal"]] + statistic
    phi = np.asarray(d["phi_deg"], float)
    limits = [f(f"iç hacim başlangıcın en az {f.percent(100 * req['min_volume_ratio'])} kadarı", f"inner volume at least {f.percent(100 * req['min_volume_ratio'])} of the start")] \
        if req.get("min_volume_ratio") else []
    if req.get("max_coverage"):
        limits.append(f("modelin bildiği tasarımlara yakın", "near the designs the model knows"))
    p.label(f("Arama", "Search"))
    p.pairs([(f("Hedef", "Goal"), goal), (f("Frekans", "Frequency"), ", ".join(f.frequency(x) for x in req["frequencies_hz"])),
             (f("Geliş açısı φ", "Incidence φ"), _angles(f, phi)), (f("Polarizasyon", "Polarization"), ", ".join(SYMBOL[q] * 2 for q in req["polarizations"])),
             (f("Koşullar", "Constraints"), "; ".join(limits) or f("yok", "none")),
             (f("Denenen tasarım", "Designs tried"), f.whole(d["evaluated"]) + (f(f" ({f.whole(d['rejected'])} tanesi koşul dışı)", f" ({f.whole(d['rejected'])} broke a constraint)") if d["rejected"] else ""))])

    if search.shapes and o.geometry and main is not None:
        gap, w, h = 12.0, (p.width - 12) / 2, 165.0
        pair = [n for n in (0, main) if n in search.shapes]
        k = max(max(extent(search.shapes[n][0], "oblique")[0] / (0.9 * w), extent(search.shapes[n][0], "oblique")[1] / (0.9 * (h - AXES_HEIGHT))) for n in pair)
        p.need(h + 46)
        for c, n in enumerate(pair):
            x = LEFT + c * (w + gap)
            p.pdf.text(x, p.y + 9, name(n), 9, "B")
            p.pdf.text(x, p.y + 20, _size(f, search.shapes[n][0]), 8, color=DIM)
            picture(p, *search.shapes[n], "oblique", x, p.y + 22, w, h, max(k, 1e-12))
        p.y += h + 30
    elif o.geometry and main is not None:
        p.note(f("Geometri görüntüsü çizilemedi: aramanın veri seti açılamadı.", "The geometry could not be drawn: the data set of the search could not be opened."))

    p.heading(f("Tasarımlar", "Designs"), 110)
    rows: list[list[Cell]] = []
    for n in shown:
        x, v = known[n], checked.get(n)
        verdict: Cell = "–"
        if v and v.get("not_converged"):
            verdict = (f("yakınsamadı", "not converged"), RED)
        elif v and v.get("agrees") is not None:
            verdict = f("uyuyor", "agrees") if v["agrees"] else (f("uymuyor", "differs"), RED)
        elif v and n in solved:
            verdict = f("sınır verilmedi", "no limit given")
        c = x.get("coverage")
        near: Cell = "–" if c is None else f("yakın", "near") if c <= 1 else f("sınırda", "at the edge") if c <= FAR else (f("uzak", "far"), AMBER)
        rows.append([name(n), _db(f, x["value_dbsm"], 2), _db(f, v.get("solver_dbsm"), 2) if v else "–",
                     f.fixed(v.get("difference_db"), 2, True) if v else "–", verdict,
                     f.percent(100 * x["volume"] / base["volume"]) if x.get("volume") and base.get("volume") else "–", near])
    p.table([("", 1.2, "left"), (f("Model (dBsm)", "Model (dBsm)"), 1, "right"), (f("Çözücü (dBsm)", "Solver (dBsm)"), 1, "right"),
             (f("Model − çözücü (dB)", "Model − solver (dB)"), 1.1, "right"), (f("Sonuç", "Verdict"), 1.1, "right"),
             (f("Hacim", "Volume"), 0.8, "right"), (f("Bilinen tasarımlara", "To known designs"), 1.1, "right")], rows, 8.5)
    refined = [(n, v["refined"]) for n, v in solved.items() if (v.get("refined") or {}).get("change_db") is not None]
    for n, r in refined:
        p.note(f(f"{name(n)}: kenarları yarıya inen ağda çözücü sonucu {f.fixed(r['change_db'], 2, True)} dB değişti.",
                 f"{name(n)}: on a mesh with half the edge length the solver result changed by {f.fixed(r['change_db'], 2, True)} dB.")
               + (f(" Bu çözüm yakınsamadı.", " That solution did not converge.") if r.get("not_converged") else ""))

    p.heading(f("Arama ve eğriler", "Search and curves"), 250)
    points = d.get("points") or []
    if points and base and base["value_dbsm"] is not None:
        n, y = np.array([q[0] for q in points], float), np.array([q[1] for q in points], float)
        best = [base["value_dbsm"]]
        for q in y:
            best.append(q if score(q) < score(best[-1]) else best[-1])
        bx = np.repeat(np.concatenate([[0.0], n]), 2)[1:]                            # steps
        p.label(f("Aramanın ilerleyişi (model tahmini)", "Progress of the search (model prediction)"), 212)
        p.chart([Curve(f("Denenen tasarımlar", "Designs tried"), n, y, SERIES[1], dots=True),
                 Curve(f("O ana kadarki en iyi", "Best so far"), bx, np.repeat(best, 2)[:-1], SERIES[0], width=1.4)],
                f("Tasarım numarası", "Design number"), "RCS (dBsm)", 190, level=(float(req["target_dbsm"]), f("hedef", "target")) if req["goal"] == "target" else None)
    curves = []
    for n in [0] + ([main] if main else []):
        color = SERIES[0] if not n else SERIES[1]
        for source, data, dash in (("model", known[n].get("curves"), DASHES[1]), (f("çözücü", "solver"), (checked.get(n) or {}).get("curves"), None)):
            m = _mean_curve(data)
            if m is not None and len(m) == len(phi):
                curves.append(Curve(f"{name(n)} ({source})", phi, m, color, dash, 1.4 if dash is None else 1.0))
    if curves and len(phi) > 1:
        several = len(req["frequencies_hz"]) * len(req["polarizations"]) > 1
        p.label(f("Açıya göre RCS" + (" (frekans ve polarizasyonların ortalaması)" if several else ""),
                  "RCS over the angle" + (" (average of frequencies and polarizations)" if several else "")), 212)
        rcs_chart(p, curves, "phi", False)

    p.heading(f("Parametreler", "Parameters"), 90)
    shape = lambda n, k: parameter(f, specs[k], known[n]["params"][k], search.absolute) if k in specs else f.short(known[n]["params"][k], 4)    # noqa: E731
    bound = lambda k, x: parameter(f, specs[k], x, search.absolute) if k in specs else f.short(x, 4)     # noqa: E731
    p.table([(f("Değişken", "Variable"), 2, "left"), (f("Aranan aralık", "Range searched"), 1.6, "right"), (name(0), 1, "right"),
             *([(name(main), 1, "right")] if main else [])],
            [[word(v["name"]), f"{bound(v['name'], v['lo'])} … {bound(v['name'], v['hi'])}", shape(0, v["name"]), *([shape(main, v["name"])] if main else [])]
             for v in req["variables"]], 8.5)

    p.heading(f("Modelin doğruluğu ve geçerlilik aralığı", "Accuracy and valid range of the model"), 90)
    if accuracy:
        count = accuracy.get("n_designs")
        on = f(f"modelin görmediği {f.whole(count)} tasarımda" if count else "modelin görmediği tasarımlarda", f"on {f.whole(count)} designs the model had not seen" if count else "on designs the model had not seen")
        p.text(f(f"Tahminin çözücüden farkı {on} {f.fixed(accuracy['rms_db'], 2)} dB (RMS) ölçüldü. Tek bir tasarımdaki hata daha büyük olabilir.",
                 f"The difference between prediction and solver was measured {on}: {f.fixed(accuracy['rms_db'], 2)} dB (RMS). The error for a single design can be larger."))
    else:
        p.text(f("Modelin doğruluğu ölçülmemiş.", "The accuracy of the model was not measured."), color=RED)
    domain = next(iter(search.domains.values()), None)
    if domain:
        lo, hi = domain["frequency_hz"]
        p.text(f(f"Geçerli frekans: {f.frequency(lo)}" + (f" – {f.frequency(hi)}" if hi > lo * 1.0001 else "") + ".", f"Valid frequency: {f.frequency(lo)}" + (f" – {f.frequency(hi)}" if hi > lo * 1.0001 else "") + "."))
    if search.params:
        p.table([(f("Parametre", "Parameter"), 2, "left"), (f("Geçerli aralık", "Valid range"), 2, "right")],
                [[word(s["name"]), f"{parameter(f, s, s['lo'], search.absolute)} … {parameter(f, s, s['hi'], search.absolute)}"] for s in search.params], 8)

    p.heading(f("Kaynak bilgileri", "Origin of the result"), 120)
    none = f("kayıt yok", "not recorded")
    p.pairs([(f("Arama numarası", "Search number"), d["id"]), (f("Arama başladı", "Search started"), f.time(d["created_at"])),
             (f("Uygulama sürümü", "Application version"), o.version), (f("Çözücü sürümü", "Solver version"), d.get("solver_version") or ("–" if not solved else none)),
             (f("Çözücü işleri", "Solver jobs"), ", ".join(j for v in d["verifications"] for j in v["jobs"]) or "–"),
             (f("Model dosyası özeti (SHA-256)", "Digest of the model file (SHA-256)"), d.get("model_sha256") or none),
             (f("Veri seti özeti (SHA-256)", "Digest of the data set (SHA-256)"), d.get("dataset_sha256") or none)], 8)
    conventions(p, model=True)
    return p.finish(_footer(o, d["id"]), _see_first(f, warn))
