"""Layout of the reports (report.py) on A4 pages: headings, paragraphs, tables and line charts that wrap and break, and
numbers and dates as Turkish or English readers write them."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .pdf import Color, Pdf, clean, fonts, jpeg_size, rgb

INK, DIM, GRID, PALE = rgb("#16191c"), rgb("#596168"), rgb("#dfe3e6"), rgb("#f5f6f7")
RED, AMBER = rgb("#a3201a"), rgb("#8a5a00")
SERIES = [INK, rgb("#bf4f12"), rgb("#0b6b60"), rgb("#6a5bc0")]        # as frontend/src/charts/PlotlyChart.tsx, light
DASHES: list[Optional[Sequence[float]]] = [None, (5, 2), (1.2, 2.4), (7, 2, 1.5, 2)]     # told apart without colour
LEFT, RIGHT, TOP, BOTTOM = 48.0, 48.0, 62.0, 54.0
LEADING = 1.38
MAX_POINTS = 4000                                                     # of a curve; more cannot be seen

Cell = Union[str, tuple[str, Color]]


class Format:
    """Numbers, units and dates of one language ("tr" | "en")."""

    def __init__(self, lang: str):
        self.lang, self.tr = lang, lang == "tr"

    def __call__(self, tr: str, en: str) -> str:
        return tr if self.tr else en

    def _marks(self, s: str) -> str:
        s = s.replace("-", "−")
        return s.translate(str.maketrans(",.", ".,")) if self.tr else s

    def fixed(self, x: Optional[float], digits: int = 1, sign: bool = False) -> str:
        if x is None or not np.isfinite(x):
            return "–"
        s = f"{x:{'+' if sign else ''},.{digits}f}"
        return self._marks(s[1:] if s[:1] in "+-" and not s.strip("+-0.,") else s)

    def short(self, x: Optional[float], digits: int = 3) -> str:
        """``digits`` significant digits."""
        return "–" if x is None or not np.isfinite(x) else self._marks(f"{x + 0.0:.{digits}g}")

    def whole(self, x: Any) -> str:
        return "–" if x is None else self._marks(f"{int(x):,}")

    def power(self, x: Optional[float]) -> str:
        return "–" if x is None or not np.isfinite(x) else self._marks(f"{x:.1e}")

    def percent(self, x: float, digits: int = 0, sign: bool = False) -> str:
        s = self.fixed(x, digits, sign)
        return f"{s}%" if not self.tr else f"{s[0]}%{s[1:]}" if s[0] in "+−" else f"%{s}"

    def frequency(self, hz: float) -> str:
        for unit, k in (("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3)):
            if hz >= k:
                return f"{self.short(hz / k, 6)} {unit}"
        return f"{self.short(hz, 6)} Hz"

    def length(self, m: float) -> str:
        return f"{self.short(1000 * m, 3)} mm" if abs(m) < 1 else f"{self.fixed(m, 2)} m"

    def seconds(self, s: float) -> str:
        if s < 60:
            return f"{self.fixed(s, 1)} {self('sn', 's')}"
        m, h = self("dk", "min"), self("sa", "h")
        return f"{int(s // 60)} {m}" if s < 3600 else f"{int(s // 3600)} {h} {int(s % 3600 // 60)} {m}"

    def time(self, when: Union[str, datetime, None]) -> str:
        if isinstance(when, str):
            try:
                when = datetime.fromisoformat(when.replace("Z", "+00:00"))
            except ValueError:
                return "–"
        if when is None:
            return "–"
        when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
        return when.strftime("%d.%m.%Y %H:%M UTC" if self.tr else "%Y-%m-%d %H:%M UTC")


@dataclass
class Curve:
    name: str
    x: np.ndarray
    y: np.ndarray
    color: Color = INK
    dash: Optional[Sequence[float]] = None
    width: float = 1.2
    dots: bool = False                                                # single points instead of a line
    bad: Optional[np.ndarray] = field(default=None)                   # points to mark as not reliable


def wrap(text: str, width: float, size: float, font: str = "R") -> list[str]:
    f, lines, line = fonts()[font], [], ""
    for word in clean(text).split():
        joined = f"{line} {word}" if line else word
        if f.width(joined, size) <= width:
            line = joined
            continue
        if line:
            lines.append(line)
        while f.width(word, size) > width and len(word) > 1:          # a word longer than the line: cut it
            n = next(k for k in range(len(word) - 1, 0, -1) if k == 1 or f.width(word[:k], size) <= width)
            lines.append(word[:n])
            word = word[n:]
        line = word
    return lines + [line] if line or not lines else lines


def ticks(lo: float, hi: float, count: int, angle: bool = False) -> np.ndarray:
    span = max(hi - lo, 1e-12)
    raw = span / max(count, 1)
    ten = 10.0 ** np.floor(np.log10(raw))
    steps = [1, 2, 5, 10, 15, 30, 45, 60, 90, 180] if angle and raw > 0.8 else [k * ten for k in (1, 2, 2.5, 5, 10)]
    step = next((s for s in steps if s >= raw * 0.999), steps[-1])
    k = np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1)
    return k * step


def _thin(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest point of every stretch of a very long curve."""
    if len(x) <= MAX_POINTS:
        return x, y
    keep = [i for part in np.array_split(np.arange(len(x)), MAX_POINTS // 2)
            for i in sorted({int(part[np.argmin(y[part])]), int(part[np.argmax(y[part])])})]
    return x[keep], y[keep]


class Sheet:
    """Pages filled from top to bottom; ``self.y`` is where the next thing goes."""

    def __init__(self, fmt: Format, title: str, created: datetime, organisation: str = "", logo: Optional[bytes] = None):
        self.f, self.title, self.organisation = fmt, title, organisation
        self.pdf = Pdf(title, fmt.lang, created)
        self.width = self.pdf.w - LEFT - RIGHT
        self.bottom = self.pdf.h - BOTTOM
        self.logo = logo
        self.y = 0.0
        self.new_page()

    def new_page(self) -> None:
        self.pdf.add_page()
        self.y = TOP

    def need(self, height: float) -> None:
        if self.y + height > self.bottom and self.y > TOP + 1:
            self.new_page()

    def space(self, height: float) -> None:
        self.y += height

    def head(self, kind: str) -> None:
        """Top of the first page: organisation and logo, what the report is, and its subject."""
        y = 40.0
        if self.logo:
            w, h, _ = jpeg_size(self.logo)
            k = min(150 / w, 46 / h)
            self.pdf.jpeg(self.pdf.w - RIGHT - w * k, y, w * k, h * k, self.logo)
        for line in wrap(self.organisation, self.width - 170, 10.5, "B") if self.organisation else []:
            self.pdf.text(LEFT, y + 10, line, 10.5, "B")
            y += 14
        self.y = max(y + 8, 96 if self.logo else 0)
        self.pdf.text(LEFT, self.y + 10, kind, 10, color=DIM)
        self.y += 16
        for line in wrap(self.title, self.width, 18, "B")[:3]:
            self.pdf.text(LEFT, self.y + 18, line, 18, "B")
            self.y += 23
        self.y += 6

    def heading(self, text: str, keep: float = 60) -> None:
        """A section title that stays with at least ``keep`` points of what follows."""
        self.need(34 + keep)
        self.y += 12 if self.y > TOP + 1 else 0
        self.pdf.text(LEFT, self.y + 12, text, 13, "B")
        self.y += 22

    def label(self, text: str, keep: float = 40) -> None:
        self.need(16 + keep)
        self.pdf.text(LEFT, self.y + 9, text, 9.5, "B")
        self.y += 16

    def text(self, text: str, size: float = 9, color: Color = INK, font: str = "R", indent: float = 0, bullet: str = "") -> None:
        for i, line in enumerate(wrap(text, self.width - indent, size, font)):
            self.need(size * LEADING)
            if bullet and not i:
                self.pdf.text(LEFT + indent - 9, self.y + size, bullet, size, font, color)
            self.pdf.text(LEFT + indent, self.y + size, line, size, font, color)
            self.y += size * LEADING
        self.y += 3

    def note(self, text: str) -> None:
        self.text(text, 8, DIM)

    def warnings(self, title: str, items: Sequence[tuple[bool, str]], none: str) -> None:
        """The box of page 1; ``items``: (serious, sentence)."""
        size, x = 9.0, LEFT + 14
        color = RED if any(s for s, _ in items) else AMBER if items else DIM
        rows = [(s, wrap(t, self.width - 36, size)) for s, t in items] or [(False, wrap(none, self.width - 26, size))]
        height = 24 + sum(len(r) * size * LEADING + 3 for _, r in rows) + 5
        self.need(height)
        self.pdf.rect(LEFT, self.y, self.width, height, fill=PALE)
        self.pdf.rect(LEFT, self.y, 3, height, fill=color)
        self.pdf.text(x, self.y + 15, title, 10.5, "B", color)
        y = self.y + 24
        for serious, lines in rows:
            for i, line in enumerate(lines):
                if items and not i:
                    self.pdf.text(x, y + size, "!" if serious else "•", size, "B", RED if serious else AMBER)
                self.pdf.text(x + (10 if items else 0), y + size, line, size)
                y += size * LEADING
            y += 3
        self.y += height + 10

    def facts(self, items: Sequence[tuple[str, str, str]]) -> None:
        """Large values side by side: (label, value, remark)."""
        w = self.width / len(items)
        self.need(58)
        below = 0
        for i, (label, value, remark) in enumerate(items):
            x = LEFT + i * w
            self.pdf.text(x, self.y + 9, label, 8, color=DIM)
            self.pdf.text(x, self.y + 27, value, 15, "B")
            lines = wrap(remark, w - 10, 8) if remark else []
            for k, line in enumerate(lines):
                self.pdf.text(x, self.y + 39 + 10.5 * k, line, 8, color=DIM)
            below = max(below, len(lines))
        self.y += 36 + 10.5 * below + 6

    def table(self, columns: Sequence[tuple[str, float, str]], rows: Sequence[Sequence[Cell]], size: float = 8.5) -> None:
        """``columns``: (title, share of the width, "left" | "right"). Long texts wrap; the title row is repeated."""
        total = sum(c[1] for c in columns)
        widths = [self.width * c[1] / total for c in columns]
        step, gap = size * LEADING, 6.0

        def row(cells: Sequence[Cell], font: str, color: Color) -> Callable[[], float]:
            texts = [(c, color) if isinstance(c, str) else c for c in cells]
            lines = [wrap(t, w - gap, size, font) for (t, _), w in zip(texts, widths, strict=True)]
            height = max(len(x) for x in lines) * step + 5

            def draw() -> float:
                x = LEFT
                for (_, ink), part, w, (_, _, align) in zip(texts, lines, widths, columns, strict=True):
                    for i, s in enumerate(part):
                        self.pdf.text(x + (w - gap if align == "right" else 0), self.y + 2 + size + i * step, s, size, font, ink, align)
                    x += w
                return height
            draw.height = height                                       # type: ignore[attr-defined]
            return draw

        def put(draw: Callable[[], float], line: Color) -> None:
            self.y += draw()
            self.pdf.line([(LEFT, self.y), (LEFT + self.width, self.y)], line, 0.5)

        title = row([c[0] for c in columns], "B", DIM) if any(c[0] for c in columns) else None
        body = [row(r, "R", INK) for r in rows]
        self.need(sum(d.height for d in [*([title] if title else []), *body[:2]]))         # type: ignore[attr-defined]
        if title:
            put(title, DIM)
        for d in body:
            if self.y + d.height > self.bottom:                       # type: ignore[attr-defined]
                self.new_page()
                if title:
                    put(title, DIM)
            put(d, GRID)
        self.y += 8

    def pairs(self, rows: Sequence[tuple[str, Cell]], size: float = 9) -> None:
        self.table([("", 0.36, "left"), ("", 0.64, "left")], rows, size)

    def chart(self, curves: Sequence[Curve], x_title: str, y_title: str, height: float = 205, angle: bool = False,
              floor: Optional[float] = None, log: bool = False, level: Optional[tuple[float, str]] = None) -> bool:
        """A line chart with its legend. ``floor``: lowest value of the axis at most (lower parts of the curves are cut);
        ``log``: y are decimal logarithms; ``level``: a horizontal line and its name. True if something was cut."""
        f, pdf = self.f, self.pdf
        ys = np.concatenate([c.y[np.isfinite(c.y)] for c in curves])
        xs = np.concatenate([c.x for c in curves])
        lo, hi = float(ys.min()), float(ys.max())
        if level:
            lo, hi = min(lo, level[0]), max(hi, level[0])
        cut = floor is not None and lo < floor
        lo = max(lo, floor) if floor is not None else lo
        pad = max(0.06 * (hi - lo), 0.5)
        lo, hi = lo - (0 if cut else pad), hi + pad
        x0, x1 = float(xs.min()), float(xs.max())
        if x1 - x0 < 1e-9:
            x0, x1 = x0 - 1, x1 + 1
        self.need(height + 30)
        x = LEFT                                                      # legend
        for c in curves:
            w = fonts()["R"].width(clean(c.name), 8.5) + 34
            if x + w > LEFT + self.width and x > LEFT:
                x, self.y = LEFT, self.y + 12
            if c.dots:
                pdf.dot(x + 9, self.y + 6, 1.7, c.color)
            else:
                pdf.line([(x, self.y + 6), (x + 18, self.y + 6)], c.color, c.width, c.dash)
            pdf.text(x + 22, self.y + 9, c.name, 8.5)
            x += w
        if any(c.bad is not None and c.bad.any() for c in curves):
            text = f("yakınsamadı", "not converged")
            if x + 90 > LEFT + self.width:
                x, self.y = LEFT, self.y + 12
            self._cross(x + 6, self.y + 6)
            pdf.text(x + 13, self.y + 9, text, 8.5)
        self.y += 17
        room = 56 if log else 42                                      # for the numbers of the y axis and its title
        bx, by, bw, bh = LEFT + room, self.y, self.width - room - 4, height - 34
        px = lambda v: bx + (v - x0) / (x1 - x0) * bw                 # noqa: E731
        py = lambda v: by + bh - (v - lo) / (hi - lo) * bh            # noqa: E731
        marks = np.arange(np.ceil(lo), np.floor(hi) + 1) if log else ticks(lo, hi, 6)
        if log and len(marks) > 8:
            marks = marks[::int(np.ceil(len(marks) / 8))]
        digits = 0 if len(marks) < 2 or abs(marks[1] - marks[0]) >= 1 else 2 if abs(marks[1] - marks[0]) < 0.1 else 1
        for m in marks:
            pdf.line([(bx, py(m)), (bx + bw, py(m))], GRID, 0.5)
            pdf.text(bx - 5, py(m) + 3, f.power(10.0 ** m) if log else f.fixed(m, digits), 8, color=DIM, align="right")
        for m in ticks(x0, x1, 9, angle):
            pdf.line([(px(m), by + bh), (px(m), by + bh + 3)], DIM, 0.5)
            pdf.text(px(m), by + bh + 12, f.short(m, 6) + ("°" if angle else ""), 8, color=DIM, align="center")
        pdf.line([(bx, by + bh), (bx + bw, by + bh)], DIM, 0.6)
        pdf.text(bx + bw / 2, by + bh + 25, x_title, 8.5, color=DIM, align="center")
        pdf.text(LEFT + 6, by + bh / 2, y_title, 8.5, color=DIM, align="center", up=True)
        if level:
            pdf.line([(bx, py(level[0])), (bx + bw, py(level[0]))], DIM, 0.8, (4, 3))
            pdf.text(bx + bw, py(level[0]) - 3, level[1], 8, color=DIM, align="right")
        pdf.clip(bx - 2, by, bw + 4, bh)
        for c in curves:
            ok = np.isfinite(c.y)
            cx, cy = _thin(c.x[ok], c.y[ok])
            if c.dots or len(cx) < 2:
                for a, b in zip(cx, cy, strict=True):
                    pdf.dot(px(a), py(b), 1.7 if len(cx) < 200 else 1.1, c.color)
            else:
                pdf.line([(px(a), py(b)) for a, b in zip(cx, cy, strict=True)], c.color, c.width, c.dash)
        for c in curves:
            if c.bad is not None and c.bad.any():
                at = np.flatnonzero(c.bad & np.isfinite(c.y))
                if len(at) > 40:                                      # the start of every stretch and some within
                    at = np.union1d(at[np.diff(at, prepend=-2) > 1], at[::len(at) // 20])
                for i in at:
                    self._cross(px(c.x[i]), py(max(c.y[i], lo)))
        pdf.unclip()
        self.y = by + bh + 34
        return cut

    def _cross(self, x: float, y: float) -> None:
        for s in (-1, 1):
            self.pdf.line([(x - 2.4, y - 2.4 * s), (x + 2.4, y + 2.4 * s)], RED, 1)

    def finish(self, remark: str, warned: str) -> bytes:
        """Page numbers on every page; from page 2 on its subject, and ``warned`` if the first page has warnings."""
        n = len(self.pdf.pages)
        for i in range(n):
            y = self.pdf.h - 30
            self.pdf.line([(LEFT, y - 11), (self.pdf.w - RIGHT, y - 11)], GRID, 0.5, page=i)
            self.pdf.text(LEFT, y, remark, 7.5, color=DIM, page=i)
            self.pdf.text(self.pdf.w - RIGHT, y, self.f(f"Sayfa {i + 1} / {n}", f"Page {i + 1} of {n}"), 7.5, color=DIM, align="right", page=i)
            if i:
                subject = wrap(self.title, self.width - (fonts()["R"].width(warned, 8) + 20 if warned else 0), 8)
                self.pdf.text(LEFT, 36, subject[0] + ("…" if len(subject) > 1 else ""), 8, color=DIM, page=i)
                if warned:
                    self.pdf.text(self.pdf.w - RIGHT, 36, warned, 8, color=RED, align="right", page=i)
        return self.pdf.output()
