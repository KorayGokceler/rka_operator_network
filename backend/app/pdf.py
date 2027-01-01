"""A small PDF writer for the reports (report.py): text in an embedded font, lines, areas, images, pages.

Nothing but the standard library: PDF 1.7 with compressed streams, the two font files of ``fonts/`` (IBM Plex Sans,
SIL OFL 1.1, unmodified) embedded as Unicode fonts, so that Turkish and Greek letters print and can be searched.
The same calls give the same bytes: the date is an argument and the file identifier is a hash of the pages.

Lengths are points (1/72 inch); the origin is the top left corner of the page, y goes down.
"""
from __future__ import annotations

import hashlib
import struct
import unicodedata
import zlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

A4 = (595.28, 841.89)
FONTS = Path(__file__).with_name("fonts")
_TABLES = ("cvt ", "fpgm", "glyf", "head", "hhea", "hmtx", "loca", "maxp", "prep")     # what a PDF viewer reads
Color = tuple[float, float, float]


def rgb(hex_color: str) -> Color:
    return tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))            # type: ignore[return-value]


def clean(text: object) -> str:
    """One line without control characters; letters in their composed form (the font has no separate accents)."""
    s = unicodedata.normalize("NFC", str(text))
    return "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in s)


class Font:
    """A TrueType font from its WOFF file: widths and glyph numbers for the text, the tables for the PDF."""

    def __init__(self, path: Path, name: str):
        self.name = name
        data = path.read_bytes()
        magic, flavor, _, n = struct.unpack(">4sIIH", data[:14])
        if magic != b"wOFF" or flavor != 0x00010000:
            raise ValueError(f"{path.name}: not a TrueType WOFF file")
        tables: dict[str, bytes] = {}
        for i in range(n):
            tag, off, comp, size, _ = struct.unpack(">4s4I", data[44 + 20 * i:64 + 20 * i])
            raw = data[off:off + comp]
            tables[tag.decode()] = zlib.decompress(raw) if comp < size else raw
        self.units = struct.unpack(">H", tables["head"][18:20])[0]
        self.bbox = struct.unpack(">4h", tables["head"][36:44])
        self.ascent, self.descent = struct.unpack(">2h", tables["hhea"][4:8])
        count = struct.unpack(">H", tables["hhea"][34:36])[0]
        glyphs = struct.unpack(">H", tables["maxp"][4:6])[0]
        adv = [struct.unpack(">H", tables["hmtx"][4 * i:4 * i + 2])[0] for i in range(count)]
        self.advance = adv + adv[-1:] * (glyphs - count)
        self.glyph = self._cmap(tables["cmap"])
        self.file = self._sfnt({t: tables[t] for t in _TABLES if t in tables})

    @staticmethod
    def _cmap(t: bytes) -> dict[int, int]:
        """Character -> glyph from the format 4 subtable (all of the basic plane)."""
        for i in range(struct.unpack(">H", t[2:4])[0]):
            platform, encoding, off = struct.unpack(">HHI", t[4 + 8 * i:12 + 8 * i])
            if (platform, encoding) in ((3, 1), (0, 3)) and struct.unpack(">H", t[off:off + 2])[0] == 4:
                seg = struct.unpack(">H", t[off + 6:off + 8])[0] // 2
                at = off + 14
                end = struct.unpack(f">{seg}H", t[at:at + 2 * seg])
                start = struct.unpack(f">{seg}H", t[at + 2 * seg + 2:at + 4 * seg + 2])
                delta = struct.unpack(f">{seg}H", t[at + 4 * seg + 2:at + 6 * seg + 2])
                base = at + 6 * seg + 2
                offs = struct.unpack(f">{seg}H", t[base:base + 2 * seg])
                out = {}
                for k in range(seg):
                    for c in range(start[k], min(end[k], 0xFFFE) + 1):
                        g = c
                        if offs[k]:
                            p = base + 2 * k + offs[k] + 2 * (c - start[k])
                            g = struct.unpack(">H", t[p:p + 2])[0]
                            if not g:
                                continue
                        if (g + delta[k]) & 0xFFFF:
                            out[c] = (g + delta[k]) & 0xFFFF
                return out
        raise ValueError("font without a Unicode table")

    @staticmethod
    def _sfnt(tables: dict[str, bytes]) -> bytes:
        n = len(tables)
        power = 1 << (n.bit_length() - 1)
        head = struct.pack(">IHHHH", 0x00010000, n, 16 * power, power.bit_length() - 1, 16 * (n - power))
        body, pos = b"", 12 + 16 * n
        for tag in sorted(tables):
            d = tables[tag]
            pad = d + b"\0" * (-len(d) % 4)
            checksum = sum(struct.unpack(f">{len(pad) // 4}I", pad)) & 0xFFFFFFFF
            head += struct.pack(">4s3I", tag.encode(), checksum, pos + len(body), len(d))
            body += pad
        return head + body

    def width(self, text: str, size: float) -> float:
        return sum(self.advance[self.glyph.get(ord(c), 0)] for c in text) * size / self.units


@lru_cache(maxsize=1)
def fonts() -> dict[str, Font]:
    return {"R": Font(FONTS / "IBMPlexSans-Regular.woff", "IBMPlexSans"),
            "B": Font(FONTS / "IBMPlexSans-SemiBold.woff", "IBMPlexSans-SemiBold")}


def jpeg_size(data: bytes) -> tuple[int, int, int]:
    """(width, height, colour channels) of a JPEG; ValueError for anything else."""
    i = 2
    if data[:2] == b"\xff\xd8":
        while i + 9 < len(data) and data[i] == 0xFF:
            marker, size = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
            if 0xC0 <= marker <= 0xC2:
                h, w, channels = struct.unpack(">HHB", data[i + 5:i + 10])
                if w and h and channels in (1, 3) and data[i + 4] == 8:
                    return w, h, channels
                break
            i += 2 + size
    raise ValueError("not a JPEG image (8 bits, grey or RGB)")


def _num(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


class Pdf:
    def __init__(self, title: str, lang: str, created: datetime, size: tuple[float, float] = A4):
        self.title, self.lang, self.created = clean(title), lang, created
        self.w, self.h = size
        self.pages: list[list[str]] = []
        self.images: list[tuple[int, int, str, str, bytes]] = []
        self.used: dict[str, dict[int, int]] = {k: {} for k in fonts()}

    # -- drawing on the last page (``page``: another one)
    def add_page(self) -> None:
        self.pages.append([])

    def _op(self, op: str, page: int = -1) -> None:
        self.pages[page].append(op)

    def text(self, x: float, y: float, text: str, size: float = 9, font: str = "R", color: Color = (0, 0, 0),
             align: str = "left", page: int = -1, up: bool = False) -> float:
        """Text with its baseline at ``y``; ``up`` turns it to run upwards. Returns its width."""
        text, f = clean(text), fonts()[font]
        width = f.width(text, size)
        back = width * {"left": 0.0, "center": 0.5, "right": 1.0}[align]
        codes = []
        for c in text:
            g = f.glyph.get(ord(c), 0)
            if g:
                self.used[font].setdefault(g, ord(c))
            codes.append(f"{g:04x}")
        m = f"0 1 -1 0 {_num(x)} {_num(self.h - y - back)}" if up else f"1 0 0 1 {_num(x - back)} {_num(self.h - y)}"
        fill = " ".join(_num(c) for c in color)
        self._op(f"BT /{font} {_num(size)} Tf {fill} rg {m} Tm <{''.join(codes)}> Tj ET", page)
        return width

    def line(self, points: Iterable[Sequence[float]], color: Color = (0, 0, 0), width: float = 0.5,
             dash: Optional[Sequence[float]] = None, page: int = -1) -> None:
        p = [f"{_num(a)} {_num(self.h - b)}" for a, b in points]
        if len(p) < 2:
            return
        d = " ".join(_num(v) for v in dash or ())
        self._op(f"q 1 J 1 j {_num(width)} w [{d}] 0 d {' '.join(_num(c) for c in color)} RG {p[0]} m "
                 + " ".join(f"{q} l" for q in p[1:]) + " S Q", page)

    def rect(self, x: float, y: float, w: float, h: float, fill: Optional[Color] = None,
             stroke: Optional[Color] = None, width: float = 0.5) -> None:
        box = f"{_num(x)} {_num(self.h - y - h)} {_num(w)} {_num(h)} re"
        if fill:
            self._op(f"q {' '.join(_num(c) for c in fill)} rg {box} f Q")
        if stroke:
            self._op(f"q {_num(width)} w {' '.join(_num(c) for c in stroke)} RG {box} S Q")

    def dot(self, x: float, y: float, r: float, color: Color) -> None:
        """A round dot: a line of no length with round ends."""
        at = f"{_num(x)} {_num(self.h - y)}"
        self._op(f"q 1 J {_num(2 * r)} w {' '.join(_num(c) for c in color)} RG {at} m {at} l S Q")

    def clip(self, x: float, y: float, w: float, h: float) -> None:
        """Nothing outside this box is drawn until ``unclip``."""
        self._op(f"q {_num(x)} {_num(self.h - y - h)} {_num(w)} {_num(h)} re W n")

    def unclip(self) -> None:
        self._op("Q")

    def _image(self, x: float, y: float, w: float, h: float, image: tuple[int, int, str, str, bytes]) -> None:
        if image not in self.images:
            self.images.append(image)
        self._op(f"q {_num(w)} 0 0 {_num(h)} {_num(x)} {_num(self.h - y - h)} cm /I{self.images.index(image)} Do Q")

    def gray(self, x: float, y: float, w: float, h: float, width: int, height: int, pixels: bytes) -> None:
        self._image(x, y, w, h, (width, height, "DeviceGray", "FlateDecode", zlib.compress(pixels, 9)))

    def jpeg(self, x: float, y: float, w: float, h: float, data: bytes) -> None:
        pw, ph, channels = jpeg_size(data)
        self._image(x, y, w, h, (pw, ph, "DeviceRGB" if channels == 3 else "DeviceGray", "DCTDecode", data))

    # -- file
    def _font_objects(self, key: str, first: int) -> list[bytes]:
        """Five objects from number ``first``: font, glyph font, descriptor, file, glyph -> character table."""
        f, used = fonts()[key], self.used[key]
        k = 1000 / f.units
        widths = " ".join(f"{g} [{_num(f.advance[g] * k)}]" for g in sorted({0, *used}))
        box = " ".join(_num(b * k) for b in f.bbox)
        items = sorted(used.items())
        maps = "".join(f"{len(part)} beginbfchar\n" + "".join(f"<{g:04x}> <{c:04x}>\n" for g, c in part) + "endbfchar\n"
                       for part in (items[i:i + 100] for i in range(0, len(items), 100)))
        cmap = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n/CIDSystemInfo << /Registry (Adobe) "
                "/Ordering (UCS) /Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
                f"1 begincodespacerange <0000> <ffff> endcodespacerange\n{maps}endcmap\n"
                "CMapName currentdict /CMap defineresource pop end end")
        return [
            (f"<< /Type /Font /Subtype /Type0 /BaseFont /{f.name} /Encoding /Identity-H "
             f"/DescendantFonts [{first + 1} 0 R] /ToUnicode {first + 4} 0 R >>").encode(),
            (f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{f.name} /CIDSystemInfo << /Registry (Adobe) "
             f"/Ordering (Identity) /Supplement 0 >> /FontDescriptor {first + 2} 0 R /CIDToGIDMap /Identity "
             f"/DW {_num(f.advance[0] * k)} /W [{widths}] >>").encode(),
            (f"<< /Type /FontDescriptor /FontName /{f.name} /Flags 32 /FontBBox [{box}] /ItalicAngle 0 "
             f"/Ascent {_num(f.ascent * k)} /Descent {_num(f.descent * k)} /CapHeight 698 /StemV "
             f"{120 if key == 'B' else 80} /FontFile2 {first + 3} 0 R >>").encode(),
            _stream(f.file, f"/Length1 {len(f.file)} "), _stream(cmap.encode())]

    def output(self) -> bytes:
        # 1 catalogue, 2 page tree, 3 information, then fonts (5 each), images, and a page with its contents
        keys = list(fonts())
        first_image = 4 + 5 * len(keys)
        first_page = first_image + len(self.images)
        res = ("<< /Font << " + " ".join(f"/{k} {4 + 5 * i} 0 R" for i, k in enumerate(keys)) + " >> /XObject << "
               + " ".join(f"/I{i} {first_image + i} 0 R" for i in range(len(self.images))) + " >> >>")
        kids = " ".join(f"{first_page + 2 * i} 0 R" for i in range(len(self.pages)))
        offset = self.created.strftime("%z") or "+0000"
        title = ("\ufeff" + self.title).encode("utf-16-be").hex()
        date = f"(D:{self.created:%Y%m%d%H%M%S}{offset[:3]}'{offset[3:5]}')"
        objects = [
            f"<< /Type /Catalog /Pages 2 0 R /Lang ({self.lang}) /ViewerPreferences << /DisplayDocTitle true >> >>".encode(),
            f"<< /Type /Pages /Count {len(self.pages)} /Kids [{kids}] >>".encode(),
            f"<< /Title <{title}> /Producer (Crest Studio) /CreationDate {date} >>".encode()]
        for i, k in enumerate(keys):
            objects += self._font_objects(k, 4 + 5 * i)
        for w, h, space, method, data in self.images:
            objects.append(_stream(data, f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /{space} "
                                         f"/BitsPerComponent 8 ", method))
        for i, ops in enumerate(self.pages):
            objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_num(self.w)} {_num(self.h)}] "
                            f"/Resources {res} /Contents {first_page + 2 * i + 1} 0 R >>").encode())
            objects.append(_stream("\n".join(ops).encode("ascii")))
        out, at = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"), []
        for n, body in enumerate(objects, 1):
            at.append(len(out))
            out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
        ident = hashlib.sha256(out).hexdigest()[:32]
        xref = len(out)
        out += f"xref\n0 {len(at) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{a:010d} 00000 n \n".encode() for a in at)
        out += (f"trailer\n<< /Size {len(at) + 1} /Root 1 0 R /Info 3 0 R /ID [<{ident}> <{ident}>] >>\n"
                f"startxref\n{xref}\n%%EOF\n").encode()
        return bytes(out)


def _stream(data: bytes, extra: str = "", method: str = "") -> bytes:
    """A stream object; data without a ``method`` is compressed here."""
    if not method:
        data, method = zlib.compress(data, 9), "FlateDecode"
    return f"<< {extra}/Filter /{method} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"
