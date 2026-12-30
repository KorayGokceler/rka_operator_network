"""Command line of ``rka``."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from . import __version__, doctor, run
from .host import Host

DEFAULT_DATA = os.environ.get("RKA_DATA_DIR", "/data") if os.environ.get("RKA_IN_IMAGE") == "1" else "~/rka-data"


def _path(text: str) -> Path:
    return Path(text).expanduser().absolute()


def _port(text: str) -> int:
    n = int(text) if text.isdigit() else 0
    if not 1 <= n <= 65535:
        raise argparse.ArgumentTypeError("1 ile 65535 arasında bir sayı olmalı")
    return n


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rka", description="RKA'yı bu bilgisayarda denetler, başlatır ve durdurur.")
    ap.add_argument("--version", action="version", version=f"rka {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="komut")
    sub.required = True

    d = sub.add_parser("doctor", help="bu bilgisayar uygun mu, ne eksik?")
    d.add_argument("--json", action="store_true", help="makine okur çıktı")
    u = sub.add_parser("up", help="ürünü başlatır ve adresini yazar")
    for p in (d, u):
        p.add_argument("--data", type=_path, default=_path(DEFAULT_DATA), metavar="KLASÖR",
                       help=f"sonuçların, modellerin ve anahtarın duracağı klasör (varsayılan {DEFAULT_DATA})")
        p.add_argument("--port", type=_port, default=8000)
    u.add_argument("--datasets", type=_path, action="append", default=[], metavar="KLASÖR",
                   help="ek veri seti klasörü, yalnız okunur (birden çok kez verilebilir)")
    u.add_argument("--work", type=_path, metavar="KLASÖR", help="ara dosyalar için hızlı bir disk (silinebilir)")
    u.add_argument("--runtime", choices=("auto", "docker", "apptainer", "local"), default="auto")
    u.add_argument("--gpu", choices=("auto", "on", "off"), default="auto", help="NVIDIA kartı (varsayılan: varsa)")
    u.add_argument("--image", help="hazır bir imaj adı ya da .sif dosyası")
    u.add_argument("--build", action="store_true", help="imajı yeniden hazırlar (yeni sürüme geçince)")
    u.add_argument("--name", default="rka", help="konteyner adı")
    u.add_argument("--python", help="yerel çalıştırmada kullanılacak Python")
    u.add_argument("--timeout", type=float, default=180.0, metavar="SN", help="açılış için beklenecek süre")
    u.add_argument("--no-hardening", action="store_true",
                   help="konteyneri kısıtlamalar olmadan başlatır (yalnız sorun ararken)")
    u.add_argument("--dry-run", action="store_true", help="hiçbir şey başlatmaz, komutu yazar")
    s = sub.add_parser("status", help="çalışıyor mu, adresi ne?")
    s.add_argument("--json", action="store_true")
    w = sub.add_parser("down", help="durdurur; veriler kalır")
    w.add_argument("--force", action="store_true", help="süren işler olsa da durdurur")
    return ap


def main(argv: Optional[list[str]] = None, host: Optional[Host] = None) -> int:
    for stream in (sys.stdout, sys.stderr):              # a console without Turkish letters must not end in an error
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = parser().parse_args(argv)
    h = host or Host()
    try:
        if a.command == "doctor":
            rep = doctor.examine(h, data=a.data, port=a.port)
            print(rep.as_json() if a.json else doctor.text(rep))
            return rep.exit_code
        if a.command == "up":
            return run.up(h, run.Options(data=a.data, work=a.work, datasets=a.datasets, port=a.port, runtime=a.runtime,
                                         gpu=a.gpu, image=a.image, build=a.build, name=a.name, dry_run=a.dry_run,
                                         timeout=a.timeout, python=a.python, hardening=not a.no_hardening))
        if a.command == "status":
            return run.status(h, a.json)
        return run.down(h, a.force)
    except run.Stop as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
