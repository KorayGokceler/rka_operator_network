"""Tries a running RKA server: health, access key, the web page, one small solution against the Mie series.

    python tools/rka/smoke_test.py --port 8000 --key-file ~/rka-data/access_key
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Client:
    def __init__(self, base: str, key: str) -> None:
        self.base, self.key = base, key

    def raw(self, path: str, body: Optional[dict] = None, key: bool = True) -> tuple[int, bytes]:
        headers = {"Authorization": f"Bearer {self.key}"} if key and self.key else {}
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        try:
            with OPENER.open(urllib.request.Request(self.base + path, data=data, headers=headers), timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def json(self, path: str, body: Optional[dict] = None) -> Any:
        code, raw = self.raw(path, body)
        assert code == 200, f"{path}: HTTP {code} {raw[:500]!r}"
        return json.loads(raw)


def smoke(c: Client, timeout: float) -> None:
    h = c.json("/api/health")
    assert h["status"] == "ok" and h["solver"] == "real", h
    print("health:", h)

    code, _ = c.raw("/api/health", key=False)
    assert code == 401, f"a request without the access key got HTTP {code}, expected 401"
    print("without the key: 401")

    code, page = c.raw(f"/?token={c.key}", key=False)
    html = page.decode("utf-8")
    assets = re.findall(r'(?:src|href)="\./(assets/[^"]+)"', html)
    assert code == 200 and '<div id="root">' in html and assets, html[:500]
    for a in assets:
        code, raw = c.raw("/" + a)
        assert code == 200 and raw, a
    print("page:", len(html), "bytes,", len(assets), "assets")

    radius, freq = 0.15, 1.0e9
    g = c.json("/api/geometries/generate", {"shape": "sphere", "params": {"radius": radius},
                                            "mesh": {"frequency_hz": freq, "elements_per_wavelength": 10}})
    job = c.json("/api/jobs", {"geometry_id": g["id"], "name": "smoke", "config": {
        "frequency_hz": freq, "excitation": {"mode": "monostatic", "theta_deg": {"start": 0, "stop": 180, "step": 45},
                                             "phi_deg": 0, "polarizations": ["theta"]}}})
    end = time.monotonic() + timeout
    while job["status"] in ("queued", "running") and time.monotonic() < end:
        time.sleep(0.5)
        job = c.json(f"/api/jobs/{job['id']}")
    assert job["status"] == "completed", job
    rcs = c.json(f"/api/jobs/{job['id']}/results/rcs?" + urlencode({"tx": "theta", "rx": "theta", "excitation_phi_deg": 0}))
    mie = c.json("/api/reference/mie?" + urlencode({"radius_m": radius, "frequency_hz": freq, "mode": "monostatic"}))
    worst = max(abs(x - mie["sigma_dbsm"]) for x in rcs["sigma_dbsm"])
    assert len(rcs["sigma_dbsm"]) == 5 and worst < 0.5, (rcs["sigma_dbsm"], mie["sigma_dbsm"])
    print(f"sphere: {g['n_edges']} unknowns, largest difference from Mie {worst:.3f} dB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    try:
        smoke(Client(f"http://127.0.0.1:{a.port}", a.key_file.expanduser().read_text(encoding="utf-8").strip()), a.timeout)
    except (AssertionError, OSError, KeyError, ValueError) as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
