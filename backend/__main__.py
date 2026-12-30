"""``python -m backend [uvicorn options]``: runs uvicorn on the FastAPI app (RKA_HOST, RKA_PORT, RKA_RELOAD=1).

Listens on 127.0.0.1 by default. Another address needs an access key (RKA_TUNNEL_TOKEN) or RKA_ALLOW_NO_TOKEN=1."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from .app.settings import env_flag, env_token, private_umask
from .app.tunnel_auth import loopback


def check_bind(host: str) -> Optional[str]:
    """Why the server must not listen on ``host`` (None: it may)."""
    if env_flag("RKA_REQUIRE_TOKEN") and not env_token():
        return "Sunucu başlatılmadı: RKA_REQUIRE_TOKEN=1 verildi ama anahtar yok (RKA_TUNNEL_TOKEN=<anahtar>)."
    if loopback(host) or env_token() or env_flag("RKA_ALLOW_NO_TOKEN"):
        return None
    return (f"Sunucu başlatılmadı: {host} adresi başka bilgisayarlara açık, ama erişim anahtarı yok.\n"
            "  * Anahtarla açmak için: RKA_TUNNEL_TOKEN=<uzun, rastgele bir anahtar>  (tarayıcıda …/?token=<anahtar>)\n"
            "  * Yalnız bu bilgisayardan kullanmak için: RKA_HOST=127.0.0.1 (varsayılan)\n"
            "  * Ağa zaten güveniyorsanız: RKA_ALLOW_NO_TOKEN=1")


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn
    ap = argparse.ArgumentParser(prog="python -m backend", add_help=False, allow_abbrev=False)
    ap.add_argument("--host", default=os.environ.get("RKA_HOST") or "127.0.0.1")
    ap.add_argument("--port", default=os.environ.get("RKA_PORT") or "8000")
    a, extra = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    problem = check_bind(a.host)
    if problem:
        sys.exit(problem)
    if 0 < len(env_token()) < 16:
        print("UYARI: erişim anahtarı kısa (16 karakterden az); uzun ve rastgele bir anahtar kullanın.", file=sys.stderr)
    private_umask()
    if os.environ.get("RKA_RELOAD", "") == "1" and "--reload" not in extra:
        extra.append("--reload")
    uvicorn.main(["backend.app.main:app", "--host", a.host, "--port", str(a.port), *extra], prog_name="python -m backend")


if __name__ == "__main__":
    main()
