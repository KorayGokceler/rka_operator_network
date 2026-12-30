#!/usr/bin/env python3
"""The HTTP interface of the server as docs/contracts/openapi.json, taken from the application itself.

    python tools/release/make_openapi.py            # write the file
    python tools/release/make_openapi.py --check    # fail if the routes or their inputs differ from the file

Needs the packages of backend/requirements.txt. WebSockets are not part of OpenAPI; they are described in
docs/contracts/rest_api.md. The check compares paths, methods, parameters and input fields (not descriptions, which
differ between FastAPI versions).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "contracts" / "openapi.json"


def schema() -> dict[str, Any]:
    sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(ROOT / "surrogate")]
    with tempfile.TemporaryDirectory() as tmp:
        old = os.environ.get("RKA_DATA_DIR")
        os.environ["RKA_DATA_DIR"] = tmp          # importing the application creates its data folder
        try:
            from backend.app.main import create_app
            from backend.app.settings import Settings
            return create_app(Settings(data_dir=Path(tmp))).openapi()
        finally:
            if old is None:
                os.environ.pop("RKA_DATA_DIR", None)
            else:
                os.environ["RKA_DATA_DIR"] = old


def surface(doc: dict[str, Any]) -> dict[str, Any]:
    """What a client depends on: operations with their parameters and body, and the fields of the input models."""
    def body(op: dict[str, Any]) -> list[str]:
        content = op.get("requestBody", {}).get("content", {})
        return sorted(f"{kind}:{c.get('schema', {}).get('$ref', '').rsplit('/', 1)[-1]}" for kind, c in content.items())

    operations = {
        f"{method.upper()} {path}": {"parameters": sorted(f"{p['in']}:{p['name']}" for p in op.get("parameters", [])),
                                     "body": [b for b in body(op) if ":Body_" not in b]}
        for path, item in doc["paths"].items() for method, op in item.items()}
    models = {name: sorted(s.get("properties", {}))
              for name, s in doc.get("components", {}).get("schemas", {}).items()
              if name not in ("HTTPValidationError", "ValidationError") and not name.startswith("Body_")}
    return {"version": doc["info"]["version"], "operations": operations, "models": models}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    doc = schema()
    if a.check:
        old = surface(json.loads(OUT.read_text(encoding="utf-8")))
        new = surface(doc)
        if old == new:
            print(f"make_openapi: {len(new['operations'])} operations, up to date")
            return 0
        for key in sorted(set(old["operations"]) ^ set(new["operations"])):
            print(("new: " if key in new["operations"] else "gone: ") + key)
        print("docs/contracts/openapi.json is out of date: run python tools/release/make_openapi.py")
        return 1
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"make_openapi: {sum(len(v) for v in doc['paths'].values())} operations -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
