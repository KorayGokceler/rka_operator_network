"""``/docs``: the list of API calls as one static page made from the OpenAPI description (no script, nothing loaded
from another site, so it also works without internet)."""
from __future__ import annotations

import html
from typing import Any

_STYLE = ("body{font:15px/1.5 system-ui,sans-serif;margin:2em auto;max-width:60em;padding:0 1em}"
          "h2{margin-top:2em;border-bottom:1px solid #ccc}code{font-size:.95em}dt{margin-top:1em;font-weight:600}"
          "dd{margin:.2em 0 0 0;color:#333;white-space:pre-line}small{color:#666;white-space:normal}")


def _type(schema: dict[str, Any]) -> str:
    if "$ref" in schema:
        return str(schema["$ref"]).rsplit("/", 1)[-1]
    if "anyOf" in schema:
        return " | ".join(_type(s) for s in schema["anyOf"])
    return str(schema.get("type", "any"))


def docs_page(spec: dict[str, Any]) -> str:
    e = html.escape
    groups: dict[str, list[str]] = {}
    for path, operations in spec.get("paths", {}).items():
        for method, op in operations.items():
            params = ", ".join(f"{p['name']}{'' if p.get('required') else '?'}: {_type(p.get('schema', {}))}"
                               for p in op.get("parameters", []))
            body = op.get("requestBody", {}).get("content", {})
            for kind, content in body.items():
                params += f"{', ' if params else ''}body ({kind}): {_type(content.get('schema', {}))}"
            text = op.get("description") or op.get("summary") or ""
            groups.setdefault((op.get("tags") or ["api"])[0], []).append(
                f"<dt><code>{e(method.upper())} {e(path)}</code></dt><dd>{e(text)}"
                + (f"<br><small>{e(params)}</small>" if params else "") + "</dd>")
    title = e(f"{spec.get('info', {}).get('title', 'API')} {spec.get('info', {}).get('version', '')}")
    parts = [f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>{title}</title>"
             f"<style>{_STYLE}</style></head><body><h1>{title}</h1>"
             "<p>Machine-readable description: <a href=\"openapi.json\">openapi.json</a></p>"]
    for tag in sorted(groups):
        parts.append(f"<h2>{e(tag)}</h2><dl>{''.join(groups[tag])}</dl>")
    return "".join(parts) + "</body></html>"
