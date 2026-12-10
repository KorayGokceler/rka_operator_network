"""Live progress of running solver runs (``*.progress.jsonl`` written by ``run_design``).

    python -m rka_py.datagen.progress <work_root>

One line per run that is in progress or recently finished: design / frequency, finished excitations out of the total,
mean seconds and GMRES iterations per excitation, elapsed time and a naive ETA.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def summarize(path: Path) -> dict:
    n_total = None
    done, secs, its = 0, 0.0, 0
    elapsed, finished, error, n_unknowns = 0.0, False, "", None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        elapsed = max(elapsed, float(e.get("t", 0.0)))
        ev = e.get("event")
        if ev == "mesh":
            n_unknowns = e.get("n_unknowns")
        elif ev == "excitation_done":
            done += 1
            secs += float(e.get("seconds", 0.0))
            its += int(e.get("iterations", 0))
            n_total = e.get("n_excitations", n_total)
        elif ev == "done":
            finished = True
        elif ev == "error":
            error = e.get("message", "error")
    return {"done": done, "total": n_total, "mean_s": secs / done if done else None,
            "mean_it": its / done if done else None, "elapsed": elapsed, "finished": finished, "error": error,
            "n_unknowns": n_unknowns, "age": time.time() - path.stat().st_mtime}


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(".")
    files = sorted(root.rglob("*.progress.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        print("live progress: no solver runs yet (or the run was started before this feature existed)")
        return 0
    print(f"live progress ({len(files)} solver runs under {root}):")
    for f in files[-24:]:
        s = summarize(f)
        tot = s["total"] or "?"
        state = "ERROR " + s["error"] if s["error"] else ("finished" if s["finished"] else "running")
        if not s["finished"] and not s["error"] and s["age"] > 900:
            state = f"no update for {s['age'] / 60:.0f} min"
        eta = ""
        if s["mean_s"] and isinstance(tot, int) and not s["finished"]:
            eta = f", ETA ~{(tot - s['done']) * s['mean_s'] / 60:.0f} min"
        mean = (f"{s['mean_s']:.1f} s/exc, {s['mean_it']:.0f} it/exc" if s["mean_s"] else "setting up")
        print(f"  {f.parent.name}/{f.name.removesuffix('.progress.jsonl')}: {s['done']}/{tot} exc, {mean}, "
              f"elapsed {s['elapsed'] / 60:.1f} min{eta}  [{state}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
