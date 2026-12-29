"""Start command of the container image (``rka-entry serve``), under Docker and Apptainer.

    serve [backend options]   start the web server (the default)
    health                    exit code 0 when the server answers (HEALTHCHECK)
    <command> ...             anything else is run as it is: rka_solve, python3, rka doctor, bash

Writes only below /data and /work (RKA_DATA_DIR, RKA_WORK_DIR), never into the image.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from . import server, solver
from .host import Host, cpus

CODE = Path("/opt/rka")


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=d):
            return True
    except OSError:
        return False


def _apptainer(env: "os._Environ[str] | dict[str, str]") -> bool:
    return bool(env.get("APPTAINER_CONTAINER") or env.get("SINGULARITY_CONTAINER"))


def data_problem(data: Path, env: "os._Environ[str] | dict[str, str]") -> str:
    uid = os.getuid() if hasattr(os, "getuid") else "?"
    how = (f"apptainer run --bind /yazılabilir/klasör:{data} ..." if _apptainer(env)
           else f'docker run --user "$(id -u):$(id -g)" -v /klasörünüz:{data} ...')
    return (f"HATA: {data} klasörüne yazılamıyor (kullanıcı no {uid}).\n"
            f"  Bu numaralı kullanıcının yazabildiği bir klasörü bağlayın:  {how}")


def gpu_device(env: "os._Environ[str] | dict[str, str]") -> tuple[str, str]:
    """(device for the model prediction, sentence for the log)."""
    if not any(os.path.exists(p) for p in ("/dev/nvidiactl", "/dev/dxg")):
        return "cpu", "NVIDIA kartı yok ya da konteynere verilmedi; model tahmini işlemcide."
    if env.get("RKA_TORCH_VARIANT") in ("cpu", "none"):
        return "cpu", "NVIDIA kartı görünüyor ama bu imaj işlemci sürümü; kart için rka:cuda imajını kullanın."
    code = "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        name = r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    if name:
        return "cuda", f"GPU: {name}"
    return "cpu", "PyTorch kartı kullanamıyor (sürücü 580 ya da yenisi mi? `rka doctor` ile bakın); işlemci kullanılacak."


def serve(extra: list[str]) -> int:
    h = Host()
    env = h.env
    data, work = Path(env.get("RKA_DATA_DIR") or "/data"), Path(env.get("RKA_WORK_DIR") or "/work")
    if not _writable(data):
        print(data_problem(data, env), file=sys.stderr)
        return 3
    if not _writable(work):
        work = data / "work"
        print(f"/work klasörüne yazılamıyor; ara dosyalar {work} altında tutulacak.")
    try:
        server.make_folders(data, work)
        key, created = env.get(server.KEY_VAR, "").strip(), False
        given = bool(key)
        if not given:
            key, created = server.load_or_create_key(data)
    except OSError as exc:
        print(f"{data_problem(data, env)}\n  ({exc})", file=sys.stderr)
        return 3
    if given and len(key) < 16:
        print("UYARI: verilen erişim anahtarı kısa (16 karakterden az); uzun ve rastgele bir anahtar kullanın.")

    # Docker forwards the published port to this address; Apptainer shares the network of the computer
    host = env.get("RKA_HOST") or ("127.0.0.1" if _apptainer(env) else "0.0.0.0")
    port = int(env.get("RKA_PORT") or 8000)
    n = cpus(h)
    env = server.server_env(env, data=data, work=work, host=host, port=port, key=key, code=CODE,
                            cpus=n["usable"], cpus_total=n["total"])
    home = env.get("HOME", "")
    if not home or home == "/" or not os.access(home, os.W_OK):     # an arbitrary user id has no home folder
        env["HOME"] = str(work)

    path = solver.find(h, None)
    check = solver.check(h, path) if path else {"ok": False, "error": "bulunamadı"}
    if check["ok"]:
        print(f"Çözücü: rka_solve {check['version']}, {n['usable']} çekirdek")
    elif check["error"] == "illegal_instruction":
        print("UYARI: bu işlemcide AVX2 yok, çözücü çalışmaz; kayıtlı sonuçlar yine açılabilir.")
    else:
        print(f"UYARI: çözücü denemesi başarısız: {check['error']}")
    if not env.get("RKA_SURROGATE_DEVICE"):
        env["RKA_SURROGATE_DEVICE"], text = gpu_device(env)
        print(text)

    public = int(env.get("RKA_PUBLIC_PORT") or port)
    if created:
        print(f"\nErişim anahtarı oluşturuldu ({data / server.KEY_FILE}). Tarayıcıda açın:\n\n"
              f"    {server.address(public, key)}\n")
    elif given:
        print(f"\nAdres: http://127.0.0.1:{public}/?token=<verdiğiniz anahtar>\n")
    else:
        print(f"\nAdres: http://127.0.0.1:{public}/?token=<{data / server.KEY_FILE} dosyasındaki anahtar>\n")
    sys.stdout.flush()
    os.chdir(data)
    # no access log: it would write the key of ?token=... into the container log
    cmd = [sys.executable, "-m", "backend", "--no-access-log", *extra]
    os.execve(sys.executable, cmd, env)
    return 0


def health() -> int:
    env = os.environ
    key = env.get(server.KEY_VAR, "").strip()
    if not key:
        try:
            key = (Path(env.get("RKA_DATA_DIR") or "/data") / server.KEY_FILE).read_text(encoding="utf-8").strip()
        except OSError:
            pass
    answer, why = server.health(int(env.get("RKA_PORT") or 8000), key)
    print(answer if answer else f"yanıt yok ({why})")
    return 0 if answer else 1


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv) or ["serve"]
    if args[0] == "serve":
        return serve(args[1:])
    if args[0] == "health":
        return health()
    exe = shutil.which(args[0])
    if not exe:
        print(f"Komut bulunamadı: {args[0]}", file=sys.stderr)
        return 127
    os.execv(exe, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
