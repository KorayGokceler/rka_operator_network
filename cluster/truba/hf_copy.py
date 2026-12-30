"""Large files over a PRIVATE Hugging Face dataset repository: TRUBA sends (send_hf.sh), Colab fetches (rka_sunum.ipynb).

The file goes as parts of 512 MB, each its own commit, in the folder <name>.<size>-<mtime>/; `complete.json`, sent last,
holds the sha256 of every part.  A cut costs at most the parts in flight: the same command sends what is missing.
The token comes from the environment variable HF_TOKEN and is never printed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

REPO = "rka-veri"
PART = 512 * 2**20
DONE = "complete.json"


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ["HF_TOKEN"].strip())


def _again(fn, say, tries: int = 8, wait: float = 15):
    """Run fn; on an error wait and try again.  A refused token or a full account does not get better by waiting."""
    for k in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network, server and library errors all look different
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if k == tries or code in (401, 402, 403, 404):
                raise
            say(f"attempt {k} failed ({type(exc).__name__} {code or ''}), again in {wait * k:.0f} s")
            time.sleep(wait * k)


def _say(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, flush=True)


def _sizes(api, repo: str, folder: str = "") -> dict[str, int]:
    return {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True)
            if getattr(e, "size", None) is not None and e.path.startswith(folder)}


def _hashes(api, repo: str, folder: str) -> dict[str, str]:
    """sha256 of the parts already there, as the server knows it: no need to read and compute them again."""
    out = {}
    for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
        lfs = getattr(e, "lfs", None)
        if e.path.startswith(folder) and lfs:
            out[e.path] = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
    return out


def _repo(api, repo: str) -> str:
    return f"{api.whoami()['name']}/{repo}"


class _Rate:
    def __init__(self, total: int, have: int, say):
        self.total, self.have, self.new, self.t0, self.say, self.lock = total, have, 0, time.time(), say, threading.Lock()

    def add(self, n: int) -> None:
        with self.lock:
            self.have, self.new = self.have + n, self.new + n
            rate = self.new / max(time.time() - self.t0, 1e-3)
            self.say(f"{self.have / 1e6:.0f} / {self.total / 1e6:.0f} MB, {100 * self.have // self.total} %, "
                     f"{rate / 1e6:.0f} MB/s, ~{(self.total - self.have) / rate / 60:.0f} min left")


def upload(path: str, repo: str = REPO, *, api=None, part: int = PART, workers: int = 3, say=_say, wait: float = 15) -> str:
    """Send `path`; returns the folder in the repository."""
    if api is None:
        api = _api()
    from huggingface_hub import CommitOperationAdd

    st = os.stat(path)
    rid = _again(lambda: _repo(api, repo), say, wait=wait)
    _again(lambda: api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True), say, wait=wait)
    if not api.repo_info(rid, repo_type="dataset").private:
        raise SystemExit(f"STOPPED: the repository {repo} is public; make it private or delete it")
    folder = f"{os.path.basename(path)}.{st.st_size}-{int(st.st_mtime)}/"
    n = -(-st.st_size // part)
    names = [f"{folder}part-{part // 2**20}M-{i:04d}" for i in range(n)]
    length = [min(part, st.st_size - i * part) for i in range(n)]
    there = _again(lambda: _sizes(api, rid, folder), say, wait=wait)
    if folder + DONE in there:
        return folder
    have = [i for i in range(n) if there.get(names[i]) == length[i]]
    say(f"{os.path.basename(path)}: {st.st_size / 1e6:.0f} MB in {n} parts, {len(have)} already there")
    rate, sums, one = _Rate(st.st_size, sum(length[i] for i in have), say), [""] * n, threading.Lock()

    known = _again(lambda: _hashes(api, rid, folder), say, wait=wait) if have else {}

    def send(i: int) -> None:
        if i in have and known.get(names[i]):
            sums[i] = known[names[i]]
            return
        with open(path, "rb") as fh:
            fh.seek(i * part)
            data = fh.read(length[i])
        if i in have:
            sums[i] = hashlib.sha256(data).hexdigest()
            return
        op = CommitOperationAdd(path_in_repo=names[i], path_or_fileobj=data)         # computes the sha256 itself
        sums[i] = op.upload_info.sha256.hex()

        def go() -> None:
            api.preupload_lfs_files(rid, [op], repo_type="dataset", free_memory=False)     # the slow step, in parallel
            with one:                                                                      # commits one after the other
                api.create_commit(rid, [op], repo_type="dataset", commit_message=f"part {i + 1}/{n}")

        _again(go, say, wait=wait)
        rate.add(length[i])

    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(send, i) for i in range(n)]
        try:
            for j in jobs:
                j.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    info = {"name": os.path.basename(path), "size": st.st_size, "part": part, "parts": names, "sha256": sums}
    op = CommitOperationAdd(path_in_repo=folder + DONE, path_or_fileobj=json.dumps(info).encode())
    _again(lambda: api.create_commit(rid, [op], repo_type="dataset", commit_message="complete"), say, wait=wait)
    return folder


def move_big(src: str, dst: str, step: int = 2**30, say=print) -> int:
    """Move a file to a mounted Google Drive folder on a machine without room for two copies (Drive keeps the whole
    file in a local cache until it is uploaded): after each GB is copied its space in `src` is given back.  `dst` gets its
    name only when complete.  A move that stops half-way needs a new transfer."""
    size, done, t0 = os.path.getsize(src), 0, time.time()
    tmp = dst + ".part"
    with open(src, "rb") as a, open(tmp, "wb") as b:
        while done < size:
            left = min(step, size - done)
            n = left
            while n:
                buf = a.read(min(n, 16 * 2**20))
                if not buf:
                    raise OSError(f"{src} is shorter than expected")
                b.write(buf)
                n -= len(buf)
            b.flush()
            subprocess.run(["fallocate", "--punch-hole", "--offset", str(done), "--length", str(left), src], check=True)
            done += left
            say(f"\r{done / 1e9:.0f} / {size / 1e9:.0f} GB kopyalandı, {done / 1e6 / max(time.time() - t0, 1e-3):.0f} MB/s ",
                end="", flush=True)
    if os.path.getsize(tmp) != size:
        raise OSError(f"{tmp}: wrong size")
    os.replace(tmp, dst)
    os.remove(src)
    say()
    return size


def download(name: str, dest: str, repo: str = REPO, *, api=None, workers: int = 4, say=_say, wait: float = 15) -> str:
    """Fetch the newest complete copy of `name` into the folder `dest`; needs room for the file and a few parts."""
    if api is None:
        api = _api()
    rid = _repo(api, repo)
    pat = re.compile(re.escape(name) + r"\.\d+-(\d+)/" + re.escape(DONE))
    found = [(int(m[1]), p) for p in _sizes(api, rid) if (m := pat.fullmatch(p))]
    if not found:
        raise FileNotFoundError(f"{name}: no complete copy in the repository {repo} (did TRUBA write DONE?)")
    os.makedirs(dest, exist_ok=True)
    out = os.path.join(dest, name)
    tmp = tempfile.mkdtemp(prefix=".hf_", dir=dest)
    try:
        def get(p: str) -> str:
            return _again(lambda: api.hf_hub_download(rid, p, repo_type="dataset", local_dir=tmp), say, wait=wait)

        with open(get(max(found)[1])) as fh:
            info = json.load(fh)
        if os.path.isfile(out) and os.path.getsize(out) == info["size"]:
            return out
        if shutil.disk_usage(dest).free < info["size"] + (workers + 1) * info["part"]:
            raise OSError(f"not enough disk: {shutil.disk_usage(dest).free / 1e9:.0f} GB free, {info['size'] / 1e9:.0f} GB file")
        rate = _Rate(info["size"], 0, say)
        with open(out + ".part", "wb") as fh:
            fh.truncate(info["size"])

        def fetch(i: int) -> None:
            for k in (1, 2, 3):
                p = get(info["parts"][i])
                h = hashlib.sha256()
                with open(p, "rb") as a, open(out + ".part", "r+b") as b:
                    b.seek(i * info["part"])
                    while buf := a.read(16 * 2**20):
                        h.update(buf)
                        b.write(buf)
                n = os.path.getsize(p)
                os.remove(p)
                if h.hexdigest() == info["sha256"][i]:
                    return rate.add(n)
                say(f"part {i} arrived damaged ({k})")
            raise OSError(f"part {i} is damaged")

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch, range(len(info["parts"]))))
        os.replace(out + ".part", out)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        upload(sys.argv[1])
    except Exception as e:  # noqa: BLE001
        code_ = getattr(getattr(e, "response", None), "status_code", None)
        why = {401: "the token is wrong: delete ~/.rka_hf_token and start again",
               402: "no space left in the Hugging Face account",
               403: "the token may not write, or the account is full: make a token of the type Write"}.get(code_, str(e)[:300])
        _say(f"STOPPED ({type(e).__name__} {code_ or ''}): {why}")
        sys.exit(1)
    _say("DONE: the file is complete on Hugging Face (private)")
