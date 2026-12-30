#!/usr/bin/env python3
"""Stand-in for the ``ssh`` program in test_targets_ssh.py: runs the remote command with a shell on this machine, with
$FAKE_SSH/home as home folder. Checks the options like a strict server admin would and can cut the connection:

    $FAKE_SSH/down       exists: every call fails like an unreachable host
    $FAKE_SSH/cuts.json  [{"match": text of the remote command, "stdin": n | null, "stdout": n | null}, ...]
                         the first matching entry is used once: the connection breaks after n bytes
    $FAKE_SSH/calls      one JSON line per call: host, remote command, bytes of stdin
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ctl = Path(os.environ["FAKE_SSH"])
args, opts, flags = sys.argv[1:], {}, {}
while args and args[0].startswith("-") and args[0] != "--":
    a = args.pop(0)
    if a == "-o":
        k, _, v = args.pop(0).partition("=")
        opts[k] = v
    elif a in ("-p", "-l"):
        flags[a] = args.pop(0)
    elif a != "-T":
        sys.exit(f"unknown option {a}")
assert args.pop(0) == "--" and len(args) == 2, args
host, command = args
assert opts["BatchMode"] == "yes" and opts["StrictHostKeyChecking"] == "yes"


def lost(msg="Connection to somewhere closed by remote host."):
    print(msg, file=sys.stderr, flush=True)
    os._exit(255)


if (ctl / "down").exists():
    lost("ssh: connect to host secret.example port 22: Connection timed out")
cut = {}
try:
    cuts = json.loads((ctl / "cuts.json").read_text())
except FileNotFoundError:
    cuts = []
for c in cuts:
    if c["match"] in command:
        cut = c
        cuts.remove(c)
        (ctl / "cuts.json").write_text(json.dumps(cuts))
        break

env = dict(os.environ, HOME=str(ctl / "home"))
env.pop("FAKE_SSH")
p = subprocess.Popen(["/bin/sh", "-c", 'echo "Welcome to the machine"; ' + command], cwd=ctl / "home", env=env,
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
n_in = 0


def note():
    with open(ctl / "calls", "a") as fh:
        fh.write(json.dumps({"host": host, "flags": flags, "command": command, "stdin": n_in, "cut": bool(cut)}) + "\n")


def break_connection():
    note()
    p.stdin.close()
    time.sleep(0.1)                     # sshd closes the pipes: what is already there is still read
    try:
        os.killpg(p.pid, signal.SIGHUP)
    except ProcessLookupError:
        pass
    lost()


def feed():
    global n_in
    limit = cut.get("stdin")
    try:
        while data := sys.stdin.buffer.read1(65536):
            if limit is not None and n_in + len(data) >= limit:
                p.stdin.write(data[:limit - n_in])
                p.stdin.flush()
                n_in = limit
                break_connection()
            n_in += len(data)
            p.stdin.write(data)
        p.stdin.close()
    except (BrokenPipeError, ValueError):
        pass


t = threading.Thread(target=feed, daemon=True)
t.start()
sent, limit = 0, cut.get("stdout")
while data := p.stdout.read1(65536):
    if limit is not None and sent + len(data) >= limit:
        sys.stdout.buffer.write(data[:limit - sent])
        sys.stdout.buffer.flush()
        break_connection()
    sent += len(data)
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
rc = p.wait()
t.join(0.2)
note()
sys.exit(rc if rc >= 0 else 255)
