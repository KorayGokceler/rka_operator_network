# Runs on the GPU server through "ssh ... bash -s -- <step> <args>". Prints "key=value" lines for the application.
# Everything it writes is below $base; packages of the system are installed only when it runs as root.
set -eu
step=$1; shift
if [ -d /workspace ] && [ -w /workspace ]; then base=/workspace/crest-studio; else base=$HOME/crest-studio; fi  # rented pods keep /workspace
umask 077
mkdir -p "$base"
say() { printf '%s=%s\n' "$1" "$2"; }
# never run or read files that another user of the server put there
[ -O "$base" ] || { say error "$base başka bir kullanıcıya ait"; exit 1; }

alive() {    # our server process: the number in server.pid may belong to another program after a restart
  [ -f "$base/server.pid" ] || return 1
  p=$(cat "$base/server.pid"); kill -0 "$p" 2>/dev/null || return 1
  [ ! -r "/proc/$p/cmdline" ] || tr '\0' ' ' < "/proc/$p/cmdline" | grep -q -- '-m backend '
}
listening() {    # listening <port>: is it our server that holds it?  (where the system does not tell: assume so)
  [ -r /proc/net/tcp ] || return 0
  ino=$(awk -v a="$(printf '0100007F:%04X' "$1")" '$2==a && $4=="0A" {print $10; exit}' /proc/net/tcp)
  [ -n "$ino" ] && ls -l "/proc/$(cat "$base/server.pid")/fd" 2>/dev/null | grep -qF "socket:[$ino]"
}

case $step in
probe)      # probe <application id>
  say base "$base"
  say cores "$(nproc)"
  say free_gb "$(df -Pk "$base" | awk 'NR==2{printf "%d", $4/1048576}')"
  say gpu "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)"
  say app "$([ -f "$base/app/$1/.complete" ] && echo ready || echo missing)"
  say env "$([ -f "$base/env-$1.ok" ] && echo ready || echo missing)"
  ;;
receive)    # receive <application id>: a tar.gz follows on standard input
  d=$base/app/$1
  rm -rf "$d.part"; mkdir -p "$d.part"
  tar -xzf - -C "$d.part"
  touch "$d.part/.complete"; rm -rf "$d"; mv "$d.part" "$d"
  say app ready
  ;;
setup)      # setup <application id>
  d=$base/app/$1; log=$base/setup.log; : > "$log"
  fail() { say error "$1"; tail -n 5 "$log" | sed 's/^/detail=/'; exit 1; }
  command -v python3 >/dev/null || fail "python3 yok"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || fail "Python 3.10 ya da yenisi gerekli"
  if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then       # libraries that gmsh loads, and venv
    (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-venv libgomp1 \
      libgl1 libglu1-mesa libx11-6 libxext6 libxfixes3 libxrender1 libxcursor1 libxft2 libxinerama1 libsm6 libice6) >>"$log" 2>&1 || true
  fi
  v=$base/venv
  if [ ! -x "$v/bin/python" ]; then
    # a PyTorch of the machine that sees the card is kept: it fits the driver
    if python3 -c 'import torch,sys; sys.exit(not torch.cuda.is_available())' >/dev/null 2>&1; then s=--system-site-packages; else s=; fi
    python3 -m venv $s "$v" >>"$log" 2>&1 || fail "Python ortamı kurulamadı"
  fi
  python3 - "$d" > "$base/req.txt" <<'PY'
import re, sys
root = sys.argv[1]
print(open(root + "/backend/requirements.txt").read())
for f in ("python", "surrogate"):
    text = open(f"{root}/{f}/pyproject.toml").read()
    print("\n".join(re.findall(r'"([^"]+)"', re.search(r"^dependencies = \[(.*?)\]", text, re.S | re.M).group(1))))
PY
  "$v/bin/python" -m pip install --disable-pip-version-check -q -r "$base/req.txt" >>"$log" 2>&1 || fail "Python paketleri kurulamadı"
  touch "$base/env-$1.ok"
  say env ready
  ;;
start)      # start <application id> <port> <drive port>
  d=$base/app/$1
  key=$base/access-key
  [ -s "$key" ] || head -c 24 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n' > "$key"
  if alive && [ "$(cat "$base/server.app" 2>/dev/null)" = "$1 $2" ] && listening "$2"; then
    say state running
  else
    if alive; then kill "$(cat "$base/server.pid")"; n=0; while alive && [ $n -lt 100 ]; do sleep 0.1; n=$((n+1)); done; fi
    mkdir -p "$base/data/models" "$base/data/datasets" "$base/work"
    dev=$("$base/venv/bin/python" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")' 2>/dev/null || echo cpu)
    export RKA_DATA_DIR=$base/data RKA_WORK_DIR=$base/work RKA_MODEL_DIRS=$base/data/models RKA_FRONTEND_DIST=$d/frontend/dist \
      RKA_SOLVER_PATH=$d/linux/rka_solve RKA_REQUIRE_TOKEN=1 RKA_DESKTOP=1 RKA_SURROGATE_DEVICE=$dev RKA_DRIVE_PORT=$3 PYTHONUNBUFFERED=1 \
      PYTHONPATH=$d:$d/python:$d/surrogate
    RKA_TUNNEL_TOKEN=$(cat "$key"); export RKA_TUNNEL_TOKEN
    own=; command -v setsid >/dev/null && own=setsid
    cd "$base/data"
    nohup $own "$base/venv/bin/python" -m backend --host 127.0.0.1 --port "$2" --no-access-log </dev/null >"$base/server.log" 2>&1 &
    echo $! > "$base/server.pid"; echo "$1 $2" > "$base/server.app"
    # the key is handed out only when this server holds the port: not to another program that had it first
    n=0
    until alive && listening "$2"; do
      n=$((n+1))
      if ! kill -0 "$(cat "$base/server.pid")" 2>/dev/null || [ $n -gt 600 ]; then
        say error "Sunucudaki uygulama başlamadı"; tail -n 3 "$base/server.log" | sed 's/^/detail=/'; exit 1
      fi
      sleep 0.3
    done
    say state started
  fi
  say key "$(cat "$key")"
  ;;
log) tail -n 20 "$base/server.log" 2>/dev/null || true ;;
stop) if alive; then kill "$(cat "$base/server.pid")"; fi; say state stopped ;;
esac
