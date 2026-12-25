#!/usr/bin/env bash
set -euo pipefail

# Run from a project folder, such as reruns/integer. Its runs/ folder receives the output.
PROJECT="$PWD"
PARTS=()
for d in probes poi replay proof gpu; do [ -d "$PROJECT/$d" ] && PARTS+=("$d"); done
SESSION="${COLAB_SESSION:-verify-lab}"
REMOTE_WORK="/content/gpu-verify-lab"

usage() {
  cat <<'EOF'
Usage:
  runner.sh up [T4|L4|A100]
  runner.sh sync
  runner.sh run <label> <script_path> [args...]
  runner.sh status | usage | stop
EOF
}

cmd="${1:-}"
shift || true

case "$cmd" in
  up)
    gpu="${1:-T4}"
    shift || true
    colab new -s "$SESSION" --gpu "$gpu" "$@"
    sleep 4
    ;;
  sync)
    tmp_tar="$(mktemp /tmp/gpu-verify-lab-XXXXXX.tar.gz)"
    trap 'rm -f "$tmp_tar"' EXIT
    tar -czf "$tmp_tar" -C "$PROJECT" "${PARTS[@]}"
    colab upload -s "$SESSION" "$tmp_tar" "/content/probes.tar.gz"
    timeout -k 5 60 colab exec -s "$SESSION" --timeout 60 <<'PY'
import os, tarfile
os.makedirs("/content/gpu-verify-lab/runs", exist_ok=True)
with tarfile.open("/content/probes.tar.gz", "r:gz") as tf:
    tf.extractall("/content/gpu-verify-lab")
print("SYNC_OK", flush=True)
PY
    ;;
  run)
    label="${1:?label required}"
    script="${2:?script path required}"
    shift 2
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    local_dir="$PROJECT/runs/${stamp}-${label}"
    remote_dir="$REMOTE_WORK/runs/${stamp}-${label}"
    mkdir -p "$local_dir"

    tmp_tar="$(mktemp /tmp/gpu-verify-lab-XXXXXX.tar.gz)"
    trap 'rm -f "$tmp_tar"' EXIT
    tar -czf "$tmp_tar" -C "$PROJECT" "${PARTS[@]}"
    colab upload -s "$SESSION" "$tmp_tar" "/content/probes.tar.gz" >/dev/null

    args_json="$(jq -cn '$ARGS.positional' --args -- "$@")"
    max_attempts="${RUNNER_RETRIES:-2}"
    attempt=1
    while [ "$attempt" -le "$max_attempts" ]; do
      : >"$local_dir/stdout.log"
      timeout -k 5 600 colab exec -s "$SESSION" --timeout 540 <<PY >"$local_dir/stdout.log" 2>&1 &
import json, os, subprocess, sys, tarfile, time
os.makedirs("$remote_dir", exist_ok=True)
with tarfile.open("/content/probes.tar.gz", "r:gz") as tf:
    tf.extractall("$REMOTE_WORK")
os.chdir("$REMOTE_WORK")
env = os.environ.copy()
env["RUN_DIR"] = "$remote_dir"
env["PYTHONPATH"] = "$REMOTE_WORK"
env["PYTHONUNBUFFERED"] = "1"
cmd = [sys.executable, "$script"] + json.loads('''$args_json''')
t0 = time.perf_counter()
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
wall = round(time.perf_counter() - t0, 3)
print("RUNNER_META:" + json.dumps({"label": "$label", "rc": rc, "wall_s": wall, "remote_dir": "$remote_dir"}), flush=True)
sys.exit(rc)
PY
      exec_pid=$!
      # Watchdog: kill hung colab_cli websocket immediately if Connection was lost
      while kill -0 "$exec_pid" 2>/dev/null; do
        if grep -q "Connection was lost\." "$local_dir/stdout.log" 2>/dev/null; then
          sleep 1
          pkill -9 -P "$exec_pid" 2>/dev/null || true
          kill -9 "$exec_pid" 2>/dev/null || true
          break
        fi
        sleep 2
      done
      wait "$exec_pid" 2>/dev/null || true

      if grep -q '"rc": 0' "$local_dir/stdout.log"; then
        break
      fi
      if grep -q "Connection was lost\." "$local_dir/stdout.log" && [ "$attempt" -lt "$max_attempts" ]; then
        echo "[runner] Websocket dropped on attempt $attempt; retrying $label..." >&2
        sleep 3
        attempt=$((attempt + 1))
        continue
      fi
      break
    done
    cat "$local_dir/stdout.log"
    if grep -q '"rc": 0' "$local_dir/stdout.log"; then
      if colab download -s "$SESSION" "$remote_dir/result.json" "$local_dir/result.json" 2>/dev/null; then
        echo "Saved -> $local_dir/result.json"
      else
        echo "Note: no result.json produced for $label"
      fi
    else
      echo "Run $label failed or disconnected" >&2
      exit 1
    fi
    ;;
  status|usage)
    colab "$cmd"
    ;;
  stop)
    colab stop -s "$SESSION"
    ;;
  *)
    usage
    exit 1
    ;;
esac
