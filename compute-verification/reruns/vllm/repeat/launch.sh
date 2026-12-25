# Run: bash reruns/vllm/repeat/launch.sh [GPU]. Stops the machine when it finishes or after 90 minutes.
G=${1:-L4}; cd "$(dirname "$0")/../../.."; SCRATCH=${SCRATCH:-$(mktemp -d)}; export COLAB_SESSION=repeat-a; O=reruns/vllm/repeat/results/$G; mkdir -p $O
sh_(){ timeout 60 colab exec -s $COLAB_SESSION --timeout 45 <<<"import subprocess;print(subprocess.run('''$1''',shell=True,capture_output=True,text=True).stdout)" 2>&1; }
for t in 1 2 3 4 5 6; do tools/runner.sh up $G 2>&1 | tail -n 1; sleep 3; ID=$(sh_ "nvidia-smi -L" | grep -o "GPU-[0-9a-f]*"); [ -n "$ID" ] && break; sleep 30; done
[ -z "$ID" ] && { echo "FAILED no $G"; tools/runner.sh stop; tools/runner.sh usage; exit 1; }
trap 'tools/runner.sh stop; tools/runner.sh usage' EXIT
echo "GPU $ID"; tar czf $SCRATCH/repeat.tgz -C reruns/vllm/repeat serve.py measure.py measure_orders.py rerun.py run.sh -C "$PWD/hidden-work/faster" guess_prompts.py -C "$PWD/reruns/vllm/recorder" recorder.py
colab upload -s $COLAB_SESSION $SCRATCH/repeat.tgz /content/repeat.tgz 2>&1 | tail -n 1
timeout 60 colab exec -s $COLAB_SESSION --timeout 50 <<'PY' 2>&1 | grep STARTED
import os, subprocess, tarfile
os.makedirs("/content/repeat", exist_ok=True)
tarfile.open("/content/repeat.tgz").extractall("/content/repeat")
subprocess.Popen(["bash", "/content/repeat/run.sh"], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print("STARTED")
PY
for i in $(seq 1 150); do
  sleep 30; R=$(sh_ "grep -aE '^(ALL_DONE|FAILED|MEASURED|INSTALLED|RESULT)' /content/repeat/repeat.log | tail -n 3")
  grep -q "Session .* not found" <<<"$R" && { echo SESSION_LOST; break; }
  grep -qE "^(ALL_DONE|FAILED)" <<<"$R" && break
done
echo "$R"
for f in changes.json rerun.json replies.json log.json repeat.log; do timeout 120 colab download -s $COLAB_SESSION /content/repeat/$f $O/$f >/dev/null 2>&1; done
grep -aE "^(RESULT|GPU|ALL_DONE|FAILED|.*Error)" $O/repeat.log | cut -c1-600; ls -la $O
