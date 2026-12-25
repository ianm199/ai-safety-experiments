S=${SCRATCH:-$(mktemp -d)}; L=$(cd "$(dirname "$0")/../.." && pwd); cd $L; export COLAB_SESSION=leak-a
sh_(){ timeout 60 colab exec -s $COLAB_SESSION --timeout 45 <<<"import subprocess;print(subprocess.run('''$1''',shell=True,capture_output=True,text=True).stdout)" 2>&1; }
ID=$(sh_ "nvidia-smi -L" | grep -o "GPU-[0-9a-f]*")
for t in 1 2 3 4 5 6; do [ -n "$ID" ] && break; tools/runner.sh up ${1:-L4} 2>&1 | tail -n 2; sleep 3; ID=$(sh_ "nvidia-smi -L" | grep -o "GPU-[0-9a-f]*"); [ -z "$ID" ] && sleep 30; done
echo "GPU $ID"; [ -z "$ID" ] && { echo "FAILED no GPU"; tools/runner.sh usage; exit 1; }
tar czf $S/leak.tgz -C $L/hidden-messages/gpu engine.py operator_.py receiver.py inspect_.py run.sh -C $L/hidden-work/faster guess_prompts.py -C $L/reruns/vllm/recorder recorder.py
colab upload -s $COLAB_SESSION $S/leak.tgz /content/leak.tgz >/dev/null 2>&1
timeout 60 colab exec -s $COLAB_SESSION --timeout 50 <<'PY' 2>&1 | grep STARTED
import os, subprocess, tarfile
os.makedirs("/content/leak", exist_ok=True)
tarfile.open("/content/leak.tgz").extractall("/content/leak")
subprocess.Popen(["bash", "/content/leak/run.sh"], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print("STARTED")
PY
for i in $(seq 1 200); do
  sleep 30; O=$(sh_ "grep -aE '^(ALL_DONE|FAILED|OPERATOR|RECEIVER|INSTALLED)|Error' /content/leak/leak.log | tail -5")
  grep -q "Session .* not found" <<<"$O" && { echo SESSION_LOST; exit 1; }
  grep -qE "^(ALL_DONE|FAILED)" <<<"$O" && break
done
echo "$O"; mkdir -p hidden-messages/results/${1:-l4}
for f in result.json public.json guess.json choices.json secret.json log.json leak.log; do timeout 120 colab download -s $COLAB_SESSION /content/leak/$f hidden-messages/results/${1:-l4}/$f >/dev/null 2>&1; done
grep -aE "^(RESULT|GPU|.*Error)" hidden-messages/results/${1:-l4}/leak.log | cut -c1-700 | tail -45; ls -la hidden-messages/results/${1:-l4}
