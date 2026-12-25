#!/bin/bash
# Usage: go.sh <session> [jobs]. Uploads the test, starts it, and follows it until it ends or 15 minutes pass.
S=$1; shift; cd "$(dirname "$0")"
for f in timed.py run.sh; do timeout 60 colab upload -s $S $f /content/t/$f >/dev/null || exit 1; done
timeout 40 colab exec -s $S --timeout 30 <<<"import subprocess; open('/content/t/run.log','w').close(); subprocess.Popen(['bash','/content/t/run.sh',*'$*'.split()], start_new_session=True)"
for _ in $(seq 60); do
  sleep 15
  o=$(timeout 40 colab exec -s $S --timeout 30 <<<'print(open("/content/t/run.log").read()[-2500:])' 2>&1)
  grep -qE "ALL_DONE|FAILED" <<<"$o" && break
done
echo "$o"
for w in first rerun changed; do timeout 60 colab download -s $S /content/t/$w.json results/$w.json >/dev/null 2>&1; done
ls -la results
