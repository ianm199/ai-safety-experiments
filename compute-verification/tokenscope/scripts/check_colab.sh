#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-serve}"
case "$mode" in
  prove|prove4|serve|check) ;;
  *) exit 2 ;;
esac
session="ts03-$mode-$$"
pkg=$(mktemp)
output=$(mktemp)
trap 'unlink "$pkg"; unlink "$output"' EXIT
tar -czf "$pkg" tokenscope/*.py tokenscope/data/*.{json,zlib} scripts/check_ts03_gpu.py vectors/{honest_smollm2_30l_meta,honest_smollm2_4l_meta,smollm2_parity}.json
if [[ "$mode" == prove4 || ( "$mode" == prove && "${GPU:-L4}" == T4 ) ]]; then
  colab new -s "$session" --gpu "${GPU:-T4}" --high-mem
else
  colab new -s "$session" --gpu "${GPU:-L4}"
fi
trap 'colab stop -s "$session"; unlink "$pkg"; unlink "$output"' EXIT
sleep 4
colab upload -s "$session" "$pkg" /content/check.tar.gz
colab exec -s "$session" --timeout 1200 <<PY | tee "$output"
import os,subprocess
subprocess.run(['tar','-xzf','/content/check.tar.gz'],check=True)
env = dict(os.environ, PYTHONPATH='.', TS03_PROFILE='1', OPENBLAS_NUM_THREADS='1')
if '$mode' == 'prove':
    # Keep the eight 2 GiB residue arrays in RAM on large Colab hosts.
    ram = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    if ram >= 50 * 2**30:
        env['TS03_MMAP_BYTES'] = str(6 * 2**30)
process=subprocess.Popen(['python3','-u','scripts/check_ts03_gpu.py','$mode'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line,end='',flush=True)
assert process.wait()==0
print('TS03 checks passed')
PY
grep -q '^TS03 checks passed' "$output"
