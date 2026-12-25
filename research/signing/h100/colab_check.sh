#!/usr/bin/env bash
# Ask a Colab H100 whether its protected mode is on and whether it will sign a report. Tries every 5 minutes, only while no other Colab session is active.
S=h100-check
cd "$(dirname "$0")" || exit 1
trap 'timeout 60 colab stop -s $S' EXIT
for _ in $(seq 24); do
  if timeout 40 colab usage 2>&1 | grep -q "Active assignments: 0"; then
    timeout 240 colab new -s $S --gpu H100 2>&1 | tail -1 | cut -c1-120
    timeout 40 colab sessions 2>&1 | grep -q "^\[$S\]" && got=1 && break
  fi
  sleep 300
done
[ -n "$got" ] || { echo "NO H100 AVAILABLE in 24 tries"; exit 1; }
timeout 200 colab exec -s $S --timeout 180 <<'PY' | tee colab_check.txt
import subprocess
def sh(c): print("$", c); r = subprocess.run(c, shell=True, capture_output=True, text=True); print((r.stdout + r.stderr).strip()[:1500], flush=True)
sh("nvidia-smi --query-gpu=name,driver_version,vbios_version,pci.device_id,pci.sub_device_id --format=csv")
for f in ("-f", "-e", "-gc", "-grs", "-mgm"): sh("nvidia-smi conf-compute " + f)
sh("ls /dev/tdx_guest /dev/sev-guest /dev/tpm0; grep -oE 'tdx_guest|sev_snp' /proc/cpuinfo | sort | uniq -c; grep -m1 'model name' /proc/cpuinfo")
sh("pip install -q nvidia-ml-py")
import pynvml as n
n.nvmlInit(); g = n.nvmlDeviceGetHandleByIndex(0)
for name, f in {"state": lambda: n.nvmlSystemGetConfComputeState().ccFeature,
                "certificate bytes": lambda: n.nvmlDeviceGetConfComputeGpuCertificate(g).attestationCertChainSize,
                "report bytes": lambda: n.nvmlDeviceGetConfComputeGpuAttestationReport(g, bytes(range(32))).attestationReportSize}.items():
    try: print(name, "=", f())
    except Exception as e: print(name, "-> ERROR", type(e).__name__, e)
print("CHECK_DONE")
PY
