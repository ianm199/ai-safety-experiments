# Raw run output

One folder per GPU run, named by UTC time and label. Three large files are in the
[research-data-2026-12 release](https://github.com/ianm199/ai-compute-verification/releases/tag/research-data-2026-12):

| Release file | Goes to |
|---|---|
| `vllm_audit_t4.tgz` | `20261221T160747Z-vllm_audit_t4/out.tgz` |
| `vllm_audit_confirm_t4.tgz` | `20261221T162454Z-vllm_audit_confirm_t4/out.tgz` |
| `vllm_schedule_t4-schedule-first.pt` | `20261221T162846Z-vllm_schedule_t4/schedule-first.pt` |

SHA-256:

```
57e66a578a82dd54c42048fe240ea5f2f019c240b0fcf02bce30e58812b89167  vllm_audit_t4.tgz
d5337fbba09680dba0dcda8e827a8fbcc315dd757afd4c293dfd61b35508aacf  vllm_audit_confirm_t4.tgz
ddab54ac5430fd2a401ab8e87cf7b1c6a8a67a4ece19437182011290b942ae80  vllm_schedule_t4-schedule-first.pt
```
