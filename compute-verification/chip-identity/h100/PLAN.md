# First test on a signed H100: plan

Status 2026-12-24: **not approved, nothing rented.**

**Question:** what do the signatures on a rented H100 actually notice, and could an inspector catch a borrowed one?

## Machine

| | Protected H100 | Ordinary H100 |
|---|---|---|
| Azure size | `Standard_NCC40ads_H100_v5` | `Standard_NC40ads_H100_v5` |
| Chip | H100 NVL, 94 GB | H100 NVL, 94 GB |
| Price, East US 2, Linux | $6.98 an hour | $6.98 an hour |
| Planned time | 4 hours, $27.92 | 1.5 hours, $10.47 |

Prices read from Azure's public price list on 2026-12-24. Planned total **$38.39**, plus a few dollars at most for disks and an address (estimate).
**Hard cap $60, everything included.** Spot is $1.29 an hour for the protected size, with 30 seconds' notice before eviction. Try it only if quota exists.

Why Azure: billed by use, and it sells the same chip with and without protection. Phala's H100 is "availability on request". Its self-serve option is an
H200 at $5.50 an hour with a 24-hour minimum, $132. Phala measures the container setup for you, so it is the better place for the later approved-server build.

**Account:** a personal Azure subscription.

## Tests and predictions

Written before any run. Copy to the ledger when the run is approved.

| # | Test | Prediction | What would prove it wrong |
|---|---|---|---|
| 1 | 20 GPU reports in each state: idle, model A, model B, hidden second program | Only the two random values and the signature change (95%) | Any other field differs between states |
| 2 | CPU report and boot measurements before and after editing vLLM, on Azure's stock image | Neither notices the edit (90%) | A measurement changes |
| 3 | The same 64 requests and schedule on both machines, same driver and vLLM | All 64 replies have bit-identical scores (80%) | Any reply differs |
| 4 | This desktop, which has no H100, answers a fresh challenge using the rented one | It passes NVIDIA's signature check (97%) | The check fails |
| 5 | Time 200 reports, idle and busy, and 200 more fetched from here | A deadline cannot separate local from borrowed (75%) | The slowest local answer beats the fastest borrowed one |

Test 3 swaps the chip as well as the mode. If replies differ, it cannot say which caused it. Rerunning in a new process on the same machine is the control.

Test 5 is the one that feeds the open question. A deadline on GPU work tied to the challenge was
tested on a T4 (`../timed/`). A helper kept up to date passes it.

## Order

1. Before paying: subscription, 40 cores of quota for each size, scripts passing their local checks.
2. Protected machine: check `nvidia-smi conf-compute -f` says ON. Then tests 1 and 5. Copy reports off after each test.
3. Tests 2 and 3 (`../../reruns/vllm/audit/schedule.py first`), then 4.
4. Delete it. Start the ordinary machine, run `schedule.py second` in both modes, delete it.
5. Confirm that the resource group is gone.

## Stop rules

- Protected mode off, or no GPU report after 60 minutes: delete the machine and write up why.
- 5 hours on the protected machine or 2 on the ordinary one: delete it, finished or not. That is $48.86 of compute.
- One machine at a time. Everything goes in one new resource group, so one deletion removes it all.
- Only our own machines are used for test 4. No outside service is shown a borrowed report.

## What this will not show

- Anything about someone who can open the server.
- A measured vLLM. Azure's CPU report covers Microsoft's boot layer. Covering vLLM takes a custom image, which is the next step.
- Several GPUs, Intel CPUs, or Blackwell.

## Can Colab do this instead?

Not answered. On 2026-12-24 Colab refused an H100 on all 20 requests between about 11:00 and 15:15 Eastern (HTTP 503, which its tool describes as possible
lack of capacity). `colab_check.sh` holds the check: protected mode, certificate, signed report. Guess: Colab's H100 will not sign (95%).
