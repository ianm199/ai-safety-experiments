# Signed chips: what an H100 can prove

Grounding notes, 2026-12-24. No GPU was rented. Sources were read in full unless marked. The page is `index.html`.

**Answer: an H100 can prove which chip it is, and which firmware and mode it runs. Its report has no field for the model, the requests or how busy
it was. The CPU beside it has to vouch for the software, and people with physical access have broken that CPU signature for under $1,000.**

## What we checked ourselves

NVIDIA publishes a sample H100 report in `nvtrust` (commit `78e7aa5`). `decode.py` reads it and `verify.py` checks it offline.

- 4,117 bytes. 64 measurement slots of 48 bytes, 26 of them non-zero in this sample.
- The other fields are driver version, VBIOS version, board and chip type, firmware ID, a protected-PCIe flag, and similar.
- The requester supplies one thing: a 32-byte random value. There is no field for a model, a VM or a customer.
- The signature verifies through five certificates to NVIDIA's root. Flipping one bit in the random value, a measurement or the driver field breaks it.
- The first two certificates carry serial numbers. NVIDIA's verifier reports the first one as the chip's ID.
- NVIDIA's reference values for these slots are named after the GPU's own firmware processors (FSP and GSP).

Rerun:

    python3 -I decode.py sample/hopperAttestationReport.txt
    uv run --no-project --with cryptography python -I verify.py sample/hopperAttestationReport.txt sample/hopperCertChain.txt sample/verifier_device_root.pem

## The chain from chip to reply

| Link | Who signs | What it covers | Weak point |
|---|---|---|---|
| GPU | Key fused into the chip, certified by NVIDIA | Firmware, versions, mode | Not tied to a particular CPU or VM |
| CPU's confidential VM | Intel TDX or AMD SEV-SNP key | The software image that booted | Physical memory-bus attack extracts Intel's signing key |
| Server software | Hash inside the CPU report, if the image is built for it | vLLM build, flags, weights | Someone must read the code behind the hash |
| Reply | A key held in the VM and named in the CPU report | This reply came from that VM | Services differ. Many bind the connection only |

## Breaks

- **TEE.fail** ([paper](https://tee.fail/files/paper.pdf)). A DDR5 probe costing under $1,000 took Intel's attestation keys from fully updated machines.
  With a forged CPU report, the authors fetched a genuine GPU report from a rented H100 and passed both checks. The work ran on a machine with an
  ordinary RTX 3060, outside any protection. No NVIDIA key was extracted. The authors say one H100 could vouch for hundreds of fake servers.
- **Vendor position.** Intel and AMD treat this as out of scope. Intel told the authors microcode cannot fix the memory encryption. We found no NVIDIA fix.
- **AMD Milan** ([paper](https://arxiv.org/abs/2605.12990)). A software-only attack recovers a root signing seed on one older generation, for good.
- **NVIDIA's own scope** ([whitepaper](https://docs.nvidia.com/nvidia-secure-ai-with-blackwell-and-hopper-gpus-whitepaper.pdf)). "Sophisticated physical
  attacks" are out of scope. H100 memory is not encrypted. Links between H100s are not encrypted. Blackwell encrypts them.

## What it changes for the six claims

| Claim | With signing | Still needed |
|---|---|---|
| C1 correct reply | Supported if the VM's image is honest | Reruns, which do not depend on any signature |
| C2 right model | Yes, if the weights' hash is in the signed image | Reading the image |
| C3 complete log | The image can refuse to serve unlogged work | A view of the network |
| C4 no hidden work | On that chip, if the image only runs logged work | Everything about chips you were never shown |
| C5 allowed use | No | Open |
| C6 known chips | Each H100 has its own certificate | Finding chips nobody declared |

The hidden-requests attack in `../hidden-work/faster/` needs a changed vLLM. If the image is built to
measure vLLM, the change shows in the signed hash. Then signing closes the attack unless the CPU report is forged. A rented machine does not measure
vLLM by default: [Azure's CPU report](https://learn.microsoft.com/en-us/azure/confidential-computing/guest-attestation-confidential-virtual-machines-design) covers Microsoft's boot layer.

Reruns and signing fail in different ways. A stolen CPU key does not help a wrong reply pass a rerun. This is our reasoning and is untested.

## Cost and access

- One-GPU slowdown in vLLM ([study](https://arxiv.org/abs/2409.03992)): about 7% on an 8B model, about none on a 70B model, on an H100.
- GPU performance counters are switched off in the protected mode, so an inspector loses them.
- Prices, checked with the sellers on 24 December: Azure $6.98 to $8.90 an hour, spot from $1.29. Phala H100 $3.08 on request, H200 $5.50 with a 24-hour minimum. Google offers its H100 version on spot or flex-start only (Google's docs).

## Policy

- Congress passed the Export Controls Modernization Act on 21 December 2026, which includes the Chip Security Act. It was awaiting signature on
  22 December ([Lawfare](https://www.lawfaremedia.org/article/what-ai-chip-tracking-can-(and-cannot)-do)). It covers where chips are. The article says nothing about signing workloads.
- [FlexHEG](https://arxiv.org/abs/2506.15093) proposes a separate checking processor inside a sealed case. Its authors put adapting existing tamper seals to data centers at
  2 to 10 person-years, usable in 1 to 3 years.

## Timed challenges, tested on a T4

`timed/README.md`. A deadline does not show which chip did the work. A second GPU kept up to date at 0.11 Gbit/s answers in time. The nonce in a GPU
report comes from the host, so one chip can compute and another can sign.

## First experiment, not approved

The costed plan is in `h100/PLAN.md`. The longer programme:

1. Rent one H100 in protected mode. Collect reports while idle, running model A, running model B, and with hidden work. Guess: identical except the random values and signature (95%).
2. Check that vLLM gives the same bits with protection on and off. Guess: yes (80%).
3. Build an image holding vLLM, our recorder and hashed weights, with replies signed by a key named in the CPU report.
4. Attack it as an operator with full control of the host and no physical access.

## Not known

- What each of the 64 slots means. We found no public description, and the firmware is closed. We did not compare the sample with NVIDIA's reference values.
- Whether NVIDIA's newest racks tie the GPU's report to the CPU's. Microsoft's preview describes both and does not say.
- NVIDIA's reply to the [IBM and Ohio State review](https://arxiv.org/abs/2507.02770). The paper lists several small leaks and no fix status.
- We could not open NVIDIA's ACM Queue article.
