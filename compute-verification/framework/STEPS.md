# Steps 2 to 7: every thread

What each step leaves, what can be recorded, what we could change, what a check proves, and what still gets past it.
Read from the vLLM 0.35 source. **Tested** means we ran it. **Idea** means nobody here has.

## Can we be certain they run our modified version?

Software alone cannot show which code ran. It can show three things:

1. The numbers are the ones the agreed program gives for these inputs.
2. The numbers did not exist before the window opened, and were fixed before it closed.
3. Across a random sample, this holds for nearly all logged traffic.

A different program that gives the same numbers passes. For step 6 that is harmless: it did the agreed computation.
The harm is in what the numbers never mention: extra work on the same chip, and requests left off the log.
Those need evidence from outside the program: a trusted chip that signs what it loaded, a measurement, or no spare capacity.

So a modification helps when it does one of four things:

- makes every value that matters show up in something checkable,
- makes the values fresh, so they cannot be prepared early,
- removes a free choice, so the operator has nothing to pick,
- leaves less unexplained time and memory.

## The forms evidence can take

| Form | What is kept | Strength | Limit |
|---|---|---|---|
| 1. Full record | the values themselves | anything can be checked later | size: about 1.2 MB of matrix products per token |
| 2. Exact hash | 32 bytes | any changed bit shows | needs an exact rerun |
| 3. Hash tree | 32 bytes, pieces opened on request | checks a random piece without the rest | same, per piece |
| 4. Tolerant fingerprint | a few values or projections | survives rounding | small changes hide inside the tolerance |
| 5. Algebraic check | inputs and outputs of each matrix product | cheaper than redoing the product | needs the full products |
| 6. Succinct proof | a short proof | no rerun, no weights | 41 to 50 times serving cost in the best result we found |
| 7. Fresh challenge | a random value mixed into the run | shows when | only if it changes the computation itself |
| 8. Second copy | the same request on a trusted machine | no change to the operator | costs a rerun |
| 9. Planted requests | the inspector's own traffic, looking normal | tests the live service | only shows what those requests got |
| 10. Marks in the reply | sampling keyed by a value the inspector knows | the client holds the evidence | weak on short or predictable replies |
| 11. Statistics over many replies | counts of small mismatches | finds changes no single reply shows | needs a sample from one operator |
| 12. Timing and counters | time and work per step | hints at extra work | self-reported |
| 13. Hardware signature | a signed statement of what was loaded | the only direct evidence of which code | trust in the maker, and attacks on the chip |
| 14. Outside measurement | power, network, memory traffic | does not rely on the operator | needs equipment on site |

## Step by step

**2. Build the prompt.** Leaves the message, a public template and a public tokenizer. Change: return the prompt's token
ids to the client and hash them; put the inspector's random tokens in front. Shows that the model saw the public template
plus the message. Tested: a hidden system prompt was flagged in 120 of 120 replies. Gets past: logging a different
question, which only the client can spot.

**3. Fill in settings.** Leaves every setting after defaults, and a seed if the client sent one. Change: derive the seed
from the inspector's value and the request, and log the final settings. Tested: a wrong temperature was flagged in 239 of
240 replies over two runs. Gets past: running a request several times and sending the favourite, unless each client request
gets exactly one log entry.

**4. Queue and batch.** Leaves, per GPU step, who ran and how many tokens. vLLM builds this list and can log a summary with
GPU time. Change: hash the list at every step, chained. Fix the scheduling rule so arrivals determine it. Tested
(`../reruns/vllm/audit/schedule.py`): with the schedule recorded, 16-bit vLLM on a T4 reran bit for bit. Four audited replies also
came out identical when every neighbour was replaced with junk of the same length, so the inspector needs the neighbours'
lengths and not their contents. Gets past (tested, `../reruns/vllm/recorder/`): unlogged requests inside a batch size that rounds the same
way, unlogged batches between steps, and a second program. Filling every batch to 64 with the inspector's requests stops the first.

**5. Reuse saved work.** Leaves 28.7 KB per token and a label per 16 tokens. The label (`hash_block_tokens`) covers the
tokens, the parent label and extra keys. It does not cover the saved values. Change: hash the values when saved and check on reuse (459 KB per
block), or turn reuse off. Gets past: other data held in memory and called cache.

**6. Run the model.** Leaves 1.2 MB of matrix results per token. Choices, from least to most invasive:

- SHA-256 of the final output, per token, with compiled graphs and async scheduling on. Tested: 8% to 14% slower.
- Fingerprint every matrix product on the GPU: one 64-bit number each, 896 bytes per token. Tested: about 20% slower, not
  tuned, and only without compiled graphs. The number is not a secure hash by itself.
- Record the schedule and rerun exactly, as in step 4.
- vLLM's batch-independent mode. Needs a newer chip than a T4. Not tested here.
- Integer arithmetic. Tested, exact on any hardware we tried, slow in our version.
- Random tokens in front, to make the values fresh. Tested.
- Reordering the weights with a fresh key each window. Rejected: an operator can run the normal weights and reorder the
  results afterwards.

Tested: one weight changed left 60 of 64 replies alone, and changed the scores of all 64. Gets past: work that never
touches these numbers.

**7. Score and pick.** Leaves 151,936 scores and one draw. Change: keep the top 64 scores and the seed; have the operator
mark close calls as they happen (idea). Tested: the auditor repeats vLLM's draw and gets 99.8% of honest tokens without the
schedule. Steering a close call beats the tolerance rule: it flagged 1 of 17 steered replies. An exact rerun caught all 17.

## Prior work on the batch list

[Bit-Exact AI Inference Verification Without Performance Tradeoffs](https://arxiv.org/abs/2606.00279) (June 2026) showed
that floating-point inference reruns exactly once batch sizes and shapes are recorded, and that neighbours' tokens never
affected the checked reply. It also reran across GPU types by emulation. Our test confirms the same-chip part on vLLM 0.35
with requests arriving over time. [BitExact LLM](https://arxiv.org/abs/2612.14014) and
[SamePath](https://arxiv.org/abs/2612.11575) give identical results across hardware by changing the arithmetic. Only the
first paper's text was searched; the other two were read as abstracts.

## Time, measured from outside

`../hidden-work/clock/` keeps all 64 seats full with fresh work and times each step's fingerprint from a separate program. At a clock the chip can
hold, hidden batches worth 1% of the time showed. An operator that raised the clock hid 30 batches in 240 steps. Reply times cannot
reveal the real speed, because the operator can hold replies back. Power can, against the same chip's own honest runs. Declaring the fastest
steady clock cut the room from over 20% to 3% to 6% on four T4s, set by heat noise, and under 0.5% on an L4.
