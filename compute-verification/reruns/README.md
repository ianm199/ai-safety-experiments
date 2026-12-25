# Reruns: check a reply by running it again

An inspector picks logged replies at random, after the log is fixed, and reruns them. There are two ways to make a rerun match exactly.

| | [`vllm`](vllm) | [`integer`](integer) |
|---|---|---|
| **Idea** | Keep ordinary 16-bit serving, and record the batch schedule | Change the model to whole-number arithmetic, which has no rounding to disagree about |
| **Exact on** | The same type of chip | Every chip tried: an L4, a T4 and an AMD CPU |
| **Cost** | The recorder added 8% to 14% to serving time | Slow in our version, about 5 tokens a second |
| **Status** | The main route | Also supports a proof with linked steps, for a checker with a secret key |

**`vllm/`**

- [`audit`](vllm/audit): judging replies without the schedule, using a tolerance. It catches changed models and misses steered close calls.
- [`recorder`](vllm/recorder): records each step of vLLM, and the attacks on that record.
- [`repeat`](vllm/repeat): how often an honest reply changes when the schedule does.

**`integer/`**

- [`replay`](integer/replay): the exact rerun.
- [`proof`](integer/proof): the linked proof.
- [`timed`](integer/timed): ties a reply to a time window.
- [`gpu`](integer/gpu): runs both on a GPU and checks them on a CPU.
- [`poi`](integer/poi): the broken first proof. Its integer engine is still in use.
- `structure`: the forgery of that proof, and measurements for the framework.
- `program`: the pinned checker for claim C1, with its own records.

The integer folders import each other, so run their commands from `reruns/integer`. TokenScope is separate code for the same claim, and it does not need a
secret key.

**A matching rerun checks the declared work.** It does not show that nothing else ran, or that the operator chose the schedule innocently. See
[`hidden-work`](../hidden-work) and [`hidden-messages`](../hidden-messages).
