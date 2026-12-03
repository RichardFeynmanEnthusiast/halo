# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @RichardFeynmanEnthusiast
- Branch of the public fork that holds the final code: opt/inkling-sft-step-time

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Not implemented yet.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Not measured yet.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Runs on 1 `H200` GPU; runtime not measured yet.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

Nothing.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Not implemented yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
