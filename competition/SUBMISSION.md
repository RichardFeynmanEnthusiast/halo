# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal
- Team lead: @RichardFeynmanEnthusiast
- Branch of the public fork that holds the final code: opt/hf-offline-grpo

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Pending implementation and verification.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Not measured yet.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Runs on 1 `RTX 6000 PRO` GPU; runtime not measured yet.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

Nothing.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Pending implementation and verification.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
