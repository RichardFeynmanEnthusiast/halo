# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @RichardFeynmanEnthusiast
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

The text SFT head applies the Glimmer logit multiplier and softcap in one dense projection for short batches and in fused cross-entropy for longer batches. Text loads can drop idle vision weights. Fused decoder kernels reduce intermediate allocations, and Hopper AdamWBF16 batches optimizer updates. For uniform pre-tokenized rows, the checkpointing planner measures device memory before choosing how many decoder layers to checkpoint.

## Result

Measurements are pending on H200.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1 --root /tmp/halo-opt-meta-reference
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-04
