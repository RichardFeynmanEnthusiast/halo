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

`GluCombine.softcapped_silu` in `halo/kernels/fused_glu.py` fuses Inkling 2's gate and up softcaps with SiLU and the elementwise product in one Triton forward kernel and one backward kernel. `EPInkling2MoELayer` and `EPInkling2LoopMoELayer` read both softcaps off the module and run packed `[gate | up]` expert projections in place, whereas the base commit ran the eager `Inkling2SoftcappedSwiGLU` module and materialized fp32 intermediates on each MoE call. In `halo/trainers/sft.py`, `_sft_fused_head_scope` scores CUDA causal-LM SFT forwards on softcapped, vocabulary-cut, or composite heads through `fused_head_ce_sum` inside `base.forward` at `lm_head`'s dtype with `logits_to_keep=1`. That path engages once a microbatch reaches 4096 next-token positions, so the trainer does not materialize the full-vocabulary logits tensor. `_record_loss_metrics` also skips per-microbatch `argmax` and `entropy_from_logits` scans during training when `logging_strategy` is `no`. A new `unweighted_rms_norm` role in `halo/model_loading/liger/family_specs.py` runs Inkling 2's weightless `Inkling2UnweightedRMSNorm` and `Inkling2LoopUnweightedRMSNorm` through torch's fused `F.rms_norm` with no weight, in place of the eager square, mean, rsqrt and multiply.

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

Below 4096 next-token positions per microbatch, `DistributedSFTTrainer` keeps the single `lm_head` matmul and scoped Liger cross-entropy because Liger's 64-way token chunking launches skinny matmuls at small token counts. `_sft_fused_head_scope` leaves context, tensor, and pipeline parallelism, MTP heads, label smoothing, custom `compute_loss_func`, and logit-reading trainers on their existing loss path. Full multi-repeat `compare.py` reference measurements across the row sweep have not been recorded yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
