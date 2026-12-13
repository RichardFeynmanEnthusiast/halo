# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use track: modal
- Team lead: @RichardFeynmanEnthusiast
- Public fork and branch for final code: RichardFeynmanEnthusiast/halo, branch opt/inkling-sft-step-time

## What changed

`GluCombine.softcapped_silu` in `halo/kernels/fused_glu.py` adds native Triton forward and backward kernels for Inkling 2's softcapped SwiGLU. The Inkling 2 EP MoE family uses them on packed gate and up projections, so the kernel does not materialize eager fp32 intermediates.

`halo/trainers/sft.py` adds a fused head loss for eligible SFT forwards. It casts `shift_hidden` to `head.weight.dtype`, activates at 4096 next-token positions, and skips accuracy and entropy scans when `logging_strategy="no"`.

The Liger `unweighted_rms_norm` role in `halo/model_loading/liger/family_specs.py` covers `Inkling2UnweightedRMSNorm` and `Inkling2LoopUnweightedRMSNorm` with fused `F.rms_norm` and no weight.

## Result

The official `compare.py` result is a 1.1781× geometric-mean speedup, from 2356.4 to 2776.1 tokens/s/GPU. It covers thinkingmachines/Inkling-2-Mini on one NVIDIA H200, seed 42, three interleaved repeats per side and 25 steps per launch. Eight of the nine comparable points were outside noise; the remaining point, 2k tokens at batch 1, counted as 1.0×. At 4k tokens and batch 5, throughput rose from 2905.9 to 3571.7 tokens/s/GPU, a 1.229× gain.

At the largest fitting batches from 1k through 16k tokens, peak allocation fell by 27.5–34.3 GiB. The change also fits 32k tokens at batch 1 using 134.2 GiB; the base OOMs there. The reference checks for finite loss, batch digests, order, data, step-1 loss, loss band and loss mean passed on every repeat. The official report and 75 compact launch recordings are in `competition/artifacts/inkling2-mini-sft-lora-1gpu/`.

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

This official 1024×1 measure took 83.7 seconds on one H200. Its `REFERENCE_RESULT` is included in `compare_run.log`; the full reference-row result is in `result.json`.

## Reuse and platform

The change builds on no unpublished team work. Modal ran the official one-H200 reference comparison and the CPU checks. No checkpoint or dataset files are included.

## Files changed since base

- `halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/model_loading/liger/applier.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/family_specs.py`, `halo/model_loading/liger/fused_modules.py`, `halo/trainers/sft.py`
- `agent-docs/models/adding-a-model.md`, `agent-docs/models/inkling2.md`, `agent-docs/optimization/liger-kernels.md`, `agent-docs/reference/trainer-architecture.md`
- `tests/cpu/model_loading/test_liger_family_coverage.py`, `tests/cpu/model_loading/test_native_rms_norm.py`, `tests/cpu/parallelism/test_fused_glu_activation_gates.py`, `tests/cpu/trainers/test_sft_fused_head_loss.py`, `tests/gpu/kernels/test_fused_glu.py`
- `competition/SUBMISSION.md`, `competition/submission.yaml`

## Limits

The fused head path begins at 4096 next-token positions per microbatch. Below that threshold, Halo uses its existing head and scoped Liger loss. The path excludes context, tensor and pipeline parallelism, MTP heads, label smoothing, custom `compute_loss_func` and trainers that read logits.

## Acknowledgment

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
