# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: other
- Reference row: qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal
- Team lead: @RichardFeynmanEnthusiast
- Public fork and branch for final code: RichardFeynmanEnthusiast/halo, branch opt/hf-offline-grpo

## What changed and why

On days 1 and 2, we packed offline GRPO training micro-batches. On CUDA outside context and pipeline parallelism, eligible batches put their real tokens in one variable-length backbone pass. The scorer gathers completion hidden states from that pass.

Round 2 changed five paths.

- `AdamWBF16` groups bf16 parameter updates into multi-tensor Triton launches on SM 8.0 and newer GPUs, including SM 12.0. An event-synchronized pinned ring buffer stages the host-to-device launch tables. On one GPU, the optimizer applies the deferred gradient clipping scale during the update.
- A token budget selects the lightest gradient checkpointing policy that fits the estimated activation and head workspace. This saves decoder recomputation on single-rank CUDA.
- The fused head scores completion tokens and reuses its bf16 logits buffer for gradients. The `batch == 1` route trims padding and slices completion hidden states directly, including under SDPA. The packed attention route transfers `cu_seq_lens` from pinned host memory.
- Dense `qwen3` uses PyTorch's fused `F.rms_norm` in Llama casting mode. Liger continues to handle RoPE, SwiGLU and fused linear cross-entropy.
- `WorldMetrics` batches per-sign diagnostic moments and reads a single-rank flush back to the host in one transfer.

## Result

Geometric-mean throughput rose from 7.28 to 13.2 samples/s/GPU (1.8163×, +81.63%) on `Qwen/Qwen3-4B-Instruct-2507` over both points of the reference row on one RTX 6000 PRO. The run used seed 42, 100 steps, three interleaved repeats per side and one discarded warm-up per side per point. It compared `db5cca3f2f529557a50dc9c76d116469dfbbdb32` with the recorded head `e69a5dd8b2c3`.

| Sequence and batch | Base samples/s/GPU | Head samples/s/GPU | Base peak GiB | Head peak GiB |
| --- | ---: | ---: | ---: | ---: |
| 6k × 1 | 5.63 | 8.06 | 31.4 | 31.4 |
| 6k × 8 | 9.42 | 21.7 | 31.4 | 49.5 |

Every repeat passed `finite_loss`, `batch_digests`, `step1_loss` and `loss_mean`. Each repeat recorded optimizer steps over the same 398 parameters.

## How to reproduce

Use the public Halo 1.3.0 Blackwell image.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

On Modal, the median launch at this point took 82.1 seconds on head and 130.2 seconds on base. The full comparison took 1,438.1 seconds. [Benchmark logs and summaries](artifacts/qwen3-4b-offline-grpo-1gpu/)

## What it builds on

The manifest lists no third-party optimizations.

## Limits

Lighter checkpointing retains more decoder activations at batch 8. The fused head also holds up to 2 GiB of completion logits for backward and uses the tiled head outside its supported cases. Scoring can differ numerically from the base within the measured loss tolerances. These measurements cover one RTX 6000 PRO and two batch sizes.

## Acknowledgment

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
