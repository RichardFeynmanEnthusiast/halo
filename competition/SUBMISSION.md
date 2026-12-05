# Muse Glimmer text SFT on one H200

- Track `opt-meta` · category `sft-step-time` · row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead: @RichardFeynmanEnthusiast
- Intended public fork branch `opt/meta-glimmer-sft`
- Model `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Data `HuggingFaceH4/ultrachat_200k`, `train_sft`, at `8049631c405ae6576f93f445c6b8166f76f5505a`

## Result

The official sweep passed on one H200. Geometric-mean throughput rose from 2,342.7 to 3,310.6 tokens/s/GPU, a 1.4131× speedup (+41.31%). All nine comparable points were outside noise. Both builds stepped all 728 LoRA tensors at every comparable point. At 32k tokens and batch 1, the base ran out of memory. The change ran at 2,939.6 tokens/s/GPU with 88.1 GiB peak allocated. The batch-1 points through 4k used more peak memory. [Official result](artifacts/muse-glimmer-30b-sft-lora-1gpu/result.json)

## What changed

- The trainer verifies and caches the output head once per base model. PEFT still runs the forward, with its internal logits projection and KV cache disabled. Below 4,096 token positions, one dense projection feeds cross-entropy. Longer batches use fused linear cross-entropy. Both apply the 0.196 logit multiplier and tanh softcap of 20.0. Returning `logits=None` skips the entropy scan.
- Text-only loads prune the idle vision tower and projector when the save policy or adapter targets allow it.
- Muse Glimmer installs its family kernels independently of `use_liger_kernel`. Liger handles 208 sandwich RMSNorms with offset 1.0 and the final learned RMSNorm with offset 0.0. The MLP fuses SiLU and multiply. Triton applies out-of-place RoPE on layers that use it.
- On Hopper SM90, AdamWBF16 batches updates into multi-tensor launches. It caches immutable parameter metadata and writes fresh stochastic-rounding seeds to row 2 and gradient offsets to row 4 of the pinned staging table. Plain data parallelism uses `defer_grad_scale` to apply the clipping scale inside the optimizer.
- On uniform pre-tokenized rows, `GradientCheckpointingPlanCallback` measures peak memory during step 2 and applies a lighter plan from step 3 when memory allows.

## Reproduce

Run from the checkout on one H200. The command uses the pinned reference row.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1 --root /tmp/halo-opt-meta-reference
```

## Platforms used

Modal supplied the H200 for the official sweep.

## Files changed from base

- Docs. `agent-docs/models/muse-glimmer.md`, `agent-docs/optimization/bf16-optimizer.md`, `agent-docs/reference/configuration-reference.md`, `agent-docs/training-methods/callbacks.md`, `agent-docs/training-methods/sft.md`
- Model and kernels. `halo/kernels/muse_glimmer_rope.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/frozen_head.py`, `halo/model_loading/model_preparation.py`, `halo/models/families/muse_glimmer.py`, `halo/models/gradient_checkpointing_plan.py`, `halo/models/introspection/module_tree.py`
- Training. `halo/callbacks/gradient_checkpointing_plan.py`, `halo/data/collators/padded.py`, `halo/entrypoints/script.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/metrics/token_metrics.py`, `halo/trainers/parallelism/mode_setup.py`, `halo/trainers/sft.py`, `scripts/training/sft.py`
- Tests. `tests/cpu/callbacks/test_gradient_checkpointing_plan.py`, `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`, `tests/cpu/trainers/test_muse_glimmer_sft_fast_paths.py`
- Submission. `competition/SUBMISSION.md`, `competition/submission.yaml`, `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu/result.json`

## Acknowledgment

Rules read and accepted by @RichardFeynmanEnthusiast on 2026-12-04.
