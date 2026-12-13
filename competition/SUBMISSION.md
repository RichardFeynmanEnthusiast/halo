# Muse Glimmer text SFT on one H200

- Track `opt-meta` · category `sft-step-time` · row `muse-glimmer-30b-sft-lora-1gpu` · best-use track `modal`
- Team lead: @RichardFeynmanEnthusiast
- Public fork and branch for final code: `RichardFeynmanEnthusiast/halo`, branch `opt/meta-glimmer-sft`
- Base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` · measured head `3094f0cf6b2af08db35e53589d02f6fa4b1f74a7`
- Model `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Data `HuggingFaceH4/ultrachat_200k`, `train_sft`, at `8049631c405ae6576f93f445c6b8166f76f5505a`

## Result

Geometric-mean throughput across the 9 comparable points rose from 2,329.2 to 3,650.3 tokens/s/GPU, a 1.5672× speedup (+56.72%). The official 12-point sweep ran on 1 H200 at seed 42, with 25 steps per launch, 1 discarded warm-up launch per side and 3 interleaved repeats per side. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`. All 9 comparable points sat outside noise, and both builds stepped all 728 LoRA tensors at every comparable point. At 32k tokens and batch 1, the base ran out of memory while the head reached 3,043.67 tokens/s/GPU at 115.2 GiB peak allocated. [Official result](artifacts/muse-glimmer-30b-sft-lora-1gpu/result.json)

## What changed

- `DistributedSFTTrainer` verifies and caches the base output projection with its 0.196 logit multiplier and 20.0 tanh softcap once per loaded model. PEFT runs the forward with `use_cache=False` and `glimmer_hidden_state` capture so the decoder hidden state returns at native dtype without projecting full-vocabulary logits inside the wrapper. Below 4,096 shifted token positions, 1 dense projection runs with device-side ignore-index cross-entropy. From 4,096 through 8,191 positions, `FrozenLinearCrossEntropySum` evaluates chunked fused cross-entropy without reading the active target count back to the host. From 8,192 positions up, Halo compacts supervised positions first to bound the chunk logits buffer. Returning `logits=None` omits the per-microbatch entropy scan, and `MuseGlimmerTextBatch` checks empty labels on CPU.
- On text-only SFT loads where saving is off or PEFT adapts only text modules, Halo replaces the 1.92B-parameter vision tower and projector modules with `nn.Identity()` at construction and skips their checkpoint keys. `apply_muse_glimmer_patches` installs family kernels independently of `use_liger_kernel` and warms their forward and backward passes at load. Liger runs the 208 sandwich RMSNorms with offset 1.0 and the 1 final text RMSNorm with offset 0.0, `F.rms_norm` runs weightless norms, `GluCombine.silu()` fuses the MLP gate-and-up product, and an out-of-place Triton kernel applies split-half RoPE on the 39 rotary layers.
- When a CPU text batch has batch size > 1, a 2D `attention_mask` of all ones and no packed `position_ids` restarts, `MuseGlimmerTextBatch` marks `_all_attended=True`. The Glimmer forward wrapper sets `attention_mask=None` when `pixel_values` is `None`, so unpadded multi-row batches skip 2D causal and sliding-window mask construction without a GPU host sync.
- `AdamWBF16` enables multi-tensor Triton launches of up to 256 bf16 parameters on Hopper `sm_90`. `_LaunchStaging` caches static parameter and moment offsets in event-guarded pinned buffers and updates stochastic-rounding seeds in row 2 and gradient offsets in row 4 each step. Single-GPU data-parallel runs set `defer_to_optimizer=True` so `AdamWBF16` applies the `max_grad_norm` scale inside `step` via `defer_grad_scale`.
- `scripts/training/sft.py` verifies uniform pre-tokenized Arrow row lengths and enables `GradientCheckpointingPlanCallback` by default on single-GPU Muse Glimmer text SFT when `gradient_checkpointing_plan` is unset. Step 2 measures peak and per-layer activation memory under full checkpointing. From step 3, `resolve_sac_layer_plan` and `apply_sac_layer_plan` assign granular `(uncheckpointed, tier2_sac, tier1_sac, full_ckpt)` counts across all 52 non-reentrant decoder layers, ordered `[full_ckpt, tier1_sac, tier2_sac, uncheckpointed]` so LIFO backward frees heavier layers first. Built on `create_selective_checkpoint_contexts`, Tier 1 saves attention outputs and frozen-base GEMMs narrower than `intermediate_size`, and Tier 2 also saves frozen `mlp.gate_proj` and `mlp.up_proj`. Reusing saved GEMM and attention tensors keeps the pass bit-exact with uncheckpointed execution while holding peak allocation between 114.0 and 116.0 GiB from 4k through 32k tokens.

## Reproduce

Run from a clean checkout inside the Halo Hopper image on 1 H200. The command runs unmodified on `base_commit` and on this branch. One `1024x1` launch runs in about 52.3 s on head and 60.9 s on base, finishing in under 2 minutes with an empty `--root` data build (12,291.1 s wall time and 11,929.8 s launch time across all 87 launches of the official sweep).

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1 --root /tmp/halo-opt-meta-reference
```

## Reuse, platforms and limits

- `builds_on` is empty. All kernels and trainer paths build directly on Halo and its pinned image libraries.
- Modal supplied 1 H200 for the official reference sweep.
- Measurements cover 1 H200 with text-only LoRA across 728 adapter tensors. At 32k tokens and batch 1, the base runs out of memory, so that point has no base throughput ratio. Selective activation checkpointing raises peak allocated memory to 73.7–116.0 GiB across points, and lowers peak allocated memory at 4k batch 5 from 125.3 to 115.3 GiB. The single-GPU Muse Glimmer SFT head, mask and auto-checkpointing paths do not cover TP, CP, PP, MTP heads or trainers that consume full logits.

## Files changed from base

29 files changed from `base_commit`:

- Docs. `agent-docs/models/muse-glimmer.md`, `agent-docs/optimization/bf16-optimizer.md`, `agent-docs/reference/configuration-reference.md`, `agent-docs/training-methods/callbacks.md`, `agent-docs/training-methods/sft.md`
- Model and kernels. `halo/kernels/muse_glimmer_rope.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/frozen_head.py`, `halo/model_loading/model_preparation.py`, `halo/models/families/muse_glimmer.py`, `halo/models/gradient_checkpointing.py`, `halo/models/gradient_checkpointing_plan.py`, `halo/models/introspection/module_tree.py`
- Training. `halo/callbacks/gradient_checkpointing_plan.py`, `halo/data/collators/padded.py`, `halo/entrypoints/script.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/metrics/token_metrics.py`, `halo/trainers/parallelism/mode_setup.py`, `halo/trainers/sft.py`, `scripts/training/sft.py`
- Tests. `tests/cpu/callbacks/test_gradient_checkpointing_plan.py`, `tests/cpu/models/test_sac_gradient_checkpointing.py`, `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`, `tests/cpu/trainers/test_muse_glimmer_sft_fast_paths.py`
- Submission. `competition/SUBMISSION.md`, `competition/submission.yaml`, `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu/result.json`

## Acknowledgment

Rules read and accepted by @RichardFeynmanEnthusiast on 2026-12-04.
