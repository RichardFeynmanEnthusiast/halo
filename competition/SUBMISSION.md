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

Offline GRPO scored every training micro-batch as a padded block, so each layer ran on the padding twice, in the forward and again in the checkpoint recompute, and the head projected the padded completion width. Now `OfflineGRPOTrainer` (`halo/trainers/grpo/offline/`) packs training forwards: on CUDA, outside CP and PP, where the model and its attention backend isolate packed documents (`can_pack_offline_rows`), a micro-batch's real tokens go through the backbone as one varlen call and only real completion tokens reach the existing chunked head. `halo/trainers/grpo/packed_forward.py` also gives flash its varlen bounds up front, so no layer derives them. The collator, evaluation forwards and the run-start KL reference sweep are unchanged.

Changed from the base: `packed_forward.py`, `logprob_scoring.py`, `offline/offline_rules.py`, `offline/trainer.py`, one CPU test file and one docs paragraph in `agent-docs/training-methods/grpo/offline.md`. The reference kit, `pyproject.toml` and `uv.lock` are untouched.

## Result

Samples per second per GPU, geometric mean over the two points of reference row `qwen3-4b-offline-grpo-1gpu`: 7.13 on the base, 9.72 with the change, 1.3630 times. One RTX 6000 PRO, 100 steps, seed 42, 3 repeats per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

- Sequence length 6k, batch 1: 5.38 to 5.33, within noise, counted as 1.0.
- Sequence length 6k, batch 8: 9.44 to 17.5.

Batch digests, step-1 loss, mean loss and finite losses passed on every repeat. Peak memory is 31.4 GiB on both sides at both points.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Runs on 1 `RTX 6000 PRO` GPU. The runtime is not measured: this command timed out inside the Modal job that ran the full comparison. The full comparison is `compare.py run qwen3-4b-offline-grpo-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Logs and `result.json` are in `competition/artifacts/qwen3-4b-offline-grpo-1gpu/`.

## What it builds on

Nothing.

## Limits

- No gain at batch 1: one row has no padding to drop.
- Memory does not drop.
- Only CUDA runs outside CP and PP on packable models take the new path.
- Packed scoring is not bit-identical to padded scoring: the head runs in fp32 tiles where the base rounds logits to bf16. The loss checks bound the difference.
- Tested on one RTX 6000 PRO only: no multi-rank, EP, MoE, FA3 or FA2 run, no GPU test suite and no run with KL on.
- The Modal job lost its stdout log, so the artifacts hold the report text (`compare_report.txt`) and `result.json` in place of `compare_stdout.log`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
