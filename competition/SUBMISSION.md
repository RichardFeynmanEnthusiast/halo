# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: modal
- Team lead: @RichardFeynmanEnthusiast
- Branch of the public fork that holds the final code: opt/gpt-oss-weight-sync

## What changed and why

`_HubForwarder` in `halo/trainers/grpo/rollout/weight_push.py` detects freshly materialized tensors that own their storage and passes `owned=True` to `update_named_param`, removing the redundant snapshot copy for gathered EP experts and folded weights. `PackedChunkStager` in `halo/weight_sync/staging.py` replaces per-chunk `torch.cat` allocations on CUDA with two reusable byte slabs filled on a staging stream, and broadcasts large single-tensor groups directly from their snapshot. `UpdateStream` (`halo/weight_sync/update_stream.py`) hands middle-chunk snapshot events to the staging stream instead of synchronizing the host on every chunk. `WeightSyncClientBase` (`halo/weight_sync/clients/base.py`) and `VLLMWeightSyncClient` (`halo/weight_sync/clients/vllm.py`) pipeline middle-chunk `/update_weights` declarations by one chunk so the trainer gathers and stages chunk `k + 1` while vLLM receives and loads chunk `k`.

## Result

Three-repeat measurement not run yet (`seconds per weight sync` in `seconds`, `seed: 42`, on reference row `gpt-oss-20b-weight-sync-ep2` across 3 `H200` GPUs: 1 `vLLM 0.32.0` server GPU and 2 `EP=2` trainer GPUs with `--attn_implementation=flex_attention`).

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --output_dir=/tmp/gpt-oss-20b-weight-sync-ep2
```

Runs on 3 `H200` GPUs (1 vLLM server GPU and 2 EP2 trainer GPUs); full 20-step runtime not measured yet.

## What it builds on

Nothing.

## Limits

Trainer-side only, against the unmodified `halo:vllm-0.32.0` server image. The first chunk still settles synchronously so a failed open stays replayable before any weights land on the server. Live dense parameters and slices into multi-expert 3D banks keep their defensive snapshot copy so neither live parameters nor whole banks remain pinned across chunks. Multi-node weight sync was not tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
