# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category: weight-sync
- Reference row: gpt-oss-20b-weight-sync-ep2
- Best-use track: Modal
- Team lead: @RichardFeynmanEnthusiast
- Public fork branch for final code: opt/gpt-oss-weight-sync

## What changed

The trainer now skips a redundant snapshot copy when `_HubForwarder` sends a newly materialized tensor that owns its storage. `PackedChunkStager` packs chunks into two reusable GPU slabs on a staging stream; a single tensor of at least 64 MiB goes directly from its snapshot to the broadcast. `UpdateStream` orders snapshot events on CUDA streams, so the host does not wait after every middle chunk. The client pipelines one `/update_weights` declaration ahead to vLLM, overlapping the next gather and stage with the current receive and load. On GPUs with at least 120 GiB, the default chunk budget rises from 1 GiB to 4 GiB; smaller GPUs retain 1 GiB.

## Result

The official three-repeat run measured 0.8906664848 seconds per sync on the base and 0.5199464858 with this change, a 1.7130x speedup (unrounded ratio 1.7129964510). The row ran 20 steps on 3 H200 GPUs, with one vLLM 0.32.0 server GPU and two EP=2 trainer GPUs; steps 3–20 were scored, using seed and data seed 42. Base repeats were 0.8987804949, 0.8906664848 and 0.8536153138 seconds per sync (spread 0.0451651812 seconds, 5.07%). Change repeats were 0.5285661817, 0.5137430429 and 0.5199464858 (spread 0.0148231387 seconds, 2.85%).

The exact-push test passed all ten checks. An unchanged push had 0.0 maximum difference across 411 forwarded tensors. The median vLLM startup report showed 0.97 GiB peak activation and 0.72 GiB CUDA graph memory on both sides, a 0 MiB difference for each measure.

## Reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --report_to=none --output_dir=/tmp/gpt-oss-20b-weight-sync-ep2
```

Use the reference row's vLLM 0.32.0 server on the third H200. The slowest of the six measured launches took 482.58 seconds; the manifest rounds the runtime up to 9 minutes.

## Complete diff from base

The change from `db5cca3f2f529557a50dc9c76d116469dfbbdb32` to `3c00ae88357517a72b39fd3e08795c887789709e` touches:

- Weight sync: `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/chunking.py`, `halo/weight_sync/clients/base.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/group.py`, `halo/weight_sync/pool.py`, `halo/weight_sync/staging.py`, `halo/weight_sync/transport/packed_broadcast.py`, and `halo/weight_sync/update_stream.py`.
- Test: `tests/cpu/weight_sync/test_pipelined_slab_sync.py`.
- Documentation: `agent-docs/infrastructure/rollout-servers.md`, `agent-docs/reference/configuration-reference.md`, and `agent-docs/reference/scale-and-limitations.md`.
- Submission records: `competition/submission.yaml` and this file.
- Evidence: `competition/artifacts/gpt-oss-20b-weight-sync-ep2/` contains the official summary, six repeat metrics and metadata files, exact-push test log and metadata, and compact vLLM memory lines.

## Builds on

Nothing.

## Limits

The vLLM server image is unchanged. The first chunk stays synchronous so a failed open can be replayed before weights reach the server. Live dense parameters and slices into multi-expert 3D banks retain defensive snapshots. The 4 GiB budget needs at least 120 GiB of GPU memory and an unset `HALO_WEIGHT_SYNC_CHUNK_MB`; smaller GPUs retain the 1 GiB default. Multi-node weight sync was not tested.

## Acknowledgment

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
