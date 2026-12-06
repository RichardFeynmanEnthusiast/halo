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

Trainer-side weight sync to vLLM removes extra tensor copies, host waits, per-tensor collectives and serial HTTP round trips across gather, chunk staging and broadcast.

- `_resolve_weight_push_plan` caches a per-model `_WeightPushPlan` so each sync reuses module names, dense parameter lists, EP prefix depths and export transforms. `_HubForwarder` marks freshly materialized tensors that own their storage (`owned=True`) so `update_named_param` skips a second snapshot copy.
- Each EP rank runs `interleave_gate_up` locally on its GLU `gate` and `up` projections before the cross-rank gather. Over NCCL (`1 < ep_size <= 8`, `expert_tp_size == 1`), `p2p_gather_cat_dict_to_rank` gathers a layer's expert tensors to the forwarding rank in 1 `dist.batch_isend_irecv` call in place of per-tensor ring gathers, and `_send_ep_expert_weights` gates `collective_side_stream` with 1 entry fence. On sync GPUs with at least 120 GiB, default gather-ahead rises from 1 to 3 layers and rank 0 reuses destination buffers from a 10-slot event-gated pool.
- `_BatchedDenseGather` packs 1-D FSDP2 `Shard(0)` dense DTensors (`1 < mesh_size <= 8`) into 16-byte-aligned flat windows, up to 256 MiB below 120 GiB and 1 window up to 16 GiB on GPUs of at least 120 GiB. Both ranks queue the P2P transfer on `collective_side_stream` once all EP layer gathers are issued, so dense transfers overlap the final EP broadcasts.
- `packed_broadcast` shrinks wire buffers from 1 GiB to 256 MiB across 2 alternating CUDA streams and enqueues non-blocking `broadcast_packed` ops that return per-stream CUDA events. `PackedChunkStager` packs multi-tensor wire groups into 2 reusable device slabs ordered by CUDA stream and event waits; single-tensor groups of at least 64 MiB bypass the slab, and `UpdateStream` sorts contiguous tensors above 256 MiB to the front of each vLLM chunk when `not _co_load_groups`. Event and RPC waits spin for 400 queries before 50 us and 500 us sleeps, with sub-millisecond `Condition` wakeups on `AsyncCall`.
- With `HALO_WEIGHT_SYNC_CHUNK_MB` unset on sync GPUs of at least 120 GiB, `chunk_budget` uses a 1.5 GiB fast-start budget on chunk 0 and 6 GiB on steady chunks, with a 4 GiB chunk-unaware floor and 1 GiB below 120 GiB. `gather_and_send_weights` starts server quiesce early via async `begin_open_update()`, `WeightSyncClientBase` sends non-retrying RPCs over a separate `Retry(total=0)` keep-alive session, and `VLLMWeightSyncClient` pipelines `/update_weights` declarations 1 chunk ahead with early next-chunk dispatch once a chunk's first broadcast above 256 MiB completes.

## Result

The 3-repeat median dropped from 0.784066 seconds per weight sync on the base commit to 0.380600 seconds with this change, a 2.060079x speedup or `+106.00%` at unrounded ratio 2.060079331666747. Six interleaved launches ran 20 steps on 3 H200 GPUs: 1 vLLM 0.32.0 server GPU and 2 `EP=2` trainer GPUs, with seed and `data_seed` 42 and steps 3 to 20 scored by `rl_metrics.py --sync`. Base repeats measured 0.786813, 0.784066 and 0.783013 seconds per sync, a spread of 0.003800 seconds or 0.48%. Change repeats measured 0.377694, 0.380600 and 0.387791 seconds per sync, a spread of 0.010097 seconds or 2.65%.

First-sync latency `first_sync_s` measured 1.433835, 1.317980 and 1.215175 seconds on the base, with a 3-repeat median of 1.317980 seconds. On the change it measured 0.791503, 0.782000 and 0.820336 seconds, with a 3-repeat median of 0.791503 seconds and 0.782000 seconds on median step-sync repeat 2. Fresh-server `test_weight_push_exact.py` on `79f4e431a18df00f29543eaa8cc7d164840296d9` for `gpt_oss`, `vllm` and `EP=2` passed with return code 0 in 184.04 seconds.

## Reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --report_to=none --output_dir=/tmp/gpt-oss-20b-weight-sync-ep2
```

Start the reference row's vLLM 0.32.0 server on the third H200 before you launch this command. A single launch finishes inside the manifest's 9-minute ceiling.

## Complete diff from base

Outside `competition/`, the diff from `db5cca3f2f529557a50dc9c76d116469dfbbdb32` to `79f4e431a18df00f29543eaa8cc7d164840296d9` changes 24 files with 2269 insertions and 436 deletions:

- Halo package, 15 files: `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/env.py`, `halo/models/moe/expert_layout.py`, `halo/runtime/collectives.py`, `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/chunking.py`, `halo/weight_sync/clients/base.py`, `halo/weight_sync/clients/server_calls.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/group.py`, `halo/weight_sync/pool.py`, `halo/weight_sync/staging.py`, `halo/weight_sync/transport/bounded_waits.py`, `halo/weight_sync/transport/packed_broadcast.py` and `halo/weight_sync/update_stream.py`.
- Tests, 6 files: `tests/common/goldens/weight_sync_transcript.json`, `tests/cpu/weight_sync/test_bounded_waits.py`, `tests/cpu/weight_sync/test_param_buffer.py`, `tests/cpu/weight_sync/test_pipelined_slab_sync.py`, `tests/cpu/weight_sync/test_protocol.py` and `tests/gpu/kernels/test_weight_sync_stream_safety.py`.
- Documentation, 3 files: `agent-docs/infrastructure/rollout-servers.md`, `agent-docs/reference/configuration-reference.md` and `agent-docs/reference/scale-and-limitations.md`.
- Submission records and evidence: `competition/submission.yaml`, `competition/SUBMISSION.md` and `competition/artifacts/gpt-oss-20b-weight-sync-ep2/summary.json`.

## Builds on

Nothing.

## Limits

The vLLM 0.32.0 server image is unchanged. Chunk 0 completes snapshots before joining `open_weight_update` and stays synchronous on `/update_weights` so a failed open remains replayable before weights reach the server. Live dense parameters and slices into multi-expert 3D banks retain defensive snapshots. Multi-node weight sync was not tested.

Layouts outside `1 < ep_size <= 8` with `expert_tp_size == 1`, or outside 1-D FSDP2 `Shard(0)` at `1 < mesh_size <= 8` without combined export conversions and PEFT folds, fall back to the standard gather paths. Co-load groups or non-vLLM backends keep original tensor order within each chunk, and GPUs below 120 GiB keep 1 GiB chunks and gather-ahead 1 unless you set `HALO_WEIGHT_SYNC_CHUNK_MB` or `HALO_WEIGHT_SYNC_GATHER_AHEAD`.

## Acknowledgment

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
