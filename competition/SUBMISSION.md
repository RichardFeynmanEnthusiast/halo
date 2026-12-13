# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category: weight-sync
- Reference row: gpt-oss-20b-weight-sync-ep2
- Best-use track: modal
- Team lead: @RichardFeynmanEnthusiast
- Public fork and branch for final code: RichardFeynmanEnthusiast/halo, branch opt/gpt-oss-weight-sync

## What changed

Trainer-side weight sync to vLLM overlaps control-plane setup, P2P EP and FSDP2 gathers, slab staging and multi-stream NCCL broadcasts from Chunk 0 through the tail.

- `_resolve_weight_push_plan` caches a per-model `_WeightPushPlan`. `_HubForwarder` skips snapshot copies on owned tensors (`owned=True`), and `sync_weights_to_client` sets `_live_params_immutable=True` so unsharded unfolded contiguous CUDA weights such as replicated MoE routers and norms skip defensive snapshots too.
- `sync_weights_to_client` starts `begin_open_update()` on a cached `PooledAsyncCall` worker before `reshard_fsdp2_modules`. `_start_engine_update` runs `/server_info` and `/pause` in parallel before `/start_weight_update`, and non-retrying RPCs reuse a dedicated `Retry(total=0)` keep-alive HTTP session.
- Each EP rank runs `interleave_gate_up` locally on its GLU `gate` and `up` weights and biases on `ep_prep_stream` ahead of `collective_side_stream`, gated by 1 entry fence. Over NCCL at `1 < ep_size <= 8` and `expert_tp_size == 1`, `p2p_gather_cat_dict_to_rank` gathers each layer in 1 `dist.batch_isend_irecv` call. On GPUs of at least 120 GiB, `_PersistentModelSyncState` persists `ep_prep_stream`, a 5-slot sender scratch ring, default 3-layer gather-ahead and a 16-slot, 32 GiB Rank-0 `_EPLayerBufferPool` retired by per-wire-buffer CUDA events across syncs.
- `_BatchedDenseGather` issues unfolded 1-D FSDP2 `Shard(0)` dense gathers at `1 < mesh_size <= 8` up front on GPUs of at least 120 GiB. Full dense tensors above 256 MiB (`embed_tokens` and `lm_head`) P2P-gather directly into persistent `[total_rows, ...]` buffers via `gather_dim0_shards_to_rank`. Tensors up to 256 MiB pack and unpack via `torch._foreach_copy_` into a persistent 256-byte-aligned `uint8` arena over 16 GiB windows, or 256 MiB windows below 120 GiB, cut into 4-chunk closed `> 256 MiB` dense prefix slabs with `embed_tokens` in Chunk 0 and `lm_head` in Chunk 1.
- `packed_broadcast` streams 256 MiB wire buffers across 4 alternating CUDA streams on GPUs of at least 120 GiB via `LARGE_DEVICE_PACKED_NUM_BUFFERS`, and 2 streams via `PACKED_NUM_BUFFERS` below 120 GiB. `PackedChunkStager` keeps a persistent 3-slab ring on GPUs of at least 120 GiB, or 2 non-persistent slabs below 120 GiB, and solo groups of at least 64 MiB bypass the slab.
- With `HALO_WEIGHT_SYNC_CHUNK_MB` unset on GPUs of at least 120 GiB, `chunk_budget` uses 12 GiB on Chunk 0 and 10 GiB on steady chunks, with a 4 GiB chunk-unaware floor and 1 GiB below 120 GiB. `UpdateStream` places 1 closed `> 256 MiB` prefix slab on stream 0 and orders solo `> 256 MiB` weights by stream priority so `lm_head` shares stream 0 in Chunk 1. `VLLMWeightSyncClient` pipelines `/update_weights` uniformly from Chunk 0 through the tail with GPU stream-ordered snapshot fences, early chunk `k + 1` dispatch after chunk `k` finishes its first broadcast above 32 MiB, `prev_done_events` multi-stream NCCL fences, 400-query spins, 50 us and 500 us sleeps and `Condition` wakeups.

## Result

The 3-repeat median dropped from 0.8195595145225525 seconds per weight sync on the base commit to 0.31938308477401733 seconds with this change, a 2.56607050778046x speedup, or `+156.60%` and 2.566070x truncated to 6 decimals. Six interleaved launches ran 20 steps on 3 H200 GPUs: 1 vLLM 0.32.0 server GPU and 2 `EP=2` trainer GPUs, at seed and `data_seed` 42 with steps 3 to 20 scored by `rl_metrics.py --sync`. Base repeats measured 0.8146767616271973, 0.8334411084651947 and 0.8195595145225525 seconds per sync, a spread of 0.018764346837997437 seconds or 2.29% at 1.2201676416172973 syncs/s. Change repeats measured 0.3146044760942459, 0.32315410673618317 and 0.31938308477401733 seconds per sync, a spread of 0.008549630641937256 seconds or 2.68% at 3.131036199702185 syncs/s.

First-sync latency `first_sync_s` measured 1.2138615846633911, 1.1448962688446045 and 1.057472825050354 seconds on the base, with a 3-repeat median of 1.1448962688446045 seconds and 1.057472825050354 seconds on median step-sync repeat 3. On the change it measured 0.7815170288085938, 0.9836276769638062 and 0.7462666034698486 seconds, with a 3-repeat median of 0.7815170288085938 seconds and 0.7462666034698486 seconds on median step-sync repeat 3. Fresh-server `test_weight_push_exact.py` on `273a34fc2e96267cce1979509c07fc7042e740e1` for `gpt_oss`, `vllm` and `EP=2` completed in 219.82778811454773 seconds with return code 0.

## Reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --report_to=none --output_dir=/tmp/gpt-oss-20b-weight-sync-ep2
```

Start the reference row's vLLM 0.32.0 server on the third H200 before you launch this command. A single launch finishes inside the manifest's 9-minute ceiling.

## Complete diff from base

Outside `competition/`, the diff from `db5cca3f2f529557a50dc9c76d116469dfbbdb32` to `273a34fc2e96267cce1979509c07fc7042e740e1` changes 26 files with 3976 insertions and 508 deletions:

- Halo package, 16 files: `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/env.py`, `halo/models/moe/expert_layout.py`, `halo/runtime/collectives.py`, `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/chunking.py`, `halo/weight_sync/clients/base.py`, `halo/weight_sync/clients/server_calls.py`, `halo/weight_sync/clients/sglang.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/group.py`, `halo/weight_sync/pool.py`, `halo/weight_sync/staging.py`, `halo/weight_sync/transport/bounded_waits.py`, `halo/weight_sync/transport/packed_broadcast.py` and `halo/weight_sync/update_stream.py`.
- Tests, 7 files: `tests/common/goldens/weight_sync_transcript.json`, `tests/cpu/weight_sync/test_bounded_waits.py`, `tests/cpu/weight_sync/test_param_buffer.py`, `tests/cpu/weight_sync/test_pipelined_slab_sync.py`, `tests/cpu/weight_sync/test_protocol.py`, `tests/cpu/weight_sync/test_restarted_engine.py` and `tests/gpu/kernels/test_weight_sync_stream_safety.py`.
- Documentation, 3 files: `agent-docs/infrastructure/rollout-servers.md`, `agent-docs/reference/configuration-reference.md` and `agent-docs/reference/scale-and-limitations.md`.
- Submission records and evidence: `competition/submission.yaml`, `competition/SUBMISSION.md` and `competition/artifacts/gpt-oss-20b-weight-sync-ep2/summary.json`.

## Builds on

Nothing.

## Limits

The vLLM 0.32.0 server image is unchanged. Chunk 0 completes snapshots before joining `open_weight_update` so a failed open remains replayable before weights reach the server, and single-chunk pushes stay synchronous on `/update_weights`. Folded, sharded or non-contiguous dense parameters, direct `gather_and_send_weights` calls without `_live_params_immutable` and non-owning views retain defensive snapshots. Multi-node weight sync was not tested.

Layouts outside `1 < ep_size <= 8` with `expert_tp_size == 1`, or outside unfolded 1-D FSDP2 `Shard(0)` at `1 < mesh_size <= 8` without combined export conversions and PEFT folds, fall back to the standard gather paths. Co-load groups, export conversions or non-vLLM backends keep original tensor order. GPUs below 120 GiB keep 1 GiB chunks, 2 packed wire buffers, 2 non-persistent slabs and gather-ahead 1 unless you set `HALO_WEIGHT_SYNC_CHUNK_MB` or `HALO_WEIGHT_SYNC_GATHER_AHEAD`.

## Acknowledgment

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
