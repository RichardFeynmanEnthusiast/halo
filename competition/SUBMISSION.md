# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @RichardFeynmanEnthusiast
- Branch of the public fork that holds the final code: opt/nemotron-data-processing

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Single-process raw-text preparation in `halo/data/preprocessed/` and `halo/data/pipeline/` ran three Hugging Face `datasets` multiprocessing passes for tokenization, filtering, and Best-Fit-Decreasing packing. Each pass rewrote intermediate Arrow caches to disk and allocated unused attention masks. We memory-map single local Parquet inputs in `halo/data/preprocessed/prepare_dataset_tool.py` and filter empty and null strings in Arrow in `halo/data/preprocessed/tokenization.py`. Before filtering finishes, `halo/data/pipeline/coordinated_map.py` pre-spawns `posix_spawn` workers (`halo/data/pipeline/text_window_worker.py`) that import only `numpy`, `pyarrow`, and `tokenizers`, skipping `halo.__init__` and `torch`. Workers memory-map one shared Arrow IPC input table, batch-encode windows with Rust `encode_batch_fast` under single-thread Rayon, and pack in memory in Longest-Processing-Time-First byte order. The parent reassembles shards in original window order so every output row and `seq_lengths` entry matches the base commit bit for bit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Throughput rose from 5920.7 to 9495.8 rows/s (gain 1.6038, +60.38%) over `base_commit` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. We measured `nemotron-3.5-lightning-data-processing-cpu16` for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` on `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on 1 `RTX 6000 PRO` Modal container with 16 map workers on CPUs 0-15. The run used one warm-up launch and 3 interleaved cold repeats per side; median launch-to-exit dropped from 30.5 s to 24.3 s (saving 6.4 s clocked and 6.2 s total), passing `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.

- `whole sample`: 5920.7 rows/s baseline, 9495.8 rows/s with this change.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Run on 1 `RTX 6000 PRO` node (with at least 16 CPU cores); from an empty scratch root and Hugging Face cache it finishes in about 3 minutes.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

Nothing.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

The standalone Arrow IPC worker and fused in-memory packing path activates for single-process offline preparation (`scratch_dataset_maps`) in `mode='text'` with fast Rust tokenizers. Chat-templated SFT, VLM preparation, slow Python-only tokenizers, and multi-rank runtime dataset maps continue to use Halo's cached `datasets` map and `coordinated_pack` paths.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
