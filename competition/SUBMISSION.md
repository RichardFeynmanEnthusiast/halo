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

Single-process raw-text preparation in `halo/data/preprocessed/` and `halo/data/pipeline/` read the whole Parquet input up front and rewrote intermediate Arrow caches across three `datasets` multiprocessing passes. We keep single-file local Parquet inputs footer-lazy in `halo/data/sources/local_parquet.py` and `halo/data/preprocessed/prepare_dataset_tool.py`. `halo/data/preprocessed/local_tokenizer.py` reads local tokenizer headers lazily, and single-process CPU runs skip CUDA probes. `halo/data/preprocessed/parquet_pages.py` indexes Snappy and uncompressed UTF-8 Parquet pages in parallel with `gigatoken` setup in `halo/data/preprocessed/packed_text_bake.py`, stopping any idle `tqdm` monitor thread before `os.fork`. Forked workers decode memory-mapped Parquet slices, batch-encode text with `gigatoken`, pack with Best-Fit-Decreasing, and write `int32` `input_ids` and `seq_lengths` into parallel Arrow IPC stream files or a `MAP_SHARED` arena. Other raw-text inputs use pre-spawned `posix_spawn` workers in `halo/data/pipeline/text_window_worker.py` and `halo/data/pipeline/coordinated_map.py`, keeping every output row bit-for-bit identical to `base_commit`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Throughput rose from 4806.8 to 58582.3 rows/s (gain 12.1875, +1118.75%) over `base_commit` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. We measured `nemotron-3.5-lightning-data-processing-cpu16` for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` on `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on 1 `RTX 6000 PRO` Modal container with 16 map workers on CPUs 0-15. Across one warm-up and 3 interleaved cold repeats per side, median launch-to-exit dropped from 35.5 s to 16.2 s (saving 19.1 s clocked and 19.3 s total, at 0.73 vs 0.28 CPU-s/CPU/s), passing `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.

- `whole sample`: 4806.8 rows/s baseline, 58582.3 rows/s with this change.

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

Direct Parquet page streaming, forked `gigatoken`, and parallel Arrow IPC output run during single-process offline preparation (`scratch_dataset_maps`) in `mode='text'` on single-file local Parquet inputs with Snappy or uncompressed non-null UTF-8 pages and compatible fast tokenizers. Other raw-text inputs use the pre-spawned `posix_spawn` Arrow IPC workers, while chat SFT, VLM preparation, slow Python tokenizers, and multi-rank runtime maps keep Halo's cached `datasets` map and `coordinated_pack` paths.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RichardFeynmanEnthusiast, 2026-12-01
