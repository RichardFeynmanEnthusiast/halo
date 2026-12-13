# Mistral Small 4 tokenization

Track `opt-mistral` · Category `tokenization` · Reference row `mistral-small-4-tokenization-cpu16` · Best-use track `modal`

Team lead: @RichardFeynmanEnthusiast

Public fork submission branch: `RichardFeynmanEnthusiast/halo`, branch `opt/mistral-tokenization`

## Result

Clean commit `640074e3` raised median throughput from 3,603,223.4 to 50,475,055.7 text-tokens/s (14.008×, +1,300.8%)
on 16 pinned CPUs, 0 through 15, in the public Halo 1.3.0 image. Median time inside the clock fell from 29.041 s to
2.073 s, and median wall time from launch to exit fell from 55.9 s to 28.7 s. Median total CPU time fell from 321.72 s
to 9.37 s, a 34.3× reduction. All 3 interleaved timed repeats per side passed `inputs`, `batch_digests`,
`cold_launches` and `whole_launch`, with bit-for-bit identical token IDs and attention masks across all 100,000
FineWeb-Edu rows and 104,641,091 tokens.

## What changed and why

Single-node raw-text tokenization on 16 cores was bottlenecked by eager Hugging Face tokenizer instantiation,
single-threaded Snappy and dictionary Parquet decoding before `os.fork()`, duplicate Rust `tokenizer.json` parses, and
Python integer list construction.

- `load_tokenizer` returns a lazy `LocalTokenizer` that reads `tokenizer_config.json` first and memoizes the full
  Hugging Face tokenizer by checkpoint path, trust setting and token overrides, so chat and VLM paths keep the exact
  Hugging Face class while raw-text tokenization avoids loading it inside the clock.
- `LocalParquetDataset` reads only the Parquet footer up front. On non-null Snappy or uncompressed UTF-8 columns,
  `scan_parquet_text_pages` memory-maps the file read-only and walks Thrift Compact Protocol page headers in about 1 ms
  without calling `pyarrow.parquet.read_table` or starting PyArrow's IO thread pool before `os.fork()`. On the
  100,000-row sample it indexes 1 dictionary page and 98 data pages, and it splits pages above 2,048 rows into 512-row
  slices.
- `inspect_raw_tokenizer_header` parses the first 512 KiB of `tokenizer.json` to verify all added tokens and resolve the
  EOS ID without reading the vocabulary or merge table, then loads `gigatoken` 0.9.0 directly once. `Tokenizer.from_file`
  stays off the fast path and runs only as a fallback.
- Sixteen forked single-threaded workers inherit the encoder copy-on-write, pull 4-byte slice IDs from a non-blocking
  `os.pipe()`, decompress Snappy and `RLE_DICTIONARY` or `PLAIN` pages in parallel, and write vectorized NumPy `int32`
  offsets and token IDs without Python integer objects into disjoint slices of one demand-paged `MAP_SHARED` arena.
  The parent assembles zero-copy Arrow `ListArray` chunks in source order and builds `attention_mask` from the same
  offsets and one shared `int8` ones buffer.
- Scratch maps skip persistent cache keys, and persistent maps reuse a tokenizer content signature.

## Reproduction

Run the reference measurement from a clean checkout inside the public Halo 1.3.0 image:

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

You can run the full interleaved comparison against `base_commit` with `compare.py run` on the same row. One cold `compare.py measure` run finishes in under 3 minutes from an empty scratch root and Hugging Face cache (28.7 s median head launch, 55.9 s median base launch and 470.2 s across all 8 launches in `result.json`), and `run.hardware` is left empty because this CPU-only row ran on a Modal 16-CPU worker with no GPU attached. The row pins `mistralai/Mistral-Small-4-119B-2603` at `a11f36bebf709121056b1dbcc943d1c6afbe494d` and `HuggingFaceFW/fineweb-edu` (`sample-10BT`) at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.

## Scope, reuse and platforms

The page-streaming fork path covers offline raw text (`--mode text`, `--tokenizer_backend hf`) on Linux with unsplit
local Parquet input, one Python thread, uninitialized CUDA and multiple workers. Splits under 2,000 rows run
in-process, columns with nulls or other encodings fall back to a single-column Arrow read, non-ByteLevel tokenizers
verify or encode with `tokenizers`, non-fork environments use `posix_spawn` Arrow stream workers, and arena overflow
spills to temporary files. Halo uses `gigatoken` 0.9.0 already installed in the public Halo 1.3.0 image and reuses no
external code, so `builds_on` is empty. Modal CPU workers ran the container benchmarks.

## Files changed from base

- Tokenization and Parquet pages: `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/text_tokenizer_worker.py`, `halo/data/preprocessed/parquet_pages.py`, `halo/data/preprocessed/text_tokenization.py`, `halo/data/preprocessed/tokenization.py`.
- Loading and tokenizer metadata: `halo/data/sources/loading.py`, `halo/data/sources/local_parquet.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/preprocessed/local_tokenizer.py`.
- Cache keys: `halo/data/pipeline/coordinated_map.py`, `halo/data/pipeline/map_cache_key.py`.
- Tests: `tests/cpu/data/test_batched_text_tokenization.py`, `tests/cpu/data/test_cache_file_naming.py`, `tests/cpu/data/test_local_data_file_sources.py`, `tests/cpu/data/test_local_parquet_preparation.py`, `tests/cpu/data/test_local_text_tokenization.py`, `tests/cpu/data/test_map_callable_pickling.py`, `tests/cpu/data/test_parquet_pages.py`, `tests/cpu/data/test_preprocess_terminator_resolution.py`, `tests/cpu/data/test_preprocessed_chat_template.py`.
- Documentation and submission: `agent-docs/data/dataset-preparation.md`, `competition/SUBMISSION.md`, `competition/submission.yaml`.
- Evidence: `competition/artifacts/mistral-small-4-tokenization-cpu16/result.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16/compare_run.log`.

## Acknowledgment

@RichardFeynmanEnthusiast accepted the rules on 2026-12-04.
