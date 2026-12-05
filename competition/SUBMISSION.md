# Mistral Small 4 tokenization

Track `opt-mistral` · Reference row `mistral-small-4-tokenization-cpu16`

Team lead: @RichardFeynmanEnthusiast

Public fork submission branch: `opt/mistral-tokenization`

## Result

Clean commit `912b0a8c` raised median throughput from **3,660,445.8 to 8,961,073.2 text-tokens/s (2.448×, +144.8%)**
on 16 pinned CPUs. All three timed repeats per side passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`.
Token IDs and attention masks matched the base bit for bit across all 100,000 FineWeb-Edu rows and 104,641,091 tokens.

## What changed

- `load_tokenizer` reads local tokenizer settings first and memoizes the full Hugging Face tokenizer by absolute
  checkpoint path, trust setting, and overrides. Chat and VLM processing use the Hugging Face tokenizer class.
- The Parquet footer supplies row count and column names. A background thread reads `columns=[text_field]` while
  the parent loads `Tokenizer.from_file` once. The parent joins the reader before `os.fork()`, so workers inherit
  the tokenizer copy-on-write and decode text from raw Arrow `memoryview`s.
- Single-threaded workers pull 64-row batches from a lock-free `os.pipe()` queue and write offsets and token IDs
  into `MAP_SHARED` arenas. They preserve row filtering, truncation and EOS behavior. The parent restores source
  order and builds zero-copy Arrow `ListArray` masks from the same offsets and one shared buffer of ones.
- Scratch maps skip persistent cache keys. Persistent maps reuse a tokenizer signature when its backend matches.

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

The row pins `mistralai/Mistral-Small-4-119B-2603` at `a11f36bebf709121056b1dbcc943d1c6afbe494d` and
`HuggingFaceFW/fineweb-edu`, subset `sample-10BT`, at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
The fork path requires unsplit local Parquet, a compatible local Hugging Face fast tokenizer and a Linux parent
with one Python thread and uninitialized CUDA. Arena overflow spills to temporary files. Eligible fast tokenizers
still use `posix_spawn` and Arrow streams when forking is unavailable.

## Platforms used

Modal ran the CPU-only comparison in the public Halo image.

## Files changed from base

- Tokenization: `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/text_tokenizer_worker.py`, `halo/data/preprocessed/text_tokenization.py`, `halo/data/preprocessed/tokenization.py`.
- Loading: `halo/data/sources/loading.py`, `halo/data/sources/local_parquet.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/preprocessed/local_tokenizer.py`.
- Cache keys: `halo/data/pipeline/coordinated_map.py`, `halo/data/pipeline/map_cache_key.py`.
- Tests: `tests/cpu/data/test_batched_text_tokenization.py`, `tests/cpu/data/test_cache_file_naming.py`, `tests/cpu/data/test_local_data_file_sources.py`, `tests/cpu/data/test_local_parquet_preparation.py`, `tests/cpu/data/test_local_text_tokenization.py`, `tests/cpu/data/test_map_callable_pickling.py`.
- Documentation: `agent-docs/data/dataset-preparation.md`, `competition/SUBMISSION.md`, `competition/submission.yaml`.
- Evidence: `competition/artifacts/mistral-small-4-tokenization-cpu16/result.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16/compare_run.log`.

## Acknowledgment

@RichardFeynmanEnthusiast accepted the rules on 2026-12-04.
