# Mistral Small 4 tokenization

Track `opt-mistral` · Reference row `mistral-small-4-tokenization-cpu16`

Team lead: @RichardFeynmanEnthusiast

## Result

The clean commit `57ca7d50` raised median throughput from **3,476,515.9 to 5,123,846.3 text-tokens/s (1.474×, +47.4%)** on 16 pinned CPUs. The reference run took three timed repeats per side and passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`. A separate parity check matched both `input_ids` and `attention_mask` bit for bit, in source order, across all 100,000 FineWeb-Edu rows and 104,641,091 tokens.

## What changed

- Halo divides the text by byte length and starts single-threaded Rust-tokenizer workers with `posix_spawn`. Each reads a shared Tekken snapshot and writes an Arrow IPC stream to `/dev/shm` when space permits. The parent memory-maps the streams in input order.
- Each worker skips invalid or empty rows inline, applies the same EOS and truncation rules, and builds attention masks from Arrow offsets. This removes the separate filter pass.
- Offline preparation reads a single local Parquet file directly into Arrow and avoids an intermediate cache write.
- Scratch maps skip persistent cache key generation. For persistent maps, a weak per-tokenizer memo reuses the parsed content signature when the serialized backend matches.

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

The row pins `mistralai/Mistral-Small-4-119B-2603` at `a11f36bebf709121056b1dbcc943d1c6afbe494d` and uses `HuggingFaceFW/fineweb-edu`, subset `sample-10BT`, at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. The worker path covers offline raw text with the standard Hugging Face fast tokenizer call. The streams use the system temporary directory when shared memory is insufficient.

## Platforms used

Modal ran the CPU-only comparison in the public Halo image.

## Files changed from base

- Tokenization: `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/text_tokenizer_worker.py`, `halo/data/preprocessed/text_tokenization.py`, `halo/data/preprocessed/tokenization.py`.
- Loading: `halo/data/sources/loading.py`, `halo/data/preprocessed/prepare_dataset_tool.py`.
- Cache keys: `halo/data/pipeline/coordinated_map.py`, `halo/data/pipeline/map_cache_key.py`.
- Tests: `tests/cpu/data/test_batched_text_tokenization.py`, `tests/cpu/data/test_cache_file_naming.py`, `tests/cpu/data/test_local_data_file_sources.py`, `tests/cpu/data/test_map_callable_pickling.py`.
- Documentation: `agent-docs/data/dataset-preparation.md`, `competition/SUBMISSION.md`, `competition/submission.yaml`.
- Evidence: `competition/artifacts/mistral-small-4-tokenization-cpu16/result.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16/compare_run.log`.

## Acknowledgment

@RichardFeynmanEnthusiast accepted the rules on 2026-12-04.
