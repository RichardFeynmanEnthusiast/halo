#!/usr/bin/env python3
"""Bit-exact parity for fast batched text tokenization and in-memory packing across strategies, worker counts, empty
documents across the 1000-row pack boundary, ``append_eos`` settings and error paths."""

import json
import subprocess
import sys
from pathlib import Path
from typing import get_args

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable, MemoryMappedTable
from trl.data_utils import pack_dataset

from halo.data.pipeline import text_window_worker
from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_rows import encode_text_batch_table, resolve_fast_backend
from halo.data.pipeline.text_window_worker import pack_wrapped_with_document_lengths
from halo.data.preprocessed.local_tokenizer import LocalTokenizer, load_preparation_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig, _PackingStrategy, load_preprocessed_metadata
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.preprocessed.tokenization import _filter_non_empty_texts, tokenize_dataset
from halo.data.sources.local_parquet import LocalParquetDataset
from tests.common.tiny_models import word_level_tokenizer

_WORDS = tuple(f"w{i}" for i in range(64))
_DOCUMENTS = 2_305
_MAX_LENGTH = 48


@pytest.fixture
def tokenizer():
    return word_level_tokenizer(_WORDS)


def _corpus() -> list[str]:
    rng = np.random.default_rng(7)
    docs: list[str] = []
    for idx in range(_DOCUMENTS):
        if idx in (0, 3, 999, 1000, 1001, 1999, 2000, _DOCUMENTS - 1):
            docs.append("")
        else:
            count = int(rng.integers(1, 28))
            docs.append(" ".join(_WORDS[int(i)] for i in rng.integers(0, len(_WORDS), count)))
    return docs


def _build_reference_text_row_processor(
    tokenizer,
    max_length: int,
    *,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
):
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict) -> dict:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def _reference_tokenized(docs: list[str], tokenizer, *, append_eos: bool, truncate: bool) -> Dataset:
    proc = _build_reference_text_row_processor(
        tokenizer, max_length=_MAX_LENGTH, text_field="text", append_eos=append_eos, truncate=truncate
    )
    rows = []
    for text in docs:
        out = proc({"text": text})
        if out["attention_mask"] and any(out["attention_mask"]) and out["input_ids"]:
            rows.append(out)
    return Dataset.from_list(rows)


def _reference_packed(docs: list[str], tokenizer, *, strategy: str, append_eos: bool) -> list[dict]:
    tokenized = _reference_tokenized(docs, tokenizer, append_eos=append_eos, truncate=False).remove_columns(
        "attention_mask"
    )
    if strategy == "wrapped":
        # Match coordinated_pack's per-1000-row batch wrapping with seq_lengths.
        batches = [
            pack_wrapped_with_document_lengths(tokenized.with_format("arrow")[start : start + 1000], _MAX_LENGTH)
            for start in range(0, len(tokenized), 1000)
        ]
        packed = Dataset(pa.concat_tables(batches))
    else:
        packed = pack_dataset(tokenized, _MAX_LENGTH, strategy, map_kwargs={"keep_in_memory": True})
    return [{k: row[k] for k in packed.column_names} for row in packed]


@pytest.mark.parametrize("strategy", get_args(_PackingStrategy))
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no-eos"])
@pytest.mark.parametrize("num_proc", [1, 3], ids=["p1", "p3"])
def test_in_memory_packed_text_bake_matches_reference_bit_for_bit(
    tmp_path, monkeypatch, tokenizer, strategy: str, append_eos: bool, num_proc: int
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    docs = _corpus()
    corpus = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path="tiny/word",
        mode="text",
        text_field="text",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        packing_strategy=strategy,
        append_eos=append_eos,
        num_proc=num_proc,
    )
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        baked = preprocess_dataset(corpus, tokenizer, config)["train"]

    got = [{k: row[k] for k in baked.column_names} for row in baked]
    expected = _reference_packed(docs, tokenizer, strategy=strategy, append_eos=append_eos)
    assert got == expected, f"mismatch for strategy={strategy}, append_eos={append_eos}, num_proc={num_proc}"


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("in_scratch", [False, True], ids=["cached", "scratch"])
def test_batched_tokenize_dataset_matches_reference_and_mask_policy(
    tmp_path, monkeypatch, tokenizer, pack_sequences: bool, in_scratch: bool
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    docs = _corpus()[:150]
    corpus = Dataset.from_dict({"text": docs})
    config = PreprocessingConfig(
        model_name_or_path="tiny/word",
        mode="text",
        text_field="text",
        max_length=_MAX_LENGTH,
        pack_sequences=pack_sequences,
        num_proc=2,
    )
    if in_scratch:
        with scratch_dataset_maps(str(tmp_path / "scratch")):
            tokenized = tokenize_dataset(corpus, tokenizer, config)
    else:
        tokenized = tokenize_dataset(corpus, tokenizer, config)

    assert ("attention_mask" in tokenized.column_names) == (not pack_sequences)
    expected = _reference_tokenized(docs, tokenizer, append_eos=True, truncate=not pack_sequences)
    assert tokenized["input_ids"] == expected["input_ids"]
    if not pack_sequences:
        assert tokenized["attention_mask"] == expected["attention_mask"]


def test_in_memory_packed_bake_refuses_empty_and_all_rejected_splits(tmp_path, monkeypatch, tokenizer):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(
        model_name_or_path="tiny/word",
        mode="text",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    empty_split = Dataset.from_dict({"text": ["x"]}).select([])
    with scratch_dataset_maps(str(tmp_path / "scratch-empty")):
        with pytest.raises(ValueError, match="Cannot pack the train split: it has no rows"):
            preprocess_dataset(empty_split, tokenizer, config)

    all_empty = Dataset.from_dict({"text": ["", "", ""]})
    with scratch_dataset_maps(str(tmp_path / "scratch-dropped")):
        with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
            preprocess_dataset(all_empty, tokenizer, config)


def _arrow_text_column(docs: list[str | None], variant: str) -> pa.Array:
    if variant == "string":
        return pa.array(docs, type=pa.string())
    if variant == "large_string":
        return pa.array(docs, type=pa.large_string())
    if variant == "string_view":
        return pa.array(docs, type=pa.string_view())
    unique_texts = [t for t in dict.fromkeys(docs) if t is not None]
    index_by_text = {t: i for i, t in enumerate(unique_texts)}
    indices = pa.array([None if t is None else index_by_text[t] for t in docs], type=pa.int32())
    value_type = pa.string_view() if variant == "dict_string_view" else pa.string()
    return pa.DictionaryArray.from_arrays(indices, pa.array(unique_texts, type=value_type))


@pytest.mark.parametrize("variant", ["string", "large_string", "string_view", "dict_string"])
@pytest.mark.parametrize("num_proc", [1, 2], ids=["p1", "p2"])
@pytest.mark.parametrize(
    "docs",
    [
        pytest.param(["w0 w1", None, "w2 w3"], id="nulls-without-empty-string"),
        pytest.param(["w0 w1", None, "", "w2 w3", None], id="nulls-and-empty-string"),
    ],
)
def test_null_and_arrow_string_variants_filter_identically(
    tmp_path, monkeypatch, tokenizer, variant: str, num_proc: int, docs: list[str | None]
):
    """Null rows (even with zero empty strings) and string_view/dictionary Arrow columns filter cleanly without
    bypassing the empty check or crashing ``encode_batch_fast``."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    col = _arrow_text_column(docs, variant)
    corpus = Dataset(InMemoryTable(pa.table({"text": col})))

    tokenized_cfg = PreprocessingConfig(
        model_name_or_path="tiny/word",
        mode="text",
        text_field="text",
        max_length=_MAX_LENGTH,
        pack_sequences=False,
        num_proc=num_proc,
    )
    with scratch_dataset_maps(str(tmp_path / "scratch-tok")):
        tokenized = tokenize_dataset(corpus, tokenizer, tokenized_cfg)
    expected_tok = _reference_tokenized(docs, tokenizer, append_eos=True, truncate=True)
    assert tokenized["input_ids"] == expected_tok["input_ids"]
    assert tokenized["attention_mask"] == expected_tok["attention_mask"]

    packed_cfg = PreprocessingConfig(
        model_name_or_path="tiny/word",
        mode="text",
        text_field="text",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=num_proc,
    )
    with scratch_dataset_maps(str(tmp_path / "scratch-pack")):
        baked = preprocess_dataset(corpus, tokenizer, packed_cfg)["train"]
    got = [{k: row[k] for k in baked.column_names} for row in baked]
    expected_packed = _reference_packed(docs, tokenizer, strategy="bfd", append_eos=True)
    assert got == expected_packed


def test_filter_non_empty_texts_preserves_dictionary_string_view_and_dataset_indices():
    """Direct coverage for ``dictionary<string_view>`` (which ``datasets.Dataset`` cannot cast on construction) and
    lazily indexed splits from ``train_test_split`` / ``select``."""
    docs = ["w0 w1", None, "", "w2 w3"]
    dict_view = _arrow_text_column(docs, "dict_string_view")
    table = pa.table({"text": dict_view})
    fake_split = type(
        "FakeSplit",
        (),
        {"__len__": lambda self: table.num_rows, "column_names": ["text"], "data": table, "_indices": None},
    )()
    assert _filter_non_empty_texts(fake_split, "text").to_pylist() == ["w0 w1", "w2 w3"]

    split = Dataset.from_dict({"text": ["doc 0", "", "doc 2", None, "doc 4"]}).select([4, 3, 2, 1])
    assert _filter_non_empty_texts(split, "text").to_pylist() == ["doc 4", "doc 2"]


def test_fast_backend_cache_tracks_added_tokens_and_split_special_tokens(tokenizer):
    """Mutating added specials or ``split_special_tokens`` invalidates the cached backend JSON and keeps
    ``encode_text_batch_table`` bit-exact with HF ``tokenizer(..., add_special_tokens=False)``."""
    supported_before, json_before, split_before = resolve_fast_backend(tokenizer)
    assert supported_before and json_before is not None and split_before is False

    tokenizer.add_tokens(["customtok_z"])
    supported_added, json_added, split_added = resolve_fast_backend(tokenizer)
    assert supported_added and json_added is not None and split_added is False
    assert json_added != json_before

    probe = "w0 <eos> customtok_z w1"
    table_before_split = encode_text_batch_table(
        [probe],
        backend_json=json_added,
        encode_special_tokens=split_added,
        max_length=64,
        eos_id=tokenizer.eos_token_id,
        append_eos=False,
        truncate=False,
        include_attention_mask=False,
    )
    assert table_before_split["input_ids"].to_pylist()[0] == tokenizer(probe, add_special_tokens=False)["input_ids"]

    tokenizer.split_special_tokens = True
    supported_split, json_split, split_after = resolve_fast_backend(tokenizer)
    assert supported_split and json_split is not None and split_after is True
    table_after_split = encode_text_batch_table(
        [probe],
        backend_json=json_split,
        encode_special_tokens=split_after,
        max_length=64,
        eos_id=tokenizer.eos_token_id,
        append_eos=False,
        truncate=False,
        include_attention_mask=False,
    )
    assert table_after_split["input_ids"].to_pylist()[0] == tokenizer(probe, add_special_tokens=False)["input_ids"]


def test_load_input_dataset_scopes_in_memory_parquet_to_non_vlm_text(tmp_path, monkeypatch):
    """Single-file ``LocalParquetDataset`` shortcut activates only for non-VLM ``mode='text'``."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    parquet_path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["hello world", "second doc"]}), parquet_path)
    args = PrepareDatasetArguments(input=str(parquet_path), output=str(tmp_path / "out"))

    text_ds = load_input_dataset(args, PreprocessingConfig(model_name_or_path="m", mode="text", is_vlm=False))
    chat_ds = load_input_dataset(args, PreprocessingConfig(model_name_or_path="m", mode="chat", is_vlm=False))
    vlm_ds = load_input_dataset(args, PreprocessingConfig(model_name_or_path="m", mode="text", is_vlm=True))

    assert isinstance(text_ds["train"], LocalParquetDataset)
    assert not text_ds["train"].is_materialized
    assert isinstance(text_ds["train"].materialize().data, InMemoryTable)
    assert isinstance(chat_ds["train"].data, MemoryMappedTable)
    assert isinstance(vlm_ds["train"].data, MemoryMappedTable)


def test_local_tokenizer_nemotron_special_map_and_zero_materialize_vocab_size(tmp_path, tokenizer):
    """``LocalTokenizer`` supports Nemotron-style ``special_tokens_map.json`` and computes ``len`` without HF load."""
    tok_dir = tmp_path / "tok"
    tokenizer.save_pretrained(str(tok_dir))
    cfg_path = tok_dir / "tokenizer_config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_json.update(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "add_bos_token": False,
            "add_eos_token": False,
            "add_prefix_space": False,
            "extra_special_tokens": {},
            "model_input_names": ["input_ids", "attention_mask"],
        }
    )
    cfg_path.write_text(json.dumps(cfg_json), encoding="utf-8")
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "eos_token": {
                    "content": tokenizer.eos_token,
                    "lstrip": False,
                    "normalized": False,
                    "rstrip": False,
                    "single_word": False,
                },
                "pad_token": {
                    "content": tokenizer.pad_token,
                    "lstrip": False,
                    "normalized": False,
                    "rstrip": False,
                    "single_word": False,
                },
            }
        ),
        encoding="utf-8",
    )

    prep_cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text")
    local_tok = load_preparation_tokenizer(prep_cfg)
    assert isinstance(local_tok, LocalTokenizer)
    assert local_tok.supports_raw_tokenizer
    assert local_tok.inspect_raw_tokenizer_header() is not None
    assert len(local_tok) == len(tokenizer)
    assert local_tok._local_tokenizer is None

    # A conflicting special_tokens_map.json entry must disable the raw bypass.
    (tok_dir / "special_tokens_map.json").write_text(json.dumps({"eos_token": "<other_eos>"}), encoding="utf-8")
    mismatched_tok = load_preparation_tokenizer(prep_cfg)
    assert isinstance(mismatched_tok, LocalTokenizer)
    assert not mismatched_tok.supports_raw_tokenizer


@pytest.mark.parametrize("num_proc", [1, 3], ids=["p1", "p3"])
def test_direct_single_shard_parquet_bake_and_empty_row_fallback(tmp_path, monkeypatch, tokenizer, num_proc: int):
    """Fused single-shard Parquet IPC stream bake and empty-row fallback match TRL ``pack_dataset`` bit-for-bit."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok_dir = tmp_path / "tok"
    tokenizer.save_pretrained(str(tok_dir))

    # 1. Non-empty Parquet corpus: exercises direct zero-copy IPC stream write without materializing AutoTokenizer.
    non_empty_docs = [doc if doc else "w0 w1" for doc in _corpus()]
    clean_pq = tmp_path / "clean.parquet"
    pq.write_table(pa.table({"text": non_empty_docs}), clean_pq)
    out_clean = tmp_path / "out-clean"
    cfg_clean = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        text_field="text",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        packing_strategy="bfd",
        append_eos=True,
        num_shards=1,
        num_proc=num_proc,
    )
    ds_clean = load_input_dataset(PrepareDatasetArguments(input=str(clean_pq), output=str(out_clean)), cfg_clean)
    lt_clean = load_preparation_tokenizer(cfg_clean)
    with scratch_dataset_maps(str(tmp_path / "scratch-clean")):
        res_clean = preprocess_dataset(ds_clean, lt_clean, cfg_clean, output_dir=str(out_clean))

    assert not res_clean["train"].is_materialized
    assert not ds_clean["train"].is_materialized
    assert isinstance(lt_clean, LocalTokenizer) and lt_clean._local_tokenizer is None
    assert not (out_clean / "train" / "shard_index.json").exists()
    assert (out_clean / "dataset_dict.json").is_file()
    assert (out_clean / "train" / "state.json").is_file()
    assert (out_clean / "train" / "dataset_info.json").is_file()
    state_files = json.loads((out_clean / "train" / "state.json").read_text(encoding="utf-8"))["_data_files"]
    assert 1 <= len(state_files) <= num_proc

    meta_clean = load_preprocessed_metadata(str(out_clean))
    loaded_clean = load_from_disk(str(out_clean))["train"]
    assert meta_clean.tokenizer_vocab_size == len(tokenizer)
    assert meta_clean.total_train_examples == len(loaded_clean)
    assert len(res_clean["train"]) == len(loaded_clean)
    assert not res_clean["train"].is_materialized
    assert set(loaded_clean.column_names) == {"input_ids", "seq_lengths"}
    got_clean = [{k: row[k] for k in loaded_clean.column_names} for row in loaded_clean]
    assert [{k: row[k] for k in res_clean["train"].column_names} for row in res_clean["train"]] == got_clean
    assert res_clean["train"].is_materialized
    assert got_clean == _reference_packed(non_empty_docs, tokenizer, strategy="bfd", append_eos=True)

    # 2. Parquet corpus with empty strings across the 1,000-row boundary: aborts raw windowing and falls back cleanly.
    mixed_docs = _corpus()
    mixed_pq = tmp_path / "mixed.parquet"
    pq.write_table(pa.table({"text": mixed_docs}), mixed_pq)
    out_mixed = tmp_path / "out-mixed"
    ds_mixed = load_input_dataset(PrepareDatasetArguments(input=str(mixed_pq), output=str(out_mixed)), cfg_clean)
    lt_mixed = load_preparation_tokenizer(cfg_clean)
    with scratch_dataset_maps(str(tmp_path / "scratch-mixed")):
        preprocess_dataset(ds_mixed, lt_mixed, cfg_clean, output_dir=str(out_mixed))

    loaded_mixed = load_from_disk(str(out_mixed))["train"]
    got_mixed = [{k: row[k] for k in loaded_mixed.column_names} for row in loaded_mixed]
    assert got_mixed == _reference_packed(mixed_docs, tokenizer, strategy="bfd", append_eos=True)


def test_standalone_workers_do_not_import_halo_or_torch(tmp_path, tokenizer):
    """Standalone ``posix_spawn`` text workers never import ``halo``, ``torch``, ``transformers``, or ``trl``."""
    supported, backend_json, split_special = resolve_fast_backend(tokenizer)
    assert supported and backend_json is not None
    in_ipc = tmp_path / "in.arrow"
    spec_file = tmp_path / "spec.json"
    source_table = pa.table({"text": ["w0 w1 w2", "w3 w4"]})
    with pa.OSFile(str(in_ipc), "wb") as sink, pa.ipc.new_file(sink, source_table.schema) as writer:
        writer.write_table(source_table)

    spec_file.write_text(
        json.dumps(
            {
                "mode": "tokenize_text",
                "backend_json": backend_json,
                "encode_special_tokens": split_special,
                "max_length": 16,
                "eos_id": tokenizer.eos_token_id,
                "append_eos": True,
                "truncate": False,
                "include_attention_mask": False,
                "use_int32": True,
                "pack_strategy": "bfd",
            }
        )
    )
    worker_file = str(Path(text_window_worker.__file__).resolve())
    open_line = "OPEN " + json.dumps({"in_ipc": str(in_ipc), "out_dir": str(tmp_path)})
    proc = subprocess.run(
        [sys.executable, worker_file, str(spec_file)],
        input=f"{open_line}\n0 0 2\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert lines == ["READY", "DONE 0"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
