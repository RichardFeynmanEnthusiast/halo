"""The local checkpoint and Parquet paths preserve the Hugging Face text rows."""

import hashlib
import json
import sys
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.pipeline.text_tokenizer_worker import TEXT_TOKEN_SCHEMA
from halo.data.preprocessed import local_tokenizer, tokenization
from halo.data.preprocessed.local_tokenizer import LocalTokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    apply_tokenizer_overrides,
    load_input_dataset,
    load_tokenizer,
)


@pytest.fixture
def checkpoint(tmp_path):
    backend = Tokenizer(WordLevel({"<unk>": 0, "</s>": 1, "x": 2, "y": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.normalizer = Replace("x", "x " * 128)
    eos = AddedToken("</s>", normalized=False, special=True)
    backend.add_special_tokens([AddedToken("<unk>", normalized=False, special=True), eos])
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": PreTrainedTokenizerFast.__name__,
                "added_tokens_decoder": {"1": eos.__getstate__() | {"__type": "AddedToken"}},
                "eos_token": {"content": "</s>", "__type": "AddedToken", "normalized": False, "special": True},
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_local_tokenizer_loads_only_settings_until_needed(checkpoint, monkeypatch):
    config = PreprocessingConfig(model_name_or_path=str(checkpoint), mode="text", bos_token="y")
    eager = AutoTokenizer.from_pretrained(checkpoint)
    apply_tokenizer_overrides(eager, config)
    loads = []
    from_pretrained = AutoTokenizer.from_pretrained

    def record_load(*args, **kwargs):
        loads.append(args[0])
        return from_pretrained(*args, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", record_load)
    first, second = load_tokenizer(config), load_tokenizer(config)
    assert isinstance(first, LocalTokenizer)
    assert first.name_or_path == str(checkpoint)
    assert first.tokenizer_json_path == checkpoint / "tokenizer.json"
    assert first.is_fast and first.pad_token == first.eos_token == "</s>"
    assert first.eos_token_id == 1
    assert first.bos_token == "y"
    assert loads == []
    assert len(first) == len(eager)
    assert second("y", add_special_tokens=False) == eager("y", add_special_tokens=False)
    assert type(second.materialize()) is type(eager)
    assert first.materialize() is second.materialize()
    assert (
        hashlib.sha256(first.backend_tokenizer.to_str().encode()).digest()
        == hashlib.sha256(eager.backend_tokenizer.to_str().encode()).digest()
    )
    assert loads == [str(checkpoint)]
    assert load_tokenizer(replace(config, bos_token="x")).materialize().bos_token == "x"
    assert len(loads) == 2


def test_tekken_file_only_blocks_raw_tokenizer_when_native_backend_is_available(checkpoint, monkeypatch):
    (checkpoint / "tekken.json").touch()
    tokenizer = load_tokenizer(PreprocessingConfig(model_name_or_path=str(checkpoint), mode="text"))
    monkeypatch.setattr(local_tokenizer, "is_mistral_common_available", lambda: False)
    assert tokenizer.supports_raw_tokenizer
    monkeypatch.setattr(local_tokenizer, "is_mistral_common_available", lambda: True)
    assert not tokenizer.supports_raw_tokenizer


@pytest.mark.skipif(sys.platform != "linux", reason="The forked tokenizer uses Linux pipe capacity")
@pytest.mark.parametrize(("pack", "eos"), [(True, True), (False, True), (False, False), (True, False)])
def test_local_parquet_fork_matches_hf_and_keeps_rows_in_order(checkpoint, monkeypatch, pack, eos):
    # Expansion forces some batches to spill. Parquet row groups straddle the tokenizer's batch boundaries.
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    rows = (["x", "y", "x y", None, "", " ", "</s>"] * 48)[:-1]
    source = checkpoint / "rows.parquet"
    pq.write_table(pa.table({"body": rows, "ignored": list(range(len(rows)))}), source, row_group_size=17)
    config = PreprocessingConfig(
        model_name_or_path=str(checkpoint),
        mode="text",
        text_field="body",
        max_length=4,
        pack_sequences=pack,
        append_eos=eos,
        num_proc=2,
    )
    dataset = load_input_dataset(PrepareDatasetArguments(str(source), str(checkpoint / "output")))["train"]
    tokenizer = load_tokenizer(config)
    eager = AutoTokenizer.from_pretrained(checkpoint)
    row_fn = build_text_row_processor(eager, 4, "body", append_eos=eos, truncate=not pack)
    reference = [row_fn({"body": text}) for text in rows]
    expected = pa.Table.from_pylist([row for row in reference if any(row["attention_mask"])], schema=TEXT_TOKEN_SCHEMA)
    monkeypatch.setattr(tokenization, "available_cpu_count", lambda: 2)

    def reject_eager(*args, **kwargs):
        pytest.fail("Eligible local text should use the Parquet buffers and pre-fork tokenizer")

    monkeypatch.setattr(type(dataset), "materialize", reject_eager)
    monkeypatch.setattr(LocalTokenizer, "materialize", reject_eager)
    actual = tokenization.tokenize_dataset(dataset, tokenizer, config)

    assert actual.data.table.equals(expected)
    assert actual.cache_files == []
    assert not dataset.is_materialized
