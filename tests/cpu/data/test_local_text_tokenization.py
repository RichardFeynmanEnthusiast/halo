"""The local checkpoint and Parquet paths preserve the Hugging Face text rows."""

import hashlib
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import ByteLevel, WhitespaceSplit
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.pipeline.text_tokenizer_worker import TEXT_TOKEN_SCHEMA
from halo.data.preprocessed import local_tokenizer, text_tokenization, tokenization
from halo.data.preprocessed.local_tokenizer import LocalTokenizer, apply_tokenizer_overrides
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    load_input_dataset,
    load_tokenizer,
)


class _StubGigatoken:
    """Awkward-shaped ``gigatoken`` double backed by ``Tokenizer.from_file``, with optional load or output faults."""

    def __init__(self, *, fail_load: bool = False, corrupt=None) -> None:
        outer_fail = fail_load
        outer_corrupt = corrupt

        class _Tokenizer:
            def __init__(self, path: str) -> None:
                if outer_fail:
                    raise ValueError("unsupported tokenizer model")
                backend = Tokenizer.from_file(path)
                backend.no_truncation()
                backend.no_padding()
                backend.encode_special_tokens = False
                self._backend = backend

            def encode_batch(self, texts: list[str], *, parallel: bool = True):
                assert parallel is False, "Forked workers must disable gigatoken's internal Rayon pool"
                offsets = [0]
                flat: list[int] = []
                for encoding in self._backend.encode_batch_fast(texts, add_special_tokens=False):
                    ids = outer_corrupt(list(encoding.ids)) if outer_corrupt is not None else encoding.ids
                    flat.extend(ids)
                    offsets.append(len(flat))
                layout = SimpleNamespace(
                    offsets=SimpleNamespace(data=np.asarray(offsets, dtype=np.int64)),
                    content=SimpleNamespace(data=np.asarray(flat, dtype=np.uint32)),
                )
                return SimpleNamespace(layout=layout)

        self.Tokenizer = _Tokenizer


def _expected_text_table(checkpoint, rows: list[str | None], *, max_length: int, pack: bool, eos: bool) -> pa.Table:
    eager = AutoTokenizer.from_pretrained(checkpoint)
    row_fn = build_text_row_processor(eager, max_length, "body", append_eos=eos, truncate=not pack)
    reference = [row_fn({"body": text}) for text in rows]
    return pa.Table.from_pylist([row for row in reference if any(row["attention_mask"])], schema=TEXT_TOKEN_SCHEMA)


def _run_forked_parquet(checkpoint, monkeypatch, rows: list[str | None], *, max_length: int, pack: bool, eos: bool):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    source = checkpoint / "rows.parquet"
    pq.write_table(pa.table({"body": rows, "ignored": list(range(len(rows)))}), source, row_group_size=17)
    config = PreprocessingConfig(
        model_name_or_path=str(checkpoint),
        mode="text",
        text_field="body",
        max_length=max_length,
        pack_sequences=pack,
        append_eos=eos,
        num_proc=2,
    )
    dataset = load_input_dataset(PrepareDatasetArguments(str(source), str(checkpoint / "output")))["train"]
    tokenizer = load_tokenizer(config)
    monkeypatch.setattr(tokenization, "available_cpu_count", lambda: 2)

    def reject_eager(*args, **kwargs):
        pytest.fail("Eligible local text should use the Parquet buffers and pre-fork tokenizer")

    monkeypatch.setattr(type(dataset), "materialize", reject_eager)
    monkeypatch.setattr(LocalTokenizer, "materialize", reject_eager)
    actual = tokenization.tokenize_dataset(dataset, tokenizer, config)
    assert actual.cache_files == []
    assert not dataset.is_materialized
    return actual.data.table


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


@pytest.fixture
def bpe_checkpoint(tmp_path):
    checkpoint_dir = tmp_path / "bpe"
    checkpoint_dir.mkdir()
    specials = ["<unk>", "</s>", "[INST]"]
    alphabet = sorted(ByteLevel.alphabet())
    vocab = {token: idx for idx, token in enumerate([*specials, *alphabet])}
    vocab["ab"] = len(vocab)
    backend = Tokenizer(BPE(vocab=vocab, merges=[("a", "b")]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    backend.post_processor = ByteLevelProcessor(trim_offsets=False)
    added = [AddedToken(token, normalized=False, special=True) for token in specials]
    backend.add_special_tokens(added)
    backend.save(str(checkpoint_dir / "tokenizer.json"))
    (checkpoint_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "backend": "tokenizers",
                "tokenizer_class": PreTrainedTokenizerFast.__name__,
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "extra_special_tokens": specials,
                "added_tokens_decoder": {
                    str(idx): token.__getstate__() | {"__type": "AddedToken"} for idx, token in enumerate(added)
                },
            }
        ),
        encoding="utf-8",
    )
    return checkpoint_dir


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


def test_find_gigatoken_encoder_skips_split_special_tokens_and_load_errors(checkpoint, monkeypatch):
    json_path = checkpoint / "tokenizer.json"
    monkeypatch.setattr(text_tokenization, "gigatoken", _StubGigatoken())
    assert text_tokenization.find_gigatoken_encoder(json_path, split_special_tokens=False) is not None
    assert text_tokenization.find_gigatoken_encoder(json_path, split_special_tokens=True) is None
    monkeypatch.setattr(text_tokenization, "gigatoken", _StubGigatoken(fail_load=True))
    assert text_tokenization.find_gigatoken_encoder(json_path, split_special_tokens=False) is None
    monkeypatch.setattr(text_tokenization, "gigatoken", None)
    assert text_tokenization.find_gigatoken_encoder(json_path, split_special_tokens=False) is None


@pytest.mark.skipif(sys.platform != "linux", reason="The forked tokenizer uses Linux pipe capacity")
@pytest.mark.parametrize(("pack", "eos"), [(True, True), (False, True), (False, False), (True, False)])
def test_local_parquet_fork_matches_hf_and_keeps_rows_in_order(checkpoint, monkeypatch, pack, eos):
    # Expansion forces batches to spill, while gigatoken=None exercises the tokenizers fallback path directly.
    monkeypatch.setattr(text_tokenization, "gigatoken", None)
    rows = (["x", "y", "x y", None, "", " ", "</s>"] * 96)[:-1]
    expected = _expected_text_table(checkpoint, rows, max_length=4, pack=pack, eos=eos)
    actual = _run_forked_parquet(checkpoint, monkeypatch, rows, max_length=4, pack=pack, eos=eos)

    assert actual.equals(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="The forked tokenizer uses Linux pipe capacity")
@pytest.mark.parametrize(
    ("pack", "eos", "max_length"),
    [
        (True, True, 4),
        (False, True, 4),
        (False, True, 1),
        (False, False, 4),
        (True, False, 4),
    ],
)
def test_local_parquet_gigatoken_fast_path_handles_eos_truncation_empties_and_spills(
    checkpoint, monkeypatch, pack, eos, max_length
):
    monkeypatch.setattr(text_tokenization, "gigatoken", _StubGigatoken())

    def reject_tokenizers_fallback(*args, **kwargs):
        pytest.fail("Compatible gigatoken encoder should write directly without falling back to tokenizers")

    monkeypatch.setattr(text_tokenization, "_write_tokenizers_batch", reject_tokenizers_fallback)
    rows = (["x", "y", "x y", None, "", " ", "</s>"] * 50) + ([None, ""] * 140) + ["y", " ", "x"]
    expected = _expected_text_table(checkpoint, rows, max_length=max_length, pack=pack, eos=eos)
    actual = _run_forked_parquet(checkpoint, monkeypatch, rows, max_length=max_length, pack=pack, eos=eos)

    assert actual.equals(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="The forked tokenizer uses Linux pipe capacity")
@pytest.mark.parametrize(
    "stub",
    [
        _StubGigatoken(fail_load=True),
        _StubGigatoken(corrupt=lambda ids: [0, *ids]),
    ],
    ids=["load_error", "probe_divergence"],
)
def test_local_parquet_falls_back_cleanly_when_gigatoken_fails_or_diverges(checkpoint, monkeypatch, stub):
    monkeypatch.setattr(text_tokenization, "gigatoken", stub)

    def reject_gigatoken_worker(*args, **kwargs):
        pytest.fail("Failed or diverging gigatoken encoder must fall back to tokenizers before fork")

    monkeypatch.setattr(text_tokenization, "_write_gigatoken_batch", reject_gigatoken_worker)
    rows = (["x", "y", "x y", None, "", " ", "</s>"] * 80)[:-1]
    expected = _expected_text_table(checkpoint, rows, max_length=4, pack=False, eos=True)
    actual = _run_forked_parquet(checkpoint, monkeypatch, rows, max_length=4, pack=False, eos=True)

    assert actual.equals(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="The forked tokenizer uses Linux pipe capacity")
@pytest.mark.parametrize(("pack", "eos"), [(True, True), (False, True), (False, False), (True, False)])
def test_local_parquet_real_gigatoken_bpe_matches_hf(bpe_checkpoint, monkeypatch, pack, eos):
    pytest.importorskip("gigatoken")

    def reject_tokenizers_fallback(*args, **kwargs):
        pytest.fail("ByteLevel BPE checkpoint should run through the real gigatoken fast path")

    monkeypatch.setattr(text_tokenization, "_write_tokenizers_batch", reject_tokenizers_fallback)
    rows = (["ab", "ab [INST]ab", "Ünïcodé 🚀", None, "", "</s>", "hello world 12345"] * 85)[:-1]
    expected = _expected_text_table(bpe_checkpoint, rows, max_length=6, pack=pack, eos=eos)
    actual = _run_forked_parquet(bpe_checkpoint, monkeypatch, rows, max_length=6, pack=pack, eos=eos)

    assert actual.equals(expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
