"""Zero-copy Parquet page scanning and parallel page decoding preserve exact text rows and fall back on nulls."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.pipeline.text_tokenizer_worker import TEXT_TOKEN_SCHEMA
from halo.data.preprocessed import text_tokenization, tokenization
from halo.data.preprocessed.local_tokenizer import LocalTokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_pages import decode_parquet_page, scan_parquet_text_pages
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer


class _DirectStubGigatoken:
    def __init__(self, *, corrupt_special: bool = False) -> None:
        outer_corrupt = corrupt_special

        class _Tokenizer:
            def __init__(self, path: str) -> None:
                backend = Tokenizer.from_file(path)
                backend.no_truncation()
                backend.no_padding()
                backend.encode_special_tokens = False
                self._backend = backend

            def encode_batch(self, texts: list[str], *, parallel: bool = True):
                assert parallel is False
                offsets = [0]
                flat: list[int] = []
                for encoding in self._backend.encode_batch_fast(texts, add_special_tokens=False):
                    ids = list(encoding.ids)
                    if outer_corrupt and ids == [1]:
                        ids = [0, 1]
                    flat.extend(ids)
                    offsets.append(len(flat))
                layout = SimpleNamespace(
                    offsets=SimpleNamespace(data=np.asarray(offsets, dtype=np.int64)),
                    content=SimpleNamespace(data=np.asarray(flat, dtype=np.uint32)),
                )
                return SimpleNamespace(layout=layout)

        self.Tokenizer = _Tokenizer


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
            }
        ),
        encoding="utf-8",
    )
    return checkpoint_dir


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("version", ["1.0", "2.6"])
@pytest.mark.parametrize("use_dictionary", [True, False])
def test_parquet_pages_decodes_plain_and_rle_dictionary_across_versions(
    tmp_path, compression, version, use_dictionary
):
    # Mix repeated strings (RLE_DICTIONARY) with high-cardinality strings (PLAIN fallback) across multiple row groups,
    # alongside a nested struct sibling column so leaf column indexing differs from top-level field order.
    repeated = ["alpha beta", "", "gamma", "alpha beta", "Ünïcodé — 🚀", ""] * 220
    unique = [f"document-{idx}-" + ("x" * (idx % 37)) for idx in range(1800)]
    rows = repeated + unique
    meta_col = [{"a": idx, "b": idx + 1} for idx in range(len(rows))]
    parquet_path = tmp_path / "mixed.parquet"
    pq.write_table(
        pa.table({"meta": meta_col, "text": rows, "tail": list(range(len(rows)))}),
        parquet_path,
        compression=compression,
        version=version,
        use_dictionary=use_dictionary,
        row_group_size=900,
        data_page_size=1024,
    )

    pages = scan_parquet_text_pages(parquet_path, "text")
    assert pages is not None
    with pages:
        assert pages.num_rows == len(rows)
        assert pages.first_nonempty_sample() == "alpha beta"
        dict_cache: dict[int, list[str]] = {}
        decoded: list[str] = []
        for page_slice in pages.slices:
            decoded.extend(decode_parquet_page(pages, page_slice, dict_cache))

    assert decoded == [row for row in rows if row]


def test_parquet_pages_splits_oversized_single_page_into_balanced_slices(tmp_path):
    rows = [f"row-{idx % 7}" if idx % 11 else "" for idx in range(5000)]
    parquet_path = tmp_path / "single_page.parquet"
    pq.write_table(
        pa.table({"text": rows}),
        parquet_path,
        compression="SNAPPY",
        use_dictionary=True,
        data_page_size=1 << 24,
    )

    pages = scan_parquet_text_pages(parquet_path, "text")
    assert pages is not None
    with pages:
        assert len(pages.pages) == 1
        assert len(pages.slices) == 10
        dict_cache: dict[int, list[str]] = {}
        decoded = [text for sl in pages.slices for text in decode_parquet_page(pages, sl, dict_cache)]
    assert decoded == [row for row in rows if row]


@pytest.mark.parametrize(
    ("column", "compression", "field"),
    [
        (pa.array(["ok", None, "after-null"], type=pa.string()), "SNAPPY", "text"),
        (pa.array(["ok", " compressed "], type=pa.string()), "GZIP", "text"),
        (pa.array([b"raw", b"bytes"], type=pa.binary()), "SNAPPY", "text"),
        (pa.array([[1, 2], [3]], type=pa.list_(pa.int32())), "SNAPPY", "text"),
        (pa.array(["ok", "fine"], type=pa.string()), "SNAPPY", "missing_field"),
    ],
    ids=["nulls_present", "unsupported_gzip", "binary_not_utf8", "repeated_list", "missing_column"],
)
def test_scan_parquet_text_pages_returns_none_on_unsupported_inputs(tmp_path, column, compression, field):
    parquet_path = tmp_path / "unsupported.parquet"
    pq.write_table(pa.table({"text": column}), parquet_path, compression=compression)

    assert scan_parquet_text_pages(parquet_path, field) is None


def test_in_process_page_table_matches_hf_across_options(bpe_checkpoint, tmp_path):
    rows = (["ab", "", "ab [INST]ab", "Ünïcodé 🚀", " ", "</s>", "hello world 12345"] * 120) + [""]
    parquet_path = tmp_path / "in_proc.parquet"
    pq.write_table(
        pa.table({"body": rows}), parquet_path, compression="SNAPPY", use_dictionary=True, data_page_size=512
    )

    backend = Tokenizer.from_file(str(bpe_checkpoint / "tokenizer.json"))
    eager = AutoTokenizer.from_pretrained(bpe_checkpoint)
    for pack in (True, False):
        for eos in (True, False):
            row_fn = build_text_row_processor(eager, 5, "body", append_eos=eos, truncate=not pack)
            expected = pa.Table.from_pylist(
                [out for r in rows if (out := row_fn({"body": r}))["input_ids"] and any(out["attention_mask"])],
                schema=TEXT_TOKEN_SCHEMA,
            )
            eos_id = eager.eos_token_id if eos else None
            cap = None if pack else 5 - int(eos_id is not None)
            pages = scan_parquet_text_pages(parquet_path, "body")
            assert pages is not None
            with pages:
                actual = text_tokenization.build_forked_page_table(
                    pages, backend, workers=1, cap=cap, eos_id=eos_id, split_special_tokens=False
                )
            assert actual.equals(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="Forked Parquet page streaming runs on Linux")
@pytest.mark.parametrize(("pack", "eos"), [(True, True), (False, True), (False, False), (True, False)])
def test_forked_page_streaming_skips_read_table_and_tokenizer_from_file(
    bpe_checkpoint, monkeypatch, tmp_path, pack, eos
):
    monkeypatch.setattr(text_tokenization, "gigatoken", _DirectStubGigatoken())
    monkeypatch.setattr(text_tokenization, "_DIRECT_GIGATOKEN_MIN_BYTES", 0)
    monkeypatch.setattr(tokenization, "available_cpu_count", lambda: 2)

    rows = (["ab", "", "ab [INST]ab", "Ünïcodé 🚀", " ", "</s>", "hello world 12345"] * 320) + ["ab"]
    assert len(rows) > 2000
    parquet_path = tmp_path / "streamed.parquet"
    pq.write_table(
        pa.table({"body": rows, "extra": list(range(len(rows)))}),
        parquet_path,
        compression="SNAPPY",
        use_dictionary=True,
        row_group_size=1100,
        data_page_size=512,
    )

    eager = AutoTokenizer.from_pretrained(bpe_checkpoint)
    row_fn = build_text_row_processor(eager, 6, "body", append_eos=eos, truncate=not pack)
    expected = pa.Table.from_pylist(
        [out for r in rows if (out := row_fn({"body": r}))["input_ids"] and any(out["attention_mask"])],
        schema=TEXT_TOKEN_SCHEMA,
    )

    config = PreprocessingConfig(
        model_name_or_path=str(bpe_checkpoint),
        mode="text",
        text_field="body",
        max_length=6,
        pack_sequences=pack,
        append_eos=eos,
        num_proc=2,
    )
    dataset = load_input_dataset(PrepareDatasetArguments(str(parquet_path), str(tmp_path / "out")))["train"]
    tokenizer = load_tokenizer(config)

    # Allow _DirectStubGigatoken.__init__ to build its internal oracle once, then forbid any Halo Tokenizer.from_file
    # or pq.read_table call during tokenize_dataset.
    stub_cls = text_tokenization.gigatoken.Tokenizer
    real_from_file = Tokenizer.from_file
    from_file_calls = 0

    def guarded_from_file(path):
        nonlocal from_file_calls
        from_file_calls += 1
        return real_from_file(path)

    monkeypatch.setattr(Tokenizer, "from_file", guarded_from_file)
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: pytest.fail("Zero-null Snappy Parquet must not read_table"))
    monkeypatch.setattr(LocalTokenizer, "materialize", lambda self: pytest.fail("Must not materialize HF tokenizer"))
    assert stub_cls is not None

    actual = tokenization.tokenize_dataset(dataset, tokenizer, config)
    assert from_file_calls == 1, "Only gigatoken itself should parse tokenizer.json on the direct BPE header path"
    assert actual.data.table.equals(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="Forked Parquet page streaming runs on Linux")
def test_header_probe_catches_corrupt_special_token_and_falls_back(bpe_checkpoint, monkeypatch, tmp_path):
    monkeypatch.setattr(text_tokenization, "gigatoken", _DirectStubGigatoken(corrupt_special=True))
    monkeypatch.setattr(text_tokenization, "_DIRECT_GIGATOKEN_MIN_BYTES", 0)
    monkeypatch.setattr(tokenization, "available_cpu_count", lambda: 2)
    monkeypatch.setattr(
        text_tokenization,
        "_write_gigatoken_batch",
        lambda *a, **kw: pytest.fail("Corrupt special-token ID must fall back to tokenizers"),
    )

    rows = ["ab", "</s>", "ab [INST]ab", ""] * 600
    parquet_path = tmp_path / "corrupt_probe.parquet"
    pq.write_table(pa.table({"body": rows}), parquet_path, compression="SNAPPY", data_page_size=512)

    eager = AutoTokenizer.from_pretrained(bpe_checkpoint)
    row_fn = build_text_row_processor(eager, 6, "body", append_eos=True, truncate=True)
    expected = pa.Table.from_pylist(
        [out for r in rows if (out := row_fn({"body": r}))["input_ids"] and any(out["attention_mask"])],
        schema=TEXT_TOKEN_SCHEMA,
    )
    config = PreprocessingConfig(
        model_name_or_path=str(bpe_checkpoint),
        mode="text",
        text_field="body",
        max_length=6,
        pack_sequences=False,
        append_eos=True,
        num_proc=2,
    )
    dataset = load_input_dataset(PrepareDatasetArguments(str(parquet_path), str(tmp_path / "out")))["train"]
    tokenizer = load_tokenizer(config)
    actual = tokenization.tokenize_dataset(dataset, tokenizer, config)
    assert actual.data.table.equals(expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
